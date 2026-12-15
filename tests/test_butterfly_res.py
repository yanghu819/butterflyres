"""ButterflyRes: SO(8) butterfly orthogonality, independent oracle, causality, optimizer ownership and cost ledger."""
from dataclasses import replace
import io

import pytest
import torch
from torch.nn import functional as F

from nanochat.common import COMPUTE_DTYPE
from nexttransformer.methods.butterfly_res import _butterfly_so8, frozen
from nexttransformer.models.backbone import norm
from nexttransformer.models.config import candidate_config, debug_config
from nexttransformer.models.lm import build_model
from nexttransformer.protocol.compute import Ledger, attention_rules, audit_graph, count_optimizer
from nexttransformer.protocol.spec import load_config, write_config
from nexttransformer.training.optimizer import parameter_groups


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def config(layers=3, sequence_len=8):
    c = debug_config("butterfly_res", sequence_len=sequence_len)
    return replace(c, layers=layers)


def activate(model):
    """Move zero-initialized projections and routers off Step-0 identity so every path is exercised."""
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
        for name, p in model.named_parameters():
            if name.startswith("residual_maps.") and (name.endswith(".W_r2") or name.endswith(".W_p2")):
                p.normal_(std=.05)


def givens_matrix_so8(theta_12, reverse=False):
    """Explicit 8x8 orthogonal matrix built as a product of 12 Givens rotations."""
    M = torch.eye(8, dtype=theta_12.dtype, device=theta_12.device)
    stages = ((1, 0), (2, 4), (4, 8))
    if reverse:
        stages = stages[::-1]
    for stride, offset in stages:
        G = torch.eye(8, dtype=theta_12.dtype, device=theta_12.device)
        k = 0
        for base in range(0, 8, 2 * stride):
            for j in range(stride):
                i0, i1 = base + j, base + j + stride
                ang = theta_12[offset + k]
                c, s = torch.cos(ang), torch.sin(ang)
                G[i0, i0], G[i0, i1] = c, -s
                G[i1, i0], G[i1, i1] = s, c
                k += 1
        M = G @ M
    return M


@pytest.mark.parametrize("reverse", [False, True])
def test_butterfly_so8_is_exact_orthogonal_and_matches_matrix_product(reverse):
    x = torch.randn(2, 5, 3, 8, 12, dtype=torch.float64, requires_grad=True)
    theta = torch.randn(2, 5, 3, 12, dtype=torch.float64, requires_grad=True)
    y = _butterfly_so8(x, theta, reverse=reverse)
    # Exact norm preservation across the 8 streams for every token, group, and channel
    torch.testing.assert_close(y.square().sum(dim=-2), x.square().sum(dim=-2), rtol=1e-12, atol=1e-12)
    # Exact invertibility by negating angles in reversed stage order
    x_rec = _butterfly_so8(y, -theta, reverse=not reverse)
    torch.testing.assert_close(x_rec, x, rtol=1e-12, atol=1e-12)
    # Exact agreement with explicit 8x8 SO(8) matrix multiplication (det = +1)
    M = givens_matrix_so8(theta[0, 0, 0], reverse=reverse)
    torch.testing.assert_close(M.T @ M, torch.eye(8, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.linalg.det(M), torch.tensor(1.0, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(y[0, 0, 0], M @ x[0, 0, 0], rtol=1e-12, atol=1e-12)
    # Finite gradients through both x and theta
    y.square().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(theta.grad).all()


def hidden_oracle(model, tokens):
    """Independent scalar-loop reference implementation of ButterflyResModel._ordinary_hidden."""
    x0 = model._embed_reference(tokens)
    B, T, D = x0.shape
    G, S = model.bf_groups, model.bf_streams
    Dh = D // G
    X = x0.view(B, T, G, 1, Dh).expand(B, T, G, S, Dh).contiguous()
    for s, rm in enumerate(model.residual_maps[:-1]):
        Xf = X.float()
        X_hat = Xf * torch.rsqrt(Xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
        e_x = (X_hat * X_hat.mean(dim=-2, keepdim=True)).mean(dim=-1)
        s_r = (X_hat * rm.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * G * S).to(X.dtype)
        h_r = F.silu(F.linear(ctx_r, rm.W_r1.to(X.dtype))).float()
        h_r = (h_r * torch.rsqrt(h_r.square().mean(dim=-1, keepdim=True) + 1e-6)).to(X.dtype)
        dr = (F.linear(h_r, rm.W_r2.to(X.dtype)).float() * (rm.rank ** -0.5)).view(B, T, rm.n_roles, G, S)
        if rm.n_roles == 1:
            u = ((rm.R_c[0].float() + dr[:, :, 0].unsqueeze(-1)) * Xf).sum(dim=-2).to(X.dtype).reshape(B, T, D)
            dr_mean = dr[:, :, 0]
            y = model.transformer.h[s // 2].mlp(norm(u))
        else:
            us = [((rm.R_c[i].float() + dr[:, :, i].unsqueeze(-1)) * Xf).sum(dim=-2).to(X.dtype).reshape(B, T, D)
                  for i in range(3)]
            dr_mean = dr.mean(dim=2)
            y = model._attention_branch_qkv(us[0], us[1], us[2], tokens, s // 2)
        yf = y.view(B, T, G, Dh).float()
        y_hat = yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 1e-2)
        m = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * rm.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * G * S).to(X.dtype)
        h_w = F.silu(F.linear(ctx_w, rm.W_p1.to(X.dtype))).float()
        h_w = (h_w * torch.rsqrt(h_w.square().mean(dim=-1, keepdim=True) + 1e-6)).to(X.dtype)
        post = (F.linear(h_w, rm.W_p2.to(X.dtype)).float() * (rm.rank ** -0.5)).view(B, T, G, 12 + 2 * S)
        theta, dw, g = post.split((12, S, S), dim=-1)
        x_rot = torch.empty_like(Xf)
        for bi in range(B):
            for ti in range(T):
                for gi in range(G):
                    M = givens_matrix_so8(theta[bi, ti, gi], reverse=(s % 2 == 1))
                    x_rot[bi, ti, gi] = M @ Xf[bi, ti, gi]
        X = (x_rot * (1.0 + g).unsqueeze(-1) + (rm.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)).to(X.dtype)
    readout = model.residual_maps[-1]
    return (X.float() * readout.readout_r.float()).sum(dim=-2).to(X.dtype).reshape(B, T, D)


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_matches_independent_oracle_forward_and_all_gradients(layers):
    c = config(layers=layers, sequence_len=4)
    model = build_model(c)
    activate(model)
    tokens = torch.randint(c.vocab_size, (1, c.sequence_len))
    actual, backout = model._ordinary_hidden(tokens)
    expected = hidden_oracle(model, tokens)
    assert backout is None
    fwd_tol = dict(rtol=2e-2, atol=2e-3) if COMPUTE_DTYPE == torch.bfloat16 else dict(rtol=1e-5, atol=1e-6)
    bwd_tol = dict(rtol=2e-2, atol=2e-3) if COMPUTE_DTYPE == torch.bfloat16 else dict(rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual, expected, **fwd_tol)
    params = [p for p in model.parameters() if p.requires_grad and p is not model.lm_head.weight]
    actual_grad = torch.autograd.grad(actual.square().mean(), params, retain_graph=True)
    oracle_grad = torch.autograd.grad(expected.square().mean(), params)
    for a, b in zip(actual_grad, oracle_grad):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, **bwd_tol)


def test_initialization_optimizer_groups_frozen_and_gradients():
    model = build_model(config())
    model.set_training_stage(0)
    # Zero-initialized output router weights and exact zero-sum mean around 1/8 and 1.0
    for rm in model.residual_maps[:-1]:
        assert not rm.W_r2.any() and not rm.W_p2.any()
        torch.testing.assert_close(rm.R_c.mean(dim=-2), torch.full_like(rm.R_c.mean(dim=-2), 1.0 / 8.0), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rm.W_c.mean(dim=-2), torch.ones_like(rm.W_c.mean(dim=-2)), rtol=1e-5, atol=1e-6)
    readout = model.residual_maps[-1]
    torch.testing.assert_close(readout.readout_r.mean(dim=-2), torch.full_like(readout.readout_r.mean(dim=-2), 1.0 / 8.0), rtol=1e-5, atol=1e-6)

    # Every residual_maps parameter is owned by AdamW with zero weight decay; unused shell params are frozen
    owners = {name: group for group in parameter_groups(model) for name in group["parameter_names"]}
    res_names = [n for n, _ in model.named_parameters() if n.startswith("residual_maps.")]
    assert res_names
    for name, p in model.named_parameters():
        if name in frozen:
            assert not p.requires_grad and name not in owners
        elif name.startswith("residual_maps."):
            assert owners[name]["kind"] == "adamw" and owners[name]["weight_decay"] == 0.0

    # All trainable parameters receive finite gradients on a backward pass
    activate(model)
    tokens = torch.randint(model.config.vocab_size, (2, model.config.sequence_len))
    loss = model(tokens, tokens)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name


def test_causality_and_batch_isolation():
    model = build_model(config())
    activate(model)
    model.eval()
    c = model.config
    x = torch.randint(c.vocab_size, (2, c.sequence_len))
    changed = x.clone()
    changed[0, 4:] = (changed[0, 4:] + 7) % c.vocab_size
    changed[1] = (changed[1] + 13) % c.vocab_size
    with torch.no_grad():
        first = model(x)
        second = model(changed)
    torch.testing.assert_close(first[0, :4], second[0, :4], rtol=0, atol=0)
    torch.testing.assert_close(first, model(x), rtol=0, atol=0)


def test_checkpoint_config_roundtrip_and_invalid_options(tmp_path):
    model = build_model(config())
    activate(model)
    model.eval()
    x = torch.randint(model.config.vocab_size, (2, model.config.sequence_len))
    with torch.no_grad():
        expected = model(x)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    restored = build_model(model.config, seed=123).eval()
    restored.load_state_dict(torch.load(buf, weights_only=True), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), expected, rtol=0, atol=0)

    path = tmp_path / "butterfly_res.json"
    write_config(path, model.config)
    assert load_config(path) == model.config
    assert candidate_config("butterfly_res").width == 1536
    assert candidate_config("butterfly_res").mlp_width == 6016

    with pytest.raises(ValueError, match="streams=8"):
        replace(model.config, options=dict(model.config.options, streams=4))
    with pytest.raises(ValueError, match="rank"):
        replace(model.config, options=dict(model.config.options, rank=0))
    with pytest.raises(ValueError, match="groups"):
        replace(model.config, options=dict(model.config.options, groups=5))
    with pytest.raises(ValueError, match="full causal"):
        replace(model.config, window_pattern="SSSL")


def test_cost_ledger_covers_all_operators():
    model = build_model(config(layers=2, sequence_len=4))
    model.set_training_stage(0)
    ledger = Ledger()
    tokens = torch.zeros((2, 4), dtype=torch.long)
    with attention_rules(model, ledger, "joint"), ledger:
        loss = model(tokens, tokens)
        ledger.phase = "backward"
        loss.backward()
    count_optimizer(model, ledger)
    proof = ledger.report()
    assert not proof["unknown"], proof["unknown"]
    assert all(proof["phases"][phase] > 0 for phase in ("forward", "backward", "optimizer"))


@pytest.mark.skipif(torch.__version__ != "2.9.1+cu128", reason="formal FakeTensor proof requires audited PyTorch")
def test_formal_fake_tensor_audit():
    proof = audit_graph(config(layers=2, sequence_len=4), batch=2)
    assert not proof["unknown"], proof["unknown"]
    assert all(proof["phases"][phase] > 0 for phase in ("forward", "backward", "optimizer"))
    assert any("optimizer/" in op for op in proof["operators"])
