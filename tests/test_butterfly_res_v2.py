"""Unit tests for ButterflyRes v2 (Bounded Reversible SO(8) + Weight-Fused SO(H) Attention)."""
import torch
from nexttransformer.methods.butterfly_res_v2 import ButterflyAttnProj, _soh_stage_pairs
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model


def test_butterfly_attn_soh_orthogonality_and_identity():
    for n_head in (4, 6, 8, 12, 16):
        pairs = _soh_stage_pairs(n_head, 4)
        for st in pairs:
            flat = [idx for p in st for idx in p]
            assert sorted(flat) == list(range(n_head))
        th = torch.randn(len(pairs) * (n_head // 2))
        R = ButterflyAttnProj._build_soh(th, n_head, pairs)
        assert (R.T @ R - torch.eye(n_head)).abs().max().item() < 1e-5
        assert abs(torch.linalg.det(R).item() - 1.0) < 1e-5
        R0 = ButterflyAttnProj._build_soh(torch.zeros_like(th), n_head, pairs, gain_vec=torch.zeros(n_head))
        assert (R0 - torch.eye(n_head)).abs().max().item() == 0.0
        if n_head == 12:
            assert len({tuple(sorted(p)) for st in pairs for p in st}) == 24


def test_butterfly_res_v2_causality_and_grads():
    cfg = debug_config("butterfly_res_v2")
    model = build_model(cfg, torch.device("cpu"), seed=42)
    T = cfg.sequence_len
    half = T // 2
    idx = torch.randint(0, cfg.vocab_size, (2, T))

    model.eval()
    with torch.no_grad():
        out1 = model(idx)
        idx2 = idx.clone()
        idx2[:, half:] = (idx2[:, half:] + 5) % cfg.vocab_size
        out2 = model(idx2)
        assert (out1[:, :half] - out2[:, :half]).abs().max().item() == 0.0

    model.train()
    loss = model(idx).square().mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
    attn_bf = model.residual_maps[0]
    assert attn_bf.theta_o.grad is not None and attn_bf.gain_o.grad is not None
    assert attn_bf.theta_q.grad is not None and attn_bf.theta_k.grad is not None
