"""CUDA Triton kernel parity for ButterflyRes (forward and backward gradients vs pure-PyTorch fallback)."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from nexttransformer.methods import butterfly_res as bf_mod
from nexttransformer.models.config import debug_config
from nexttransformer.models.lm import build_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton kernel parity")


def close_bf16(actual, expected, relative=.015, norm_atol=1e-4):
    a, b = actual.float(), expected.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert (a - b).norm() <= relative * b.norm() + norm_atol
    assert (a - b).abs().max() <= relative * 4 * b.abs().max().clamp_min(1e-8) + norm_atol + 1e-5


@pytest.mark.parametrize("n_roles,reverse_bf", [(3, False), (1, True)])
def test_sublayer_triton_matches_pytorch_forward_and_backward(n_roles, reverse_bf):
    torch.manual_seed(42)
    B, T, G, S, Dh = 2, 16, 4, 8, 64
    sub = bf_mod.ButterflySublayer(width=G * Dh, groups=G, streams=S, n_roles=n_roles, rank=16, reverse_bf=reverse_bf).cuda().bfloat16()
    sub.reset_parameters()
    with torch.no_grad():
        sub.W_r2.normal_(std=.05)
        sub.W_p2.normal_(std=.05)
    next_k = (torch.randn(G, S, Dh, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_()

    def run(use_triton):
        X = torch.randn(B, T, G, S, Dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y = torch.randn(B, T, G * Dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with patch.object(bf_mod, "can_use_butterfly_triton", return_value=use_triton):
            u, fb = sub.read(X)
            X_out, _ = sub.write(X, y, fb, next_K=(next_k if use_triton else None))
        u_sum = u if n_roles == 1 else sum(u)
        return X, y, u_sum, X_out

    torch.manual_seed(7)
    X_t, y_t, u_t, out_t = run(True)
    torch.manual_seed(7)
    X_p, y_p, u_p, out_p = run(False)

    close_bf16(u_t, u_p)
    close_bf16(out_t, out_p)

    gu = torch.randn_like(u_t)
    go = torch.randn_like(out_t)
    params = list(sub.parameters())
    grads_t = torch.autograd.grad((u_t * gu).sum() + (out_t * go).sum(), (X_t, y_t, *params))
    grads_p = torch.autograd.grad((u_p * gu).sum() + (out_p * go).sum(), (X_p, y_p, *params))
    for gt, gp in zip(grads_t, grads_p):
        close_bf16(gt, gp, relative=.03, norm_atol=.01)


def test_full_model_hidden_triton_vs_pytorch_parity():
    c = replace(debug_config("butterfly_res", sequence_len=16), width=256, heads=4, layers=3,
                options=dict(streams=8, groups=4, rank=16))
    model = build_model(c, "cuda").bfloat16()
    with torch.no_grad():
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=.03)
            block.mlp.c_proj.weight.normal_(std=.03)
        for name, p in model.named_parameters():
            if name.startswith("residual_maps.") and (name.endswith(".W_r2") or name.endswith(".W_p2")):
                p.normal_(std=.05)
    tokens = torch.randint(c.vocab_size, (2, 16), device="cuda")
    actual = model._ordinary_hidden(tokens)[0]
    with patch.object(bf_mod, "can_use_butterfly_triton", return_value=False):
        expected = model._ordinary_hidden(tokens)[0]
    close_bf16(actual, expected, relative=.02)

    params = [p for p in model.parameters() if p.requires_grad and p is not model.lm_head.weight]
    grad = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, params, grad)
    gb = torch.autograd.grad(expected, params, grad)
    err2 = sum((a.float() - b.float()).square().sum() for a, b in zip(ga, gb))
    ref2 = sum(b.float().square().sum() for b in gb)
    assert torch.sqrt(err2 / ref2) < .015
