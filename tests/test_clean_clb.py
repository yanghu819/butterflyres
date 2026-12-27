"""Comprehensive CPU CI + CUDA 6-Gate Parity, Zero-Y-Leakage, Causality & Deep FP32-Master Tests for Pure Zero-x0 Clean-CLB."""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if (_ROOT / "nexttransformer").is_dir() and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest
import torch

from nexttransformer.models.config import candidate_config
from nexttransformer.models.lm import build_model


CUDA_CASES = [
    # (label, S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ep, en)
    ("S4_G8_strict_clean",   4, 8, 1, "scalar",  24, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
    ("S4_G8_M00_open_ihc",   4, 8, 1, "channel", 24, "silu_rmsnorm", True,  False, False, False, 0.12, 0.68),
    ("S4_G8_M01_open_so4",   4, 8, 1, "channel", 24, "silu_rmsnorm", True,  False, False, True,  0.12, 0.68),
    ("S4_G8_M10_cl_ihc",     4, 8, 1, "channel", 24, "silu_rmsnorm", True,  False, True,  False, 0.12, 0.68),
    ("S4_G8_linear_sem",     4, 8, 1, "channel", 24, "linear",       True,  False, True,  True,  0.12, 0.68),
    ("S4_G8_sem_only",       4, 8, 1, "channel", 24, "silu_rmsnorm", False, False, True,  True,  0.12, 0.68),
    ("S4_G8_geo_only",       4, 8, 1, "channel",  0, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
    ("S4_G8_3role_asym",     4, 8, 3, "channel", 24, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
    ("S8_G8_1role_dropin",   8, 8, 1, "channel", 24, "silu_rmsnorm", True,  True,  True,  True,  0.12, 0.68),
    ("S8_G8_1role_scalar",   8, 8, 1, "scalar",  24, "silu_rmsnorm", True,  True,  True,  True,  0.12, 0.68),
    ("S8_G8_M01_open_so8",   8, 8, 1, "channel", 24, "silu_rmsnorm", True,  True,  False, True,  0.12, 0.68),
    ("S8_G8_sem_only",       8, 8, 1, "channel", 24, "silu_rmsnorm", False, False, True,  True,  0.12, 0.68),
    ("S8_G8_wphi_only",      8, 8, 1, "channel", 24, "silu_rmsnorm", False, True,  True,  True,  0.12, 0.68),
    ("S8_G8_geo_only",       8, 8, 1, "channel",  0, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
    ("S8_flagship_3role",    8, 8, 3, "channel", 24, "silu_rmsnorm", True,  True,  True,  True,  0.12, 0.68),
    ("S4_G1_scalar_ref",     4, 1, 1, "scalar",  24, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
    ("S4_G1_chan_ref",       4, 1, 1, "channel", 24, "silu_rmsnorm", True,  False, True,  True,  0.12, 0.68),
]


def _make_cfg(S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ep, en, layers=4, width=512, heads=4, mlp_width=1024, anchor_every=2):
    opts = (
        ("anchor_every", anchor_every), ("attn_roles", roles), ("ctrl_act", act),
        ("eps_gamma", ep), ("eps_neg", en), ("groups", G), ("rank_h", rh),
        ("read_mode", rmode), ("streams", S), ("use_geo", ugeo), ("use_rot", urot),
        ("use_wphi", uwphi), ("use_y_fb", uyfb),
    )
    return dataclasses.replace(
        candidate_config("clean_clb"),
        scale="debug", layers=layers, width=width, heads=heads, mlp_width=mlp_width,
        sequence_len=32, vocab_size=128, options=opts,
    )


def _perturb_model_(m, S: int) -> None:
    with torch.no_grad():
        m.lm_head.weight.normal_(0, 0.05)
        for b in m.transformer.h:
            b.attn.c_proj.weight.normal_(0, 0.05)
            b.mlp.c_proj.weight.normal_(0, 0.05)
        for rm in m.residual_maps[1:]:
            rm.p_0.normal_(0, 0.12)
            rm.p_0[:, rm.n_wings + S :] += 1.0
            if rm.W_geo is not None:
                rm.W_geo.normal_(0, 0.05)
            if rm.W_2 is not None:
                rm.W_2.normal_(0, 0.05)


def test_clean_clb_cpu_smoke_causality_and_zero_y_leak():
    """CPU-CI safe test: builds S=4 & S=8 zero-x0 reference paths, checks finite grads, causality, and open-loop zero-Y-leakage."""
    torch.manual_seed(0)
    for S, roles, uwphi, uyfb, ep, en in [
        (4, 1, False, False, 0.12, 0.68),
        (8, 3, True,  True,  0.12, 0.68),
        (8, 1, True,  False, 0.12, 0.68),
    ]:
        mc = _make_cfg(S, 4, roles, "channel", 8, "silu_rmsnorm", True, uwphi, uyfb, True, ep, en, layers=2, width=32, heads=2, mlp_width=64)
        m = build_model(mc)
        _perturb_model_(m, S)
        idx = torch.randint(0, 128, (2, 16))
        tgt = torch.randint(0, 128, (2, 16))
        loss = m(idx, tgt)
        loss.backward()
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"CPU grad failure: {n}"
        with torch.no_grad():
            idx2 = idx.clone()
            idx2[:, 8:] = torch.randint(0, 128, (2, 8))
            h1, _ = m._ordinary_hidden(idx)
            h2, _ = m._ordinary_hidden(idx2)
            assert (h1[:, :8] - h2[:, :8]).abs().max().item() == 0.0
        if not uyfb:
            with torch.no_grad():
                rm0 = m.residual_maps[1]
                X_t = torch.randn(2, 8, 4, S, 8, dtype=torch.float32)
                u_b = torch.randn(2, 8, 32, dtype=torch.float32)
                y0 = torch.zeros(2, 8, 4, 8, dtype=torch.float32)
                y1 = torch.randn(2, 8, 4, 8, dtype=torch.float32)
                y2 = 2.0 * y1

                def _run_one(yy):
                    if S == 4:
                        from nexttransformer.methods.clean_clb.kernels_s4 import ref_clb_s4_step
                        cs = rm0.build_ctrl_sem(u_b, yy.view(2, 8, 32))
                        return ref_clb_s4_step(X_t, yy, rm0.p_0, rm0.R_c_next, rm0.W_geo, cs, m.eps_pos, m.eps_neg, rm0.reverse_bf, False, True)[0]
                    from nexttransformer.methods.clean_clb.kernels_s8 import ref_clb_s8_feat26, ref_clb_s8_step
                    f26 = ref_clb_s8_feat26(X_t, yy, False)
                    pf = f26.reshape(2, 8, 4 * 26) if rm0.W_phi is not None else None
                    cs = rm0.build_ctrl_sem(u_b, yy.view(2, 8, 32), pf)
                    cg = torch.einsum("btgf,gfc->btgc", f26, rm0.W_geo)
                    return ref_clb_s8_step(X_t, yy, rm0.p_0, rm0.R_c_next, cs + cg, m.eps_pos, m.eps_neg, rm0.reverse_bf, True)[0]

                o0, o1, o2 = _run_one(y0), _run_one(y1), _run_one(y2)
                assert ((o2 - o1) - (o1 - o0)).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel parity")
@pytest.mark.parametrize("case", CUDA_CASES, ids=[c[0] for c in CUDA_CASES])
def test_clean_clb_cuda_6gate(case):
    label, S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ep, en = case
    device = "cuda"
    mc = _make_cfg(S, G, roles, rmode, rh, act, ugeo, uwphi, uyfb, urot, ep, en)
    torch.manual_seed(42)
    m_ref = build_model(mc).to(device=device, dtype=torch.bfloat16)
    _perturb_model_(m_ref, S)
    m_tri = build_model(mc).to(device=device, dtype=torch.bfloat16)
    m_tri.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    os.environ["CLB_TRITON"] = "0"
    loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    os.environ["CLB_TRITON"] = "1"
    loss_tri = m_tri(idx, tgt)
    loss_tri.backward()

    ldiff = abs(loss_ref.item() - loss_tri.item())
    min_cos, worst, checked = 1.0, "", 0
    for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        assert pr.grad is not None and pt.grad is not None, f"{label}: grad mismatch {n}"
        gr, gt = pr.grad.float().reshape(-1), pt.grad.float().reshape(-1)
        if gr.norm().item() < 1e-6 and gt.norm().item() < 1e-6:
            continue
        checked += 1
        cos = torch.nn.functional.cosine_similarity(gr, gt, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n

    with torch.no_grad():
        os.environ["CLB_TRITON"] = "1"
        idx2 = idx.clone()
        idx2[:, 16:] = torch.randint(0, 128, (2, 16), device=device)
        h1, _ = m_tri._ordinary_hidden(idx)
        h2, _ = m_tri._ordinary_hidden(idx2)
        cdiff = (h1[:, :16] - h2[:, :16]).float().abs().max().item()

    aerr_str = ""
    if not uyfb:
        with torch.no_grad():
            rm0 = m_tri.residual_maps[1]
            X_t = torch.randn(2, 16, G, S, 512 // G, device=device, dtype=torch.float32)
            u_b = torch.randn(2, 16, 512, device=device, dtype=torch.bfloat16)
            y0 = torch.zeros(2, 16, G, 512 // G, device=device, dtype=torch.bfloat16)
            y1 = torch.randn(2, 16, G, 512 // G, device=device, dtype=torch.bfloat16)
            y2 = 2.0 * y1

            def _run_one(yy):
                if S == 4:
                    from nexttransformer.methods.clean_clb.kernels_s4 import ref_clb_s4_step
                    cs = rm0.build_ctrl_sem(u_b, yy.view(2, 16, 512))
                    return ref_clb_s4_step(X_t, yy, rm0.p_0, rm0.R_c_next, rm0.W_geo, cs, m_tri.eps_pos, m_tri.eps_neg, rm0.reverse_bf, False, urot)[0]
                from nexttransformer.methods.clean_clb.kernels_s8 import ref_clb_s8_feat26, ref_clb_s8_step
                f26 = ref_clb_s8_feat26(X_t, yy, False)
                pf = f26.to(yy.dtype).reshape(2, 16, G * 26) if rm0.W_phi is not None else None
                cs = rm0.build_ctrl_sem(u_b, yy.view(2, 16, 512), pf)
                cg = torch.einsum("btgf,gfc->btgc", f26.to(yy.dtype), rm0.W_geo.to(yy.dtype)) if rm0.W_geo is not None else None
                c = cg if cs is None else (cs if cg is None else cs + cg)
                return ref_clb_s8_step(X_t, yy, rm0.p_0, rm0.R_c_next, c, m_tri.eps_pos, m_tri.eps_neg, rm0.reverse_bf, urot)[0]

            o0, o1, o2 = _run_one(y0), _run_one(y1), _run_one(y2)
            aerr = ((o2 - o1) - (o1 - o0)).abs().max().item()
            assert aerr < 1e-5, f"{label}: Y-leakage detected! affine_err={aerr}"
            aerr_str = f" ZERO_Y_LEAK(aff={aerr:.2e})"

    print(f"CLEAN_CLB GATE {label:21s}: loss_diff={ldiff:.2e} bwd_min_cos={min_cos:.6f} (n={checked:2d}, worst={worst}) causal={cdiff:.1e}{aerr_str}", flush=True)
    assert ldiff < 3e-3, f"{label}: ldiff={ldiff}"
    assert min_cos > 0.999, f"{label}: min_cos={min_cos} worst={worst}"
    assert cdiff == 0.0, f"{label}: causal_diff={cdiff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for deep FP32-master S=8 flagship parity")
def test_clean_clb_cuda_deep_fp32_master_s8_flagship():
    """Matches train.py contract: FP32 master weights + BF16 autocast over 12L (24 sublayers), zero-x0, anchor=2, asym(0.12,0.68)."""
    device = "cuda"
    mc = _make_cfg(8, 8, 3, "channel", 24, "silu_rmsnorm", True, True, True, True, 0.12, 0.68, layers=12, anchor_every=2)
    torch.manual_seed(123)
    m_ref = build_model(mc).to(device=device, dtype=torch.float32)
    _perturb_model_(m_ref, 8)
    m_tri = build_model(mc).to(device=device, dtype=torch.float32)
    m_tri.load_state_dict(m_ref.state_dict())

    idx = torch.randint(0, 128, (2, 32), device=device)
    tgt = torch.randint(0, 128, (2, 32), device=device)

    os.environ["CLB_TRITON"] = "0"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    os.environ["CLB_TRITON"] = "1"
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss_tri = m_tri(idx, tgt)
    loss_tri.backward()

    ldiff = abs(loss_ref.item() - loss_tri.item())
    min_cos, worst = 1.0, ""
    for (n, pr), (_, pt) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if pr.grad is None and pt.grad is None:
            continue
        assert pr.grad is not None and pt.grad is not None, f"deep_s8_flagship: grad mismatch {n}"
        gr, gt = pr.grad.float().reshape(-1), pt.grad.float().reshape(-1)
        if gr.norm().item() < 1e-6 and gt.norm().item() < 1e-6:
            continue
        cos = torch.nn.functional.cosine_similarity(gr, gt, dim=0).item()
        if cos < min_cos:
            min_cos, worst = cos, n
    print(f"CLEAN_CLB DEEP FP32-MASTER 12L S=8 flagship anchor=2: loss_diff={ldiff:.2e} bwd_min_cos={min_cos:.6f} (worst={worst})", flush=True)
    assert ldiff < 5e-3, f"deep_s8_flagship: ldiff={ldiff}"
    assert min_cos > 0.998, f"deep_s8_flagship: min_cos={min_cos} worst={worst}"


if __name__ == "__main__":
    test_clean_clb_cpu_smoke_causality_and_zero_y_leak()
    print("CPU_SMOKE_AND_ZERO_Y_LEAK_PASSED", flush=True)
    if torch.cuda.is_available():
        for c in CUDA_CASES:
            test_clean_clb_cuda_6gate(c)
        test_clean_clb_cuda_deep_fp32_master_s8_flagship()
        print("ALL_18_CLEAN_CLB_FINAL_6GATE_CHECKS_PASSED", flush=True)
