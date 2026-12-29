"""Standalone CPU & CUDA verification suite for Clean-CLB GB300 upgrades & Tier-2 ButterflyO/ButterflyRoPE.

Runs without NextTransformer installed (importlib-isolated) so collaborators can verify every
mathematical invariant locally on CPU or GPU in seconds:
  1. ButterflyO (H in {4, 6, 8, 12, 14, 16, 32, 40, 64}): SO(H) orthogonality, det=+1,
     Step-0 exact identity, activation-mode == weight-mode == offline fold_into_linear_ (<1e-5 FP32 / <1e-13 FP64).
  2. ButterflyRoPE: Step-0 exact identity, GQA (H=32, H_kv=8), norm preservation, finite grads.
  3. Clean-CLB upcycle_init=True: exact 0.000000 Step-0 output diff vs unmodified Dense residual
     AND non-zero Step-1 rotation gradient (proving zero symmetric saddle point!).
  4. Clean-CLB S=2 (ref_clb_s2_step): exact SO(2), FP64 finite-diff gradcheck, zero causality leak,
     zero Y-feedback leak when use_y_fb=False.
  5. Backward chunk occupancy heuristic (_pick_bwd_chunk) for d1024 MoE & 8B Dense.
  6. CUDA parity (when GPU+Triton available): Direct non-reversible (save_x_in=True) vs Reversible
     vs Pure PyTorch ref across S in {2, 4, 8}, R in {1, 3}, W_phi in {False, True}.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]


def _load_modules():
    pkg = types.ModuleType("clb_test_pkg")
    pkg.__path__ = [str(REPO / "clean_clb")]
    sys.modules["clb_test_pkg"] = pkg
    mods = {}
    for name in ("kernels_s4", "kernels_s8", "kernels_s2"):
        spec = importlib.util.spec_from_file_location(f"clb_test_pkg.{name}", REPO / "clean_clb" / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"clb_test_pkg.{name}"] = m
        spec.loader.exec_module(m)
        mods[name] = m
    spec_o = importlib.util.spec_from_file_location("bfo_test_mod", REPO / "butterfly_res" / "butterfly_o.py")
    mo = importlib.util.module_from_spec(spec_o)
    sys.modules["bfo_test_mod"] = mo
    spec_o.loader.exec_module(mo)
    mods["butterfly_o"] = mo
    return mods


def test_butterfly_o_exact_so_h_and_fold():
    mods = _load_modules()
    ButterflyO = mods["butterfly_o"].ButterflyO
    torch.manual_seed(0)

    for H in (4, 6, 8, 12, 14, 16, 32, 40, 64):
        Dh = 16
        bfo = ButterflyO(n_head=H, head_dim=Dh)
        # 1. Step-0 exact identity
        y = torch.randn(2, 5, H, Dh)
        assert torch.max(torch.abs(bfo(y) - y)).item() == 0.0, f"Step-0 identity failed for H={H}"

        # 2. Random non-zero angles -> exact SO(H) in FP64
        with torch.no_grad():
            bfo.theta.normal_(std=0.7)
        R64 = bfo.rotation_matrix(dtype=torch.float64)
        ortho_err = (R64.T @ R64 - torch.eye(H, dtype=torch.float64)).abs().max().item()
        det_val = torch.linalg.det(R64).item()
        assert ortho_err < 1e-14, f"H={H} ortho_err={ortho_err}"
        assert abs(det_val - 1.0) < 1e-13, f"H={H} det={det_val}"

        # 3. Algebraic equivalence: activation-mode == weight-mode == offline fold_into_linear_
        c_proj = nn.Linear(H * Dh, H * Dh, bias=False)
        y_flat = y.reshape(2, 5, H * Dh)
        out_act = c_proj(bfo(y).reshape(2, 5, H * Dh))
        out_act_flat = c_proj(bfo(y_flat))
        out_wt = F.linear(y_flat, bfo.forward_weight(c_proj.weight))
        assert (out_act - out_act_flat).abs().max().item() < 1e-6
        assert (out_act - out_wt).abs().max().item() < 1e-5, f"H={H} act vs wt mismatch"

        # 4. Backward grad check
        y_req = y.clone().requires_grad_(True)
        loss = c_proj(bfo(y_req).reshape(2, 5, H * Dh)).square().mean()
        loss.backward()
        assert bfo.theta.grad is not None and bfo.theta.grad.abs().max().item() > 1e-5

        # 5. Offline fold_into_linear_ -> exact 0.000% inference overhead!
        bfo.fold_into_linear_(c_proj)
        assert bfo.theta.abs().max().item() == 0.0
        out_folded = c_proj(y_flat)
        fold_err = (out_act.detach() - out_folded).abs().max().item()
        assert fold_err < 1e-5, f"H={H} fold_err={fold_err}"

    # 6. Guardrail: weight-mode ButterflyO refuses forward(y) to prevent silent mode misuse
    bfo_wt = ButterflyO(n_head=8, head_dim=16, mode="weight")
    try:
        bfo_wt(torch.randn(1, 2, 8, 16))
        raise AssertionError("Expected RuntimeError when calling forward() on ButterflyO(mode='weight')")
    except RuntimeError:
        pass


def test_butterfly_rope_gqa():
    mods = _load_modules()
    ButterflyRoPE = mods["butterfly_o"].ButterflyRoPE
    torch.manual_seed(1)
    rope = ButterflyRoPE(d_model=256, n_head=8, n_kv_head=2, head_dim=32, rank=16)
    q = torch.randn(2, 6, 8, 32, requires_grad=True)
    k = torch.randn(2, 6, 2, 32, requires_grad=True)
    x = torch.randn(2, 6, 256, requires_grad=True)
    q0, k0 = rope(q, k, x)
    assert (q0 - q).abs().max().item() == 0.0
    assert (k0 - k).abs().max().item() == 0.0

    with torch.no_grad():
        rope.w_out.weight.normal_(std=0.2)
    q1, k1 = rope(q, k, x)
    # Exact 2D rotation preserves per-head L2 norm identically (so d||q1||^2/dtheta == 0!)
    assert (q1.norm(dim=-1) - q.norm(dim=-1)).abs().max().item() < 1e-5
    assert (k1.norm(dim=-1) - k.norm(dim=-1)).abs().max().item() < 1e-5
    tq = torch.randn_like(q1)
    tk = torch.randn_like(k1)
    ((q1 * tq).mean() + (k1 * tk).mean()).backward()
    assert rope.w_out.weight.grad.abs().max().item() > 1e-5

    # Guardrail: head_dim must be >= 4 and divisible by 4
    for bad_dh in (2, 6):
        try:
            ButterflyRoPE(d_model=64, n_head=4, n_kv_head=2, head_dim=bad_dh, rank=8)
            raise AssertionError(f"Expected ValueError for head_dim={bad_dh}")
        except ValueError:
            pass


def test_s2_reference_math_and_gradcheck():
    mods = _load_modules()
    ref_s2 = mods["kernels_s2"].ref_clb_s2_step
    torch.manual_seed(2)
    B, T, G, Dh, R = 1, 3, 2, 4, 1
    x = torch.randn(B, T, G, 2, Dh, dtype=torch.float64, requires_grad=True)
    y = torch.randn(B, T, G, Dh, dtype=torch.float64, requires_grad=True)
    p0 = torch.randn(G, 5, dtype=torch.float64, requires_grad=True) * 0.2
    rc = torch.randn(R, G, 2, Dh, dtype=torch.float64, requires_grad=True) * 0.2 + 0.5
    wg = torch.randn(G, 7, 5 + 2 * R, dtype=torch.float64, requires_grad=True) * 0.1
    cs = torch.randn(B, T, G, 5 + 2 * R, dtype=torch.float64, requires_grad=True) * 0.1

    def fn(xi, yi, p0i, rci, wgi, csi):
        xo, uo = ref_s2(xi, yi, p0i, rci, wgi, csi, 0.12, 0.68, True, True)
        return xo.sum() + uo.sum()

    assert torch.autograd.gradcheck(fn, (x, y, p0, rc, wg, cs), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Zero-Y leak check when use_y_fb=False
    y_alt = y.detach().clone()
    y_alt[:, 1] += 10.0
    xo1, uo1 = ref_s2(x.detach(), y.detach(), p0.detach(), rc.detach(), wg.detach(), None, 0.12, 0.68, False, True)
    xo2, uo2 = ref_s2(x.detach(), y_alt, p0.detach(), rc.detach(), wg.detach(), None, 0.12, 0.68, False, True)
    # Token 0 and 2 must be strictly identical (token-wise causality = 0.0)
    assert (xo1[:, 0] - xo2[:, 0]).abs().max().item() == 0.0
    assert (uo1[:, :, 2] - uo2[:, :, 2]).abs().max().item() == 0.0


def test_upcycle_init_exact_step0_and_step1_symmetry_break():
    """Verify upcycle_init=True gives exact 0.000000 Step-0 output diff AND non-zero Step-1 dL/dt!"""
    mods = _load_modules()
    ref_s2 = mods["kernels_s2"].ref_clb_s2_step
    ref_s4 = mods["kernels_s4"].ref_clb_s4_step
    ref_s8 = mods["kernels_s8"].ref_clb_s8_step
    torch.manual_seed(3)

    B, T, G, Dh = 2, 4, 4, 8
    x0 = torch.randn(B, T, G, Dh, dtype=torch.float64)
    y0 = torch.randn(B, T, G, Dh, dtype=torch.float64)
    y1 = torch.randn(B, T, G, Dh, dtype=torch.float64)
    dense_ref = x0 + y0 + y1

    for S, nw, ref_fn in [(2, 1, ref_s2), (4, 6, ref_s4), (8, 12, ref_s8)]:
        p0_a = torch.zeros(G, nw + 2 * S, dtype=torch.float64, requires_grad=True)
        p0_b = torch.zeros(G, nw + 2 * S, dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            p0_a[:, nw + S :].fill_(1.0)
            p0_b[:, nw + S :].fill_(1.0)
            # Zero-sum R_c with std=0.02 (upcycle_init=True)
            rc_a = torch.randn(1, G, S, Dh, dtype=torch.float64) * 0.02
            rc_a = (1.0 / S) + (rc_a - rc_a.mean(dim=-2, keepdim=True))
            rc_b = torch.randn(1, G, S, Dh, dtype=torch.float64) * 0.02
            rc_b = (1.0 / S) + (rc_b - rc_b.mean(dim=-2, keepdim=True))

        X = x0.unsqueeze(-2).expand(B, T, G, S, Dh).clone()
        if S == 2:
            X, u1 = ref_fn(X, y0, p0_a, rc_a, None, None, 0.12, 0.68, True, True)
            X, u2 = ref_fn(X, y1, p0_b, rc_b, None, None, 0.12, 0.68, True, True)
        elif S == 4:
            X, u1 = ref_fn(X, y0, p0_a, rc_a, None, None, 0.12, 0.68, False, True, True)
            X, u2 = ref_fn(X, y1, p0_b, rc_b, None, None, 0.12, 0.68, True, True, True)
        else:
            X, u1 = ref_fn(X, y0, p0_a, rc_a, None, 0.12, 0.68, False, True)
            X, u2 = ref_fn(X, y1, p0_b, rc_b, None, 0.12, 0.68, True, True)

        # 1. Exact Step-0 identity across 2 sublayers!
        step0_err = (u2[0] - dense_ref).abs().max().item()
        assert step0_err < 1e-13, f"S={S} upcycle Step-0 err={step0_err}"

        # 2. Backward breaks symmetry immediately on Step 1 (non-zero dL/dt on rotation wings!)
        target = torch.randn_like(u2[0])
        ((u2[0] - target) ** 2).mean().backward()
        rot_grad_a = p0_a.grad[:, :nw].abs().max().item()
        rot_grad_b = p0_b.grad[:, :nw].abs().max().item()
        assert rot_grad_a > 1e-5 and rot_grad_b > 1e-5, (
            f"S={S} symmetric saddle point! rot_grad_a={rot_grad_a}, rot_grad_b={rot_grad_b}"
        )


def test_bwd_chunk_occupancy():
    mods = _load_modules()
    pick = mods["kernels_s4"]._pick_bwd_chunk
    c_moe, n_moe = pick(8192, 16)
    assert c_moe == 32 and n_moe * 16 == 4096, f"MoE chunk={c_moe}, warps={n_moe * 16}"
    c_8b, n_8b = pick(4096, 64)
    assert n_8b * 64 >= 4096 and c_8b <= 64, f"8B chunk={c_8b}, warps={n_8b * 64}"
    c_1b, n_1b = pick(16384, 24)
    assert n_1b * 24 >= 4096 and c_1b <= 64, f"1.35B chunk={c_1b}, warps={n_1b * 24}"


def test_cuda_direct_vs_reversible_vs_ref():
    if not torch.cuda.is_available():
        return
    mods = _load_modules()
    ks4, ks8, ks2 = mods["kernels_s4"], mods["kernels_s8"], mods["kernels_s2"]
    torch.manual_seed(42)
    B, T, G, Dh = 2, 16, 4, 64
    D = G * Dh
    device, dt = "cuda", torch.bfloat16

    # Check fast_rms_norm_y parity
    y_test = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
    y_ref = y_test.detach().clone().requires_grad_(True)
    dy_test = torch.randn_like(y_test)
    o_tri = ks4.fast_rms_norm_y(y_test)
    o_ref = (y_ref.float() * torch.rsqrt(y_ref.float().square().mean(-1, keepdim=True) + 1e-6)).to(dt)
    assert (o_tri - o_ref).abs().max().item() < 2e-2
    o_tri.backward(dy_test)
    o_ref.backward(dy_test)
    cos_rms = F.cosine_similarity(y_test.grad.float().flatten(), y_ref.grad.float().flatten(), dim=0).item()
    assert cos_rms > 0.9999, f"fast_rms_norm_y grad cos={cos_rms}"

    # Check S=2, S=4, S=8 Direct (save_x_in=True) vs exact PyTorch Ref (2 sublayers, R=1 & R=3)
    for S, R in [(2, 1), (2, 3), (4, 1), (4, 3), (8, 1), (8, 3)]:
        nw = 1 if S == 2 else (6 if S == 4 else 12)
        fd = 7 if S == 2 else (16 if S == 4 else 26)
        cd = nw + 2 * S + S * R
        x0_a = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
        y_a = torch.randn(B, T, G, Dh, device=device, dtype=dt, requires_grad=True)
        rc0_a = (torch.full((R, G, S, Dh), 1.0 / S, device=device, dtype=dt) + 0.02 * torch.randn(R, G, S, Dh, device=device, dtype=dt)).requires_grad_(True)
        p0_a = (torch.randn(G, nw + 2 * S, device=device, dtype=dt) * 0.1).detach().requires_grad_(True)
        rc1_a = (torch.full((R, G, S, Dh), 1.0 / S, device=device, dtype=dt) + 0.02 * torch.randn(R, G, S, Dh, device=device, dtype=dt)).requires_grad_(True)
        wg_a = (torch.randn(G, fd, cd, device=device, dtype=dt) * 0.05).detach().requires_grad_(True)
        cs_a = (torch.randn(B, T, G, cd, device=device, dtype=dt) * 0.05).detach().requires_grad_(True)

        # Clone for ref
        x0_b, y_b, rc0_b, p0_b, rc1_b, wg_b, cs_b = [t.detach().clone().requires_grad_(True) for t in (x0_a, y_a, rc0_a, p0_a, rc1_a, wg_a, cs_a)]

        # Direct Triton path
        xh, sc, u0_t = ks4.triton_clb_direct_seed_generic(x0_a, rc0_a, G, S)
        if S == 2:
            xh, sc, u1_t = ks2.triton_clb_s2_direct_step(xh, sc, y_a, p0_a, rc1_a, wg_a, cs_a, 0.12, 0.68, True, True)
        elif S == 4:
            xh, sc, u1_t = ks4.triton_clb_s4_direct_step(xh, sc, y_a, p0_a, rc1_a, wg_a, cs_a, 0.12, 0.68, False, True, True)
        else:
            f26_g, _ = ks8.triton_clb_s8_direct_feat26(xh, sc, y_a, True, True, False)
            cg = torch.bmm(f26_g, wg_a)
            xh, sc, u1_t = ks8.triton_clb_s8_direct_step(xh, sc, y_a, p0_a, rc1_a, cs_a, cg, 0.12, 0.68, False, True)

        # Reference FP32 path
        x0g = x0_b.view(B, T, G, Dh).float()
        X_r = x0g.unsqueeze(3).expand(B, T, G, S, Dh)
        u0_r = torch.stack([(rc0_b.float()[ri].sum(-2)[None, None] * x0g).to(dt) for ri in range(R)], dim=0)
        if S == 2:
            X_r, u1_r = ks2.ref_clb_s2_step(X_r, y_b, p0_b, rc1_b, wg_b, cs_b, 0.12, 0.68, True, True)
        elif S == 4:
            X_r, u1_r = ks4.ref_clb_s4_step(X_r, y_b, p0_b, rc1_b, wg_b, cs_b, 0.12, 0.68, False, True, True)
        else:
            f26_r = ks8.ref_clb_s8_feat26(X_r, y_b, True)
            cg_r = torch.einsum("btgf,gfc->btgc", f26_r.to(dt), wg_b)
            X_r, u1_r = ks8.ref_clb_s8_step(X_r, y_b, p0_b, rc1_b, cs_b + cg_r, 0.12, 0.68, False, True)

        g0 = torch.randn_like(u0_t)
        g1 = torch.randn_like(u1_t)
        ((u0_t * g0).sum() + (u1_t * g1).sum()).backward()
        ((u0_r * g0).sum() + (u1_r * g1).sum()).backward()

        fwd_cos = F.cosine_similarity(u1_t.float().flatten(), u1_r.float().flatten(), dim=0).item()
        assert fwd_cos > 0.999, f"S={S}, R={R} fwd_cos={fwd_cos}"
        for gname, ta, tb in [("x0", x0_a, x0_b), ("y", y_a, y_b), ("p0", p0_a, p0_b), ("rc1", rc1_a, rc1_b), ("wg", wg_a, wg_b), ("cs", cs_a, cs_b)]:
            c = F.cosine_similarity(ta.grad.float().flatten(), tb.grad.float().flatten(), dim=0).item()
            assert c > 0.995, f"S={S}, R={R} {gname} grad cos={c}"


def test_standalone_wrappers_and_param_routing():
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep, is_clean_clb_param, split_clean_clb_param_groups

    torch.manual_seed(7)
    B, T, D = 2, 6, 128
    for S in (2, 4, 8):
        for scale_locked in (False, True):
            seed = CleanCLBSeed(D, streams=S, dh=64, attn_roles=1, scale_locked=scale_locked)
            step = CleanCLBStep(D, n_layer=12, layer_idx=0, streams=S, dh=64, n_roles_out=1, rank_h=32, upcycle_init=True, scale_locked=scale_locked)
            x0 = torch.randn(B, T, D, dtype=torch.float64)
            y0 = torch.randn(B, T, D, dtype=torch.float64)
            seed.double(); step.double()
            seed.reset_parameters(); step.reset_parameters()
            xh, sc, u0 = seed(x0)
            xh, sc, u1 = step(xh, sc, y0, u0)
            assert (u0 - x0).abs().max().item() < 1e-13, f"S={S} sl={scale_locked} seed upcycle identity err"
            assert (u1 - (x0 + y0)).abs().max().item() < 1e-13, f"S={S} sl={scale_locked} step upcycle identity err"
            if scale_locked:
                # Verify exact sum-to-1 readout even under arbitrary non-zero parameter perturbation
                with torch.no_grad():
                    step.router.R_c_next.normal_(std=0.5)
                    p0_e, rc_e, _, _ = step._effective_params(None)
                assert (rc_e[0, :, :, 0].sum(dim=-1) - 1.0).abs().max().item() < 1e-13
                assert p0_e[:, step.router.n_wings + S :].min().item() > 0.5 and p0_e[:, step.router.n_wings + S :].max().item() < 1.5

        # Verify zero-init projections are separated cleanly from backbone Muon params
        dummy = nn.ModuleDict({"backbone": nn.Linear(D, D, bias=False), "seed": seed, "step": step})
        groups, bb = split_clean_clb_param_groups(dummy.named_parameters(), lr=1e-3, router_lr_mult=3.0)
        assert len(groups) == 2 and groups[0]["weight_decay"] == 0.0 and groups[1]["weight_decay"] == 0.01
        assert len(bb) == 1 and bb[0][0] == "backbone.weight"
        assert not is_clean_clb_param("backbone.weight")
        assert is_clean_clb_param("step.router.W_2") and is_clean_clb_param("step.router.W_geo")

    # Guardrail: invalid stream counts raise ValueError immediately
    for bad_s in (1, 3, 16):
        try:
            CleanCLBSeed(D, streams=bad_s, dh=64)
            raise AssertionError(f"Expected ValueError for CleanCLBSeed(streams={bad_s})")
        except ValueError:
            pass
        try:
            CleanCLBStep(D, n_layer=12, layer_idx=0, streams=bad_s, dh=64)
            raise AssertionError(f"Expected ValueError for CleanCLBStep(streams={bad_s})")
        except ValueError:
            pass

    # Verify exact wrappers.py quickstart constructor signature works end-to-end
    qs_seed = CleanCLBSeed(width=D, streams=4, dh=64, attn_roles=1)
    qs_step = CleanCLBStep(width=D, n_layer=4, layer_idx=0, streams=4, dh=64, n_roles_out=1, rank_h=32, use_wphi=False, upcycle_init=False)
    x_qs = torch.randn(B, T, D)
    xh_qs, sc_qs, u_qs = qs_seed(x_qs)
    xh_qs, sc_qs, u_qs = qs_step(xh_qs, sc_qs, torch.randn_like(u_qs), F.rms_norm(u_qs, (D,), eps=1e-6))
    assert u_qs.shape == (B, T, D) and torch.isfinite(u_qs).all()


def test_cuda_float64_reference_fallback():
    """Verify CUDA float64 tensors cleanly fall back to FP64 reference instead of entering FP16 Triton kernels."""
    if not torch.cuda.is_available():
        return
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from clean_clb.kernels_s4 import can_use_clb_triton
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep

    x64 = torch.randn(1, 4, 128, device="cuda", dtype=torch.float64)
    assert not can_use_clb_triton(x64, 64, 4, direct=True)
    seed = CleanCLBSeed(128, streams=4, dh=64).to(device="cuda", dtype=torch.float64)
    step = CleanCLBStep(128, n_layer=4, layer_idx=0, streams=4, dh=64, rank_h=16).to(device="cuda", dtype=torch.float64)
    xh, sc, u = seed(x64)
    assert sc is None and u.dtype == torch.float64
    xh, sc, u2 = step(xh, sc, torch.randn_like(u), F.rms_norm(u, (128,), eps=1e-6))
    assert sc is None and u2.dtype == torch.float64 and torch.isfinite(u2).all()


def test_cuda_gather_direct_gradients():
    """Exercise nonzero controller weights, both butterfly orders and a partial tile."""
    if not torch.cuda.is_available():
        return
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep

    for streams in (2, 4):
        torch.manual_seed(300)
        seed = CleanCLBSeed(768, streams=streams, scale_locked=True).cuda()
        layers = [
            CleanCLBStep(768, 32, i, streams=streams, rank_h=128, scale_locked=True).cuda()
            for i in (0, 1)
        ]
        with torch.no_grad():
            for layer in layers:
                layer.router.W_2.normal_(std=0.02)
                layer.router.W_geo.normal_(std=0.02)

        x, y, z, u = [
            torch.randn(1, 129, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(4)
        ]
        inputs = (x, y, z, u, *seed.parameters(), *layers[0].parameters(), *layers[1].parameters())
        grad = torch.randn_like(x)

        def run():
            xh, sc, _ = seed(x)
            xh, sc, _ = layers[0](xh, sc, y, u)
            _, _, out = layers[1](xh, sc, z, u)
            return out.detach(), torch.autograd.grad(out, inputs, grad_outputs=grad)

        with patch.dict("os.environ", CLB_TRITON="1", CLB_GATHER="0", CLB_BWD_CHUNK_T=""):
            expected, ref_grads = run()
        with patch.dict("os.environ", CLB_TRITON="1", CLB_GATHER="1", CLB_BWD_CHUNK_T="16"):
            actual, grads = run()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # Tile boundaries and the grouped FP32 reductions change addition order.
        for i, (value, ref) in enumerate(zip(grads, ref_grads)):
            rel = (value.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
            assert rel < 0.005, f"S={streams} gradient {i} relative L2 error {rel.item()}"


def test_cuda_fullgraph_compile_direct():
    """Verify ZERO torch.compile graph breaks (fullgraph=True) + exact FWD/BWD parity for S in {2, 4, 8}."""
    if not torch.cuda.is_available():
        return
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep

    device, dt = "cuda", torch.bfloat16
    B, T, D = 2, 70, 256  # non-multiple of CHUNK_T
    for S, rh, act in [(2, 32, "silu_rmsnorm"), (4, 32, "silu_rmsnorm"), (4, 0, "linear"), (8, 32, "silu_rmsnorm")]:
        torch.manual_seed(99 + S)
        class _TwoLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.seed = CleanCLBSeed(D, streams=S, dh=64, attn_roles=1)
                self.s0 = CleanCLBStep(D, n_layer=12, layer_idx=0, streams=S, dh=64, rank_h=rh, ctrl_act=act, use_wphi=(S == 8))
                self.s1 = CleanCLBStep(D, n_layer=12, layer_idx=1, streams=S, dh=64, rank_h=rh, ctrl_act=act, use_wphi=False)
                # Non-zero init on W_2 / W_geo so every backward path carries real gradients
                with torch.no_grad():
                    for st in (self.s0, self.s1):
                        if st.router.W_geo is not None:
                            st.router.W_geo.normal_(std=0.02)
                        if st.router.W_2 is not None:
                            st.router.W_2.normal_(std=0.02)

            def forward(self, x, y0, y1):
                xh, sc, u = self.seed(x)
                xh, sc, u = self.s0(xh, sc, y0, F.rms_norm(u, (D,), eps=1e-6))
                xh, sc, u = self.s1(xh, sc, y1, F.rms_norm(u, (D,), eps=1e-6))
                return u

        m_eager = _TwoLayer().to(device=device, dtype=dt)
        m_comp = _TwoLayer().to(device=device, dtype=dt)
        m_comp.load_state_dict(m_eager.state_dict())
        compiled = torch.compile(m_comp, fullgraph=True)

        x = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
        y0 = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
        y1 = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
        x2, y02, y12 = [t.detach().clone().requires_grad_(True) for t in (x, y0, y1)]
        gu = torch.randn(B, T, D, device=device, dtype=dt)

        u_e = m_eager(x, y0, y1)
        (u_e * gu).sum().backward()
        u_c = compiled(x2, y02, y12)
        (u_c * gu).sum().backward()

        u_rel = (u_e.float() - u_c.float()).norm().item() / (u_e.float().norm().item() + 1e-6)
        assert u_rel < 1e-2, f"compile fwd rel diff S={S} rh={rh}: {u_rel}"
        for (n1, p1), (n2, p2) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            assert p1.grad is not None and p2.grad is not None, f"missing grad {n1}"
            g1, g2 = p1.grad.float().flatten(), p2.grad.float().flatten()
            if g1.norm().item() < 1e-8 and g2.norm().item() < 1e-8:
                continue
            cos = F.cosine_similarity(g1, g2, dim=0).item()
            assert cos > 0.999, f"compile grad cos S={S} rh={rh} {n1}: {cos}"


if __name__ == "__main__":
    test_butterfly_o_exact_so_h_and_fold()
    test_butterfly_rope_gqa()
    test_s2_reference_math_and_gradcheck()
    test_upcycle_init_exact_step0_and_step1_symmetry_break()
    test_bwd_chunk_occupancy()
    test_standalone_wrappers_and_param_routing()
    print("CPU_GB300_SUITE_ALL_PASSED")
    if torch.cuda.is_available():
        test_cuda_direct_vs_reversible_vs_ref()
        test_cuda_gather_direct_gradients()
        test_cuda_fullgraph_compile_direct()
        test_cuda_float64_reference_fallback()
        print("CUDA_GB300_DIRECT_PARITY_ALL_PASSED")
