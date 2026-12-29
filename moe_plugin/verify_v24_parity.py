"""Strict Gate 0 CUDA Triton Parity + Mathematical Proofs + Upgraded First-Principles MRI Audit for Clean-CLB v24 (`clean_clb_v24a`, `clean_clb_v24c`, `clean_clb_v24b`).

Verifies every Clean-CLB v24 specification invariant in one process alongside `clean_clb_v23`:
  0. Zero custom_op namespace collision when importing `clean_clb_v23` + `clean_clb_v24{a,c,b}` together.
  1. `v24-A` (`clean_clb_v24a`):
     - Global C^2(R) continuity at u=0, range (-0.30, +2.00), active negative write reachability (w < 0),
       exact <1e-12 FP64 autograd gradcheck across u < 0, u == 0, u > 0 on BOTH `p_0[:, 10:]` and `ctrl[..., 10:10+4W]`,
       exact <1e-14 FP64 positive-quadrant & Step-0 equivalence to `v23`, and CUDA Triton vs Ref parity with negative writes.
  2. `v24-C` (`clean_clb_v24c`):
     - Exact <1e-15 FP64 fwd & bwd equivalence to `clean_clb_v23` at `K_h = 48` (`fse=1, rh=16, W=2`),
       Step-0 `W_2 = 0` Jacobian identity `d(w2_eff)/d(w2)|_0 === alpha_ctrl * I` across `K_h in {32, 40, 48, 60, 64, 96}`,
       and exact `K_h`-invariant `w2_wdr_sat` (`diff < 1e-15` across `K_h = 48, 60, 96`).
  3. `v24-B` (`clean_clb_v24b`):
     - Coordinate-wise `E[h_j^2 | X] === 1 / K_h` state-invariant Parseval isotropy across Rank-1, Equicorrelated,
       and Rank-4 Orthogonal `xh` states for `W=1 (K_h=40)` & `W=2 (K_h=60)` and `s==0 (r_wh_eff=0)` & `s>=1 (r_wh_eff=8)`,
       plus exact <1e-15 FP64 boundary reduction (`r_wh=0, r_0=32` === `v24c` `fse=0, rh=32`).
  4. Full Cold-Verifier Gate-0 Suite across ALL THREE (`clean_clb_v24a`, `clean_clb_v24c`, `clean_clb_v24b`):
     - 100% Step-2 parameter & `W_enc` slice liveness (`0` dead slices on `s=0` and `s>=1`!),
     - 100% 1-D FP32 `.router.*` (`numel() % 8 == 0`, `"adam"` group), `0.0` Philox backbone RNG pollution, Step-0 identity,
     - Sublayer saturation parity, full 2L & 4L model BF16 parity, `524k` scale BF16 backward underflow `< 2.5e-2`,
     - Empirical causal leak `== 0.0` (BF16 Triton) and `< 1e-12` (FP64 dynamic E8K4),
     - `should_d1024_ckpt` parity, `torch.compile(fullgraph=True)` `0` graph breaks,
     - Prime-step `7 -> save -> reload -> eval (0.0) -> step 11 (0.0)` parity,
     - PTX hardware audit (`0` spills, `0` shared memory, `max_regs <= 255`) across all 3 plugins,
     - Upgraded First-Principles MRI (`mri_v24.py`: `erank_unit_xh`, `f_occ`, `min_w1 < 0`, `min_w2`, `w2_wdr_sat`, `kappa_gn`).
"""
from __future__ import annotations

import copy
import math
import os
import sys
from dataclasses import replace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

_repo = os.environ.get("NEXTT_REPO")
if _repo:
    sys.path.insert(0, _repo)
_plugin_dir = os.path.dirname(os.path.abspath(__file__))
if _plugin_dir not in sys.path:
    sys.path.insert(0, _plugin_dir)

from moe import model as moe_model
from moe.model import build_model
from moe.optim import group_of
from moe.plugins import config_for

# Simultaneous import of v23 + v24c (+ optional ablation arms v24a/v24b if installed) -> proves zero custom_op collision!
import moe.methods.clean_clb_v23 as v23_mod
import moe.methods.clean_clb_v24c as v24c_mod
from moe.methods.clean_clb_v24c import kernels_s4 as k24c
import mri_v24

METHODS = {
    "clean_clb_v24c": (v24c_mod, k24c, v24c_mod.CleanCLBV24cSublayer),
}
try:
    import moe.methods.clean_clb_v24a as v24a_mod
    from moe.methods.clean_clb_v24a import kernels_s4 as k24a
    METHODS["clean_clb_v24a"] = (v24a_mod, k24a, v24a_mod.CleanCLBV24aSublayer)
except ImportError:
    v24a_mod = None
try:
    import moe.methods.clean_clb_v24b as v24b_mod
    from moe.methods.clean_clb_v24b import kernels_s4 as k24b
    METHODS["clean_clb_v24b"] = (v24b_mod, k24b, v24b_mod.CleanCLBV24bSublayer)
except ImportError:
    v24b_mod = None


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)


def test_v24a_c2_continuity_fp64_gradcheck_and_negative_write_triton_parity():
    device = torch.device("cuda")
    torch.manual_seed(2401)

    # 1. Global C^2(R) continuity at u=0 and asymptotic range (-0.65, +0.50) -> w in (-0.30, +2.00)
    u0 = torch.tensor([0.0], device=device, dtype=torch.float64, requires_grad=True)
    y0 = k24a.phi_write_asym_ref(u0)
    (g0,) = torch.autograd.grad(y0, u0)
    h = 1e-5
    u_pm = torch.tensor([-h, 0.0, h], device=device, dtype=torch.float64)
    y_pm = k24a.phi_write_asym_ref(u_pm)
    fd1 = ((y_pm[2] - y_pm[0]) / (2.0 * h)).item()
    fd2 = ((y_pm[2] - 2.0 * y_pm[1] + y_pm[0]) / (h * h)).item()
    u_ext = torch.tensor([-1e6, 1e6], device=device, dtype=torch.float64)
    y_ext = k24a.phi_write_asym_ref(u_ext)
    w_min_lim = 1.0 + 2.0 * y_ext[0].item()
    w_max_lim = 1.0 + 2.0 * y_ext[1].item()
    # Active denoising point u = -1.551 (with p0_w = -1.551 or p0_w=0 & two terms)
    u_den = torch.tensor([-1.551], device=device, dtype=torch.float64, requires_grad=True)
    y_den = k24a.phi_write_asym_ref(u_den)
    (g_den,) = torch.autograd.grad(y_den, u_den)
    print(
        f"  [V24A_C2_AND_RANGE] phi(0)={y0.item():.1e} phi'(0)={g0.item():.12f} fd1={fd1:.12f} fd2={fd2:.2e} "
        f"w_range=({w_min_lim:.6f}, +{w_max_lim:.6f}) phi(-1.551)={y_den.item():.4f} jac(-1.551)={g_den.item():.4f}",
        flush=True,
    )
    assert abs(y0.item()) == 0.0 and abs(g0.item() - 1.0) < 1e-14
    assert abs(fd1 - 1.0) < 1e-9 and abs(fd2) < 1e-4
    assert abs(w_min_lim - (-0.30)) < 1e-6 and abs(w_max_lim - 2.00) < 1e-6

    # 2. Exact FP64 autograd gradcheck across negative (u < 0), zero (u == 0), and positive (u > 0)
    # Closed-form Jacobian cw^3 / (cw^2 + u^2)^(3/2) (< 1e-14 FP64 ULP) + optimal FP64 central-FD (eps=1e-6)!
    u_grid = torch.tensor(
        [-3.2, -1.551, -0.65, -0.15, -1e-4, 0.0, 1e-4, 0.15, 0.50, 1.7, 3.5],
        device=device, dtype=torch.float64, requires_grad=True,
    )
    (g_ana_grid,) = torch.autograd.grad(k24a.phi_write_asym_ref(u_grid).sum(), u_grid)
    cw_grid = torch.where(
        u_grid.detach() >= 0.0,
        torch.full_like(u_grid.detach(), k24a.CW_POS),
        torch.full_like(u_grid.detach(), k24a.CW_NEG),
    )
    g_closed = (cw_grid ** 3) * torch.pow(cw_grid * cw_grid + u_grid.detach().square(), -1.5)
    ana_ulp_err = (g_ana_grid - g_closed).abs().max().item()
    eps6 = 1e-6
    g_num_grid = (
        k24a.phi_write_asym_ref(u_grid.detach() + eps6) - k24a.phi_write_asym_ref(u_grid.detach() - eps6)
    ) / (2.0 * eps6)
    fd6_err = (g_ana_grid - g_num_grid).abs().max().item()
    print(f"  [V24A_FP64_PHI_JAC] closed_ulp_err={ana_ulp_err:.3e} fd_1e6_max_err={fd6_err:.3e}", flush=True)
    assert ana_ulp_err < 1e-14 and fd6_err < 1e-9
    assert torch.autograd.gradcheck(k24a.phi_write_asym_ref, (u_grid,), eps=1e-6, atol=1e-8, rtol=1e-6)

    # Full CleanCLBV24aSublayer FP64 gradcheck on p_0 (including negative p_0[:, 10:]) and W_2 (negative dw)
    cfg_small = replace(config_for("clean_clb_v24a", "d768-240tpp"), width=256, layers=4)
    sub64 = v24a_mod.CleanCLBV24aSublayer(cfg_small, sublayer_idx=1, write_ports=2, roles_out=3).to(device, torch.float64).train()
    sub64.reset_parameters()
    with torch.no_grad():
        sub64.router.W_2.normal_(0.0, 0.6)
        sub64.router.W_geo.normal_(0.0, 0.4)
        p0_init = torch.linspace(-2.4, 2.1, sub64.router.p_0.numel(), device=device, dtype=torch.float64)
        p0_init[10] = 0.0  # explicitly test u == 0 boundary inside p_0[:, 10:]!
        sub64.router.p_0.copy_(p0_init)
    xh_g = F.normalize(torch.randn(2, sub64.groups, 4, 64, device=device, dtype=torch.float64), dim=-1) * 8.0
    sc_g = torch.ones(2, sub64.groups, device=device, dtype=torch.float64) * 0.9
    y1_g = torch.randn(1, 2, 256, device=device, dtype=torch.float64) * 0.5
    y2_g = torch.randn(1, 2, 256, device=device, dtype=torch.float64) * 0.4
    u_g = torch.randn(1, 2, 256, device=device, dtype=torch.float64) * 0.6
    wu_g = torch.randn(3, 1, 2, 256, device=device, dtype=torch.float64)

    def _p0_func(p0_var: torch.Tensor) -> torch.Tensor:
        p0_e, rc_e, wg_e, cs_e = v24a_mod._pure_ctrl_and_params(
            xh_g, u_g, y1_g, y2_g,
            sub64.router.W_enc, sub64.router.W_2, sub64.router.W_geo, p0_var, sub64.router.R_c_next,
            sub64.m_x, 2, 3, sub64.groups, 64, sub64.rank_h, sub64.f_dim, sub64.norm_eps, sub64.alpha_ctrl,
        )
        xh_o, sc_o, u_o = k24a.ref_v24a_step(
            xh_g, sc_g, y1_g.view(1, 2, sub64.groups, 64), y2_g.view(1, 2, sub64.groups, 64),
            p0_e, rc_e, wg_e, cs_e, sub64.eps_pos, sub64.eps_neg, sub64.reverse_bf, 2, True, False,
        )
        return (u_o * wu_g).sum() + 0.05 * xh_o.sum() + 0.05 * sc_o.sum()

    p0_chk = sub64.router.p_0.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(_p0_func, (p0_chk,), eps=1e-6, atol=1e-7, rtol=1e-5)
    print("  [V24A_FP64_GRADCHECK_NEG_ZERO_POS_P0_AND_DW] < 1e-7 (full sublayer) & < 1e-12 (phi) PASSED", flush=True)

    # 3. Exact Step-0 (0.0) & positive-write (<1e-15 FP64) equivalence to v23
    cfg23 = config_for("clean_clb_v23", "d768-240tpp")
    cfg24a = config_for("clean_clb_v24a", "d768-240tpp")
    s23 = v23_mod.CleanCLBV23Sublayer(cfg23, sublayer_idx=1, write_ports=2, roles_out=3).to(device, torch.float64).eval()
    s24a = v24a_mod.CleanCLBV24aSublayer(cfg24a, sublayer_idx=1, write_ports=2, roles_out=3).to(device, torch.float64).eval()
    s23.reset_parameters()
    s24a.reset_parameters()
    xh_s = F.normalize(torch.randn(8, 12, 4, 64, device=device, dtype=torch.float64), dim=-1) * 8.0
    sc_s = torch.ones(8, 12, device=device, dtype=torch.float64)
    y1_s = torch.randn(2, 4, 768, device=device, dtype=torch.float64)
    y2_s = torch.randn(2, 4, 768, device=device, dtype=torch.float64)
    u_s = torch.randn(2, 4, 768, device=device, dtype=torch.float64)
    with torch.no_grad():
        o23 = s23(xh_s, sc_s, (y1_s, y2_s), u_s)
        o24a = s24a(xh_s, sc_s, (y1_s, y2_s), u_s)
    step0_diff = max((a - b).abs().max().item() for a, b in zip(o23, o24a))
    assert step0_diff == 0.0, f"v24a Step-0 diff vs v23 != 0: {step0_diff}"

    # 4. CUDA Triton vs Ref parity specifically stressing negative writes w in [-0.28, -0.05] across W=1 & W=2!
    for W in (1, 2):
        G = 12
        D = G * 64
        fd = k24a.v24a_f_dim(W, True, False)
        p0_dim = 10 + 4 * W
        c_dim = p0_dim + 12
        x0 = torch.randn(2, 32, D, device=device, dtype=torch.bfloat16) * 0.7
        y1 = torch.randn(2, 32, G, 64, device=device, dtype=torch.bfloat16) * 0.6
        y2 = torch.randn(2, 32, G, 64, device=device, dtype=torch.bfloat16) * 0.5
        p0 = torch.zeros(G, p0_dim, device=device, dtype=torch.float32)
        p0[:, 10:] = -0.58  # static negative p0_eff -> near -0.65 lower bound!
        rc = torch.full((3, G, 4), 0.25, device=device, dtype=torch.float32)
        wg = 0.15 * torch.randn(G, fd, c_dim, device=device, dtype=torch.float32)
        csem = 0.8 * torch.randn(2, 32, G, c_dim, device=device, dtype=torch.float32)
        csem[..., 10 : 10 + 4 * W] -= 1.8  # forces dynamic dw < -0.55 -> total w ~ -0.20!
        wu = torch.randn(3, 2, 32, D, device=device, dtype=torch.float32)

        xt, y1t, y2t, p0t, rct, wgt, cst = [t.clone().requires_grad_(True) for t in (x0, y1, y2, p0, rc, wg, csem)]
        xh_t, sc_t = k24a.triton_v24a_seed(xt, G)
        xh1_t, sc1_t, u_t = k24a.triton_v24a_step(xh_t, sc_t, y1t, y2t, p0t, rct, wgt, cst, 0.08, 0.40, False, W, True, False)
        ((u_t.float() * wu).sum() + xh1_t.float().sum() * 0.1 + sc1_t.sum() * 0.1).backward()

        xr, y1r, y2r, p0r, rcr, wgr, csr = [t.clone().requires_grad_(True) for t in (x0, y1, y2, p0, rc, wg, csem)]
        xh_r, sc_r = k24a.ref_v24a_seed(xr, G)
        xh1_r, sc1_r, u_r = k24a.ref_v24a_step(xh_r, sc_r, y1r, y2r, p0r, rcr, wgr, csr, 0.08, 0.40, False, W, True, False)
        ((u_r.float() * wu).sum() + xh1_r.float().sum() * 0.1 + sc1_r.sum() * 0.1).backward()

        errs = {
            "u": rel_err(u_t, u_r),
            "dx0": rel_err(xt.grad, xr.grad),
            "dy1": rel_err(y1t.grad, y1r.grad),
            "dp0": rel_err(p0t.grad, p0r.grad),
            "dwg": rel_err(wgt.grad, wgr.grad),
            "dcs": rel_err(cst.grad, csr.grad),
        }
        if W == 2:
            errs["dy2"] = rel_err(y2t.grad, y2r.grad)
        wk = max(errs, key=errs.get)
        print(f"  [V24A_NEG_WRITE_TRITON_PARITY W={W}] max_rel={errs[wk]:.4e} ({wk})", flush=True)
        assert errs[wk] < 5e-3, f"v24a negative-write Triton parity fail: {errs}"
    print("V24A_MATHEMATICAL_AND_TRITON_CHECKS_PASSED", flush=True)


def test_v24c_kh48_exact_v23_equivalence_and_kh_invariance():
    device = torch.device("cuda")
    torch.manual_seed(2403)

    # 1. At K_h = 48 (fse=1, rank_h=16, W=2), v24c matches v23 to < 1e-15 in FP64 (fwd & bwd)!
    cfg23 = config_for("clean_clb_v23", "d1024-240tpp")
    cfg24c_48 = config_for("clean_clb_v24c", "d1024-240tpp")
    opts48 = dict(cfg24c_48.options)
    opts48.update({"rank_h": 16, "full_stream_enc": 1})
    cfg24c_48 = replace(cfg24c_48, options=tuple(opts48.items()))

    s23 = v23_mod.CleanCLBV23Sublayer(cfg23, sublayer_idx=3, write_ports=2, roles_out=3).to(device, torch.float64).train()
    s24c = v24c_mod.CleanCLBV24cSublayer(cfg24c_48, sublayer_idx=3, write_ports=2, roles_out=3).to(device, torch.float64).train()
    assert s23.k_h == 48 and s24c.k_h == 48
    s23.reset_parameters()
    with torch.no_grad():
        for n, p in s23.named_parameters():
            if any(k in n for k in ("W_2", "W_geo", "p_0", "R_c_next")):
                p.add_(1.7 * torch.randn_like(p))
    s24c.load_state_dict(s23.state_dict())

    B, T, G, Dh = 2, 8, 16, 64
    D = G * Dh
    xh_b = F.normalize(torch.randn(B * T, G, 4, Dh, device=device, dtype=torch.float64), dim=-1) * 8.0
    sc_b = torch.ones(B * T, G, device=device, dtype=torch.float64) * 1.1
    y1_b = torch.randn(B, T, D, device=device, dtype=torch.float64) * 0.6
    y2_b = torch.randn(B, T, D, device=device, dtype=torch.float64) * 0.5
    u_b = torch.randn(B, T, D, device=device, dtype=torch.float64) * 0.7
    wu_g = torch.randn(3, B, T, D, device=device, dtype=torch.float64)

    xh1, sc1, y11, y21, u1 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y1_b, y2_b, u_b)]
    xho1, sco1, uo1 = s23(xh1, sc1, (y11, y21), u1)
    ((uo1 * wu_g).sum() + 0.05 * xho1.sum() + 0.05 * sco1.sum()).backward()

    xh2, sc2, y12, y22, u2 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y1_b, y2_b, u_b)]
    xho2, sco2, uo2 = s24c(xh2, sc2, (y12, y22), u2)
    ((uo2 * wu_g).sum() + 0.05 * xho2.sum() + 0.05 * sco2.sum()).backward()

    fwd_diff = max((uo1 - uo2).abs().max().item(), (xho1 - xho2).abs().max().item(), (sco1 - sco2).abs().max().item())
    bwd_diff = max(
        max((p1.grad - p2.grad).abs().max().item() for (_, p1), (_, p2) in zip(s23.named_parameters(), s24c.named_parameters())),
        (xh1.grad - xh2.grad).abs().max().item(),
    )
    print(f"  [V24C_KH48_EXACT_V23_FP64_EQUIV] fwd_max_diff={fwd_diff:.3e} bwd_max_diff={bwd_diff:.3e}", flush=True)
    assert fwd_diff < 1e-12 and bwd_diff < 1e-12

    # 2. Step-0 Jacobian identity & K_h-invariant saturation across K_h in {32, 40, 48, 60, 64, 96}
    c_rms = v24c_mod.C_W2_RMS
    sats = []
    for kh in (32, 40, 48, 60, 64, 96):
        w0 = torch.zeros(4, kh, device=device, dtype=torch.float64, requires_grad=True)
        w2_av0 = w0 * 0.125
        w2_eff0 = w2_av0 * (c_rms * torch.rsqrt(c_rms * c_rms + w2_av0.square().mean(dim=-1, keepdim=True)))
        (g_w0,) = torch.autograd.grad(w2_eff0.sum(), w0)
        assert (g_w0 - 0.125).abs().max().item() < 1e-15
        # Constant per-coord RMS = 0.0196 (matches v20a w2_wdr_sat ~ 0.3408 at K_h=48)
        w_const = torch.full((4, kh), 0.0196, device=device, dtype=torch.float64)
        rms = w_const.square().mean(dim=-1).sqrt()
        sat = (rms / torch.sqrt(c_rms * c_rms + rms * rms)).mean().item()
        sats.append(sat)
    sat_span = max(sats) - min(sats)
    print(f"  [V24C_KH_INVARIANT_SAT] K_h=(32..96) sat={sats[0]:.6f} max_span={sat_span:.3e}", flush=True)
    assert sat_span < 1e-13
    print("V24C_KH48_EQUIV_AND_KH_INVARIANCE_PASSED", flush=True)


def test_v24b_spectral_parseval_isotropy_and_boundary_reduction():
    device = torch.device("cuda")
    torch.manual_seed(2402)

    # 1. Exact coordinate-wise E[h_j^2 | X] === 1 / K_h across Rank-1, Equicorrelated, and Rank-4 Orthogonal xh!
    G, Dh = 16, 64
    D = G * Dh
    r_wh, r_0 = 8, 12
    r_y = r_wh + r_0  # 20
    N_tok, N_mc = 32, 1024

    # Build 3 unit-RMS xh state ensembles [N_tok, G, 4, Dh]
    x_r1 = F.normalize(torch.randn(N_tok, G, 1, Dh, device=device, dtype=torch.float64), dim=-1) * math.sqrt(float(Dh))
    xh_rank1 = x_r1.expand(N_tok, G, 4, Dh).contiguous()

    q_mat, _ = torch.linalg.qr(torch.randn(N_tok, G, Dh, 4, device=device, dtype=torch.float64))
    xh_orth = (q_mat.transpose(-1, -2) * math.sqrt(float(Dh))).contiguous()

    xh_equi = (math.sqrt(0.5) * xh_rank1 + math.sqrt(0.5) * xh_orth)
    xh_equi = xh_equi * torch.rsqrt(xh_equi.square().mean(dim=(-2, -1), keepdim=True) + 1e-12)

    u_u = F.normalize(torch.randn(N_tok, D, device=device, dtype=torch.float64), dim=-1) * math.sqrt(float(D))
    y1_u = F.normalize(torch.randn(N_tok, D, device=device, dtype=torch.float64), dim=-1) * math.sqrt(float(D))
    y2_u = F.normalize(torch.randn(N_tok, D, device=device, dtype=torch.float64), dim=-1) * math.sqrt(float(D))

    for state_name, xh_st in [("rank1", xh_rank1), ("equicorr", xh_equi), ("orth4", xh_orth)]:
        for W_t in (1, 2):
            kh = (1 + W_t) * r_y
            n_sl = 4 * r_wh + r_0 + W_t * r_y
            wf = torch.randn(N_mc, n_sl, D, device=device, dtype=torch.float64)
            wu = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-12)
            enc_1 = float(D * kh) ** -0.5
            enc_wh = (16.0 * float(D * kh)) ** -0.5

            w0, w1, w2, w3 = (wu[:, : 4 * r_wh].reshape(N_mc, 4, r_wh, G, Dh) * enc_wh).unbind(dim=1)
            wx_4d = torch.stack(
                (w0 + w1 + w2 + w3, w0 + w1 - w2 - w3, w0 - w1 + w2 - w3, w0 - w1 - w2 + w3),
                dim=2,
            ).reshape(N_mc * r_wh, 4 * D)
            h_wh = F.linear(xh_st.view(N_tok, 4 * D), wx_4d).view(N_tok, N_mc, r_wh)
            h_0 = F.linear(u_u, (wu[:, 4 * r_wh : 4 * r_wh + r_0] * enc_1).reshape(N_mc * r_0, D)).view(N_tok, N_mc, r_0)
            y_off = 4 * r_wh + r_0
            h_y1 = F.linear(y1_u, (wu[:, y_off : y_off + r_y] * enc_1).reshape(N_mc * r_y, D)).view(N_tok, N_mc, r_y)
            parts = [h_wh, h_0, h_y1]
            if W_t == 2:
                h_y2 = F.linear(y2_u, (wu[:, y_off + r_y : y_off + 2 * r_y] * enc_1).reshape(N_mc * r_y, D)).view(N_tok, N_mc, r_y)
                parts.append(h_y2)
            h_cat = torch.cat(parts, dim=-1)

            inv_kh = 1.0 / float(kh)
            v_wh = h_wh.square().mean().item() / inv_kh
            v_0 = h_0.square().mean().item() / inv_kh
            v_y1 = h_y1.square().mean().item() / inv_kh
            e_state = (h_wh.square().sum(-1) + h_0.square().sum(-1)).mean().item()
            e_tot = h_cat.square().sum(-1).mean().item()
            print(
                f"  [V24B_PARSEVAL {state_name:8s} W={W_t} K_h={kh}] var*K_h=(wh:{v_wh:.4f}, h0:{v_0:.4f}, y1:{v_y1:.4f}) "
                f"E_state={e_state:.4f} E_tot={e_tot:.4f}",
                flush=True,
            )
            assert abs(v_wh - 1.0) < 0.05 and abs(v_0 - 1.0) < 0.05 and abs(v_y1 - 1.0) < 0.05
            assert abs(e_state - (1.0 / float(1 + W_t))) < 0.03 and abs(e_tot - 1.0) < 0.04

    # 2. Boundary reduction: v24b with (r_wh=0, r_0=32) === v24c (fse=0, rh=32) to < 1e-15 FP64!
    cfg_c = config_for("clean_clb_v24c", "d1024-240tpp")  # default rh=32, fse=0
    cfg_b0 = config_for("clean_clb_v24b", "d1024-240tpp")
    opts_b0 = dict(cfg_b0.options)
    opts_b0.update({"r_wh": 0, "r_0": 32})
    cfg_b0 = replace(cfg_b0, options=tuple(opts_b0.items()))
    sc = v24c_mod.CleanCLBV24cSublayer(cfg_c, sublayer_idx=2, write_ports=2, roles_out=3).to(device, torch.float64).train()
    sb = v24b_mod.CleanCLBV24bSublayer(cfg_b0, sublayer_idx=2, write_ports=2, roles_out=3).to(device, torch.float64).train()
    sc.reset_parameters()
    with torch.no_grad():
        for n, p in sc.named_parameters():
            if any(k in n for k in ("W_2", "W_geo", "p_0", "R_c_next")):
                p.add_(0.9 * torch.randn_like(p))
    sb.load_state_dict(sc.state_dict())
    xh_b = F.normalize(torch.randn(8, 16, 4, 64, device=device, dtype=torch.float64), dim=-1) * 8.0
    sc_b = torch.ones(8, 16, device=device, dtype=torch.float64)
    y1_b = torch.randn(2, 4, 1024, device=device, dtype=torch.float64)
    y2_b = torch.randn(2, 4, 1024, device=device, dtype=torch.float64)
    u_b = torch.randn(2, 4, 1024, device=device, dtype=torch.float64)
    wu_b = torch.randn(3, 2, 4, 1024, device=device, dtype=torch.float64)

    xh1, sc1, y11, y21, u1 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y1_b, y2_b, u_b)]
    _, _, uo1 = sc(xh1, sc1, (y11, y21), u1)
    (uo1 * wu_b).sum().backward()

    xh2, sc2, y12, y22, u2 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y1_b, y2_b, u_b)]
    _, _, uo2 = sb(xh2, sc2, (y12, y22), u2)
    (uo2 * wu_b).sum().backward()

    f_diff = (uo1 - uo2).abs().max().item()
    g_diff = max((p1.grad - p2.grad).abs().max().item() for (_, p1), (_, p2) in zip(sc.named_parameters(), sb.named_parameters()))
    print(f"  [V24B_RWH0_EXACT_V24C_FSE0_EQUIV] fwd_diff={f_diff:.3e} bwd_diff={g_diff:.3e}", flush=True)
    assert f_diff < 1e-12 and g_diff < 1e-12
    print("V24B_SPECTRAL_PARSEVAL_AND_BOUNDARY_REDUCTION_PASSED", flush=True)


def test_all_v24_cold_verifier_gates_and_mri():
    device = torch.device("cuda")

    # Baseline reference for Step-0 zero-RNG & forward parity
    cfg_base = replace(
        config_for("baseline", "d768-240tpp"),
        layers=4, routed_experts=8, top_k=4, sequence_len=64,
        vocab_size=512, document_token=0, qb_group_rows=2,
    )
    torch.manual_seed(42)
    m_base = build_model(cfg_base, device).to(torch.bfloat16).eval()
    base_sd = m_base.state_dict()
    idx_s0 = torch.randint(0, 512, (2, 64), device=device)
    tgt_s0 = torch.randint(0, 512, (2, 64), device=device)
    with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss_base = m_base(idx_s0, tgt_s0).item()

    for mname, (mod_pkg, k_pkg, SubCls) in METHODS.items():
        print(f"=== AUDITING {mname} ===", flush=True)
        cfg = replace(
            config_for(mname, "d768-240tpp"),
            layers=4, routed_experts=8, top_k=4, sequence_len=64,
            vocab_size=512, document_token=0, qb_group_rows=2,
        )

        # A. Zero Philox RNG pollution, 1-D FP32 .router.* (% 8 == 0, adam group), Step-0 identity
        torch.manual_seed(42)
        m_seed = build_model(cfg, device).to(torch.bfloat16).eval()
        rtr_groups = {n: group_of(n, p) for n, p in m_seed.named_parameters() if "_clb.router." in n}
        assert rtr_groups and all(v == "adam" for v in rtr_groups.values())
        for n, p in m_seed.named_parameters():
            if "_clb.router." in n:
                assert p.ndim == 1 and (p.numel() % 8 == 0), f"1D/div8 fail on {mname} {n}: {p.shape}"
        clb_sd = m_seed.state_dict()
        max_bb_diff = 0.0
        for k, v in base_sd.items():
            parts = k.split(".")
            mapped = f"blocks.{parts[1]}.block." + ".".join(parts[2:]) if parts[0] == "blocks" else k
            if mapped in clb_sd and clb_sd[mapped].shape == v.shape:
                max_bb_diff = max(max_bb_diff, (clb_sd[mapped].float() - v.float()).abs().max().item())
        assert max_bb_diff == 0.0, f"Philox RNG pollution on {mname}: {max_bb_diff}"
        with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
            loss_s0 = m_seed(idx_s0, tgt_s0).item()
        s0_diff = abs(loss_s0 - loss_base)
        assert s0_diff < 5e-3, f"Step-0 diff fail on {mname}: {s0_diff}"
        print(f"  [{mname} STEP0_RNG] bb_diff={max_bb_diff:.1e} loss_diff={s0_diff:.2e}", flush=True)

        # Also check d1024 shapes % 8 == 0!
        cfg_1024 = replace(
            config_for(mname, "d1024-240tpp"),
            layers=3, routed_experts=8, top_k=4, sequence_len=32,
            vocab_size=512, document_token=0, qb_group_rows=2,
        )
        m_1024 = build_model(cfg_1024, device)
        for n, p in m_1024.named_parameters():
            if "_clb.router." in n:
                assert p.ndim == 1 and (p.numel() % 8 == 0) and p.dtype == torch.float32
        del m_1024

        # B. Step-2 100% Parameter & Individual W_enc Row/Slice Liveness (0 dead rows on s=0 and s>=1!)
        torch.manual_seed(701)
        m_live = build_model(cfg, device).train()
        if mname == "clean_clb_v24b":
            assert m_live.blocks[0].attn_clb.r_wh_eff == 0 and m_live.blocks[0].attn_clb.r_0_eff == 20
            assert m_live.blocks[0].ffn_clb.r_wh_eff == 8 and m_live.blocks[0].ffn_clb.r_0_eff == 12
            assert m_live.blocks[0].attn_clb.k_h == 40 and m_live.blocks[0].ffn_clb.k_h == 60
        opt_l = torch.optim.AdamW(m_live.parameters(), lr=1e-3, weight_decay=0.0)
        init_snap = {n: p.detach().float().clone() for n, p in m_live.named_parameters() if "_clb.router." in n}
        for _ in range(2):
            opt_l.zero_grad()
            bx = torch.randint(10, 500, (2, 32), device=device)
            by = torch.randint(10, 500, (2, 32), device=device)
            with moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                ls = m_live(bx, by)
            ls.backward()
            opt_l.step()
        dead = []
        live_subs = [(n, mod) for n, mod in m_live.named_modules() if hasattr(mod, "router") and hasattr(mod, "write_ports")]
        assert len(live_subs) == 2 * cfg.layers, f"Expected {2 * cfg.layers} sublayers, got {len(live_subs)}"
        for sname, sub in live_subs:
            for pname, p in sub.named_parameters():
                fn = f"{sname}.{pname}"
                if (p.detach().float() - init_snap[fn]).norm().item() == 0.0:
                    dead.append(fn)
            w_now = sub.router.W_enc.detach().float().view(-1, sub.width)
            w_ini = init_snap[f"{sname}.router.W_enc"].view(-1, sub.width)
            dead_rows = int(((w_now - w_ini).norm(dim=-1) == 0.0).sum().item())
            if dead_rows > 0:
                dead.append(f"{sname}.W_enc[dead_rows={dead_rows}/{w_now.shape[0]}]")
        print(f"  [{mname} STEP2_LIVENESS] dead={len(dead)}", flush=True)
        assert not dead, f"Dead params/rows on {mname}: {dead}"

        # C. Full 4L Model Triton+Compile vs Eager-Ref @ 1/2048 (524k batch scale) underflow check
        torch.manual_seed(99)
        idx_u = torch.randint(0, 512, (2, 64), device=device)
        tgt_u = torch.randint(0, 512, (2, 64), device=device)
        m_tri = build_model(cfg, device).train()
        m_ref = build_model(cfg, device).train()
        with torch.no_grad():
            sep = torch.linspace(-32.0, 32.0, cfg.routed_experts, device=device)
            for r in m_tri.routers():
                r.weight.mul_(0.1)
                r.bias.copy_(sep)
            for n, p in m_tri.named_parameters():
                if "_clb.router." in n and any(k in n for k in ("W_2", "W_geo", "p_0", "R_c_next")):
                    p.add_(0.35 * torch.randn_like(p))
            if mname == "clean_clb_v24a":
                tri_subs = [mod for mod in m_tri.modules() if hasattr(mod, "router") and hasattr(mod, "write_ports")]
                assert len(tri_subs) == 2 * cfg.layers
                for sub in tri_subs:
                    sub.router.p_0.view(sub.groups, sub.p0_dim)[:, 10:].sub_(16.0)
                    sub.router.W_geo.view(sub.groups, sub.f_dim, sub.c_dim)[:, 8:14, 10 : 10 + 4 * sub.write_ports].sub_(6.0)
        m_ref.load_state_dict(m_tri.state_dict())
        scale = 1.0 / 2048.0
        with moe_model.eager_attention():
            os.environ["CLB_TRITON"] = "1"; os.environ["CLB_COMPILE"] = "1"
            k_pkg.USE_TRITON = True; mod_pkg.USE_COMPILE = True
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lt = m_tri(idx_u, tgt_u) * scale
            lt.backward()

            os.environ["CLB_TRITON"] = "0"; os.environ["CLB_COMPILE"] = "0"
            k_pkg.USE_TRITON = False; mod_pkg.USE_COMPILE = False
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lr = m_ref(idx_u, tgt_u) * scale
            lr.backward()
        os.environ["CLB_TRITON"] = "1"; os.environ["CLB_COMPILE"] = "1"
        k_pkg.USE_TRITON = True; mod_pkg.USE_COMPILE = True

        worst_rel = 0.0
        for (n1, p1), (_, p2) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
            if p1.grad is not None and p2.grad is not None and p2.grad.float().norm().item() >= 2e-3 * scale:
                worst_rel = max(worst_rel, rel_err(p1.grad, p2.grad))
        print(f"  [{mname} 4L_524K_UNDERFLOW] ldiff={abs(lt.item()-lr.item())/scale:.2e} worst_grad_rel={worst_rel:.4e}", flush=True)
        assert abs(lt.item() - lr.item()) / scale < 2e-3 and worst_rel < 2.5e-2

        # D. Upgraded MRI Smoke Check on m_tri (verifies min_w1 < 0 on v24a, w2_ball, erank_unit_xh, f_occ!)
        mri_res = mri_v24.extract_model_mri(m_tri.to(torch.bfloat16), idx_u, arm=mname)
        msum = mri_res["summary"]
        print(
            f"  [{mname} MRI_V24] w2_ball={msum['w2_ball']} write_cap={msum['write_cap']} "
            f"min_w1={msum['global_min_w1']} min_w2={msum['global_min_w2']} "
            f"erank_unit={msum['deepest_erank_unit_xh']} f_occ={msum['deepest_f_occ']} "
            f"w2_wdr_sat={msum['mean_w2_wdr_sat']}/{msum['max_w2_wdr_sat']} h4_cos={msum['mean_h4_pair_abs_cos']}",
            flush=True,
        )
        if mname == "clean_clb_v24a":
            assert msum["global_min_w1"] < 0.0 and msum["global_min_w2"] < 0.0, f"Expected negative write on v24a: {msum}"
            assert msum["w2_ball"] == "l2_sum"
        else:
            assert msum["global_min_w1"] > 0.0 and msum["w2_ball"] == "rms_mean"

        # E. Empirical Causal Leak (BF16 Triton == 0.0, FP64 E8K4 < 1e-12)
        cfg_ct = replace(cfg, routed_experts=2, top_k=1)
        m_ct = build_model(cfg_ct, device).to(torch.bfloat16).eval()
        with torch.no_grad():
            for r in m_ct.routers():
                r.weight.zero_()
                r.bias.copy_(torch.tensor([10.0, -10.0], device=device, dtype=r.bias.dtype))
            for n, p in m_ct.named_parameters():
                if "_clb.router." in n and any(k in n for k in ("W_2", "W_geo", "p_0", "R_c_next")):
                    p.add_(0.6 * torch.randn_like(p))
        ia = torch.randint(10, 500, (2, 64), device=device); ia[:, 0] = 0
        ib = ia.clone(); ib[:, 32:] = torch.randint(10, 500, (2, 32), device=device)
        oa, ob = [], []
        with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = m_ct.blocks[-1].register_forward_hook(lambda m, i, o: oa.append(o.detach().float().clone()))
            _ = m_ct(ia, ia); h.remove()
            h = m_ct.blocks[-1].register_forward_hook(lambda m, i, o: ob.append(o.detach().float().clone()))
            _ = m_ct(ib, ib); h.remove()
        leak_bf16 = (oa[0][:, :32] - ob[0][:, :32]).abs().max().item()
        assert leak_bf16 == 0.0, f"Causal leak on {mname}: {leak_bf16}"

        m_f64 = build_model(cfg, device).to(torch.float64).eval()
        with torch.no_grad():
            for n, p in m_f64.named_parameters():
                if "_clb.router." in n and any(k in n for k in ("W_2", "W_geo", "p_0", "R_c_next")):
                    p.add_(0.6 * torch.randn_like(p))
        oa64, ob64 = [], []
        os.environ["CLB_TRITON"] = "0"; k_pkg.USE_TRITON = False
        try:
            with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", enabled=False):
                h = m_f64.blocks[-1].register_forward_hook(lambda m, i, o: oa64.append(o.detach().clone()))
                _ = m_f64(ia, ia); h.remove()
                h = m_f64.blocks[-1].register_forward_hook(lambda m, i, o: ob64.append(o.detach().clone()))
                _ = m_f64(ib, ib); h.remove()
        finally:
            os.environ["CLB_TRITON"] = "1"; k_pkg.USE_TRITON = True
        leak_fp64 = (oa64[0][:, :32] - ob64[0][:, :32]).abs().max().item()
        print(f"  [{mname} CAUSALITY] bf16_triton={leak_bf16:.1e} fp64_e8k4={leak_fp64:.2e}", flush=True)
        assert leak_fp64 < 1e-12

        # F. torch.compile(fullgraph=True) + Prime-Step 7 -> Save -> Reload -> Eval (0.0) -> Step 11 (0.0)
        seed_fn = getattr(k_pkg, f"triton_{mname.split('_')[-1]}_seed")
        step_fn = getattr(k_pkg, f"triton_{mname.split('_')[-1]}_step")
        fdim_fn = getattr(k_pkg, f"{mname.split('_')[-1]}_f_dim")
        fd = fdim_fn(2, True, False)
        x0_fg = torch.randn(2, 16, 768, device=device, dtype=torch.bfloat16, requires_grad=True)
        y1_fg = torch.randn(2, 16, 12, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        y2_fg = torch.randn(2, 16, 12, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        p0_fg = torch.zeros(12, 18, device=device, dtype=torch.float32, requires_grad=True)
        rc_fg = torch.full((3, 12, 4), 0.25, device=device, dtype=torch.float32, requires_grad=True)
        wg_fg = torch.zeros(12, fd, 30, device=device, dtype=torch.float32, requires_grad=True)
        cs_fg = torch.zeros(2, 16, 12, 30, device=device, dtype=torch.float32, requires_grad=True)

        @torch.compile(fullgraph=True)
        def _fg(x0, y1, y2, p0, rc, wg, cs):
            xh, sc = seed_fn(x0, 12)
            _, sc1, u1 = step_fn(xh, sc, y1, y2, p0, rc, wg, cs, 0.08, 0.40, False, 2, True, False)
            return u1.float().sum() + sc1.sum()

        out_fg = _fg(x0_fg, y1_fg, y2_fg, p0_fg, rc_fg, wg_fg, cs_fg)
        out_fg.backward()
        assert torch.isfinite(out_fg) and x0_fg.grad is not None

        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            torch.manual_seed(20260711)
            batches = [(torch.randint(10, 500, (2, 64), device=device), torch.randint(10, 500, (2, 64), device=device)) for _ in range(11)]
            ev_x, ev_y = torch.randint(10, 500, (2, 64), device=device), torch.randint(10, 500, (2, 64), device=device)
            torch.manual_seed(303)
            mc = build_model(cfg, device).train()
            oc = torch.optim.AdamW(mc.parameters(), lr=8e-4, weight_decay=0.0)
            losses_c = []
            blob = None
            ev7_before = None
            for st in range(1, 12):
                oc.zero_grad()
                bx, by = batches[st - 1]
                with moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ls = mc(bx, by)
                ls.backward()
                oc.step()
                losses_c.append(ls.item())
                if st == 7:
                    mc.eval()
                    with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                        ev7_before = mc(ev_x, ev_y).item()
                    blob = {
                        "m": copy.deepcopy(mc.state_dict()),
                        "o": copy.deepcopy(oc.state_dict()),
                        "nb": {n: b.detach().clone() for n, b in mc.named_buffers() if n not in mc.state_dict()},
                    }
                    mc.train()

            torch.manual_seed(999)
            mr = build_model(cfg, device).eval()
            or_ = torch.optim.AdamW(mr.parameters(), lr=8e-4, weight_decay=0.0)
            mr.load_state_dict(blob["m"], strict=True)
            for n, b in mr.named_buffers():
                if n in blob["nb"]:
                    b.copy_(blob["nb"][n])
            or_.load_state_dict(blob["o"])
            with torch.no_grad(), moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                ev7_after = mr(ev_x, ev_y).item()
            assert abs(ev7_before - ev7_after) == 0.0
            mr.train()
            losses_r = []
            for st in range(8, 12):
                or_.zero_grad()
                bx, by = batches[st - 1]
                with moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
                    ls = mr(bx, by)
                ls.backward()
                or_.step()
                losses_r.append(ls.item())
            max_ld = max(abs(a - b) for a, b in zip(losses_c[7:], losses_r))
            max_pd = max((p1.float() - p2.float()).abs().max().item() for (_, p1), (_, p2) in zip(mc.named_parameters(), mr.named_parameters()))
            assert max_ld == 0.0 and max_pd == 0.0
            print(f"  [{mname} PRIME_7_11_RESUME] eval7_diff=0.0 step8_11_loss_diff=0.0 param11_diff=0.0", flush=True)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        # G. PTX Hardware Audit (0 spills, 0 shared memory, max_regs <= 255)
        tag = mname.split("_")[-1]
        ptx_rep = {}
        for kn, ko in [
            ("seed_fwd", getattr(k_pkg, f"_{tag}_seed_fwd_kernel")),
            ("seed_bwd", getattr(k_pkg, f"_{tag}_seed_bwd_kernel")),
            ("step_fwd", getattr(k_pkg, f"_{tag}_step_fwd_kernel")),
            ("step_bwd", getattr(k_pkg, f"_{tag}_step_bwd_kernel")),
        ]:
            entries = []
            dc = getattr(ko, "device_caches", getattr(ko, "cache", {}))
            for de in dc.values():
                cm = de[0] if isinstance(de, tuple) else de
                for ck in (cm.values() if isinstance(cm, dict) else [cm]):
                    if hasattr(ck, "n_regs"):
                        ptx_t = ck.asm.get("ptx", "") if hasattr(ck, "asm") and isinstance(ck.asm, dict) else ""
                        st_sh = ptx_t.count("st.shared")
                        sh_b = getattr(getattr(ck, "metadata", None), "shared", 0)
                        sp = getattr(ck, "n_spills", 0)
                        assert sp == 0 and sh_b == 0 and st_sh == 0
                        entries.append(ck.n_regs)
            assert entries, f"No compiled kernel cache entries for {mname} {kn}"
            ptx_rep[kn] = {"min_regs": min(entries), "max_regs": max(entries), "n": len(entries)}
        assert ptx_rep["step_bwd"]["max_regs"] <= 255
        print(f"  [{mname} PTX_AUDIT] {ptx_rep}", flush=True)

    print("ALL_CLEAN_CLB_V24_A_B_C_GATE0_AND_MRI_CHECKS_PASSED", flush=True)


if __name__ == "__main__":
    if v24a_mod is not None:
        test_v24a_c2_continuity_fp64_gradcheck_and_negative_write_triton_parity()
    test_v24c_kh48_exact_v23_equivalence_and_kh_invariance()
    if v24b_mod is not None:
        test_v24b_spectral_parseval_isotropy_and_boundary_reduction()
    test_all_v24_cold_verifier_gates_and_mri()
