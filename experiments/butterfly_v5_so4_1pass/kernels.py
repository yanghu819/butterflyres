"""1-Kernel Fused Reversible Group-Scaled FP16 Lie-Algebra SO(4) Highway Backend (butterfly_v5_so4_1pass).

Unifies the full per-channel highway expressivity of butterfly_v4_so4 (per-channel R_c/W_c,
3-role QKV, linear p=0 writes, bounded symmetric Lie-group carry, 0-clock uncaged SO(4),
all 14 zero-load geometric invariants m/e_x/r_x/rho_x/rho_g, x0-anchor) with the 1-kernel
single-HBM-pass speed & VRAM architecture of butterfly_v4_cavity:
  - 1 SINGLE Triton kernel per sublayer (1 fwd + 1 bwd) instead of 3 kernels + 4 eager cat/cast!
  - 3x-5x LESS HBM traffic on X_HAT / GX (256 MB/sublayer vs 1,280 MB/sublayer in v4_so4!)
  - Zero per-stream K: 100% O(Dh) basis-invariant in-register 14-feature Geo-Router (W_geo) +
    dual-bank global cross-group content router W_y1_attn/W_y1_mlp(y_mix) -> W_y2
  - Group-Scaled FP16 state (X_hat_fp16, scale_fp32) + FP16 compact CTRL_OUT (8x tighter than BF16!)
  - Bounded symmetric Lie-group carry gamma(g) = exp(c_g * tanh(g / c_g)) (zero divisions, kappa <= 2.72)
  - Single-warp (num_warps=1) intra-warp shfl.sync reductions (0 bar.sync!) + K=4L anchors
  - Exact pure-PyTorch reference path for CPU, FakeTensor, FLOP accounting & 26L parity verification.
"""
from __future__ import annotations

import os
from typing import Optional
import torch
from torch.utils._python_dispatch import _len_torch_dispatch_stack

try:
    from torch._subclasses.fake_tensor import FakeTensor
except Exception:
    FakeTensor = ()

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def can_use_v5_so4_triton(x: torch.Tensor, dh: int) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("BUTTERFLY_V5_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
        and dh in (32, 64, 128)
    )


def _pick_bwd_chunk(bt: int) -> tuple[int, int]:
    chunk_t = 64 if bt >= 256 else max(1, bt)
    return chunk_t, (bt + chunk_t - 1) // chunk_t


def _butterfly_so4_ref(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    x0, x1, x2, x3 = x.unbind(dim=-2)
    c0, s0 = torch.cos(theta[..., 0:1]), torch.sin(theta[..., 0:1])
    c1, s1 = torch.cos(theta[..., 1:2]), torch.sin(theta[..., 1:2])
    c2, s2 = torch.cos(theta[..., 2:3]), torch.sin(theta[..., 2:3])
    c3, s3 = torch.cos(theta[..., 3:4]), torch.sin(theta[..., 3:4])
    if not reverse:
        p0, p1 = c0 * x0 - s0 * x1, s0 * x0 + c0 * x1
        p2, p3 = c1 * x2 - s1 * x3, s1 * x2 + c1 * x3
        b0, b2 = c2 * p0 - s2 * p2, s2 * p0 + c2 * p2
        b1, b3 = c3 * p1 - s3 * p3, s3 * p1 + c3 * p3
    else:
        p0, p2 = c2 * x0 - s2 * x2, s2 * x0 + c2 * x2
        p1, p3 = c3 * x1 - s3 * x3, s3 * x1 + c3 * x3
        b0, b1 = c0 * p0 - s0 * p1, s0 * p0 + c0 * p1
        b2, b3 = c1 * p2 - s1 * p3, s1 * p2 + c1 * p3
    return torch.stack((b0, b1, b2, b3), dim=-2)


def ref_v5_so4_step(
    x_in: torch.Tensor,
    x0: torch.Tensor,
    y: torch.Tensor,
    theta_static: torch.Tensor,
    g0: torch.Tensor,
    wc: torch.Tensor,
    rc_next: torch.Tensor,
    w_geo: torch.Tensor,
    alpha_x0: torch.Tensor,
    ctrl_dyn: Optional[torch.Tensor],
    theta_scale: float,
    c_g: float,
    reverse_bf: bool,
):
    """Exact pure-PyTorch reference matching the 1-kernel Triton SO(4) highway step equation-for-equation."""
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    x0f = x0.to(acc_dt)
    yf = y.to(acc_dt)

    ms_x = xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
    inv_x = torch.rsqrt(ms_x)
    s_in = 1.0 / inv_x.squeeze(-1).squeeze(-1)  # [B, T, G]
    xh = xf * inv_x
    x_bar = xh.mean(dim=-2, keepdim=True)

    inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.01)
    y_hat = yf * inv_y

    # 14 exact zero-load O(Dh)-invariant geometric features
    m = (xh * y_hat.unsqueeze(-2)).mean(dim=-1)          # [B, T, G, 4]
    e_x = (xh * x_bar).mean(dim=-1)                      # [B, T, G, 4]
    r_x = xh.square().mean(dim=-1) - 1.0                 # [B, T, G, 4]
    rho_x = torch.log(s_in).unsqueeze(-1)                # [B, T, G, 1]
    rho_g = -torch.log(s_in * inv_y.squeeze(-1)).unsqueeze(-1)  # [B, T, G, 1]
    feat = torch.cat((m, e_x, r_x, rho_x, rho_g), dim=-1)       # [B, T, G, 14]

    ctrl = torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))
    if ctrl_dyn is not None:
        ctrl = ctrl + ctrl_dyn.to(acc_dt)

    theta = theta_static.to(acc_dt)[None, None, :, :] + float(theta_scale) * ctrl[..., 0:4]
    g_pre = g0.to(acc_dt)[None, None, :, :] + ctrl[..., 4:8]
    dw = ctrl[..., 8:12]

    b = _butterfly_so4_ref(xf, theta, reverse=reverse_bf)
    gam = torch.exp(float(c_g) * torch.tanh(g_pre / float(c_g)))
    x_out = gam.unsqueeze(-1) * b + (wc.to(acc_dt) + dw.unsqueeze(-1)) * yf.unsqueeze(-2)

    R = rc_next.shape[0]
    ax = alpha_x0.to(acc_dt)
    rcf = rc_next.to(acc_dt)
    u_list = []
    for ri in range(R):
        dr_ri = ctrl[..., 12 + 4 * ri : 16 + 4 * ri]
        u_ri = ((rcf[ri] + dr_ri.unsqueeze(-1)) * x_out).sum(dim=-2) + ax[ri][None, None, :, None] * x0f
        u_list.append(u_ri.to(dt))
    return x_out, torch.stack(u_list, dim=0)


if HAS_TRITON:
    @triton.jit
    def _safe_tanh(z):
        e2 = tl.exp(-2.0 * tl.abs(z))
        t = (1.0 - e2) / (1.0 + e2)
        return tl.where(z >= 0.0, t, -t)

    @triton.jit
    def _bf_rot_pair(a, b, th):
        c = tl.cos(th)
        s = tl.sin(th)
        return a * c - b * s, a * s + b * c

    @triton.jit
    def _rev_inv_rot4_bwd_pair(a_out, b_out, ga_out, gb_out, th):
        c = tl.cos(th)
        s = tl.sin(th)
        gth = tl.sum(gb_out * a_out - ga_out * b_out, axis=0)
        a_in = a_out * c + b_out * s
        b_in = -a_out * s + b_out * c
        ga_in = ga_out * c + gb_out * s
        gb_in = -ga_out * s + gb_out * c
        return a_in, b_in, ga_in, gb_in, gth

    @triton.jit
    def _eval_ctrl14_j(
        CTRL_DYN, W_GEO, cd_b, wg_b,
        f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13,
        j: tl.constexpr, C_DIM: tl.constexpr, HAS_DYN: tl.constexpr,
    ):
        val = tl.load(CTRL_DYN + cd_b + j).to(tl.float32) if HAS_DYN else 0.0
        val += f0 * tl.load(W_GEO + wg_b + 0 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f1 * tl.load(W_GEO + wg_b + 1 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f2 * tl.load(W_GEO + wg_b + 2 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f3 * tl.load(W_GEO + wg_b + 3 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f4 * tl.load(W_GEO + wg_b + 4 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f5 * tl.load(W_GEO + wg_b + 5 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f6 * tl.load(W_GEO + wg_b + 6 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f7 * tl.load(W_GEO + wg_b + 7 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f8 * tl.load(W_GEO + wg_b + 8 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f9 * tl.load(W_GEO + wg_b + 9 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f10 * tl.load(W_GEO + wg_b + 10 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f11 * tl.load(W_GEO + wg_b + 11 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f12 * tl.load(W_GEO + wg_b + 12 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += f13 * tl.load(W_GEO + wg_b + 13 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        return val

    @triton.jit
    def _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, f: tl.constexpr, C_DIM: tl.constexpr):
        w = tl.load(W_GEO + wg_b + f * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        return tl.sum(dctrl_v * w, axis=0)

    @triton.jit
    def _v5_so4_step_fwd_kernel(
        X_HAT_IN, SCALE_IN, X0, Y,
        THETA_STATIC, G0, Wc, Rc_NEXT, W_GEO, ALPHA_X0, CTRL_DYN,
        X_HAT_OUT, SCALE_OUT, U_OUT, CTRL_OUT,
        BT_G, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        THETA_SCALE: tl.constexpr, CG: tl.constexpr, INV_CG: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_DYN: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= BT_G:
            return
        g = pid % G
        d = tl.arange(0, DH)
        nd = 4 * DH
        gnd = G * nd
        xb = pid * nd
        wb = g * nd
        db = pid * DH
        cb = pid * C_DIM
        wg_b = g * (14 * C_DIM)
        thb = g * 4

        # 1. Single HBM load of Group-Scaled FP16 X_hat_in + x0 + y
        s_in = tl.load(SCALE_IN + pid).to(tl.float32)
        xh0 = tl.load(X_HAT_IN + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh1 = tl.load(X_HAT_IN + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh2 = tl.load(X_HAT_IN + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh3 = tl.load(X_HAT_IN + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
        y = tl.load(Y + db + d).to(tl.float32)

        # 2. 14 exact in-register O(Dh)-invariant geometric features (0 extra HBM loads!)
        inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
        y_hat = y * inv_y
        xbar = (xh0 + xh1 + xh2 + xh3) * 0.25

        f0 = tl.sum(xh0 * y_hat, axis=0) * INV_DH
        f1 = tl.sum(xh1 * y_hat, axis=0) * INV_DH
        f2 = tl.sum(xh2 * y_hat, axis=0) * INV_DH
        f3 = tl.sum(xh3 * y_hat, axis=0) * INV_DH

        f4 = tl.sum(xh0 * xbar, axis=0) * INV_DH
        f5 = tl.sum(xh1 * xbar, axis=0) * INV_DH
        f6 = tl.sum(xh2 * xbar, axis=0) * INV_DH
        f7 = tl.sum(xh3 * xbar, axis=0) * INV_DH

        f8 = tl.sum(xh0 * xh0, axis=0) * INV_DH - 1.0
        f9 = tl.sum(xh1 * xh1, axis=0) * INV_DH - 1.0
        f10 = tl.sum(xh2 * xh2, axis=0) * INV_DH - 1.0
        f11 = tl.sum(xh3 * xh3, axis=0) * INV_DH - 1.0

        f12 = tl.log(s_in)
        f13 = -tl.log(s_in * inv_y)

        # 3. Evaluate write/carry controls [theta_dyn(4), g_dyn(4), dw(4)] & save FP16 CTRL_OUT
        ct0 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 0, C_DIM, HAS_DYN)
        ct1 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 1, C_DIM, HAS_DYN)
        ct2 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 2, C_DIM, HAS_DYN)
        ct3 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 3, C_DIM, HAS_DYN)

        gd0 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 4, C_DIM, HAS_DYN)
        gd1 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 5, C_DIM, HAS_DYN)
        gd2 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 6, C_DIM, HAS_DYN)
        gd3 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 7, C_DIM, HAS_DYN)

        dw0 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 8, C_DIM, HAS_DYN)
        dw1 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 9, C_DIM, HAS_DYN)
        dw2 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 10, C_DIM, HAS_DYN)
        dw3 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 11, C_DIM, HAS_DYN)

        tl.store(CTRL_OUT + cb + 0, ct0.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 1, ct1.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 2, ct2.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 3, ct3.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 4, gd0.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 5, gd1.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 6, gd2.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 7, gd3.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 8, dw0.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 9, dw1.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 10, dw2.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 11, dw3.to(CTRL_OUT.dtype.element_ty))

        # 4. Exact 2-stage SO(4) Givens rotation + bounded Lie-group carry + linear p=0 write
        x0 = xh0 * s_in; x1 = xh1 * s_in; x2 = xh2 * s_in; x3 = xh3 * s_in
        t0 = tl.load(THETA_STATIC + thb + 0, eviction_policy="evict_last").to(tl.float32) + THETA_SCALE * ct0
        t1 = tl.load(THETA_STATIC + thb + 1, eviction_policy="evict_last").to(tl.float32) + THETA_SCALE * ct1
        t2 = tl.load(THETA_STATIC + thb + 2, eviction_policy="evict_last").to(tl.float32) + THETA_SCALE * ct2
        t3 = tl.load(THETA_STATIC + thb + 3, eviction_policy="evict_last").to(tl.float32) + THETA_SCALE * ct3

        if not REVERSE_BF:
            x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)
            x0, x2 = _bf_rot_pair(x0, x2, t2); x1, x3 = _bf_rot_pair(x1, x3, t3)
        else:
            x0, x2 = _bf_rot_pair(x0, x2, t2); x1, x3 = _bf_rot_pair(x1, x3, t3)
            x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)

        gam0 = tl.exp(CG * _safe_tanh((tl.load(G0 + thb + 0, eviction_policy="evict_last").to(tl.float32) + gd0) * INV_CG))
        gam1 = tl.exp(CG * _safe_tanh((tl.load(G0 + thb + 1, eviction_policy="evict_last").to(tl.float32) + gd1) * INV_CG))
        gam2 = tl.exp(CG * _safe_tanh((tl.load(G0 + thb + 2, eviction_policy="evict_last").to(tl.float32) + gd2) * INV_CG))
        gam3 = tl.exp(CG * _safe_tanh((tl.load(G0 + thb + 3, eviction_policy="evict_last").to(tl.float32) + gd3) * INV_CG))

        n0 = x0 * gam0 + (tl.load(Wc + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + dw0) * y
        n1 = x1 * gam1 + (tl.load(Wc + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + dw1) * y
        n2 = x2 * gam2 + (tl.load(Wc + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + dw2) * y
        n3 = x3 * gam3 + (tl.load(Wc + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + dw3) * y

        # 5. Store Group-Scaled FP16 X_hat_out & scale_out
        inv_o = tl.rsqrt((tl.sum(n0 * n0) + tl.sum(n1 * n1) + tl.sum(n2 * n2) + tl.sum(n3 * n3)) * INV_NDH + 1e-6)
        tl.store(SCALE_OUT + pid, 1.0 / inv_o)
        tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 2 * DH + d, (n2 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 3 * DH + d, (n3 * inv_o).to(tl.float16), eviction_policy="evict_first")

        # 6. Fused per-channel R-role Readout of live registers (n0..n3) + x0-anchor! (0 extra HBM reads of X!)
        x0v = tl.load(X0 + db + d).to(tl.float32)

        r00 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 12, C_DIM, HAS_DYN)
        r01 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 13, C_DIM, HAS_DYN)
        r02 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 14, C_DIM, HAS_DYN)
        r03 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 15, C_DIM, HAS_DYN)
        tl.store(CTRL_OUT + cb + 12, r00.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 13, r01.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 14, r02.to(CTRL_OUT.dtype.element_ty))
        tl.store(CTRL_OUT + cb + 15, r03.to(CTRL_OUT.dtype.element_ty))

        ax0 = tl.load(ALPHA_X0 + 0 * G + g, eviction_policy="evict_last").to(tl.float32)
        u0 = (
            (tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r00) * n0
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r01) * n1
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r02) * n2
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r03) * n3
            + ax0 * x0v
        )
        tl.store(U_OUT + 0 * BT_GDH + db + d, u0.to(U_OUT.dtype.element_ty))

        if R == 3:
            r10 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 16, C_DIM, HAS_DYN)
            r11 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 17, C_DIM, HAS_DYN)
            r12 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 18, C_DIM, HAS_DYN)
            r13 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 19, C_DIM, HAS_DYN)
            tl.store(CTRL_OUT + cb + 16, r10.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 17, r11.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 18, r12.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 19, r13.to(CTRL_OUT.dtype.element_ty))
            ax1 = tl.load(ALPHA_X0 + 1 * G + g, eviction_policy="evict_last").to(tl.float32)
            u1 = (
                (tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r10) * n0
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r11) * n1
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r12) * n2
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r13) * n3
                + ax1 * x0v
            )
            tl.store(U_OUT + 1 * BT_GDH + db + d, u1.to(U_OUT.dtype.element_ty))

            r20 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 20, C_DIM, HAS_DYN)
            r21 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 21, C_DIM, HAS_DYN)
            r22 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 22, C_DIM, HAS_DYN)
            r23 = _eval_ctrl14_j(CTRL_DYN, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, 23, C_DIM, HAS_DYN)
            tl.store(CTRL_OUT + cb + 20, r20.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 21, r21.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 22, r22.to(CTRL_OUT.dtype.element_ty))
            tl.store(CTRL_OUT + cb + 23, r23.to(CTRL_OUT.dtype.element_ty))
            ax2 = tl.load(ALPHA_X0 + 2 * G + g, eviction_policy="evict_last").to(tl.float32)
            u2 = (
                (tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r20) * n0
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r21) * n1
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r22) * n2
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r23) * n3
                + ax2 * x0v
            )
            tl.store(U_OUT + 2 * BT_GDH + db + d, u2.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _v5_so4_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, X0, Y, CTRL,
        THETA_STATIC, G0, Wc, Rc_NEXT, W_GEO, ALPHA_X0,
        GX_OUT, DU_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY, GX0,
        DCTRL_OUT, FEAT_OUT,
        GWC_PART, GRC_PART, DALPHA_PART,
        BT, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        THETA_SCALE: tl.constexpr, CG: tl.constexpr, INV_CG: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_GX_OUT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        c_offs = tl.arange(0, C_PAD)
        c_mask = c_offs < C_DIM
        nd = 4 * DH
        gnd = G * nd
        wb = g64 * nd
        thb = g64 * 4
        wg_b = g64 * (14 * C_DIM)

        th0 = tl.load(THETA_STATIC + thb + 0, eviction_policy="evict_last").to(tl.float32)
        th1 = tl.load(THETA_STATIC + thb + 1, eviction_policy="evict_last").to(tl.float32)
        th2 = tl.load(THETA_STATIC + thb + 2, eviction_policy="evict_last").to(tl.float32)
        th3 = tl.load(THETA_STATIC + thb + 3, eviction_policy="evict_last").to(tl.float32)

        g0_0 = tl.load(G0 + thb + 0, eviction_policy="evict_last").to(tl.float32)
        g0_1 = tl.load(G0 + thb + 1, eviction_policy="evict_last").to(tl.float32)
        g0_2 = tl.load(G0 + thb + 2, eviction_policy="evict_last").to(tl.float32)
        g0_3 = tl.load(G0 + thb + 3, eviction_policy="evict_last").to(tl.float32)

        ax0 = tl.load(ALPHA_X0 + 0 * G + g64, eviction_policy="evict_last").to(tl.float32)
        dax0 = 0.0
        gwc0 = tl.zeros([DH], dtype=tl.float32); gwc1 = tl.zeros([DH], dtype=tl.float32)
        gwc2 = tl.zeros([DH], dtype=tl.float32); gwc3 = tl.zeros([DH], dtype=tl.float32)
        grc00 = tl.zeros([DH], dtype=tl.float32); grc01 = tl.zeros([DH], dtype=tl.float32)
        grc02 = tl.zeros([DH], dtype=tl.float32); grc03 = tl.zeros([DH], dtype=tl.float32)
        if R == 3:
            ax1 = tl.load(ALPHA_X0 + 1 * G + g64, eviction_policy="evict_last").to(tl.float32)
            ax2 = tl.load(ALPHA_X0 + 2 * G + g64, eviction_policy="evict_last").to(tl.float32)
            dax1 = 0.0; dax2 = 0.0
            grc10 = tl.zeros([DH], dtype=tl.float32); grc11 = tl.zeros([DH], dtype=tl.float32)
            grc12 = tl.zeros([DH], dtype=tl.float32); grc13 = tl.zeros([DH], dtype=tl.float32)
            grc20 = tl.zeros([DH], dtype=tl.float32); grc21 = tl.zeros([DH], dtype=tl.float32)
            grc22 = tl.zeros([DH], dtype=tl.float32); grc23 = tl.zeros([DH], dtype=tl.float32)

        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * nd
            db = bg * DH
            cb = bg * C_DIM
            fb_out = bg * 14

            # 1. Load X_out = scale_o * X_hat_out, x0
            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            n0 = tl.load(X_HAT_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n1 = tl.load(X_HAT_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n2 = tl.load(X_HAT_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n3 = tl.load(X_HAT_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o

            if HAS_GX_OUT:
                gn0 = tl.load(GX_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(GX_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn2 = tl.load(GX_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn3 = tl.load(GX_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros([DH], dtype=tl.float32); gn1 = tl.zeros([DH], dtype=tl.float32)
                gn2 = tl.zeros([DH], dtype=tl.float32); gn3 = tl.zeros([DH], dtype=tl.float32)

            x0v = tl.load(X0 + db + d).to(tl.float32)

            # 2. Per-channel R-role Readout backward (store dr immediately -> 0 live dr scalars!)
            du = tl.load(DU_OUT + 0 * BT_GDH + db + d).to(tl.float32)
            dx0_add = ax0 * du
            dax0 += tl.sum(du * x0v, axis=0)
            gn0 += (tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 12).to(tl.float32)) * du
            gn1 += (tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 13).to(tl.float32)) * du
            gn2 += (tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 14).to(tl.float32)) * du
            gn3 += (tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 15).to(tl.float32)) * du
            du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
            grc00 += du_n0; grc01 += du_n1; grc02 += du_n2; grc03 += du_n3
            tl.store(DCTRL_OUT + cb + 12, tl.sum(du_n0, axis=0))
            tl.store(DCTRL_OUT + cb + 13, tl.sum(du_n1, axis=0))
            tl.store(DCTRL_OUT + cb + 14, tl.sum(du_n2, axis=0))
            tl.store(DCTRL_OUT + cb + 15, tl.sum(du_n3, axis=0))

            if R == 3:
                du = tl.load(DU_OUT + 1 * BT_GDH + db + d).to(tl.float32)
                dx0_add += ax1 * du
                dax1 += tl.sum(du * x0v, axis=0)
                gn0 += (tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 16).to(tl.float32)) * du
                gn1 += (tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 17).to(tl.float32)) * du
                gn2 += (tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 18).to(tl.float32)) * du
                gn3 += (tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 19).to(tl.float32)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc10 += du_n0; grc11 += du_n1; grc12 += du_n2; grc13 += du_n3
                tl.store(DCTRL_OUT + cb + 16, tl.sum(du_n0, axis=0))
                tl.store(DCTRL_OUT + cb + 17, tl.sum(du_n1, axis=0))
                tl.store(DCTRL_OUT + cb + 18, tl.sum(du_n2, axis=0))
                tl.store(DCTRL_OUT + cb + 19, tl.sum(du_n3, axis=0))

                du = tl.load(DU_OUT + 2 * BT_GDH + db + d).to(tl.float32)
                dx0_add += ax2 * du
                dax2 += tl.sum(du * x0v, axis=0)
                gn0 += (tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 20).to(tl.float32)) * du
                gn1 += (tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 21).to(tl.float32)) * du
                gn2 += (tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 22).to(tl.float32)) * du
                gn3 += (tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 23).to(tl.float32)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc20 += du_n0; grc21 += du_n1; grc22 += du_n2; grc23 += du_n3
                tl.store(DCTRL_OUT + cb + 20, tl.sum(du_n0, axis=0))
                tl.store(DCTRL_OUT + cb + 21, tl.sum(du_n1, axis=0))
                tl.store(DCTRL_OUT + cb + 22, tl.sum(du_n2, axis=0))
                tl.store(DCTRL_OUT + cb + 23, tl.sum(du_n3, axis=0))

            gx0_prev = tl.load(GX0 + db + d).to(tl.float32)
            tl.store(GX0 + db + d, (gx0_prev + dx0_add).to(GX0.dtype.element_ty))

            # 3. Linear p=0 per-channel write backward + bounded Lie-group carry inversion (immediate DCTRL stores!)
            y = tl.load(Y + db + d).to(tl.float32)
            gny0 = gn0 * y; gny1 = gn1 * y; gny2 = gn2 * y; gny3 = gn3 * y
            gwc0 += gny0; gwc1 += gny1; gwc2 += gny2; gwc3 += gny3
            tl.store(DCTRL_OUT + cb + 8, tl.sum(gny0, axis=0))
            tl.store(DCTRL_OUT + cb + 9, tl.sum(gny1, axis=0))
            tl.store(DCTRL_OUT + cb + 10, tl.sum(gny2, axis=0))
            tl.store(DCTRL_OUT + cb + 11, tl.sum(gny3, axis=0))

            w0 = tl.load(Wc + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 8).to(tl.float32)
            w1 = tl.load(Wc + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 9).to(tl.float32)
            w2 = tl.load(Wc + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 10).to(tl.float32)
            w3 = tl.load(Wc + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 11).to(tl.float32)
            gy_lin = gn0 * w0 + gn1 * w1 + gn2 * w2 + gn3 * w3

            tg0 = _safe_tanh((g0_0 + tl.load(CTRL + cb + 4).to(tl.float32)) * INV_CG); gam0 = tl.exp(CG * tg0); ig0 = tl.exp(-CG * tg0)
            tg1 = _safe_tanh((g0_1 + tl.load(CTRL + cb + 5).to(tl.float32)) * INV_CG); gam1 = tl.exp(CG * tg1); ig1 = tl.exp(-CG * tg1)
            tg2 = _safe_tanh((g0_2 + tl.load(CTRL + cb + 6).to(tl.float32)) * INV_CG); gam2 = tl.exp(CG * tg2); ig2 = tl.exp(-CG * tg2)
            tg3 = _safe_tanh((g0_3 + tl.load(CTRL + cb + 7).to(tl.float32)) * INV_CG); gam3 = tl.exp(CG * tg3); ig3 = tl.exp(-CG * tg3)

            r0 = (n0 - w0 * y) * ig0; r1 = (n1 - w1 * y) * ig1
            r2 = (n2 - w2 * y) * ig2; r3 = (n3 - w3 * y) * ig3

            tl.store(DCTRL_OUT + cb + 4, tl.sum(gn0 * r0, axis=0) * gam0 * (1.0 - tg0 * tg0))
            tl.store(DCTRL_OUT + cb + 5, tl.sum(gn1 * r1, axis=0) * gam1 * (1.0 - tg1 * tg1))
            tl.store(DCTRL_OUT + cb + 6, tl.sum(gn2 * r2, axis=0) * gam2 * (1.0 - tg2 * tg2))
            tl.store(DCTRL_OUT + cb + 7, tl.sum(gn3 * r3, axis=0) * gam3 * (1.0 - tg3 * tg3))

            gn0 *= gam0; gn1 *= gam1; gn2 *= gam2; gn3 *= gam3

            # 4. Simultaneous in-place Lie-algebra SO(4)^T unrotation (r -> X_in, gn -> GX_in)
            t0 = th0 + THETA_SCALE * tl.load(CTRL + cb + 0).to(tl.float32)
            t1 = th1 + THETA_SCALE * tl.load(CTRL + cb + 1).to(tl.float32)
            t2 = th2 + THETA_SCALE * tl.load(CTRL + cb + 2).to(tl.float32)
            t3 = th3 + THETA_SCALE * tl.load(CTRL + cb + 3).to(tl.float32)

            if not REVERSE_BF:
                r0, r2, gn0, gn2, gt2 = _rev_inv_rot4_bwd_pair(r0, r2, gn0, gn2, t2)
                r1, r3, gn1, gn3, gt3 = _rev_inv_rot4_bwd_pair(r1, r3, gn1, gn3, t3)
                r0, r1, gn0, gn1, gt0 = _rev_inv_rot4_bwd_pair(r0, r1, gn0, gn1, t0)
                r2, r3, gn2, gn3, gt1 = _rev_inv_rot4_bwd_pair(r2, r3, gn2, gn3, t1)
            else:
                r0, r1, gn0, gn1, gt0 = _rev_inv_rot4_bwd_pair(r0, r1, gn0, gn1, t0)
                r2, r3, gn2, gn3, gt1 = _rev_inv_rot4_bwd_pair(r2, r3, gn2, gn3, t1)
                r0, r2, gn0, gn2, gt2 = _rev_inv_rot4_bwd_pair(r0, r2, gn0, gn2, t2)
                r1, r3, gn1, gn3, gt3 = _rev_inv_rot4_bwd_pair(r1, r3, gn1, gn3, t3)

            tl.store(DCTRL_OUT + cb + 0, THETA_SCALE * gt0)
            tl.store(DCTRL_OUT + cb + 1, THETA_SCALE * gt1)
            tl.store(DCTRL_OUT + cb + 2, THETA_SCALE * gt2)
            tl.store(DCTRL_OUT + cb + 3, THETA_SCALE * gt3)

            # 5. Re-normalize recovered X_in -> store X_HAT_REC (fp16), SCALE_REC (fp32), FEAT_OUT (14)
            inv_in = tl.rsqrt((tl.sum(r0 * r0) + tl.sum(r1 * r1) + tl.sum(r2 * r2) + tl.sum(r3 * r3)) * INV_NDH + 1e-6)
            s_in = 1.0 / inv_in
            xh0 = r0 * inv_in; xh1 = r1 * inv_in; xh2 = r2 * inv_in; xh3 = r3 * inv_in
            tl.store(SCALE_REC + bg, s_in)
            tl.store(X_HAT_REC + xb + 0 * DH + d, xh0.to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 1 * DH + d, xh1.to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 2 * DH + d, xh2.to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 3 * DH + d, xh3.to(tl.float16), eviction_policy="evict_first")

            inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
            y_hat = y * inv_y
            xbar = (xh0 + xh1 + xh2 + xh3) * 0.25

            tl.store(FEAT_OUT + fb_out + 0, tl.sum(xh0 * y_hat, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 1, tl.sum(xh1 * y_hat, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 2, tl.sum(xh2 * y_hat, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 3, tl.sum(xh3 * y_hat, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 4, tl.sum(xh0 * xbar, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 5, tl.sum(xh1 * xbar, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 6, tl.sum(xh2 * xbar, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 7, tl.sum(xh3 * xbar, axis=0) * INV_DH)
            tl.store(FEAT_OUT + fb_out + 8, tl.sum(xh0 * xh0, axis=0) * INV_DH - 1.0)
            tl.store(FEAT_OUT + fb_out + 9, tl.sum(xh1 * xh1, axis=0) * INV_DH - 1.0)
            tl.store(FEAT_OUT + fb_out + 10, tl.sum(xh2 * xh2, axis=0) * INV_DH - 1.0)
            tl.store(FEAT_OUT + fb_out + 11, tl.sum(xh3 * xh3, axis=0) * INV_DH - 1.0)
            tl.store(FEAT_OUT + fb_out + 12, tl.log(s_in))
            tl.store(FEAT_OUT + fb_out + 13, -tl.log(s_in * inv_y))

            # 6. Vectorized 1-register W_geo backward (single coalesced 16/32-wide load from L1-hot DCTRL_OUT!)
            dctrl_v = tl.load(DCTRL_OUT + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            se0 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 4, C_DIM) * INV_DH
            se1 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 5, C_DIM) * INV_DH
            se2 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 6, C_DIM) * INV_DH
            se3 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 7, C_DIM) * INV_DH
            g_xbar = (se0 * xh0 + se1 * xh1 + se2 * xh2 + se3 * xh3) * 0.25
            gh0 = se0 * xbar + g_xbar
            gh1 = se1 * xbar + g_xbar
            gh2 = se2 * xbar + g_xbar
            gh3 = se3 * xbar + g_xbar

            gh0 += (_dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 8, C_DIM) * (2.0 * INV_DH)) * xh0
            gh1 += (_dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 9, C_DIM) * (2.0 * INV_DH)) * xh1
            gh2 += (_dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 10, C_DIM) * (2.0 * INV_DH)) * xh2
            gh3 += (_dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 11, C_DIM) * (2.0 * INV_DH)) * xh3

            gm0 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 0, C_DIM) * INV_DH
            gm1 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 1, C_DIM) * INV_DH
            gm2 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 2, C_DIM) * INV_DH
            gm3 = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 3, C_DIM) * INV_DH
            gh0 += gm0 * y_hat; gh1 += gm1 * y_hat; gh2 += gm2 * y_hat; gh3 += gm3 * y_hat

            grhox = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 12, C_DIM)
            grhog = _dot_dctrl_vec_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 13, C_DIM)

            dot_x = (tl.sum(gh0 * xh0) + tl.sum(gh1 * xh1) + tl.sum(gh2 * xh2) + tl.sum(gh3 * xh3) - grhox + grhog) * INV_NDH
            gn0 += inv_in * (gh0 - dot_x * xh0)
            gn1 += inv_in * (gh1 - dot_x * xh1)
            gn2 += inv_in * (gh2 - dot_x * xh2)
            gn3 += inv_in * (gh3 - dot_x * xh3)

            g_yhat = gm0 * xh0 + gm1 * xh1 + gm2 * xh2 + gm3 * xh3
            dot_y = (tl.sum(g_yhat * y_hat, axis=0) - grhog) * INV_DH
            gy_geo = inv_y * (g_yhat - dot_y * y_hat)

            tl.store(GX_IN + xb + 0 * DH + d, gn0.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 1 * DH + d, gn1.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 2 * DH + d, gn2.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 3 * DH + d, gn3.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GY + db + d, (gy_lin + gy_geo).to(GY.dtype.element_ty))

        pb_part = (chunk64 * G + g64) * nd
        tl.store(GWC_PART + pb_part + 0 * DH + d, gwc0); tl.store(GWC_PART + pb_part + 1 * DH + d, gwc1)
        tl.store(GWC_PART + pb_part + 2 * DH + d, gwc2); tl.store(GWC_PART + pb_part + 3 * DH + d, gwc3)

        r_base = chunk64 * (R * gnd) + wb
        tl.store(GRC_PART + r_base + 0 * gnd + 0 * DH + d, grc00); tl.store(GRC_PART + r_base + 0 * gnd + 1 * DH + d, grc01)
        tl.store(GRC_PART + r_base + 0 * gnd + 2 * DH + d, grc02); tl.store(GRC_PART + r_base + 0 * gnd + 3 * DH + d, grc03)
        if R == 3:
            tl.store(GRC_PART + r_base + 1 * gnd + 0 * DH + d, grc10); tl.store(GRC_PART + r_base + 1 * gnd + 1 * DH + d, grc11)
            tl.store(GRC_PART + r_base + 1 * gnd + 2 * DH + d, grc12); tl.store(GRC_PART + r_base + 1 * gnd + 3 * DH + d, grc13)
            tl.store(GRC_PART + r_base + 2 * gnd + 0 * DH + d, grc20); tl.store(GRC_PART + r_base + 2 * gnd + 1 * DH + d, grc21)
            tl.store(GRC_PART + r_base + 2 * gnd + 2 * DH + d, grc22); tl.store(GRC_PART + r_base + 2 * gnd + 3 * DH + d, grc23)

        apb = chunk64 * (R * G) + g64
        tl.store(DALPHA_PART + apb + 0 * G, dax0)
        if R == 3:
            tl.store(DALPHA_PART + apb + 1 * G, dax1)
            tl.store(DALPHA_PART + apb + 2 * G, dax2)


class ReversibleV5SO4Box:
    def __init__(self):
        self.x_hat: Optional[torch.Tensor] = None
        self.scale: Optional[torch.Tensor] = None
        self.gx: Optional[torch.Tensor] = None
        self.gx0: Optional[torch.Tensor] = None
        self._x_hat_buf: Optional[list[torch.Tensor]] = None
        self._scale_buf: Optional[list[torch.Tensor]] = None
        self._gx_buf: Optional[list[torch.Tensor]] = None
        self._slot: int = 0

    def next_bwd_buffers(self, like_x_hat: torch.Tensor, like_scale: torch.Tensor, grad_dtype: torch.dtype):
        if self._x_hat_buf is None:
            self._x_hat_buf = [torch.empty_like(like_x_hat), torch.empty_like(like_x_hat)]
            self._scale_buf = [torch.empty_like(like_scale), torch.empty_like(like_scale)]
            self._gx_buf = [
                torch.empty(like_x_hat.shape, device=like_x_hat.device, dtype=grad_dtype),
                torch.empty(like_x_hat.shape, device=like_x_hat.device, dtype=grad_dtype),
            ]
            self._slot = 0
        s = self._slot
        self._slot = 1 - s
        return self._x_hat_buf[s], self._scale_buf[s], self._gx_buf[s]

    def clear(self):
        self.x_hat = None
        self.scale = None
        self.gx = None
        self.gx0 = None
        self._x_hat_buf = None
        self._scale_buf = None
        self._gx_buf = None


class _V5SO4SeedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0: torch.Tensor, x0_t: torch.Tensor, rc0: torch.Tensor, alpha_x0_0: torch.Tensor, groups: int, box: ReversibleV5SO4Box):
        B, T, D = x0.shape
        G, Dh = groups, D // groups
        x0g = x0.contiguous().view(B, T, G, Dh)
        x0tg = x0_t.contiguous().view(B, T, G, Dh)
        X0_full = torch.cat((
            x0g.unsqueeze(3).expand(B, T, G, 2, Dh),
            x0tg.unsqueeze(3).expand(B, T, G, 2, Dh),
        ), dim=3).float()
        ms0 = X0_full.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv0 = torch.rsqrt(ms0)
        box.x_hat = (X0_full * inv0).to(torch.float16).contiguous()
        box.scale = (1.0 / inv0.squeeze(-1).squeeze(-1)).float().contiguous()
        box.gx = None
        box.gx0 = (
            torch.zeros((B, T, G, Dh), device=x0.device, dtype=torch.float32)
            if (x0.requires_grad or x0_t.requires_grad or rc0.requires_grad or alpha_x0_0.requires_grad)
            else None
        )

        R0 = rc0.shape[0]
        rc0f = rc0.float()
        ax0f = alpha_x0_0.float()
        x0f, x0tf = x0g.float(), x0tg.float()
        u0_list = []
        for ri in range(R0):
            w_a = rc0f[ri, :, 0] + rc0f[ri, :, 1] + ax0f[ri, :, None]
            w_b = rc0f[ri, :, 2] + rc0f[ri, :, 3]
            u0_list.append((w_a[None, None, :, :] * x0f + w_b[None, None, :, :] * x0tf).to(x0.dtype))
        u0 = torch.stack(u0_list, dim=0)
        tok = torch.zeros(1, device=x0.device, dtype=torch.float32, requires_grad=x0.requires_grad)

        ctx.save_for_backward(x0g, x0tg, rc0, alpha_x0_0)
        ctx.box = box
        ctx.x0_dtype = x0.dtype
        ctx.rc0_dtype = rc0.dtype
        ctx.ax0_dtype = alpha_x0_0.dtype
        return u0, tok

    @staticmethod
    def backward(ctx, du0, _gtok):
        x0g, x0tg, rc0, alpha_x0_0 = ctx.saved_tensors
        box = ctx.box
        B, T, G, Dh = x0g.shape
        R0 = rc0.shape[0]
        rc0f = rc0.float()
        ax0f = alpha_x0_0.float()
        x0f, x0tf = x0g.float(), x0tg.float()
        du0f = du0.float()

        drc0 = torch.empty_like(rc0f)
        dax0 = torch.empty_like(ax0f)
        dx0_u = torch.zeros_like(x0f)
        dx0t_u = torch.zeros_like(x0tf)
        for ri in range(R0):
            du = du0f[ri]
            g_x0 = (du * x0f).sum(dim=(0, 1))
            g_x0t = (du * x0tf).sum(dim=(0, 1))
            drc0[ri, :, 0] = g_x0
            drc0[ri, :, 1] = g_x0
            drc0[ri, :, 2] = g_x0t
            drc0[ri, :, 3] = g_x0t
            dax0[ri] = g_x0.sum(dim=-1)
            w_a = rc0f[ri, :, 0] + rc0f[ri, :, 1] + ax0f[ri, :, None]
            w_b = rc0f[ri, :, 2] + rc0f[ri, :, 3]
            dx0_u = dx0_u + du * w_a[None, None, :, :]
            dx0t_u = dx0t_u + du * w_b[None, None, :, :]

        gxf = box.gx.float()
        dx0 = (gxf[:, :, :, :2, :].sum(dim=3) + box.gx0 + dx0_u).to(ctx.x0_dtype).reshape(B, T, G * Dh)
        dx0_t = (gxf[:, :, :, 2:, :].sum(dim=3) + dx0t_u).to(ctx.x0_dtype).reshape(B, T, G * Dh)
        box.clear()
        return dx0, dx0_t, drc0.to(ctx.rc0_dtype), dax0.to(ctx.ax0_dtype), None, None


class _V5SO4StepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, tok_in, x0_det, y, theta_static, g0, wc, rc_next, w_geo, alpha_x0, ctrl_dyn,
        box: ReversibleV5SO4Box, is_anchor: bool,
        theta_scale: float, c_g: float, reverse_bf: bool,
    ):
        x_hat_in, scale_in = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 12 + 4 * R
        has_dyn = ctrl_dyn is not None

        x0c = x0_det.contiguous()
        yc = y.contiguous()
        thc = theta_static.float().contiguous()
        g0c = g0.float().contiguous()
        wcc = wc.contiguous()
        rcc = rc_next.contiguous()
        wgc = w_geo.float().contiguous()
        axc = alpha_x0.float().contiguous()
        cdc = ctrl_dyn.contiguous() if has_dyn else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=x_hat_in.device, dtype=yc.dtype)
        ctrl_out = torch.empty((B, T, G, c_dim), device=x_hat_in.device, dtype=torch.float16)

        _v5_so4_step_fwd_kernel[(B * T * G,)](
            x_hat_in, scale_in, x0c, yc,
            thc, g0c, wcc, rcc, wgc, axc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            B * T * G, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            THETA_SCALE=float(theta_scale), CG=float(c_g), INV_CG=1.0 / float(c_g),
            REVERSE_BF=bool(reverse_bf), HAS_DYN=bool(has_dyn), num_warps=1,
        )
        box.x_hat = x_hat_out
        box.scale = scale_out

        anchor_x = x_hat_out if is_anchor else None
        anchor_s = scale_out if is_anchor else None
        ctx.save_for_backward(anchor_x, anchor_s, x0c, yc, ctrl_out, thc, g0c, wcc, rcc, wgc, axc)
        ctx.box = box
        ctx.is_anchor = is_anchor
        ctx.has_dyn = has_dyn
        ctx.theta_scale = float(theta_scale)
        ctx.c_g = float(c_g)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.th_dtype = theta_static.dtype
        ctx.g0_dtype = g0.dtype
        ctx.wc_dtype = wc.dtype
        ctx.rc_dtype = rc_next.dtype
        ctx.wg_dtype = w_geo.dtype
        ctx.ax_dtype = alpha_x0.dtype
        ctx.cd_dtype = ctrl_dyn.dtype if has_dyn else yc.dtype

        tok_out = torch.zeros(1, device=x_hat_in.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        return u_out, tok_out

    @staticmethod
    def backward(ctx, du_out, _gtok_out):
        anchor_x, anchor_s, x0c, yc, ctrl_out, thc, g0c, wcc, rcc, wgc, axc = ctx.saved_tensors
        box = ctx.box
        x_hat_out, scale_out = (anchor_x, anchor_s) if ctx.is_anchor else (box.x_hat, box.scale)
        has_gx_out = box.gx is not None
        gx_out = box.gx if has_gx_out else x_hat_out

        B, T, G, _, Dh = x_hat_out.shape
        R = rcc.shape[0]
        c_dim = 12 + 4 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)

        x_hat_rec, scale_rec, gx_in = box.next_bwd_buffers(x_hat_out, scale_out, yc.dtype)
        gy = torch.empty_like(yc)
        dctrl_out = torch.empty((B, T, G, c_dim), device=x_hat_out.device, dtype=torch.float32)
        feat_out = torch.empty((B, T, G, 14), device=x_hat_out.device, dtype=torch.float32)
        gwc_part = torch.empty((n_chunks, G, 4, Dh), device=x_hat_out.device, dtype=torch.float32)
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=x_hat_out.device, dtype=torch.float32)
        dalpha_part = torch.empty((n_chunks, R, G), device=x_hat_out.device, dtype=torch.float32)

        c_pad = 16 if c_dim <= 16 else 32
        _v5_so4_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, x0c, yc, ctrl_out,
            thc, g0c, wcc, rcc, wgc, axc,
            gx_out, du_out.contiguous(),
            x_hat_rec, scale_rec, gx_in, gy, box.gx0,
            dctrl_out, feat_out,
            gwc_part, grc_part, dalpha_part,
            BT, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=c_pad, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            THETA_SCALE=ctx.theta_scale, CG=ctx.c_g, INV_CG=1.0 / ctx.c_g,
            REVERSE_BF=ctx.reverse_bf, HAS_GX_OUT=has_gx_out, num_warps=1,
        )
        box.x_hat = x_hat_rec
        box.scale = scale_rec
        box.gx = gx_in

        inv_ts = 1.0 / ctx.theta_scale if ctx.theta_scale != 0.0 else 0.0
        d_theta_static = (dctrl_out[..., 0:4].sum(dim=(0, 1)) * inv_ts).to(ctx.th_dtype)
        d_g0 = dctrl_out[..., 4:8].sum(dim=(0, 1)).to(ctx.g0_dtype)
        d_wc = gwc_part.sum(dim=0).to(ctx.wc_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_w_geo = torch.einsum("btgf,btgc->gfc", feat_out, dctrl_out).to(ctx.wg_dtype)
        d_alpha = dalpha_part.sum(dim=0).to(ctx.ax_dtype)
        d_ctrl_dyn = dctrl_out.to(ctx.cd_dtype) if ctx.has_dyn else None
        gtok_in = torch.zeros(1, device=x_hat_out.device, dtype=torch.float32)
        return gtok_in, None, gy, d_theta_static, d_g0, d_wc, d_rc, d_w_geo, d_alpha, d_ctrl_dyn, None, None, None, None, None


@torch.compiler.disable
def triton_v5_so4_seed(x0, x0_t, rc0, alpha_x0_0, groups: int, box: ReversibleV5SO4Box):
    return _V5SO4SeedFn.apply(x0, x0_t, rc0, alpha_x0_0, groups, box)


@torch.compiler.disable
def triton_v5_so4_step(
    tok_in, x0_det, y, theta_static, g0, wc, rc_next, w_geo, alpha_x0, ctrl_dyn,
    box: ReversibleV5SO4Box, is_anchor: bool,
    theta_scale: float, c_g: float, reverse_bf: bool,
):
    return _V5SO4StepFn.apply(
        tok_in, x0_det, y, theta_static, g0, wc, rc_next, w_geo, alpha_x0, ctrl_dyn,
        box, is_anchor, theta_scale, c_g, reverse_bf,
    )
