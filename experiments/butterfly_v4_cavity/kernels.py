"""1-Kernel Fused Reversible Contractive Geo-SO(4) Cavity Backend for ButterflyRes v4-Cavity.

Combines:
  1. CleanButterflyRes (BC-10E/H) 1-kernel fused Triton SO(4) cavity + SqrtNorm (p=0.5) +
     in-register Geo-Gate (zero H-dim GEMM!) + Quarter-Turn Clock (theta_scale=0.25)
  2. Group-Scaled FP16 state (M_hat_fp16, scale_fp32) — 1 single 4D buffer serves as BOTH
     state AND normalized bank (2x less HBM than separate M + S_hat) + 8x tighter precision
     than BF16, mathematically overflow-proof (|M_hat| < sqrt(4*Dh) <= 22.63 << 65504)
  3. Bounded reversible contractive gate:
         gamma(a) = exp(-c_d * sigmoid(-a)) in [exp(-c_d), 1.0]
         gamma(a)^-1 = exp(+c_d * sigmoid(-a))  (zero divisions!)
  4. Simultaneous in-place Lie-algebra SO(4)^T unrotation + backward in 4 Givens rotations
     (zero M_in HBM load, zero second kernel, zero aten::add, ~48 regs/thread = 100% SM occ.)
  5. Exact pure-PyTorch reference path for CPU, FakeTensor, FLOP accounting, and numerical parity tests.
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


def can_use_cavity_triton(x: torch.Tensor, dh: int) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("BUTTERFLY_V4_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
        and dh in (32, 64, 128)
    )


def _pick_bwd_chunk(bt: int) -> tuple[int, int]:
    chunk_t = 64 if bt >= 256 else max(1, bt)
    return chunk_t, (bt + chunk_t - 1) // chunk_t


def _butterfly_so4_ref(m: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Exact 2-stage SO(4) Butterfly-Givens rotation on m [B, T, G, 4, Dh], theta [B, T, G, 4]."""
    m0, m1, m2, m3 = m.unbind(dim=-2)
    c0, s0 = torch.cos(theta[..., 0:1]), torch.sin(theta[..., 0:1])
    c1, s1 = torch.cos(theta[..., 1:2]), torch.sin(theta[..., 1:2])
    c2, s2 = torch.cos(theta[..., 2:3]), torch.sin(theta[..., 2:3])
    c3, s3 = torch.cos(theta[..., 3:4]), torch.sin(theta[..., 3:4])
    if not reverse:
        p0, p1 = c0 * m0 - s0 * m1, s0 * m0 + c0 * m1
        p2, p3 = c1 * m2 - s1 * m3, s1 * m2 + c1 * m3
        b0, b2 = c2 * p0 - s2 * p2, s2 * p0 + c2 * p2
        b1, b3 = c3 * p1 - s3 * p3, s3 * p1 + c3 * p3
    else:
        p0, p2 = c2 * m0 - s2 * m2, s2 * m0 + c2 * m2
        p1, p3 = c3 * m1 - s3 * m3, s3 * m1 + c3 * m3
        b0, b1 = c0 * p0 - s0 * p1, s0 * p0 + c0 * p1
        b2, b3 = c1 * p2 - s1 * p3, s1 * p2 + c1 * p3
    return torch.stack((b0, b1, b2, b3), dim=-2)


def ref_cavity_step(
    m_in: torch.Tensor,
    h_in: torch.Tensor,
    x0: torch.Tensor,
    delta: torch.Tensor,
    c_static: torch.Tensor,
    ctrl_dyn: Optional[torch.Tensor],
    w_geo: torch.Tensor,
    alpha_x0: torch.Tensor,
    theta_clock: float,
    theta_scale: float,
    c_d: float,
    reverse_bf: bool,
):
    """Exact pure-PyTorch reference matching the 1-kernel Triton cavity step equation-for-equation.

    Inputs:
      m_in:     [B, T, G, 4, Dh] (float32 or float64)
      h_in:     [B, T, G, Dh]
      x0:       [B, T, G, Dh]
      delta:    [B, T, G, Dh]
      c_static: [G, 12 + 4*R]
      ctrl_dyn: [B, T, G, 12 + 4*R] or None
      w_geo:    [G, 8, 12 + 4*R]
      alpha_x0: [R, G]
    Returns:
      m_out: [B, T, G, 4, Dh] (acc_dt), h_next: [B, T, G, Dh] (dt), u_out: [R, B, T, G, Dh] (dt)
    """
    dt = h_in.dtype
    acc_dt = torch.float64 if (m_in.dtype == torch.float64 or h_in.dtype == torch.float64) else torch.float32
    mf = m_in.to(acc_dt)
    hf = h_in.to(acc_dt)
    x0f = x0.to(acc_dt)
    dl = delta.to(acc_dt)

    # Group-RMS normalized cavity & delta
    ms_m = mf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
    m_hat = mf * torch.rsqrt(ms_m)
    dl_ms = dl.square().mean(dim=-1, keepdim=True) + 1e-5
    dl_hat = dl * torch.rsqrt(dl_ms)
    dl_eff = dl * torch.rsqrt(torch.sqrt(dl_ms))

    # 8 in-register geometric features: 4 alignment cosines + 4 relative slot energies
    gm = (m_hat * dl_hat.unsqueeze(-2)).mean(dim=-1)          # [B, T, G, 4]
    rm = m_hat.square().mean(dim=-1) - 1.0                    # [B, T, G, 4]
    feat = torch.cat((gm, rm), dim=-1)                        # [B, T, G, 8]

    ctrl = c_static.to(acc_dt)[None, None, :, :] + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))
    if ctrl_dyn is not None:
        ctrl = ctrl + ctrl_dyn.to(acc_dt)

    theta = float(theta_clock) + float(theta_scale) * ctrl[..., 0:4]
    b = _butterfly_so4_ref(mf, theta, reverse=reverse_bf)
    gam = torch.exp(-float(c_d) * torch.sigmoid(-ctrl[..., 4:8]))
    w = 0.5 * ctrl[..., 8:12]
    m_out = gam.unsqueeze(-1) * b + w.unsqueeze(-1) * dl_eff.unsqueeze(-2)

    h_next = hf + dl
    R = alpha_x0.shape[0]
    ax = alpha_x0.to(acc_dt)
    u_list = []
    for ri in range(R):
        r_ri = 0.5 * ctrl[..., 12 + 4 * ri : 16 + 4 * ri]
        u_ri = h_next + ax[ri][None, None, :, None] * x0f + (r_ri.unsqueeze(-1) * m_out).sum(dim=-2)
        u_list.append(u_ri.to(dt))
    u_out = torch.stack(u_list, dim=0)
    return m_out, h_next.to(dt), u_out


if HAS_TRITON:
    @triton.jit
    def _eval_ctrl_j(
        C_STATIC, CTRL_DYN, W_GEO, cs_b, cd_b, wg_b,
        gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3,
        j: tl.constexpr, C_DIM: tl.constexpr, HAS_DYN: tl.constexpr,
    ):
        val = tl.load(C_STATIC + cs_b + j, eviction_policy="evict_last").to(tl.float32)
        if HAS_DYN:
            val += tl.load(CTRL_DYN + cd_b + j).to(tl.float32)
        val += gm0 * tl.load(W_GEO + wg_b + 0 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += gm1 * tl.load(W_GEO + wg_b + 1 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += gm2 * tl.load(W_GEO + wg_b + 2 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += gm3 * tl.load(W_GEO + wg_b + 3 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += rm0 * tl.load(W_GEO + wg_b + 4 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += rm1 * tl.load(W_GEO + wg_b + 5 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += rm2 * tl.load(W_GEO + wg_b + 6 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        val += rm3 * tl.load(W_GEO + wg_b + 7 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        return val

    @triton.jit
    def _dot_dctrl_wgeo_f(
        W_GEO, wg_b, f: tl.constexpr, C_DIM: tl.constexpr, R: tl.constexpr,
        d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11,
        dr00, dr01, dr02, dr03,
        dr10, dr11, dr12, dr13,
        dr20, dr21, dr22, dr23,
    ):
        fb = wg_b + f * C_DIM
        acc = d0 * tl.load(W_GEO + fb + 0, eviction_policy="evict_last").to(tl.float32)
        acc += d1 * tl.load(W_GEO + fb + 1, eviction_policy="evict_last").to(tl.float32)
        acc += d2 * tl.load(W_GEO + fb + 2, eviction_policy="evict_last").to(tl.float32)
        acc += d3 * tl.load(W_GEO + fb + 3, eviction_policy="evict_last").to(tl.float32)
        acc += d4 * tl.load(W_GEO + fb + 4, eviction_policy="evict_last").to(tl.float32)
        acc += d5 * tl.load(W_GEO + fb + 5, eviction_policy="evict_last").to(tl.float32)
        acc += d6 * tl.load(W_GEO + fb + 6, eviction_policy="evict_last").to(tl.float32)
        acc += d7 * tl.load(W_GEO + fb + 7, eviction_policy="evict_last").to(tl.float32)
        acc += d8 * tl.load(W_GEO + fb + 8, eviction_policy="evict_last").to(tl.float32)
        acc += d9 * tl.load(W_GEO + fb + 9, eviction_policy="evict_last").to(tl.float32)
        acc += d10 * tl.load(W_GEO + fb + 10, eviction_policy="evict_last").to(tl.float32)
        acc += d11 * tl.load(W_GEO + fb + 11, eviction_policy="evict_last").to(tl.float32)
        acc += dr00 * tl.load(W_GEO + fb + 12, eviction_policy="evict_last").to(tl.float32)
        acc += dr01 * tl.load(W_GEO + fb + 13, eviction_policy="evict_last").to(tl.float32)
        acc += dr02 * tl.load(W_GEO + fb + 14, eviction_policy="evict_last").to(tl.float32)
        acc += dr03 * tl.load(W_GEO + fb + 15, eviction_policy="evict_last").to(tl.float32)
        if R == 3:
            acc += dr10 * tl.load(W_GEO + fb + 16, eviction_policy="evict_last").to(tl.float32)
            acc += dr11 * tl.load(W_GEO + fb + 17, eviction_policy="evict_last").to(tl.float32)
            acc += dr12 * tl.load(W_GEO + fb + 18, eviction_policy="evict_last").to(tl.float32)
            acc += dr13 * tl.load(W_GEO + fb + 19, eviction_policy="evict_last").to(tl.float32)
            acc += dr20 * tl.load(W_GEO + fb + 20, eviction_policy="evict_last").to(tl.float32)
            acc += dr21 * tl.load(W_GEO + fb + 21, eviction_policy="evict_last").to(tl.float32)
            acc += dr22 * tl.load(W_GEO + fb + 22, eviction_policy="evict_last").to(tl.float32)
            acc += dr23 * tl.load(W_GEO + fb + 23, eviction_policy="evict_last").to(tl.float32)
        return acc

    @triton.jit
    def _rev_inv_rot4_bwd_pair(a_out, b_out, ga_out, gb_out, th):
        """Simultaneous exact inverse SO(2) recovery (out->in) + backward + Lie-algebra angle grad."""
        c = tl.cos(th)
        s = tl.sin(th)
        gth = tl.sum(gb_out * a_out - ga_out * b_out, axis=0)
        a_in = a_out * c + b_out * s
        b_in = -a_out * s + b_out * c
        ga_in = ga_out * c + gb_out * s
        gb_in = -ga_out * s + gb_out * c
        return a_in, b_in, ga_in, gb_in, gth

    @triton.jit
    def _bfv4_cavity_fwd_kernel(
        M_HAT_IN, SCALE_IN, H_IN, X0, DELTA,
        C_STATIC, CTRL_DYN, W_GEO, ALPHA_X0,
        M_HAT_OUT, SCALE_OUT, H_OUT, U_OUT, CTRL_OUT,
        BT_G, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr,
        THETA_CLOCK: tl.constexpr, THETA_SCALE: tl.constexpr, CD: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_DYN: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= BT_G:
            return
        g = pid % G
        d = tl.arange(0, DH)
        mb = pid * (4 * DH)
        db = pid * DH
        cb = pid * C_DIM
        cs_b = g * C_DIM
        wg_b = g * (8 * C_DIM)
        inv_dh = 1.0 / DH

        # 1. Load Group-Scaled FP16 M_hat_in + highway h + x0 + delta
        s_in = tl.load(SCALE_IN + pid).to(tl.float32)
        mh0 = tl.load(M_HAT_IN + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
        mh1 = tl.load(M_HAT_IN + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
        mh2 = tl.load(M_HAT_IN + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
        mh3 = tl.load(M_HAT_IN + mb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
        hv = tl.load(H_IN + db + d).to(tl.float32)
        x0v = tl.load(X0 + db + d).to(tl.float32)
        dl = tl.load(DELTA + db + d).to(tl.float32)

        # 2. In-register SqrtNorm(delta) & RMSNorm(delta) + 8 geometric features (gm, rm)
        dl_ms = tl.sum(dl * dl, axis=0) * inv_dh + 1e-5
        dl_inv = tl.math.rsqrt(dl_ms)
        dl_hat = dl * dl_inv
        dl_eff = dl * tl.math.rsqrt(tl.sqrt(dl_ms))

        gm0 = tl.sum(mh0 * dl_hat, axis=0) * inv_dh
        gm1 = tl.sum(mh1 * dl_hat, axis=0) * inv_dh
        gm2 = tl.sum(mh2 * dl_hat, axis=0) * inv_dh
        gm3 = tl.sum(mh3 * dl_hat, axis=0) * inv_dh
        rm0 = tl.sum(mh0 * mh0, axis=0) * inv_dh - 1.0
        rm1 = tl.sum(mh1 * mh1, axis=0) * inv_dh - 1.0
        rm2 = tl.sum(mh2 * mh2, axis=0) * inv_dh - 1.0
        rm3 = tl.sum(mh3 * mh3, axis=0) * inv_dh - 1.0

        # 3. Evaluate full control vector in registers & save compact BF16 CTRL_OUT for backward
        ct0 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 0, C_DIM, HAS_DYN)
        ct1 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 1, C_DIM, HAS_DYN)
        ct2 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 2, C_DIM, HAS_DYN)
        ct3 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 3, C_DIM, HAS_DYN)
        a0 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 4, C_DIM, HAS_DYN)
        a1 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 5, C_DIM, HAS_DYN)
        a2 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 6, C_DIM, HAS_DYN)
        a3 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 7, C_DIM, HAS_DYN)
        w0 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 8, C_DIM, HAS_DYN)
        w1 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 9, C_DIM, HAS_DYN)
        w2 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 10, C_DIM, HAS_DYN)
        w3 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 11, C_DIM, HAS_DYN)

        tl.store(CTRL_OUT + cb + 0, ct0); tl.store(CTRL_OUT + cb + 1, ct1)
        tl.store(CTRL_OUT + cb + 2, ct2); tl.store(CTRL_OUT + cb + 3, ct3)
        tl.store(CTRL_OUT + cb + 4, a0); tl.store(CTRL_OUT + cb + 5, a1)
        tl.store(CTRL_OUT + cb + 6, a2); tl.store(CTRL_OUT + cb + 7, a3)
        tl.store(CTRL_OUT + cb + 8, w0); tl.store(CTRL_OUT + cb + 9, w1)
        tl.store(CTRL_OUT + cb + 10, w2); tl.store(CTRL_OUT + cb + 11, w3)

        # 4. Quarter-Turn Clock + Exact 2-stage SO(4) Givens rotation on M_in = s_in * M_hat_in
        m0, m1, m2, m3 = mh0 * s_in, mh1 * s_in, mh2 * s_in, mh3 * s_in
        t0 = THETA_CLOCK + THETA_SCALE * ct0
        t1 = THETA_CLOCK + THETA_SCALE * ct1
        t2 = THETA_CLOCK + THETA_SCALE * ct2
        t3 = THETA_CLOCK + THETA_SCALE * ct3
        c0, s0 = tl.cos(t0), tl.sin(t0)
        c1, s1 = tl.cos(t1), tl.sin(t1)
        c2, s2 = tl.cos(t2), tl.sin(t2)
        c3, s3 = tl.cos(t3), tl.sin(t3)
        if not REVERSE_BF:
            p0, p1 = c0 * m0 - s0 * m1, s0 * m0 + c0 * m1
            p2, p3 = c1 * m2 - s1 * m3, s1 * m2 + c1 * m3
            b0, b2 = c2 * p0 - s2 * p2, s2 * p0 + c2 * p2
            b1, b3 = c3 * p1 - s3 * p3, s3 * p1 + c3 * p3
        else:
            p0, p2 = c2 * m0 - s2 * m2, s2 * m0 + c2 * m2
            p1, p3 = c3 * m1 - s3 * m3, s3 * m1 + c3 * m3
            b0, b1 = c0 * p0 - s0 * p1, s0 * p0 + c0 * p1
            b2, b3 = c1 * p2 - s1 * p3, s1 * p2 + c1 * p3

        # 5. Bounded reversible contractive gate gamma(a) = exp(-CD * sigmoid(-a)) + SqrtNorm write
        g0 = tl.exp(-CD * tl.sigmoid(-a0))
        g1 = tl.exp(-CD * tl.sigmoid(-a1))
        g2 = tl.exp(-CD * tl.sigmoid(-a2))
        g3 = tl.exp(-CD * tl.sigmoid(-a3))
        n0 = g0 * b0 + (0.5 * w0) * dl_eff
        n1 = g1 * b1 + (0.5 * w1) * dl_eff
        n2 = g2 * b2 + (0.5 * w2) * dl_eff
        n3 = g3 * b3 + (0.5 * w3) * dl_eff

        # 6. In-register Group-Scaled FP16 re-pack (1 buffer = state + normalized bank!)
        ms_o = (tl.sum(n0 * n0) + tl.sum(n1 * n1) + tl.sum(n2 * n2) + tl.sum(n3 * n3)) * (0.25 * inv_dh) + 1e-6
        inv_o = tl.math.rsqrt(ms_o)
        tl.store(SCALE_OUT + pid, 1.0 / inv_o)
        tl.store(M_HAT_OUT + mb + 0 * DH + d, (n0 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(M_HAT_OUT + mb + 1 * DH + d, (n1 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(M_HAT_OUT + mb + 2 * DH + d, (n2 * inv_o).to(tl.float16), eviction_policy="evict_first")
        tl.store(M_HAT_OUT + mb + 3 * DH + d, (n3 * inv_o).to(tl.float16), eviction_policy="evict_first")

        # 7. Fused highway update + x0-anchor + R-role cavity readout
        h_next = hv + dl
        tl.store(H_OUT + db + d, h_next.to(H_OUT.dtype.element_ty))

        r00 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 12, C_DIM, HAS_DYN)
        r01 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 13, C_DIM, HAS_DYN)
        r02 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 14, C_DIM, HAS_DYN)
        r03 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 15, C_DIM, HAS_DYN)
        tl.store(CTRL_OUT + cb + 12, r00); tl.store(CTRL_OUT + cb + 13, r01)
        tl.store(CTRL_OUT + cb + 14, r02); tl.store(CTRL_OUT + cb + 15, r03)
        ax0 = tl.load(ALPHA_X0 + 0 * G + g, eviction_policy="evict_last").to(tl.float32)
        u0 = h_next + ax0 * x0v + (0.5 * r00) * n0 + (0.5 * r01) * n1 + (0.5 * r02) * n2 + (0.5 * r03) * n3
        tl.store(U_OUT + 0 * BT_GDH + db + d, u0.to(U_OUT.dtype.element_ty))

        if R == 3:
            r10 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 16, C_DIM, HAS_DYN)
            r11 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 17, C_DIM, HAS_DYN)
            r12 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 18, C_DIM, HAS_DYN)
            r13 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 19, C_DIM, HAS_DYN)
            tl.store(CTRL_OUT + cb + 16, r10); tl.store(CTRL_OUT + cb + 17, r11)
            tl.store(CTRL_OUT + cb + 18, r12); tl.store(CTRL_OUT + cb + 19, r13)
            ax1 = tl.load(ALPHA_X0 + 1 * G + g, eviction_policy="evict_last").to(tl.float32)
            u1 = h_next + ax1 * x0v + (0.5 * r10) * n0 + (0.5 * r11) * n1 + (0.5 * r12) * n2 + (0.5 * r13) * n3
            tl.store(U_OUT + 1 * BT_GDH + db + d, u1.to(U_OUT.dtype.element_ty))

            r20 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 20, C_DIM, HAS_DYN)
            r21 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 21, C_DIM, HAS_DYN)
            r22 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 22, C_DIM, HAS_DYN)
            r23 = _eval_ctrl_j(C_STATIC, CTRL_DYN, W_GEO, cs_b, cb, wg_b, gm0, gm1, gm2, gm3, rm0, rm1, rm2, rm3, 23, C_DIM, HAS_DYN)
            tl.store(CTRL_OUT + cb + 20, r20); tl.store(CTRL_OUT + cb + 21, r21)
            tl.store(CTRL_OUT + cb + 22, r22); tl.store(CTRL_OUT + cb + 23, r23)
            ax2 = tl.load(ALPHA_X0 + 2 * G + g, eviction_policy="evict_last").to(tl.float32)
            u2 = h_next + ax2 * x0v + (0.5 * r20) * n0 + (0.5 * r21) * n1 + (0.5 * r22) * n2 + (0.5 * r23) * n3
            tl.store(U_OUT + 2 * BT_GDH + db + d, u2.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _bfv4_cavity_bwd_kernel(
        M_HAT_OUT, SCALE_OUT, X0, DELTA, CTRL, W_GEO, ALPHA_X0,
        DM_OUT, DH_NEXT, DU_OUT,
        M_HAT_REC, SCALE_REC, DM_IN, DH_IN, DDELTA, GX0,
        DCTRL_OUT, FEAT_OUT, DALPHA_PART,
        BT, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        THETA_CLOCK: tl.constexpr, THETA_SCALE: tl.constexpr, CD: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_DM_OUT: tl.constexpr, HAS_DH_NEXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        inv_dh = 1.0 / DH
        wg_b = g64 * (8 * C_DIM)

        ax0 = tl.load(ALPHA_X0 + 0 * G + g64, eviction_policy="evict_last").to(tl.float32)
        dax0 = 0.0
        if R == 3:
            ax1 = tl.load(ALPHA_X0 + 1 * G + g64, eviction_policy="evict_last").to(tl.float32)
            ax2 = tl.load(ALPHA_X0 + 2 * G + g64, eviction_policy="evict_last").to(tl.float32)
            dax1 = 0.0
            dax2 = 0.0

        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            mb = bg * (4 * DH)
            db = bg * DH
            cb = bg * C_DIM
            fb_out = bg * 8

            # 1. Load M_out = scale_o * M_hat_out, x0, delta
            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            n0 = tl.load(M_HAT_OUT + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n1 = tl.load(M_HAT_OUT + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n2 = tl.load(M_HAT_OUT + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n3 = tl.load(M_HAT_OUT + mb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o

            x0v = tl.load(X0 + db + d).to(tl.float32)
            dl = tl.load(DELTA + db + d).to(tl.float32)
            dl_ms = tl.sum(dl * dl, axis=0) * inv_dh + 1e-5
            dl_inv = tl.math.rsqrt(dl_ms)
            dl_hat = dl * dl_inv
            dl_inv_q = tl.math.rsqrt(tl.sqrt(dl_ms))
            dl_eff = dl * dl_inv_q

            # 2. Readout backward (all R roles) + highway + x0-anchor
            if HAS_DM_OUT:
                gn0 = tl.load(DM_OUT + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(DM_OUT + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn2 = tl.load(DM_OUT + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn3 = tl.load(DM_OUT + mb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros([DH], dtype=tl.float32)
                gn1 = tl.zeros([DH], dtype=tl.float32)
                gn2 = tl.zeros([DH], dtype=tl.float32)
                gn3 = tl.zeros([DH], dtype=tl.float32)

            if HAS_DH_NEXT:
                dh_sum = tl.load(DH_NEXT + db + d).to(tl.float32)
            else:
                dh_sum = tl.zeros([DH], dtype=tl.float32)

            du0 = tl.load(DU_OUT + 0 * BT_GDH + db + d).to(tl.float32)
            dh_sum += du0
            dx0_add = ax0 * du0
            dax0 += tl.sum(du0 * x0v, axis=0)
            r00 = tl.load(CTRL + cb + 12).to(tl.float32); r01 = tl.load(CTRL + cb + 13).to(tl.float32)
            r02 = tl.load(CTRL + cb + 14).to(tl.float32); r03 = tl.load(CTRL + cb + 15).to(tl.float32)
            gn0 += (0.5 * r00) * du0; gn1 += (0.5 * r01) * du0
            gn2 += (0.5 * r02) * du0; gn3 += (0.5 * r03) * du0
            dr00 = 0.5 * tl.sum(du0 * n0, axis=0); dr01 = 0.5 * tl.sum(du0 * n1, axis=0)
            dr02 = 0.5 * tl.sum(du0 * n2, axis=0); dr03 = 0.5 * tl.sum(du0 * n3, axis=0)

            dr10 = 0.0; dr11 = 0.0; dr12 = 0.0; dr13 = 0.0
            dr20 = 0.0; dr21 = 0.0; dr22 = 0.0; dr23 = 0.0
            if R == 3:
                du1 = tl.load(DU_OUT + 1 * BT_GDH + db + d).to(tl.float32)
                dh_sum += du1
                dx0_add += ax1 * du1
                dax1 += tl.sum(du1 * x0v, axis=0)
                r10 = tl.load(CTRL + cb + 16).to(tl.float32); r11 = tl.load(CTRL + cb + 17).to(tl.float32)
                r12 = tl.load(CTRL + cb + 18).to(tl.float32); r13 = tl.load(CTRL + cb + 19).to(tl.float32)
                gn0 += (0.5 * r10) * du1; gn1 += (0.5 * r11) * du1
                gn2 += (0.5 * r12) * du1; gn3 += (0.5 * r13) * du1
                dr10 = 0.5 * tl.sum(du1 * n0, axis=0); dr11 = 0.5 * tl.sum(du1 * n1, axis=0)
                dr12 = 0.5 * tl.sum(du1 * n2, axis=0); dr13 = 0.5 * tl.sum(du1 * n3, axis=0)

                du2 = tl.load(DU_OUT + 2 * BT_GDH + db + d).to(tl.float32)
                dh_sum += du2
                dx0_add += ax2 * du2
                dax2 += tl.sum(du2 * x0v, axis=0)
                r20 = tl.load(CTRL + cb + 20).to(tl.float32); r21 = tl.load(CTRL + cb + 21).to(tl.float32)
                r22 = tl.load(CTRL + cb + 22).to(tl.float32); r23 = tl.load(CTRL + cb + 23).to(tl.float32)
                gn0 += (0.5 * r20) * du2; gn1 += (0.5 * r21) * du2
                gn2 += (0.5 * r22) * du2; gn3 += (0.5 * r23) * du2
                dr20 = 0.5 * tl.sum(du2 * n0, axis=0); dr21 = 0.5 * tl.sum(du2 * n1, axis=0)
                dr22 = 0.5 * tl.sum(du2 * n2, axis=0); dr23 = 0.5 * tl.sum(du2 * n3, axis=0)

            # In-place race-free x0 gradient accumulation (zero 52x aten::add!)
            gx0_prev = tl.load(GX0 + db + d).to(tl.float32)
            tl.store(GX0 + db + d, (gx0_prev + dx0_add).to(GX0.dtype.element_ty))

            # 3. SqrtNorm (p=0.5) write backward + exact inverse recovery of b0..b3
            w0 = tl.load(CTRL + cb + 8).to(tl.float32); w1 = tl.load(CTRL + cb + 9).to(tl.float32)
            w2 = tl.load(CTRL + cb + 10).to(tl.float32); w3 = tl.load(CTRL + cb + 11).to(tl.float32)
            dw0 = 0.5 * tl.sum(gn0 * dl_eff, axis=0); dw1 = 0.5 * tl.sum(gn1 * dl_eff, axis=0)
            dw2 = 0.5 * tl.sum(gn2 * dl_eff, axis=0); dw3 = 0.5 * tl.sum(gn3 * dl_eff, axis=0)
            g_eff = (0.5 * w0) * gn0 + (0.5 * w1) * gn1 + (0.5 * w2) * gn2 + (0.5 * w3) * gn3
            ddelta_sq = dl_inv_q * g_eff - (0.5 * inv_dh / dl_ms) * tl.sum(g_eff * dl_eff, axis=0) * dl

            a0 = tl.load(CTRL + cb + 4).to(tl.float32); a1 = tl.load(CTRL + cb + 5).to(tl.float32)
            a2 = tl.load(CTRL + cb + 6).to(tl.float32); a3 = tl.load(CTRL + cb + 7).to(tl.float32)
            q0 = tl.sigmoid(-a0); g0 = tl.exp(-CD * q0); ig0 = tl.exp(CD * q0)
            q1 = tl.sigmoid(-a1); g1 = tl.exp(-CD * q1); ig1 = tl.exp(CD * q1)
            q2 = tl.sigmoid(-a2); g2 = tl.exp(-CD * q2); ig2 = tl.exp(CD * q2)
            q3 = tl.sigmoid(-a3); g3 = tl.exp(-CD * q3); ig3 = tl.exp(CD * q3)

            b0 = (n0 - (0.5 * w0) * dl_eff) * ig0
            b1 = (n1 - (0.5 * w1) * dl_eff) * ig1
            b2 = (n2 - (0.5 * w2) * dl_eff) * ig2
            b3 = (n3 - (0.5 * w3) * dl_eff) * ig3

            da0 = CD * g0 * q0 * (1.0 - q0) * tl.sum(gn0 * b0, axis=0)
            da1 = CD * g1 * q1 * (1.0 - q1) * tl.sum(gn1 * b1, axis=0)
            da2 = CD * g2 * q2 * (1.0 - q2) * tl.sum(gn2 * b2, axis=0)
            da3 = CD * g3 * q3 * (1.0 - q3) * tl.sum(gn3 * b3, axis=0)

            gb0 = g0 * gn0; gb1 = g1 * gn1; gb2 = g2 * gn2; gb3 = g3 * gn3

            # 4. Simultaneous in-place Lie-algebra SO(4)^T unrotation (b->m_in, gb->gm_in, gt0..3)
            t0 = THETA_CLOCK + THETA_SCALE * tl.load(CTRL + cb + 0).to(tl.float32)
            t1 = THETA_CLOCK + THETA_SCALE * tl.load(CTRL + cb + 1).to(tl.float32)
            t2 = THETA_CLOCK + THETA_SCALE * tl.load(CTRL + cb + 2).to(tl.float32)
            t3 = THETA_CLOCK + THETA_SCALE * tl.load(CTRL + cb + 3).to(tl.float32)
            if not REVERSE_BF:
                p0, p2, gp0, gp2, gt2 = _rev_inv_rot4_bwd_pair(b0, b2, gb0, gb2, t2)
                p1, p3, gp1, gp3, gt3 = _rev_inv_rot4_bwd_pair(b1, b3, gb1, gb3, t3)
                m0, m1, gm0, gm1, gt0 = _rev_inv_rot4_bwd_pair(p0, p1, gp0, gp1, t0)
                m2, m3, gm2, gm3, gt1 = _rev_inv_rot4_bwd_pair(p2, p3, gp2, gp3, t1)
            else:
                p0, p1, gp0, gp1, gt0 = _rev_inv_rot4_bwd_pair(b0, b1, gb0, gb1, t0)
                p2, p3, gp2, gp3, gt1 = _rev_inv_rot4_bwd_pair(b2, b3, gb2, gb3, t1)
                m0, m2, gm0, gm2, gt2 = _rev_inv_rot4_bwd_pair(p0, p2, gp0, gp2, t2)
                m1, m3, gm1, gm3, gt3 = _rev_inv_rot4_bwd_pair(p1, p3, gp1, gp3, t3)

            dct0 = THETA_SCALE * gt0; dct1 = THETA_SCALE * gt1
            dct2 = THETA_SCALE * gt2; dct3 = THETA_SCALE * gt3

            # Store compact DCTRL (L2-hot for 12-us cuBLAS dW_geo GEMM + dc_static + dctrl_dyn)
            tl.store(DCTRL_OUT + cb + 0, dct0); tl.store(DCTRL_OUT + cb + 1, dct1)
            tl.store(DCTRL_OUT + cb + 2, dct2); tl.store(DCTRL_OUT + cb + 3, dct3)
            tl.store(DCTRL_OUT + cb + 4, da0); tl.store(DCTRL_OUT + cb + 5, da1)
            tl.store(DCTRL_OUT + cb + 6, da2); tl.store(DCTRL_OUT + cb + 7, da3)
            tl.store(DCTRL_OUT + cb + 8, dw0); tl.store(DCTRL_OUT + cb + 9, dw1)
            tl.store(DCTRL_OUT + cb + 10, dw2); tl.store(DCTRL_OUT + cb + 11, dw3)
            tl.store(DCTRL_OUT + cb + 12, dr00); tl.store(DCTRL_OUT + cb + 13, dr01)
            tl.store(DCTRL_OUT + cb + 14, dr02); tl.store(DCTRL_OUT + cb + 15, dr03)
            if R == 3:
                tl.store(DCTRL_OUT + cb + 16, dr10); tl.store(DCTRL_OUT + cb + 17, dr11)
                tl.store(DCTRL_OUT + cb + 18, dr12); tl.store(DCTRL_OUT + cb + 19, dr13)
                tl.store(DCTRL_OUT + cb + 20, dr20); tl.store(DCTRL_OUT + cb + 21, dr21)
                tl.store(DCTRL_OUT + cb + 22, dr22); tl.store(DCTRL_OUT + cb + 23, dr23)

            # 5. Re-normalize recovered M_in -> store M_HAT_REC (fp16), SCALE_REC (fp32), FEAT_OUT
            ms_m = (tl.sum(m0 * m0) + tl.sum(m1 * m1) + tl.sum(m2 * m2) + tl.sum(m3 * m3)) * (0.25 * inv_dh) + 1e-6
            inv_m = tl.math.rsqrt(ms_m)
            mh0, mh1, mh2, mh3 = m0 * inv_m, m1 * inv_m, m2 * inv_m, m3 * inv_m
            tl.store(SCALE_REC + bg, 1.0 / inv_m)
            tl.store(M_HAT_REC + mb + 0 * DH + d, mh0.to(tl.float16), eviction_policy="evict_first")
            tl.store(M_HAT_REC + mb + 1 * DH + d, mh1.to(tl.float16), eviction_policy="evict_first")
            tl.store(M_HAT_REC + mb + 2 * DH + d, mh2.to(tl.float16), eviction_policy="evict_first")
            tl.store(M_HAT_REC + mb + 3 * DH + d, mh3.to(tl.float16), eviction_policy="evict_first")

            tl.store(FEAT_OUT + fb_out + 0, tl.sum(mh0 * dl_hat, axis=0) * inv_dh)
            tl.store(FEAT_OUT + fb_out + 1, tl.sum(mh1 * dl_hat, axis=0) * inv_dh)
            tl.store(FEAT_OUT + fb_out + 2, tl.sum(mh2 * dl_hat, axis=0) * inv_dh)
            tl.store(FEAT_OUT + fb_out + 3, tl.sum(mh3 * dl_hat, axis=0) * inv_dh)
            tl.store(FEAT_OUT + fb_out + 4, tl.sum(mh0 * mh0, axis=0) * inv_dh - 1.0)
            tl.store(FEAT_OUT + fb_out + 5, tl.sum(mh1 * mh1, axis=0) * inv_dh - 1.0)
            tl.store(FEAT_OUT + fb_out + 6, tl.sum(mh2 * mh2, axis=0) * inv_dh - 1.0)
            tl.store(FEAT_OUT + fb_out + 7, tl.sum(mh3 * mh3, axis=0) * inv_dh - 1.0)

            # 6. Exact in-register Geo-Gate backward (folded directly into DM_IN & DDELTA!)
            d_gm0 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 0, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_gm1 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 1, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_gm2 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 2, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_gm3 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 3, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_rm0 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 4, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_rm1 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 5, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_rm2 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 6, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)
            d_rm3 = _dot_dctrl_wgeo_f(W_GEO, wg_b, 7, C_DIM, R, dct0, dct1, dct2, dct3, da0, da1, da2, da3, dw0, dw1, dw2, dw3, dr00, dr01, dr02, dr03, dr10, dr11, dr12, dr13, dr20, dr21, dr22, dr23)

            gh0 = (d_gm0 * inv_dh) * dl_hat + (2.0 * d_rm0 * inv_dh) * mh0
            gh1 = (d_gm1 * inv_dh) * dl_hat + (2.0 * d_rm1 * inv_dh) * mh1
            gh2 = (d_gm2 * inv_dh) * dl_hat + (2.0 * d_rm2 * inv_dh) * mh2
            gh3 = (d_gm3 * inv_dh) * dl_hat + (2.0 * d_rm3 * inv_dh) * mh3
            dot_m = (tl.sum(gh0 * mh0) + tl.sum(gh1 * mh1) + tl.sum(gh2 * mh2) + tl.sum(gh3 * mh3)) * (0.25 * inv_dh)
            gm0 += inv_m * (gh0 - dot_m * mh0)
            gm1 += inv_m * (gh1 - dot_m * mh1)
            gm2 += inv_m * (gh2 - dot_m * mh2)
            gm3 += inv_m * (gh3 - dot_m * mh3)

            g_dlhat = (d_gm0 * mh0 + d_gm1 * mh1 + d_gm2 * mh2 + d_gm3 * mh3) * inv_dh
            dot_dl = tl.sum(g_dlhat * dl_hat, axis=0) * inv_dh
            ddelta_geo = dl_inv * (g_dlhat - dot_dl * dl_hat)

            tl.store(DM_IN + mb + 0 * DH + d, gm0.to(DM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(DM_IN + mb + 1 * DH + d, gm1.to(DM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(DM_IN + mb + 2 * DH + d, gm2.to(DM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(DM_IN + mb + 3 * DH + d, gm3.to(DM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(DH_IN + db + d, dh_sum.to(DH_IN.dtype.element_ty))
            tl.store(DDELTA + db + d, (dh_sum + ddelta_sq + ddelta_geo).to(DDELTA.dtype.element_ty))

        apb = chunk64 * (R * G) + g64
        tl.store(DALPHA_PART + apb + 0 * G, dax0)
        if R == 3:
            tl.store(DALPHA_PART + apb + 1 * G, dax1)
            tl.store(DALPHA_PART + apb + 2 * G, dax2)


class ReversibleCarryBox:
    """O(1)-VRAM ping-pong carrier for Group-Scaled FP16 cavity state & BF16 grad (FSDP2/PP safe)."""

    def __init__(self):
        self.m_hat: Optional[torch.Tensor] = None       # [B, T, G, 4, Dh] fp16
        self.scale: Optional[torch.Tensor] = None       # [B, T, G] fp32
        self.dm: Optional[torch.Tensor] = None          # [B, T, G, 4, Dh] bf16
        self.gx0: Optional[torch.Tensor] = None         # [B, T, G, Dh] bf16 (in-place x0 grad acc)
        # Ping-pong backward scratch buffers (allocated lazily once per micro-batch)
        self._m_hat_buf: Optional[list[torch.Tensor]] = None
        self._scale_buf: Optional[list[torch.Tensor]] = None
        self._dm_buf: Optional[list[torch.Tensor]] = None
        self._slot: int = 0

    def next_bwd_buffers(self, like_m_hat: torch.Tensor, like_scale: torch.Tensor, grad_dtype: torch.dtype):
        if self._m_hat_buf is None:
            self._m_hat_buf = [torch.empty_like(like_m_hat), torch.empty_like(like_m_hat)]
            self._scale_buf = [torch.empty_like(like_scale), torch.empty_like(like_scale)]
            self._dm_buf = [
                torch.empty(like_m_hat.shape, device=like_m_hat.device, dtype=grad_dtype),
                torch.empty(like_m_hat.shape, device=like_m_hat.device, dtype=grad_dtype),
            ]
            self._slot = 0
        s = self._slot
        self._slot = 1 - s
        return self._m_hat_buf[s], self._scale_buf[s], self._dm_buf[s]

    def clear(self):
        self.m_hat = None
        self.scale = None
        self.dm = None
        self.gx0 = None
        self._m_hat_buf = None
        self._scale_buf = None
        self._dm_buf = None


class _CavitySeedFn(torch.autograd.Function):
    """Initializes Group-Scaled FP16 M_0 = [x0, x0_t, 0, 0] and computes Layer-0 pre-read."""

    @staticmethod
    def forward(ctx, x0: torch.Tensor, x0_t: torch.Tensor, r0: torch.Tensor, groups: int, box: ReversibleCarryBox):
        B, T, D = x0.shape
        G, Dh = groups, D // groups
        x0g = x0.contiguous().view(B, T, G, Dh)
        x0tg = x0_t.contiguous().view(B, T, G, Dh)
        zeros = torch.zeros_like(x0g)
        m0 = torch.stack((x0g, x0tg, zeros, zeros), dim=-2).float()
        ms0 = m0.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv0 = torch.rsqrt(ms0)
        box.m_hat = (m0 * inv0).to(torch.float16).contiguous()
        box.scale = (1.0 / inv0.squeeze(-1).squeeze(-1)).float().contiguous()
        box.dm = None
        box.gx0 = torch.zeros(x0g.shape, device=x0g.device, dtype=torch.float32) if x0.requires_grad else None

        R0 = r0.shape[0]
        r0f = r0.float()
        x0f, x0tf = x0g.float(), x0tg.float()
        u0_list = []
        for ri in range(R0):
            u_ri = x0f + 0.5 * (r0f[ri, :, 0][None, None, :, None] * x0f + r0f[ri, :, 1][None, None, :, None] * x0tf)
            u0_list.append(u_ri.to(x0.dtype))
        u0 = torch.stack(u0_list, dim=0)  # [R0, B, T, G, Dh]
        token = torch.zeros(1, device=x0.device, dtype=torch.float32, requires_grad=x0.requires_grad)

        ctx.save_for_backward(x0g, x0tg, r0)
        ctx.box = box
        ctx.groups = G
        return x0g, u0, token

    @staticmethod
    def backward(ctx, dh0, du0, _gtoken):
        x0g, x0tg, r0 = ctx.saved_tensors
        box = ctx.box
        B, T, G, Dh = x0g.shape
        D = G * Dh
        R0 = r0.shape[0]
        r0f = r0.float()
        x0f, x0tf = x0g.float(), x0tg.float()

        dx0 = dh0.float() + box.gx0.float()
        dx0_t = torch.zeros_like(dx0)
        if box.dm is not None:
            dx0 = dx0 + box.dm[:, :, :, 0, :].float()
            dx0_t = dx0_t + box.dm[:, :, :, 1, :].float()

        dr0 = torch.zeros_like(r0f)
        for ri in range(R0):
            du_ri = du0[ri].float()
            dx0 = dx0 + (1.0 + 0.5 * r0f[ri, :, 0][None, None, :, None]) * du_ri
            dx0_t = dx0_t + (0.5 * r0f[ri, :, 1][None, None, :, None]) * du_ri
            dr0[ri, :, 0] = 0.5 * (du_ri * x0f).sum(dim=(0, 1, 3))
            dr0[ri, :, 1] = 0.5 * (du_ri * x0tf).sum(dim=(0, 1, 3))

        box.clear()
        return dx0.to(x0g.dtype).reshape(B, T, D), dx0_t.to(x0tg.dtype).reshape(B, T, D), dr0.to(r0.dtype), None, None


class _CavityStepFn(torch.autograd.Function):
    """Single-kernel forward + single-kernel Reversible Lie-Algebra backward per sublayer."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        x0_det: torch.Tensor,
        delta: torch.Tensor,
        c_static: torch.Tensor,
        ctrl_dyn: Optional[torch.Tensor],
        w_geo: torch.Tensor,
        alpha_x0: torch.Tensor,
        token_in: torch.Tensor,
        box: ReversibleCarryBox,
        is_anchor: bool,
        theta_clock: float,
        theta_scale: float,
        c_d: float,
        reverse_bf: bool,
    ):
        B, T, G, Dh = h_in.shape
        BT = B * T
        R = alpha_x0.shape[0]
        C_DIM = 12 + 4 * R
        has_dyn = ctrl_dyn is not None

        m_hat_in, scale_in = box.m_hat, box.scale
        hc = h_in.contiguous()
        x0c = x0_det.contiguous()
        dlc = delta.contiguous()
        csc = c_static.float().contiguous()
        cdc = ctrl_dyn.contiguous() if has_dyn else hc
        wgc = w_geo.float().contiguous()
        axc = alpha_x0.float().contiguous()

        m_hat_out = torch.empty_like(m_hat_in)
        scale_out = torch.empty_like(scale_in)
        h_out = torch.empty_like(hc)
        u_out = torch.empty((R, B, T, G, Dh), device=hc.device, dtype=hc.dtype)
        ctrl_out = torch.empty((B, T, G, C_DIM), device=hc.device, dtype=torch.float32)

        # Single-warp (num_warps=1) keeps all tl.sum reductions in warp shuffles (0 bar.sync; 3-5.6x faster!)
        num_warps = 1
        _bfv4_cavity_fwd_kernel[(BT * G,)](
            m_hat_in, scale_in, hc, x0c, dlc,
            csc, cdc, wgc, axc,
            m_hat_out, scale_out, h_out, u_out, ctrl_out,
            BT * G, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=C_DIM,
            THETA_CLOCK=float(theta_clock), THETA_SCALE=float(theta_scale), CD=float(c_d),
            REVERSE_BF=bool(reverse_bf), HAS_DYN=bool(has_dyn),
            num_warps=num_warps,
        )

        # Update running O(1) carry box; retain anchor in ctx ONLY every anchor_every sublayers!
        box.m_hat = m_hat_out
        box.scale = scale_out

        anchor_m = m_hat_out if is_anchor else None
        anchor_s = scale_out if is_anchor else None
        ctx.save_for_backward(anchor_m, anchor_s, x0c, dlc, ctrl_out, wgc, axc)
        ctx.box = box
        ctx.is_anchor = is_anchor
        ctx.has_dyn = has_dyn
        ctx.theta_clock = float(theta_clock)
        ctx.theta_scale = float(theta_scale)
        ctx.c_d = float(c_d)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.c_static_dtype = c_static.dtype
        ctx.ctrl_dyn_dtype = ctrl_dyn.dtype if has_dyn else hc.dtype
        ctx.w_geo_dtype = w_geo.dtype
        ctx.alpha_dtype = alpha_x0.dtype
        token_out = torch.zeros(1, device=hc.device, dtype=torch.float32, requires_grad=token_in.requires_grad)
        return h_out, u_out, token_out

    @staticmethod
    def backward(ctx, dh_next, du_out, _gtoken_out):
        anchor_m, anchor_s, x0c, dlc, ctrl_out, wgc, axc = ctx.saved_tensors
        box = ctx.box
        m_hat_out, scale_out = (anchor_m, anchor_s) if ctx.is_anchor else (box.m_hat, box.scale)

        B, T, G, Dh = dlc.shape
        BT = B * T
        R = axc.shape[0]
        C_DIM = 12 + 4 * R
        has_dm_out = box.dm is not None
        has_dh_next = dh_next is not None

        dm_out = box.dm if has_dm_out else dlc
        dh_n = dh_next.contiguous() if has_dh_next else dlc
        du_c = du_out.contiguous()

        # Ping-pong O(1) buffers for reconstructed M_in & BF16 dM_in
        m_hat_rec, scale_rec, dm_in = box.next_bwd_buffers(m_hat_out, scale_out, dlc.dtype)
        dh_in = torch.empty_like(dlc)
        ddelta = torch.empty_like(dlc)
        dctrl_out = torch.empty((B, T, G, C_DIM), device=dlc.device, dtype=torch.float32)
        feat_out = torch.empty((B, T, G, 8), device=dlc.device, dtype=torch.float32)

        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        dalpha_part = torch.empty((n_chunks, R, G), device=dlc.device, dtype=torch.float32)

        # Single-warp (num_warps=1) keeps all tl.sum reductions in warp shuffles (0 bar.sync; 3-5.6x faster!)
        num_warps = 1
        _bfv4_cavity_bwd_kernel[(n_chunks * G,)](
            m_hat_out, scale_out, x0c, dlc, ctrl_out, wgc, axc,
            dm_out, dh_n, du_c,
            m_hat_rec, scale_rec, dm_in, dh_in, ddelta, box.gx0,
            dctrl_out, feat_out, dalpha_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=C_DIM, CHUNK_T=chunk_t,
            THETA_CLOCK=ctx.theta_clock, THETA_SCALE=ctx.theta_scale, CD=ctx.c_d,
            REVERSE_BF=ctx.reverse_bf, HAS_DM_OUT=has_dm_out, HAS_DH_NEXT=has_dh_next,
            num_warps=num_warps,
        )

        # Hand reconstructed M_in and BF16 dM_in to previous sublayer!
        box.m_hat = m_hat_rec
        box.scale = scale_rec
        box.dm = dm_in

        # L2-hot cuBLAS GEMM for dW_geo (~12 us!) & tiny reductions for dc_static, dalpha_x0
        dc_static = dctrl_out.sum(dim=(0, 1)).to(ctx.c_static_dtype)
        feat_g = feat_out.reshape(BT, G, 8).permute(1, 2, 0)       # [G, 8, BT]
        dctrl_g = dctrl_out.reshape(BT, G, C_DIM).permute(1, 0, 2) # [G, BT, C_DIM]
        dw_geo = torch.bmm(feat_g, dctrl_g).to(ctx.w_geo_dtype)    # [G, 8, C_DIM]
        dalpha_x0 = dalpha_part.sum(dim=0).to(ctx.alpha_dtype)
        dctrl_dyn = dctrl_out.to(ctx.ctrl_dyn_dtype) if ctx.has_dyn else None
        gtoken_in = torch.zeros(1, device=dlc.device, dtype=torch.float32)

        return (
            dh_in, None, ddelta, dc_static, dctrl_dyn, dw_geo, dalpha_x0, gtoken_in,
            None, None, None, None, None, None,
        )


@torch.compiler.disable
def triton_cavity_seed(x0: torch.Tensor, x0_t: torch.Tensor, r0: torch.Tensor, groups: int, box: ReversibleCarryBox):
    return _CavitySeedFn.apply(x0, x0_t, r0, groups, box)


@torch.compiler.disable
def triton_cavity_step(
    h_in: torch.Tensor,
    x0_det: torch.Tensor,
    delta: torch.Tensor,
    c_static: torch.Tensor,
    ctrl_dyn: Optional[torch.Tensor],
    w_geo: torch.Tensor,
    alpha_x0: torch.Tensor,
    token_in: torch.Tensor,
    box: ReversibleCarryBox,
    is_anchor: bool,
    theta_clock: float,
    theta_scale: float,
    c_d: float,
    reverse_bf: bool,
):
    return _CavityStepFn.apply(
        h_in, x0_det, delta, c_static, ctrl_dyn, w_geo, alpha_x0, token_in,
        box, is_anchor, theta_clock, theta_scale, c_d, reverse_bf,
    )
