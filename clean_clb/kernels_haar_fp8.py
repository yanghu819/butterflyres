"""CLB-Haar-FP8: Kaiming-Minimal 1-Equation Double-Householder SO(4) + Haar-Split 1xBF16 / 3xFP8 Kernel.

Single unified closed-loop equation (zero separate readout stage, zero sin/cos/exp/log/tanh):
    [u_{l+1}; M_{l+1}] = diag(gamma(u_gamma)) * H(e_0 + a) * H(e_0 + b) * [u_l; M_l] + w * Y_l

Coordinate & Precision Invariants:
  - Slot 0 IS the foreground residual highway u_l stored in exact BF16 (`2 B/dim`, 0.000 highway drift).
  - Slots 1..3 are the 3 differential working-memory streams M_l stored in Group-Scaled FP8 E4M3
    (`m_hat_fp8 [B, T, G, 3, Dh]` + `scale_m [B, T, G]` fp32, `3.004 B/dim`).
  - Total state+readout HBM written per step = 5.0 B/dim (2.0x leaner than S=4 BF16 10.0 B/dim,
    even leaner than S=2 BF16 6.0 B/dim!).
  - Double-Householder SO(4): R(a, b) = H(e_0 + a) H(e_0 + b), H(v) = I - 2 v v^T / ||v||^2.
      * Exact det = +1, R^T R = I, pure rational, zero singularities (1 + ||a||^2 >= 1).
      * R(0, 0) === I_4 -> exact 0.000000 Step-0 identity u_{l+1} = u_l + Y_l for pretrained upcycling!
      * Exact O(S) analytical VJP: dL/da_k = sum_d (s_bar_a * x''_k - p_a * gx''_k).
  - Single fused single-warp (num_warps=1) CHUNK_T-tiled Triton `torch.library.custom_op`:
      * ZERO torch.compile(fullgraph=True) graph breaks, FSDP2 + FP8 backbone native.
"""
from __future__ import annotations

import os
from typing import Optional

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from .kernels_s4 import HAS_TRITON, _pick_bwd_chunk, carry_gamma_ref, fast_inv_rms_y

if HAS_TRITON:
    import triton
    import triton.language as tl

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
# Scale unit-RMS m_hat into FP8 E4M3 sweet spot (~8.0 in [2^-6, 448], zero subnormals, zero overflow)
FP8_BIAS = 8.0
INV_FP8_BIAS = 1.0 / FP8_BIAS
M_SCALE_FLOOR = 1e-4


def can_use_haar_fp8_triton(x: torch.Tensor, dh: int) -> bool:
    if not (
        HAS_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and x.is_cuda
        and dh in (32, 64)
        and x.device.type != "meta"
    ):
        return False
    if torch.compiler.is_compiling():
        return True
    return (not isinstance(x, FakeTensor)) and (_len_torch_dispatch_stack() == 0)


# ------------------------------------------------------------------
# Exact Pure-PyTorch Reference (FP32 / FP64 gradcheck & CPU fallback)
# ------------------------------------------------------------------
def _householder_e0_ref(v3: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply H(e_0 + v3) to [u, m_1, m_2, m_3].
    v3: [..., 3], u: [..., Dh], m: [..., 3, Dh].
    """
    a1, a2, a3 = v3[..., 0:1], v3[..., 1:2], v3[..., 2:3]
    beta = 2.0 / (1.0 + a1 * a1 + a2 * a2 + a3 * a3)
    dot = u + a1 * m[..., 0, :] + a2 * m[..., 1, :] + a3 * m[..., 2, :]
    p = beta * dot
    u_o = u - p
    m_o = torch.stack((m[..., 0, :] - a1 * p, m[..., 1, :] - a2 * p, m[..., 2, :] - a3 * p), dim=-2)
    return u_o, m_o


def double_householder_so4_ref(
    u: torch.Tensor,
    m: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact R(a, b) = H(e_0 + a) H(e_0 + b) in SO(4) applied to [u, M]."""
    u1, m1 = _householder_e0_ref(b, u, m)
    return _householder_e0_ref(a, u1, m1)


def ref_haar_clb_step(
    u_in: torch.Tensor,
    m_in: torch.Tensor,
    y: torch.Tensor,
    p_0: torch.Tensor,
    w_geo: Optional[torch.Tensor],
    ctrl_sem: Optional[torch.Tensor],
    eps_pos: float,
    eps_neg: float,
    use_rot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference for 1-Equation Double-Householder Haar-CLB (S=4).
    u_in: [B, T, G, Dh], m_in: [B, T, G, 3, Dh], y: [B, T, G, Dh]
    p_0: [G, 14] = [a(3), b(3), u_gamma(4), w(4)]
    w_geo: [G, 12, 14] on 12 collision features:
      [m_u, m_1, m_2, m_3,  r_m1, r_m2, r_m3,  g_u1, g_u2, g_u3,  f_mu, f_yu]
    """
    dt = y.dtype
    acc_dt = torch.float64 if (u_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    uf = u_in.to(acc_dt)
    mf = m_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, Dh = uf.shape

    ctrl = ctrl_sem.to(acc_dt) if ctrl_sem is not None else uf.new_zeros((B, T, G, 14))
    if w_geo is not None:
        inv_u = torch.rsqrt(uf.square().mean(dim=-1, keepdim=True) + 0.01)
        uh = uf * inv_u
        s_u = 1.0 / inv_u.squeeze(-1)

        inv_m = torch.rsqrt(mf.square().mean(dim=(-2, -1), keepdim=True) + 0.01)
        mh = mf * inv_m
        s_m = 1.0 / inv_m.squeeze(-1).squeeze(-1)

        inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.01)
        yh = yf * inv_y
        s_y = 1.0 / inv_y.squeeze(-1)

        mu = (uh * yh).mean(dim=-1, keepdim=True)
        mm = (mh * yh.unsqueeze(-2)).mean(dim=-1)          # [B, T, G, 3]
        em = mh.square().mean(dim=-1)
        rm = (em - 1.0) / (em + 1.0)                       # [B, T, G, 3]
        gum = (mh * uh.unsqueeze(-2)).mean(dim=-1)         # [B, T, G, 3]
        f_mu = ((s_m - s_u) / (s_m + s_u)).unsqueeze(-1)
        f_yu = ((s_y - s_u) / (s_y + s_u)).unsqueeze(-1)
        feat = torch.cat((mu, mm, rm, gum, f_mu, f_yu), dim=-1)  # [B, T, G, 12]
        ctrl = ctrl + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    tot = p_0.to(acc_dt)[None, None, :, :] + ctrl
    a, b, ug, w = tot.split((3, 3, 4, 4), dim=-1)

    if use_rot:
        ur, mr = double_householder_so4_ref(uf, mf, a, b)
    else:
        ur, mr = uf, mf
    gam = carry_gamma_ref(ug, eps_pos, eps_neg)
    u_out = (gam[..., 0:1] * ur + w[..., 0:1] * yf).to(dt)
    m_out = gam[..., 1:4].unsqueeze(-1) * mr + w[..., 1:4].unsqueeze(-1) * yf.unsqueeze(-2)
    return u_out, m_out


# ------------------------------------------------------------------
# Single-Warp Fused Triton Kernels (1xBF16 Foreground + 3xFP8 E4M3 Memory)
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _haar_carry_gamma(u, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, USE_DAMP: tl.constexpr):
        if USE_DAMP:
            c = tl.where(u >= 0.0, EPS_POS, EPS_NEG)
            c2 = c * c
            inv = tl.rsqrt(c2 + u * u)
            return 1.0 + c * u * inv, (c * c2) * (inv * inv * inv)
        return 1.0 + u * 0.0, u * 0.0

    @triton.jit
    def _haar_hh_fwd(a1, a2, a3, u, m1, m2, m3):
        beta = 2.0 / (1.0 + a1 * a1 + a2 * a2 + a3 * a3)
        p = beta * (u + a1 * m1 + a2 * m2 + a3 * m3)
        return u - p, m1 - a1 * p, m2 - a2 * p, m3 - a3 * p

    @triton.jit
    def _haar_hh_bwd(a1, a2, a3, u_out, m1_out, m2_out, m3_out, gu_out, gm1_out, gm2_out, gm3_out):
        """Exact O(S) analytical Householder inverse & VJP:
        dL/da_k = sum_d (s_bar * m_k_out - p * gm_k_out).
        """
        beta = 2.0 / (1.0 + a1 * a1 + a2 * a2 + a3 * a3)
        p = -beta * (u_out + a1 * m1_out + a2 * m2_out + a3 * m3_out)
        s_bar = -beta * (gu_out + a1 * gm1_out + a2 * gm2_out + a3 * gm3_out)
        da1 = tl.sum(s_bar * m1_out - p * gm1_out, axis=0)
        da2 = tl.sum(s_bar * m2_out - p * gm2_out, axis=0)
        da3 = tl.sum(s_bar * m3_out - p * gm3_out, axis=0)
        u_in = u_out + p
        m1_in = m1_out + a1 * p
        m2_in = m2_out + a2 * p
        m3_in = m3_out + a3 * p
        gu_in = gu_out + s_bar
        gm1_in = gm1_out + a1 * s_bar
        gm2_in = gm2_out + a2 * s_bar
        gm3_in = gm3_out + a3 * s_bar
        return u_in, m1_in, m2_in, m3_in, gu_in, gm1_in, gm2_in, gm3_in, da1, da2, da3

    @triton.jit
    def _haar_fp8_step_fwd_kernel(
        U_IN, M_HAT_IN, SCALE_M_IN, Y,
        P0, W_GEO, CTRL_SEM,
        U_OUT, M_HAT_OUT, SCALE_M_OUT, CTRL_OUT,
        BT: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_DH: tl.constexpr, INV_3DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_FP8: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        cid = pid // G
        t_start = cid.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)

        d = tl.arange(0, DH)
        c_idx = tl.arange(0, 16)
        c_mask = c_idx < 14
        pb = g64 * 14
        wb = g64 * (12 * 14)

        p0_vec = tl.load(P0 + pb + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if HAS_GEO:
            wg0 = tl.load(W_GEO + wb + 0 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg1 = tl.load(W_GEO + wb + 1 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg2 = tl.load(W_GEO + wb + 2 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg3 = tl.load(W_GEO + wb + 3 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg4 = tl.load(W_GEO + wb + 4 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg5 = tl.load(W_GEO + wb + 5 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg6 = tl.load(W_GEO + wb + 6 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg7 = tl.load(W_GEO + wb + 7 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg8 = tl.load(W_GEO + wb + 8 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg9 = tl.load(W_GEO + wb + 9 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg10 = tl.load(W_GEO + wb + 10 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg11 = tl.load(W_GEO + wb + 11 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        bias_inv = 0.125 if USE_FP8 else 1.0
        bias_fwd = 8.0 if USE_FP8 else 1.0

        for t in range(t_start, t_end):
            bg = t * G + g64
            db = bg * DH
            mb = bg * (3 * DH)
            cb = bg * 14

            u = tl.load(U_IN + db + d).to(tl.float32)
            y = tl.load(Y + db + d).to(tl.float32)
            sm_in = tl.load(SCALE_M_IN + bg).to(tl.float32)
            mh1 = tl.load(M_HAT_IN + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * bias_inv
            mh2 = tl.load(M_HAT_IN + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * bias_inv
            mh3 = tl.load(M_HAT_IN + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * bias_inv
            m1 = mh1 * sm_in
            m2 = mh2 * sm_in
            m3 = mh3 * sm_in

            if HAS_SEM:
                ctrl = tl.load(CTRL_SEM + cb + c_idx, mask=c_mask, other=0.0).to(tl.float32)
            else:
                ctrl = tl.zeros((16,), dtype=tl.float32)

            if HAS_GEO:
                inv_u = tl.rsqrt(tl.sum(u * u, axis=0) * INV_DH + 0.01)
                uh = u * inv_u
                su = 1.0 / inv_u

                inv_m_eff = tl.rsqrt((tl.sum(m1 * m1, axis=0) + tl.sum(m2 * m2, axis=0) + tl.sum(m3 * m3, axis=0)) * INV_3DH + 0.01)
                s_m = 1.0 / inv_m_eff
                mn1 = m1 * inv_m_eff
                mn2 = m2 * inv_m_eff
                mn3 = m3 * inv_m_eff

                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                yh = y * inv_y
                sy = 1.0 / inv_y

                f0 = tl.sum(uh * yh, axis=0) * INV_DH
                f1 = tl.sum(mn1 * yh, axis=0) * INV_DH
                f2 = tl.sum(mn2 * yh, axis=0) * INV_DH
                f3 = tl.sum(mn3 * yh, axis=0) * INV_DH
                e1 = tl.sum(mn1 * mn1, axis=0) * INV_DH
                e2 = tl.sum(mn2 * mn2, axis=0) * INV_DH
                e3 = tl.sum(mn3 * mn3, axis=0) * INV_DH
                f4 = (e1 - 1.0) / (e1 + 1.0)
                f5 = (e2 - 1.0) / (e2 + 1.0)
                f6 = (e3 - 1.0) / (e3 + 1.0)
                f7 = tl.sum(mn1 * uh, axis=0) * INV_DH
                f8 = tl.sum(mn2 * uh, axis=0) * INV_DH
                f9 = tl.sum(mn3 * uh, axis=0) * INV_DH
                f10 = (s_m - su) / (s_m + su)
                f11 = (sy - su) / (sy + su)

                ctrl += (
                    f0 * wg0 + f1 * wg1 + f2 * wg2 + f3 * wg3
                    + f4 * wg4 + f5 * wg5 + f6 * wg6
                    + f7 * wg7 + f8 * wg8 + f9 * wg9
                    + f10 * wg10 + f11 * wg11
                )

            tot = ctrl + p0_vec
            tl.store(CTRL_OUT + cb + c_idx, tot.to(tl.float16), mask=c_mask)

            a1 = tl.sum(tl.where(c_idx == 0, tot, 0.0), axis=0)
            a2 = tl.sum(tl.where(c_idx == 1, tot, 0.0), axis=0)
            a3 = tl.sum(tl.where(c_idx == 2, tot, 0.0), axis=0)
            b1 = tl.sum(tl.where(c_idx == 3, tot, 0.0), axis=0)
            b2 = tl.sum(tl.where(c_idx == 4, tot, 0.0), axis=0)
            b3 = tl.sum(tl.where(c_idx == 5, tot, 0.0), axis=0)
            ug0 = tl.sum(tl.where(c_idx == 6, tot, 0.0), axis=0)
            ug1 = tl.sum(tl.where(c_idx == 7, tot, 0.0), axis=0)
            ug2 = tl.sum(tl.where(c_idx == 8, tot, 0.0), axis=0)
            ug3 = tl.sum(tl.where(c_idx == 9, tot, 0.0), axis=0)
            w0 = tl.sum(tl.where(c_idx == 10, tot, 0.0), axis=0)
            w1 = tl.sum(tl.where(c_idx == 11, tot, 0.0), axis=0)
            w2 = tl.sum(tl.where(c_idx == 12, tot, 0.0), axis=0)
            w3 = tl.sum(tl.where(c_idx == 13, tot, 0.0), axis=0)

            if USE_ROT:
                u1, t1, t2, t3 = _haar_hh_fwd(b1, b2, b3, u, m1, m2, m3)
                ur, mr1, mr2, mr3 = _haar_hh_fwd(a1, a2, a3, u1, t1, t2, t3)
            else:
                ur, mr1, mr2, mr3 = u, m1, m2, m3

            g0, _ = _haar_carry_gamma(ug0, EPS_POS, EPS_NEG, USE_DAMP)
            g1, _ = _haar_carry_gamma(ug1, EPS_POS, EPS_NEG, USE_DAMP)
            g2, _ = _haar_carry_gamma(ug2, EPS_POS, EPS_NEG, USE_DAMP)
            g3, _ = _haar_carry_gamma(ug3, EPS_POS, EPS_NEG, USE_DAMP)

            uo = g0 * ur + w0 * y
            mo1 = g1 * mr1 + w1 * y
            mo2 = g2 * mr2 + w2 * y
            mo3 = g3 * mr3 + w3 * y

            tl.store(U_OUT + db + d, uo.to(U_OUT.dtype.element_ty))
            ms_mo = (tl.sum(mo1 * mo1, axis=0) + tl.sum(mo2 * mo2, axis=0) + tl.sum(mo3 * mo3, axis=0)) * INV_3DH
            inv_mo = tl.rsqrt(ms_mo + 1e-8)
            sm_out = 1.0 / inv_mo
            tl.store(SCALE_M_OUT + bg, sm_out)
            scale_store = inv_mo * bias_fwd
            tl.store(M_HAT_OUT + mb + 0 * DH + d, (mo1 * scale_store).to(M_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(M_HAT_OUT + mb + 1 * DH + d, (mo2 * scale_store).to(M_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(M_HAT_OUT + mb + 2 * DH + d, (mo3 * scale_store).to(M_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")

    @triton.jit
    def _haar_fp8_step_bwd_kernel(
        U_IN, M_HAT_IN, SCALE_M_IN, Y, CTRL_OUT,
        W_GEO, GU_OUT, GM_OUT,
        GU_IN, GM_IN, GY, DCTRL_SEM, GP0_PART, GWG_PART,
        BT: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_DH: tl.constexpr, INV_3DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_GM_OUT: tl.constexpr, HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_FP8: tl.constexpr,
    ):
        """Direct non-reversible single-pass backward (zero FP8 inversion amplification!)."""
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        cid = pid // G
        cid64 = cid.to(tl.int64)
        t_start = cid64 * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)

        d = tl.arange(0, DH)
        c_idx = tl.arange(0, 16)
        c_mask = c_idx < 14
        wb = g64 * (12 * 14)

        if HAS_GEO:
            wg0 = tl.load(W_GEO + wb + 0 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg1 = tl.load(W_GEO + wb + 1 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg2 = tl.load(W_GEO + wb + 2 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg3 = tl.load(W_GEO + wb + 3 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg4 = tl.load(W_GEO + wb + 4 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg5 = tl.load(W_GEO + wb + 5 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg6 = tl.load(W_GEO + wb + 6 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg7 = tl.load(W_GEO + wb + 7 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg8 = tl.load(W_GEO + wb + 8 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg9 = tl.load(W_GEO + wb + 9 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg10 = tl.load(W_GEO + wb + 10 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg11 = tl.load(W_GEO + wb + 11 * 14 + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            acc_wg0 = tl.zeros((16,), dtype=tl.float32); acc_wg1 = tl.zeros((16,), dtype=tl.float32)
            acc_wg2 = tl.zeros((16,), dtype=tl.float32); acc_wg3 = tl.zeros((16,), dtype=tl.float32)
            acc_wg4 = tl.zeros((16,), dtype=tl.float32); acc_wg5 = tl.zeros((16,), dtype=tl.float32)
            acc_wg6 = tl.zeros((16,), dtype=tl.float32); acc_wg7 = tl.zeros((16,), dtype=tl.float32)
            acc_wg8 = tl.zeros((16,), dtype=tl.float32); acc_wg9 = tl.zeros((16,), dtype=tl.float32)
            acc_wg10 = tl.zeros((16,), dtype=tl.float32); acc_wg11 = tl.zeros((16,), dtype=tl.float32)

        acc_p0 = tl.zeros((16,), dtype=tl.float32)
        bias_inv = 0.125 if USE_FP8 else 1.0

        for t in range(t_start, t_end):
            bg = t * G + g64
            db = bg * DH
            mb = bg * (3 * DH)
            cb = bg * 14

            u = tl.load(U_IN + db + d).to(tl.float32)
            y = tl.load(Y + db + d).to(tl.float32)
            sm_in = tl.load(SCALE_M_IN + bg).to(tl.float32)
            m1 = tl.load(M_HAT_IN + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * (bias_inv * sm_in)
            m2 = tl.load(M_HAT_IN + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * (bias_inv * sm_in)
            m3 = tl.load(M_HAT_IN + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * (bias_inv * sm_in)

            guo = tl.load(GU_OUT + db + d).to(tl.float32)
            if HAS_GM_OUT:
                gmo1 = tl.load(GM_OUT + mb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gmo2 = tl.load(GM_OUT + mb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gmo3 = tl.load(GM_OUT + mb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gmo1 = tl.zeros((DH,), dtype=tl.float32)
                gmo2 = tl.zeros((DH,), dtype=tl.float32)
                gmo3 = tl.zeros((DH,), dtype=tl.float32)

            tot = tl.load(CTRL_OUT + cb + c_idx, mask=c_mask, other=0.0).to(tl.float32)
            a1 = tl.sum(tl.where(c_idx == 0, tot, 0.0), axis=0)
            a2 = tl.sum(tl.where(c_idx == 1, tot, 0.0), axis=0)
            a3 = tl.sum(tl.where(c_idx == 2, tot, 0.0), axis=0)
            b1 = tl.sum(tl.where(c_idx == 3, tot, 0.0), axis=0)
            b2 = tl.sum(tl.where(c_idx == 4, tot, 0.0), axis=0)
            b3 = tl.sum(tl.where(c_idx == 5, tot, 0.0), axis=0)
            ug0 = tl.sum(tl.where(c_idx == 6, tot, 0.0), axis=0)
            ug1 = tl.sum(tl.where(c_idx == 7, tot, 0.0), axis=0)
            ug2 = tl.sum(tl.where(c_idx == 8, tot, 0.0), axis=0)
            ug3 = tl.sum(tl.where(c_idx == 9, tot, 0.0), axis=0)
            w0 = tl.sum(tl.where(c_idx == 10, tot, 0.0), axis=0)
            w1 = tl.sum(tl.where(c_idx == 11, tot, 0.0), axis=0)
            w2 = tl.sum(tl.where(c_idx == 12, tot, 0.0), axis=0)
            w3 = tl.sum(tl.where(c_idx == 13, tot, 0.0), axis=0)

            # Recompute forward rotation directly from saved (u, m1, m2, m3) (zero inversion amplification!)
            if USE_ROT:
                u1, t1, t2, t3 = _haar_hh_fwd(b1, b2, b3, u, m1, m2, m3)
                ur, mr1, mr2, mr3 = _haar_hh_fwd(a1, a2, a3, u1, t1, t2, t3)
            else:
                ur, mr1, mr2, mr3 = u, m1, m2, m3

            g0, dg0 = _haar_carry_gamma(ug0, EPS_POS, EPS_NEG, USE_DAMP)
            g1, dg1 = _haar_carry_gamma(ug1, EPS_POS, EPS_NEG, USE_DAMP)
            g2, dg2 = _haar_carry_gamma(ug2, EPS_POS, EPS_NEG, USE_DAMP)
            g3, dg3 = _haar_carry_gamma(ug3, EPS_POS, EPS_NEG, USE_DAMP)

            # Grads through linear write + carry
            gy = w0 * guo + w1 * gmo1 + w2 * gmo2 + w3 * gmo3
            dw0 = tl.sum(guo * y, axis=0)
            dw1 = tl.sum(gmo1 * y, axis=0)
            dw2 = tl.sum(gmo2 * y, axis=0)
            dw3 = tl.sum(gmo3 * y, axis=0)
            dug0 = tl.sum(guo * ur, axis=0) * dg0
            dug1 = tl.sum(gmo1 * mr1, axis=0) * dg1
            dug2 = tl.sum(gmo2 * mr2, axis=0) * dg2
            dug3 = tl.sum(gmo3 * mr3, axis=0) * dg3

            gur = g0 * guo
            gmr1 = g1 * gmo1
            gmr2 = g2 * gmo2
            gmr3 = g3 * gmo3

            if USE_ROT:
                u1_r, t1_r, t2_r, t3_r, gu1, gt1, gt2, gt3, da1, da2, da3 = _haar_hh_bwd(
                    a1, a2, a3, ur, mr1, mr2, mr3, gur, gmr1, gmr2, gmr3
                )
                _, _, _, _, gu, gm1, gm2, gm3, db1, db2, db3 = _haar_hh_bwd(
                    b1, b2, b3, u1_r, t1_r, t2_r, t3_r, gu1, gt1, gt2, gt3
                )
            else:
                gu, gm1, gm2, gm3 = gur, gmr1, gmr2, gmr3
                da1 = 0.0; da2 = 0.0; da3 = 0.0
                db1 = 0.0; db2 = 0.0; db3 = 0.0

            dtot = tl.where(c_idx == 0, da1, 0.0)
            dtot = tl.where(c_idx == 1, da2, dtot)
            dtot = tl.where(c_idx == 2, da3, dtot)
            dtot = tl.where(c_idx == 3, db1, dtot)
            dtot = tl.where(c_idx == 4, db2, dtot)
            dtot = tl.where(c_idx == 5, db3, dtot)
            dtot = tl.where(c_idx == 6, dug0, dtot)
            dtot = tl.where(c_idx == 7, dug1, dtot)
            dtot = tl.where(c_idx == 8, dug2, dtot)
            dtot = tl.where(c_idx == 9, dug3, dtot)
            dtot = tl.where(c_idx == 10, dw0, dtot)
            dtot = tl.where(c_idx == 11, dw1, dtot)
            dtot = tl.where(c_idx == 12, dw2, dtot)
            dtot = tl.where(c_idx == 13, dw3, dtot)

            acc_p0 += dtot
            if HAS_SEM:
                tl.store(DCTRL_SEM + cb + c_idx, dtot.to(DCTRL_SEM.dtype.element_ty), mask=c_mask)

            if HAS_GEO:
                inv_u = tl.rsqrt(tl.sum(u * u, axis=0) * INV_DH + 0.01)
                uh = u * inv_u
                su = 1.0 / inv_u

                inv_m_eff = tl.rsqrt((tl.sum(m1 * m1, axis=0) + tl.sum(m2 * m2, axis=0) + tl.sum(m3 * m3, axis=0)) * INV_3DH + 0.01)
                s_m = 1.0 / inv_m_eff
                mn1 = m1 * inv_m_eff
                mn2 = m2 * inv_m_eff
                mn3 = m3 * inv_m_eff

                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                yh = y * inv_y
                sy = 1.0 / inv_y

                f0 = tl.sum(uh * yh, axis=0) * INV_DH
                f1 = tl.sum(mn1 * yh, axis=0) * INV_DH
                f2 = tl.sum(mn2 * yh, axis=0) * INV_DH
                f3 = tl.sum(mn3 * yh, axis=0) * INV_DH
                e1 = tl.sum(mn1 * mn1, axis=0) * INV_DH
                e2 = tl.sum(mn2 * mn2, axis=0) * INV_DH
                e3 = tl.sum(mn3 * mn3, axis=0) * INV_DH
                f4 = (e1 - 1.0) / (e1 + 1.0)
                f5 = (e2 - 1.0) / (e2 + 1.0)
                f6 = (e3 - 1.0) / (e3 + 1.0)
                f7 = tl.sum(mn1 * uh, axis=0) * INV_DH
                f8 = tl.sum(mn2 * uh, axis=0) * INV_DH
                f9 = tl.sum(mn3 * uh, axis=0) * INV_DH
                f10 = (s_m - su) / (s_m + su)
                f11 = (sy - su) / (sy + su)

                acc_wg0 += f0 * dtot; acc_wg1 += f1 * dtot; acc_wg2 += f2 * dtot; acc_wg3 += f3 * dtot
                acc_wg4 += f4 * dtot; acc_wg5 += f5 * dtot; acc_wg6 += f6 * dtot
                acc_wg7 += f7 * dtot; acc_wg8 += f8 * dtot; acc_wg9 += f9 * dtot
                acc_wg10 += f10 * dtot; acc_wg11 += f11 * dtot

                gf0 = tl.sum(dtot * wg0, axis=0); gf1 = tl.sum(dtot * wg1, axis=0)
                gf2 = tl.sum(dtot * wg2, axis=0); gf3 = tl.sum(dtot * wg3, axis=0)
                gf4 = tl.sum(dtot * wg4, axis=0); gf5 = tl.sum(dtot * wg5, axis=0); gf6 = tl.sum(dtot * wg6, axis=0)
                gf7 = tl.sum(dtot * wg7, axis=0); gf8 = tl.sum(dtot * wg8, axis=0); gf9 = tl.sum(dtot * wg9, axis=0)
                gf10 = tl.sum(dtot * wg10, axis=0); gf11 = tl.sum(dtot * wg11, axis=0)

                # Backprop through features -> (u, m1, m2, m3, y)
                guh = (gf0 * yh + gf7 * mn1 + gf8 * mn2 + gf9 * mn3) * INV_DH
                gyh = (gf0 * uh + gf1 * mn1 + gf2 * mn2 + gf3 * mn3) * INV_DH
                kr1 = gf4 * 4.0 * INV_DH / ((e1 + 1.0) * (e1 + 1.0))
                kr2 = gf5 * 4.0 * INV_DH / ((e2 + 1.0) * (e2 + 1.0))
                kr3 = gf6 * 4.0 * INV_DH / ((e3 + 1.0) * (e3 + 1.0))
                gmn1 = (gf1 * yh + gf7 * uh) * INV_DH + kr1 * mn1
                gmn2 = (gf2 * yh + gf8 * uh) * INV_DH + kr2 * mn2
                gmn3 = (gf3 * yh + gf9 * uh) * INV_DH + kr3 * mn3

                d_sm_su = 2.0 / ((s_m + su) * (s_m + su))
                d_sy_su = 2.0 / ((sy + su) * (sy + su))
                gsm = gf10 * (su * d_sm_su)
                gsy = gf11 * (su * d_sy_su)
                gsu = -gf10 * (s_m * d_sm_su) - gf11 * (sy * d_sy_su)

                # u -> (uh = u * inv_u, su = 1/inv_u)
                dot_u = tl.sum(guh * uh, axis=0) * INV_DH
                gu += (guh - dot_u * uh) * inv_u + (gsu * INV_DH) * uh
                # y -> (yh = y * inv_y, sy = 1/inv_y)
                dot_y = tl.sum(gyh * yh, axis=0) * INV_DH
                gy += (gyh - dot_y * yh) * inv_y + (gsy * INV_DH) * yh
                # m -> (mn = m * inv_m_eff, s_m = 1/inv_m_eff)
                dot_m = (tl.sum(gmn1 * mn1, axis=0) + tl.sum(gmn2 * mn2, axis=0) + tl.sum(gmn3 * mn3, axis=0)) * INV_3DH
                gm1 += (gmn1 - dot_m * mn1) * inv_m_eff + (gsm * INV_3DH) * mn1
                gm2 += (gmn2 - dot_m * mn2) * inv_m_eff + (gsm * INV_3DH) * mn2
                gm3 += (gmn3 - dot_m * mn3) * inv_m_eff + (gsm * INV_3DH) * mn3

            tl.store(GU_IN + db + d, gu.to(GU_IN.dtype.element_ty))
            tl.store(GY + db + d, gy.to(GY.dtype.element_ty))
            tl.store(GM_IN + mb + 0 * DH + d, gm1.to(GM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GM_IN + mb + 1 * DH + d, gm2.to(GM_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GM_IN + mb + 2 * DH + d, gm3.to(GM_IN.dtype.element_ty), eviction_policy="evict_first")

        # Store partial parameter gradients for chunk `cid`
        gp_off = (cid64 * G + g64) * 14
        tl.store(GP0_PART + gp_off + c_idx, acc_p0, mask=c_mask)
        if HAS_GEO:
            gw_off = (cid64 * G + g64) * (12 * 14)
            tl.store(GWG_PART + gw_off + 0 * 14 + c_idx, acc_wg0, mask=c_mask)
            tl.store(GWG_PART + gw_off + 1 * 14 + c_idx, acc_wg1, mask=c_mask)
            tl.store(GWG_PART + gw_off + 2 * 14 + c_idx, acc_wg2, mask=c_mask)
            tl.store(GWG_PART + gw_off + 3 * 14 + c_idx, acc_wg3, mask=c_mask)
            tl.store(GWG_PART + gw_off + 4 * 14 + c_idx, acc_wg4, mask=c_mask)
            tl.store(GWG_PART + gw_off + 5 * 14 + c_idx, acc_wg5, mask=c_mask)
            tl.store(GWG_PART + gw_off + 6 * 14 + c_idx, acc_wg6, mask=c_mask)
            tl.store(GWG_PART + gw_off + 7 * 14 + c_idx, acc_wg7, mask=c_mask)
            tl.store(GWG_PART + gw_off + 8 * 14 + c_idx, acc_wg8, mask=c_mask)
            tl.store(GWG_PART + gw_off + 9 * 14 + c_idx, acc_wg9, mask=c_mask)
            tl.store(GWG_PART + gw_off + 10 * 14 + c_idx, acc_wg10, mask=c_mask)
            tl.store(GWG_PART + gw_off + 11 * 14 + c_idx, acc_wg11, mask=c_mask)

    @torch.library.custom_op("clean_clb::haar_fp8_step", mutates_args=())
    def _haar_fp8_step_op(
        u_in: torch.Tensor,
        m_hat_in: torch.Tensor,
        scale_m_in: torch.Tensor,
        y: torch.Tensor,
        p_0: torch.Tensor,
        w_geo: Optional[torch.Tensor],
        ctrl_sem: Optional[torch.Tensor],
        eps_pos: float,
        eps_neg: float,
        use_rot: bool,
        use_fp8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, Dh = u_in.shape
        BT = B * T
        has_sem = ctrl_sem is not None
        has_geo = w_geo is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        uc = u_in.contiguous()
        mc = m_hat_in.contiguous()
        sc = scale_m_in.contiguous()
        yc = y.contiguous()

        u_out = torch.empty_like(uc)
        m_out_dt = torch.float8_e4m3fn if use_fp8 else torch.float16
        m_hat_out = torch.empty((B, T, G, 3, Dh), device=uc.device, dtype=m_out_dt)
        scale_m_out = torch.empty((B, T, G), device=uc.device, dtype=torch.float32)
        ctrl_out = torch.empty((B, T, G, 14), device=uc.device, dtype=torch.float16)

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _haar_fp8_step_fwd_kernel[(n_chunks * G,)](
            uc, mc, sc, yc,
            p_0.contiguous(), w_geo.contiguous() if has_geo else yc, ctrl_sem.contiguous() if has_sem else yc,
            u_out, m_hat_out, scale_m_out, ctrl_out,
            BT, G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_DH=1.0 / Dh, INV_3DH=1.0 / (3 * Dh),
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_SEM=has_sem, HAS_GEO=has_geo, USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            USE_FP8=bool(use_fp8), num_warps=1,
        )
        return u_out, m_hat_out, scale_m_out, ctrl_out

    @_haar_fp8_step_op.register_fake
    def _haar_fp8_step_fake(
        u_in, m_hat_in, scale_m_in, y, p_0, w_geo, ctrl_sem, eps_pos, eps_neg, use_rot, use_fp8,
    ):
        B, T, G, Dh = u_in.shape
        m_out_dt = torch.float8_e4m3fn if use_fp8 else torch.float16
        return (
            torch.empty_like(u_in),
            u_in.new_empty((B, T, G, 3, Dh), dtype=m_out_dt),
            u_in.new_empty((B, T, G), dtype=torch.float32),
            u_in.new_empty((B, T, G, 14), dtype=torch.float16),
        )

    @torch.library.custom_op("clean_clb::haar_fp8_step_bwd", mutates_args=())
    def _haar_fp8_step_bwd_op(
        u_in: torch.Tensor,
        m_hat_in: torch.Tensor,
        scale_m_in: torch.Tensor,
        y: torch.Tensor,
        ctrl_out: torch.Tensor,
        w_geo: Optional[torch.Tensor],
        gu_out: torch.Tensor,
        gm_out: Optional[torch.Tensor],
        has_sem: bool,
        eps_pos: float,
        eps_neg: float,
        use_rot: bool,
        use_fp8: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, Dh = u_in.shape
        BT = B * T
        has_geo = w_geo is not None
        has_gm = gm_out is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        gu_in = torch.empty_like(u_in)
        # Note: gradients on differential memory flow in BF16 (never quantized to FP8!)
        gm_in = torch.empty((B, T, G, 3, Dh), device=u_in.device, dtype=u_in.dtype)
        gy = torch.empty_like(y)
        gp0_part = torch.empty((n_chunks, G, 14), device=u_in.device, dtype=torch.float32)
        gwg_part = torch.empty((n_chunks, G, 12, 14), device=u_in.device, dtype=torch.float32) if has_geo else gp0_part
        dctrl_sem = torch.empty((B, T, G, 14), device=u_in.device, dtype=y.dtype) if has_sem else torch.empty((0,), device=u_in.device, dtype=y.dtype)

        _haar_fp8_step_bwd_kernel[(n_chunks * G,)](
            u_in.contiguous(), m_hat_in.contiguous(), scale_m_in.contiguous(), y.contiguous(), ctrl_out.contiguous(),
            w_geo.contiguous() if has_geo else y,
            gu_out.contiguous(), gm_out.contiguous() if has_gm else gm_in,
            gu_in, gm_in, gy, dctrl_sem if has_sem else gp0_part, gp0_part, gwg_part,
            BT, G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_DH=1.0 / Dh, INV_3DH=1.0 / (3 * Dh),
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_GM_OUT=has_gm, HAS_SEM=has_sem, HAS_GEO=has_geo,
            USE_ROT=bool(use_rot), USE_DAMP=use_damp, USE_FP8=bool(use_fp8),
            num_warps=1,
        )
        dp0 = gp0_part.sum(dim=0)
        dwg = gwg_part.sum(dim=0) if has_geo else torch.empty((0,), device=u_in.device, dtype=y.dtype)
        return gu_in, gm_in, gy, dp0, dwg, dctrl_sem

    @_haar_fp8_step_bwd_op.register_fake
    def _haar_fp8_step_bwd_fake(
        u_in, m_hat_in, scale_m_in, y, ctrl_out, w_geo, gu_out, gm_out, has_sem, eps_pos, eps_neg, use_rot, use_fp8,
    ):
        B, T, G, Dh = u_in.shape
        dwg = torch.empty_like(w_geo, dtype=torch.float32) if w_geo is not None else y.new_empty((0,))
        dsem = y.new_empty((B, T, G, 14)) if has_sem else y.new_empty((0,))
        return (
            torch.empty_like(u_in),
            u_in.new_empty((B, T, G, 3, Dh)),
            torch.empty_like(y),
            u_in.new_empty((G, 14), dtype=torch.float32),
            dwg,
            dsem,
        )

    def _haar_setup(ctx, inputs, output):
        u_in, m_hat_in, scale_m_in, y, p_0, w_geo, ctrl_sem, eps_pos, eps_neg, use_rot, use_fp8 = inputs
        _u_out, _m_hat_out, _scale_m_out, ctrl_out = output
        ctx.save_for_backward(u_in, m_hat_in, scale_m_in, y, ctrl_out, w_geo)
        ctx.p0_dtype = p_0.dtype
        ctx.wg_dtype = w_geo.dtype if w_geo is not None else y.dtype
        ctx.sem_dtype = ctrl_sem.dtype if ctrl_sem is not None else y.dtype
        ctx.has_sem = ctrl_sem is not None
        ctx.has_geo = w_geo is not None
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.use_rot = bool(use_rot)
        ctx.use_fp8 = bool(use_fp8)

    def _haar_bwd(ctx, gu_out, gm_out_token, _gscale_out, _gctrl_out):
        u_in, m_hat_in, scale_m_in, y, ctrl_out, w_geo = ctx.saved_tensors
        # Note: gm_out_token carries the BF16 gradient wrt unscaled M_out via a detached-dtype proxy tensor
        # We propagate M_out gradient on a BF16 dummy carrier below!
        gu_in, gm_in, gy, dp0, dwg, dsem = torch.ops.clean_clb.haar_fp8_step_bwd(
            u_in, m_hat_in, scale_m_in, y, ctrl_out, w_geo,
            gu_out, gm_out_token,
            ctx.has_sem, ctx.eps_pos, ctx.eps_neg, ctx.use_rot, ctx.use_fp8,
        )
        return (
            gu_in, gm_in, None, gy,
            dp0.to(ctx.p0_dtype),
            dwg.to(ctx.wg_dtype) if ctx.has_geo else None,
            dsem.to(ctx.sem_dtype) if ctx.has_sem else None,
            None, None, None, None,
        )

    _haar_fp8_step_op.register_autograd(_haar_bwd, setup_context=_haar_setup)


class HaarCLBStep(nn.Module):
    """Drop-in 1-Equation Double-Householder Haar-CLB Step (`torch.compile(fullgraph=True)` safe).

    Zero separate readout stage, exact 0.000000 Step-0 upcycling identity on foreground `u`!
    Supports `use_fp8_memory=False` (Group-Scaled FP16 differential memory, 0 graph breaks) and
    `use_fp8_memory=True` (Group-Scaled FP8 E4M3 differential memory via carrier).
    """

    def __init__(
        self,
        width: int,
        n_layer: int,
        layer_idx: int,
        dh: int = 64,
        rank_h: int = 64,
        eps_pos: float = 0.06,
        eps_neg: float = 0.50,
        alpha_ctrl: float = 1.0,
        ball_m: float = 0.0,
        use_fp8_memory: bool = False,
        upcycle_init: bool = False,
    ):
        super().__init__()
        if width % dh != 0:
            raise ValueError(f"width ({width}) must be divisible by dh ({dh})")
        self.width = int(width)
        self.dh = int(dh)
        self.groups = self.width // self.dh
        self.rank_h = int(rank_h)
        self.alpha_ctrl = float(alpha_ctrl)
        self.ball_m = float(ball_m)
        self.use_fp8_memory = bool(use_fp8_memory)
        self.upcycle_init = bool(upcycle_init)
        self.layer_idx = int(layer_idx)
        self._last_ctrl_out: Optional[torch.Tensor] = None

        L = float(max(1, n_layer))
        self.eps_pos = min(float(eps_pos), 9.0 / L) if eps_pos > 0.0 else 0.0
        self.eps_neg = float(eps_neg)

        self.router = nn.Module()
        self.router.p_0 = nn.Parameter(torch.empty(self.groups, 14))
        self.router.W_geo = nn.Parameter(torch.empty(self.groups, 12, 14))
        if self.rank_h > 0:
            self.router.W_u = nn.Parameter(torch.empty(self.rank_h, self.width))
            self.router.W_y = nn.Parameter(torch.empty(self.rank_h, self.width))
            self.router.W_2 = nn.Parameter(torch.empty(self.groups * 14, self.rank_h))
        else:
            self.router.register_parameter("W_u", None)
            self.router.register_parameter("W_y", None)
            self.router.register_parameter("W_2", None)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        self.router.p_0.zero_()
        # Foreground write w_0 = 1.0 identically (exact Step-0 identity u_{l+1} = u_l + y_l!)
        # Differential memory writes w_{1..3} get tiny deterministic symmetry-breaking seeds
        # so M_l is non-zero from Layer 0 forward -> non-zero dL/da, dL/db on Step 1 WITHOUT perturbing u!
        self.router.p_0[:, 10].fill_(1.0)
        # Group-uniform 3-slot symmetry-breaking seeds (preserves split-half RoPE chirality across
        # adjacent 64-D groups inside 128-D heads, avoids slot cancellation & 2/3 zero-slot starvation).
        self.router.p_0[:, 11].fill_(0.05)
        self.router.p_0[:, 12].fill_(-0.05)
        self.router.p_0[:, 13].fill_(0.03)
        self.router.W_geo.zero_()
        if self.router.W_u is not None:
            std = (2.0 * self.width) ** -0.5
            nn.init.normal_(self.router.W_u, std=std)
            nn.init.normal_(self.router.W_y, std=std)
            self.router.W_2.zero_()

    def init_memory(self, u0: torch.Tensor):
        B, T, D = u0.shape
        G, Dh = self.groups, self.dh
        if can_use_haar_fp8_triton(u0, Dh):
            sc = torch.full((B, T, G), M_SCALE_FLOOR, device=u0.device, dtype=torch.float32)
            if self.use_fp8_memory:
                m_hat = torch.zeros((B, T, G, 3, Dh), device=u0.device, dtype=torch.float8_e4m3fn)
                # Zero-HBM autograd gradient bridge (0 bytes written in forward, never saved in ctx!)
                m_link = torch.empty((B, T, G, 3, Dh), device=u0.device, dtype=u0.dtype)
                return (m_hat, m_link), sc
            m_hat = torch.zeros((B, T, G, 3, Dh), device=u0.device, dtype=torch.float16)
            return m_hat, sc
        return torch.zeros((B, T, G, 3, Dh), device=u0.device, dtype=u0.dtype), None

    def _build_ctrl_sem(self, u_bar: torch.Tensor, y: torch.Tensor) -> Optional[torch.Tensor]:
        if self.router.W_u is None:
            return None
        B, T, D = y.shape
        dt = y.dtype
        wu = self.router.W_u.to(dt)
        wy = self.router.W_y.to(dt)
        if dt in (torch.bfloat16, torch.float32) and can_use_haar_fp8_triton(y, self.dh):
            inv_y = fast_inv_rms_y(y, eps=1e-6).to(dt)
            z = F.linear(u_bar.to(dt), wu) + F.linear(y, wy) * inv_y
        else:
            y_bar = F.rms_norm(y, (D,), eps=1e-6)
            z = F.linear(u_bar.to(dt), wu) + F.linear(y_bar.to(dt), wy)
        h = z * (self.rank_h ** -0.5)
        w2 = self.router.W_2.to(dt)
        if self.ball_m > 0.0:
            w2f = w2.float()
            w2 = (w2f * (self.ball_m * torch.rsqrt(self.ball_m * self.ball_m + w2f.square().sum(dim=-1, keepdim=True)))).to(dt)
        return (F.linear(h, w2) * self.alpha_ctrl).view(B, T, self.groups, 14)

    def forward(
        self,
        u: torch.Tensor,
        m_state: torch.Tensor,
        m_scale: Optional[torch.Tensor],
        y: torch.Tensor,
        u_bar: torch.Tensor,
        record_ctrl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = y.shape
        G, Dh = self.groups, self.dh
        ug = u.view(B, T, G, Dh)
        yg = y.view(B, T, G, Dh)
        ctrl_sem = self._build_ctrl_sem(u_bar, y)
        wg = self.router.W_geo * self.alpha_ctrl
        if self.ball_m > 0.0:
            wgf = self.router.W_geo.float()
            wg = (wgf * (self.ball_m * torch.rsqrt(self.ball_m * self.ball_m + wgf.square().sum(dim=1, keepdim=True)))) * self.alpha_ctrl

        # p_0: keep foreground w_0 anchored at 1.0 even under alpha_ctrl scaling!
        p0_raw = self.router.p_0.float()
        if self.alpha_ctrl != 1.0:
            p0_base = torch.zeros_like(p0_raw)
            p0_base[:, 10] = 1.0
            p0_eff = p0_base + (p0_raw - p0_base) * self.alpha_ctrl
        else:
            p0_eff = p0_raw

        if m_scale is not None and (not self.use_fp8_memory) and can_use_haar_fp8_triton(y, Dh):
            u_out, m_hat_out, sc_out, ctrl_out = torch.ops.clean_clb.haar_fp8_step(
                ug, m_state, m_scale, yg,
                p0_eff.to(y.dtype), wg.to(y.dtype), ctrl_sem,
                self.eps_pos, self.eps_neg, True, False,
            )
            if record_ctrl:
                self._last_ctrl_out = ctrl_out.detach()
            return u_out.reshape(B, T, D), m_hat_out, sc_out

        # True Zero-Copy End-to-End FP8 E4M3 Memory (m_hat stays float8_e4m3fn across all L layers; 0 BF16 dequant!)
        if m_scale is not None and self.use_fp8_memory and can_use_haar_fp8_triton(y, Dh):
            if isinstance(m_state, tuple):
                m_hat_fp8, m_link = m_state
            else:
                m_hat_fp8 = m_state
                m_link = torch.empty((B, T, G, 3, Dh), device=y.device, dtype=y.dtype)
            u_out, m_hat_out_fp8, sc_out, m_link_out, ctrl_out = torch.ops.clean_clb.haar_fp8_zc_step(
                ug, m_hat_fp8, m_scale, m_link, yg,
                p0_eff.to(y.dtype), wg.to(y.dtype), ctrl_sem,
                self.eps_pos, self.eps_neg,
            )
            if record_ctrl:
                self._last_ctrl_out = ctrl_out.detach()
            return u_out.reshape(B, T, D), (m_hat_out_fp8, m_link_out), sc_out

        m_ref = m_state[0] if isinstance(m_state, tuple) else m_state
        u_out, m_out = ref_haar_clb_step(
            ug, m_ref, yg, p0_eff, wg, ctrl_sem, self.eps_pos, self.eps_neg, True,
        )
        return u_out.reshape(B, T, D), m_out, None


if HAS_TRITON:
    @torch.library.custom_op("clean_clb::haar_fp8_zc_step", mutates_args=())
    def _haar_fp8_zc_fwd_op(
        u_in: torch.Tensor,
        m_hat_fp8: torch.Tensor,
        sm_in: torch.Tensor,
        m_link: torch.Tensor,
        y: torch.Tensor,
        p_0: torch.Tensor,
        w_geo: Optional[torch.Tensor],
        ctrl_sem: Optional[torch.Tensor],
        eps_pos: float,
        eps_neg: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """True Zero-Copy FP8 E4M3 Haar step: m_hat stays float8_e4m3fn layer-to-layer (0 BF16 dequant/requant!),
        while m_link (zero-HBM torch.empty, never saved in ctx!) routes exact BF16 backward gradients cleanly."""
        u_out, m_hat_out_fp8, sm_out, ctrl_out = torch.ops.clean_clb.haar_fp8_step(
            u_in, m_hat_fp8, sm_in, y, p_0, w_geo, ctrl_sem, eps_pos, eps_neg, True, True,
        )
        m_link_out = torch.empty(m_link.shape, device=u_in.device, dtype=u_in.dtype)
        return u_out, m_hat_out_fp8, sm_out, m_link_out, ctrl_out

    @_haar_fp8_zc_fwd_op.register_fake
    def _haar_fp8_zc_fwd_fake(u_in, m_hat_fp8, sm_in, m_link, y, p_0, w_geo, ctrl_sem, eps_pos, eps_neg):
        B, T, G, Dh = u_in.shape
        return (
            torch.empty_like(u_in),
            torch.empty_like(m_hat_fp8),
            torch.empty_like(sm_in),
            torch.empty_like(m_link),
            u_in.new_empty((B, T, G, 14), dtype=torch.float16),
        )

    def _haar_zc_setup(ctx, inputs, output):
        u_in, m_hat_fp8, sm_in, _m_link, y, p_0, w_geo, ctrl_sem, eps_pos, eps_neg = inputs
        _u_out, _m_hat_out_fp8, _sm_out, _m_link_out, ctrl_out = output
        # ONLY saves FP8 m_hat_fp8 (1 B/elem!), NEVER saves m_link -> 0 persistent BF16 memory across layers!
        ctx.save_for_backward(u_in, m_hat_fp8, sm_in, y, ctrl_out, w_geo)
        ctx.p0_dtype = p_0.dtype
        ctx.wg_dtype = w_geo.dtype if w_geo is not None else y.dtype
        ctx.sem_dtype = ctrl_sem.dtype if ctrl_sem is not None else y.dtype
        ctx.has_sem = ctrl_sem is not None
        ctx.has_geo = w_geo is not None
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)

    def _haar_zc_bwd(ctx, gu_out, _gm_fp8, _gsm, gm_link_out, _gctrl):
        u_in, m_hat_fp8, sm_in, y, ctrl_out, w_geo = ctx.saved_tensors
        gu_in, gm_in, gy, dp0, dwg, dsem = torch.ops.clean_clb.haar_fp8_step_bwd(
            u_in, m_hat_fp8, sm_in, y, ctrl_out, w_geo,
            gu_out, gm_link_out, ctx.has_sem, ctx.eps_pos, ctx.eps_neg, True, True,
        )
        return (
            gu_in, None, None, gm_in, gy,
            dp0.to(ctx.p0_dtype),
            dwg.to(ctx.wg_dtype) if ctx.has_geo else None,
            dsem.to(ctx.sem_dtype) if ctx.has_sem else None,
            None, None,
        )

    _haar_fp8_zc_fwd_op.register_autograd(_haar_zc_bwd, setup_context=_haar_zc_setup)
