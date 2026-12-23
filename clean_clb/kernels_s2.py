"""Pure-Rational State Dynamics & Geometric Invariants — Ultra-Lean 2-Stream Triton Kernels (S=2).

Designed for low-overhead 8B FP8 Dense and sparse MoE scaling (4x less state HBM traffic than S=8,
2x less than S=4), preserving the minimal 2-subspace orthogonal SO(2) highway + erasable scratchpad:
  - 1 exact rational Cayley SO(2) wing: (c, s) = ((1 - t^2)/(1 + t^2), 2t/(1 + t^2)), n_wings = 1
  - Piecewise-symmetric C^2 zero-curvature asymmetric rational carry gamma(u) in (1 - eps_neg, 1 + eps_pos)
  - 7 unified Inverse-Cayley invariants in [-1, 1]:
      phi_7 = [m0, m1, r_cay0, r_cay1, g01, f14, f15]
  - Supports BOTH reversible (ReversibleCLBS2Box) and stateless high-VRAM non-reversible (save_x_in=True)
    via torch.library.custom_op (zero torch.compile graph breaks, FSDP2 block-AC safe).
"""
from __future__ import annotations

from typing import Optional

import torch

from .kernels_s4 import HAS_TRITON, S_REF, _pick_bwd_chunk, carry_gamma_ref

if HAS_TRITON:
    import triton
    import triton.language as tl


# ------------------------------------------------------------------
# Pure-Rational PyTorch Reference (Exact FP32/FP64 Spec & G=1 Path)
# ------------------------------------------------------------------
def _cayley_so2_ref(raw_t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor):
    t = 0.5 * raw_t
    inv = 1.0 / (1.0 + t * t)
    c = (1.0 - t * t) * inv
    s = (2.0 * t) * inv
    return c * x0 - s * x1, s * x0 + c * x1


def ref_clb_s2_step(
    x_in: torch.Tensor,
    y: torch.Tensor,
    p_0: torch.Tensor,
    rc_next: torch.Tensor,
    w_geo: Optional[torch.Tensor],
    ctrl_sem: Optional[torch.Tensor],
    eps_pos: float,
    eps_neg: float,
    use_y_fb: bool,
    use_rot: bool,
):
    """Exact reference for S=2 Clean-CLB.
    p_0: [G, 5] = [t0(1), u0(2), w0(2)]
    c_dim = 5 + 2 * R,  f_dim = 7: [m0, m1, r_cay0, r_cay1, g01, f14, f15]
    """
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, _, _ = xf.shape
    R = rc_next.shape[0]
    c_dim = 5 + 2 * R

    ctrl = ctrl_sem.to(acc_dt) if ctrl_sem is not None else xf.new_zeros((B, T, G, c_dim))
    if w_geo is not None:
        ms_x = xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv_x = torch.rsqrt(ms_x)
        s_in = 1.0 / inv_x.squeeze(-1).squeeze(-1)
        xh = xf * inv_x

        e_x = xh.square().mean(dim=-1)
        r_cay = (e_x - 1.0) / (e_x + 1.0)
        g01 = (xh[..., 0, :] * xh[..., 1, :]).mean(dim=-1, keepdim=True)
        f14 = ((s_in - S_REF) / (s_in + S_REF)).unsqueeze(-1)
        if use_y_fb:
            # +0.01 enforces a 0.1 soft RMS floor on group slices y_g so quiet ReLU^2 groups have bounded Jacobian <= 10
            ms_y = yf.square().mean(dim=-1, keepdim=True) + 0.01
            inv_y = torch.rsqrt(ms_y)
            s_y = 1.0 / inv_y.squeeze(-1)
            yh = yf * inv_y
            m = (xh * yh.unsqueeze(-2)).mean(dim=-1)
            f15 = ((s_y - s_in) / (s_y + s_in)).unsqueeze(-1)
        else:
            m = xf.new_zeros((B, T, G, 2))
            f15 = xf.new_zeros((B, T, G, 1))
        feat = torch.cat((m, r_cay, g01, f14, f15), dim=-1)
        ctrl = ctrl + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    p0f = p_0.to(acc_dt)[None, None, :, :]
    raw_t = p0f[..., 0:1] + ctrl[..., 0:1]
    u_g = p0f[..., 1:3] + ctrl[..., 1:3]
    w_tot = p0f[..., 3:5] + ctrl[..., 3:5]
    dr = ctrl[..., 5:].view(B, T, G, R, 2)

    if use_rot:
        x0, x1 = _cayley_so2_ref(raw_t, xf[..., 0, :], xf[..., 1, :])
        xr = torch.stack((x0, x1), dim=-2)
    else:
        xr = xf
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    x_out = gam.unsqueeze(-1) * xr + w_tot.unsqueeze(-1) * yf.unsqueeze(-2)

    rcf = rc_next.to(acc_dt)
    u_list = []
    for ri in range(R):
        w_r = rcf[ri][None, None, :, :, :] + dr[:, :, :, ri, :].unsqueeze(-1)
        u_list.append((w_r * x_out).sum(dim=-2).to(dt))
    return x_out, torch.stack(u_list, dim=0)


# ------------------------------------------------------------------
# Single-Warp Fused S=2 Triton Kernels (Supports BOTH Reversible & Direct save_x_in)
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _s2_carry_gamma_and_deriv(u, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, USE_DAMP: tl.constexpr):
        if USE_DAMP:
            c = tl.where(u >= 0.0, EPS_POS, EPS_NEG)
            c2 = c * c
            inv = tl.rsqrt(c2 + u * u)
            gam = 1.0 + c * u * inv
            dg = (c * c2) * (inv * inv * inv)
            return gam, dg
        return 1.0 + u * 0.0, u * 0.0

    @triton.jit
    def _s2_cayley_wing_fwd(raw_t, a, b):
        t = 0.5 * raw_t
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        c = (1.0 - t2) * inv
        s = (2.0 * t) * inv
        return c * a - s * b, s * a + c * b

    @triton.jit
    def _s2_cayley_wing_bwd_inv(raw_t, a_out, b_out, ga_out, gb_out):
        t = 0.5 * raw_t
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        c = (1.0 - t2) * inv
        s = (2.0 * t) * inv
        gt = tl.sum(gb_out * a_out - ga_out * b_out, axis=0) * inv
        a_in = c * a_out + s * b_out
        b_in = -s * a_out + c * b_out
        ga_in = c * ga_out + s * gb_out
        gb_in = -s * ga_out + c * gb_out
        return a_in, b_in, ga_in, gb_in, gt

    @triton.jit
    def _clb_s2_step_fwd_kernel(
        X_HAT_IN, SCALE_IN, Y,
        P0, Rc_NEXT, W_GEO, CTRL_SEM,
        X_HAT_OUT, SCALE_OUT, U_OUT, CTRL_OUT,
        BT_G: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr,
        INV_2DH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
    ):
        bg = tl.program_id(0).to(tl.int64)
        g = (bg % G).to(tl.int64)
        d = tl.arange(0, DH)
        xb = bg * (2 * DH)
        db = bg * DH
        cb = bg * C_DIM

        s_in = tl.load(SCALE_IN + bg).to(tl.float32)
        xh0 = tl.load(X_HAT_IN + xb + 0 * DH + d).to(tl.float32)
        xh1 = tl.load(X_HAT_IN + xb + 1 * DH + d).to(tl.float32)
        y = tl.load(Y + db + d).to(tl.float32)

        c_idx = tl.arange(0, C_PAD)
        c_mask = c_idx < C_DIM
        if HAS_SEM:
            ctrl = tl.load(CTRL_SEM + cb + c_idx, mask=c_mask, other=0.0).to(tl.float32)
        else:
            ctrl = tl.zeros((C_PAD,), dtype=tl.float32)

        if HAS_GEO:
            e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
            e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
            rc0 = (e0 - 1.0) / (e0 + 1.0)
            rc1 = (e1 - 1.0) / (e1 + 1.0)
            g01 = tl.sum(xh0 * xh1, axis=0) * INV_DH
            f14 = (s_in - 16.0) / (s_in + 16.0)
            if USE_Y_FB:
                ms_y = tl.sum(y * y, axis=0) * INV_DH + 0.01
                inv_y = tl.rsqrt(ms_y)
                s_y = 1.0 / inv_y
                yh = y * inv_y
                m0 = tl.sum(xh0 * yh, axis=0) * INV_DH
                m1 = tl.sum(xh1 * yh, axis=0) * INV_DH
                f15 = (s_y - s_in) / (s_y + s_in)
            else:
                m0 = 0.0; m1 = 0.0; f15 = 0.0
            wb = g * (7 * C_DIM)
            ctrl += m0  * tl.load(W_GEO + wb + 0 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += m1  * tl.load(W_GEO + wb + 1 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += rc0 * tl.load(W_GEO + wb + 2 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += rc1 * tl.load(W_GEO + wb + 3 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += g01 * tl.load(W_GEO + wb + 4 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += f14 * tl.load(W_GEO + wb + 5 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            ctrl += f15 * tl.load(W_GEO + wb + 6 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        pb = g * 5
        p0_vec = tl.load(P0 + pb + c_idx, mask=(c_idx < 5), other=0.0, eviction_policy="evict_last").to(tl.float32)
        tot = ctrl + p0_vec
        tl.store(CTRL_OUT + cb + c_idx, tot.to(tl.float16), mask=c_mask)

        raw_t = tl.sum(tl.where(c_idx == 0, tot, 0.0), axis=0)
        u0 = tl.sum(tl.where(c_idx == 1, tot, 0.0), axis=0)
        u1 = tl.sum(tl.where(c_idx == 2, tot, 0.0), axis=0)
        w0 = tl.sum(tl.where(c_idx == 3, tot, 0.0), axis=0)
        w1 = tl.sum(tl.where(c_idx == 4, tot, 0.0), axis=0)

        x0 = xh0 * s_in
        x1 = xh1 * s_in
        if USE_ROT:
            x0, x1 = _s2_cayley_wing_fwd(raw_t, x0, x1)
        gam0, _ = _s2_carry_gamma_and_deriv(u0, EPS_POS, EPS_NEG, USE_DAMP)
        gam1, _ = _s2_carry_gamma_and_deriv(u1, EPS_POS, EPS_NEG, USE_DAMP)
        n0 = gam0 * x0 + w0 * y
        n1 = gam1 * x1 + w1 * y

        ms_o = (tl.sum(n0 * n0, axis=0) + tl.sum(n1 * n1, axis=0)) * INV_2DH + 1e-6
        inv_o = tl.rsqrt(ms_o)
        tl.store(SCALE_OUT + bg, 1.0 / inv_o)
        tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(X_HAT_OUT.dtype.element_ty))
        tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(X_HAT_OUT.dtype.element_ty))

        gnd = G * (2 * DH)
        rc_g = g * (2 * DH)
        for ri in tl.static_range(R):
            dr0 = tl.sum(tl.where(c_idx == (5 + 2 * ri + 0), tot, 0.0), axis=0)
            dr1 = tl.sum(tl.where(c_idx == (5 + 2 * ri + 1), tot, 0.0), axis=0)
            rc_b = ri * gnd + rc_g
            r0 = tl.load(Rc_NEXT + rc_b + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr0
            r1 = tl.load(Rc_NEXT + rc_b + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr1
            tl.store(U_OUT + ri * BT_GDH + db + d, (r0 * n0 + r1 * n1).to(U_OUT.dtype.element_ty))

    @triton.jit
    def _clb_s2_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, Y, CTRL_OUT,
        Rc_NEXT, W_GEO, GX_OUT, DU_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY_OUT,
        DCTRL_G, DCTRL_SEM, FEAT_G, GRC_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_2DH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_GX_OUT: tl.constexpr, HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        WRITE_REC: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        chunk_id = pid // G
        t_start = chunk_id.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)

        d = tl.arange(0, DH)
        c_idx = tl.arange(0, C_PAD)
        c_mask = c_idx < C_DIM
        gnd = G * (2 * DH)
        rc_g = g64 * (2 * DH)
        wb = g64 * (7 * C_DIM)

        grc0_0 = tl.zeros((DH,), dtype=tl.float32)
        grc0_1 = tl.zeros((DH,), dtype=tl.float32)
        if R == 3:
            grc1_0 = tl.zeros((DH,), dtype=tl.float32); grc1_1 = tl.zeros((DH,), dtype=tl.float32)
            grc2_0 = tl.zeros((DH,), dtype=tl.float32); grc2_1 = tl.zeros((DH,), dtype=tl.float32)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g64
            xb = bg * (2 * DH)
            db = bg * DH
            cb = bg * C_DIM
            cgb = (g64 * BT + t_idx) * C_DIM

            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            r0 = tl.load(X_HAT_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r1 = tl.load(X_HAT_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            tot = tl.load(CTRL_OUT + cb + c_idx, mask=c_mask, other=0.0).to(tl.float32)

            if HAS_GX_OUT:
                gn0 = tl.load(GX_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(GX_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros((DH,), dtype=tl.float32)
                gn1 = tl.zeros((DH,), dtype=tl.float32)

            du0 = tl.load(DU_OUT + 0 * BT_GDH + db + d).to(tl.float32)
            dr00 = tl.sum(tl.where(c_idx == 5, tot, 0.0), axis=0)
            dr01 = tl.sum(tl.where(c_idx == 6, tot, 0.0), axis=0)
            gn0 += (tl.load(Rc_NEXT + 0 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr00) * du0
            gn1 += (tl.load(Rc_NEXT + 0 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr01) * du0
            grc0_0 += du0 * r0; grc0_1 += du0 * r1
            gdr00 = tl.sum(du0 * r0, axis=0); gdr01 = tl.sum(du0 * r1, axis=0)

            gdr10 = 0.0; gdr11 = 0.0; gdr20 = 0.0; gdr21 = 0.0
            if R == 3:
                du1 = tl.load(DU_OUT + 1 * BT_GDH + db + d).to(tl.float32)
                dr10 = tl.sum(tl.where(c_idx == 7, tot, 0.0), axis=0)
                dr11 = tl.sum(tl.where(c_idx == 8, tot, 0.0), axis=0)
                gn0 += (tl.load(Rc_NEXT + 1 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr10) * du1
                gn1 += (tl.load(Rc_NEXT + 1 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr11) * du1
                grc1_0 += du1 * r0; grc1_1 += du1 * r1
                gdr10 = tl.sum(du1 * r0, axis=0); gdr11 = tl.sum(du1 * r1, axis=0)

                du2 = tl.load(DU_OUT + 2 * BT_GDH + db + d).to(tl.float32)
                dr20 = tl.sum(tl.where(c_idx == 9, tot, 0.0), axis=0)
                dr21 = tl.sum(tl.where(c_idx == 10, tot, 0.0), axis=0)
                gn0 += (tl.load(Rc_NEXT + 2 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr20) * du2
                gn1 += (tl.load(Rc_NEXT + 2 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + dr21) * du2
                grc2_0 += du2 * r0; grc2_1 += du2 * r1
                gdr20 = tl.sum(du2 * r0, axis=0); gdr21 = tl.sum(du2 * r1, axis=0)

            y = tl.load(Y + db + d).to(tl.float32)
            raw_t = tl.sum(tl.where(c_idx == 0, tot, 0.0), axis=0)
            u0 = tl.sum(tl.where(c_idx == 1, tot, 0.0), axis=0)
            u1 = tl.sum(tl.where(c_idx == 2, tot, 0.0), axis=0)
            w0 = tl.sum(tl.where(c_idx == 3, tot, 0.0), axis=0)
            w1 = tl.sum(tl.where(c_idx == 4, tot, 0.0), axis=0)

            gy = w0 * gn0 + w1 * gn1
            gw0 = tl.sum(gn0 * y, axis=0)
            gw1 = tl.sum(gn1 * y, axis=0)

            r0 -= w0 * y
            r1 -= w1 * y
            gam0, dg0 = _s2_carry_gamma_and_deriv(u0, EPS_POS, EPS_NEG, USE_DAMP)
            gam1, dg1 = _s2_carry_gamma_and_deriv(u1, EPS_POS, EPS_NEG, USE_DAMP)
            r0 = r0 / gam0
            r1 = r1 / gam1
            gu0 = tl.sum(gn0 * r0, axis=0) * dg0
            gu1 = tl.sum(gn1 * r1, axis=0) * dg1
            gn0 *= gam0
            gn1 *= gam1

            if USE_ROT:
                r0, r1, gn0, gn1, gt0 = _s2_cayley_wing_bwd_inv(raw_t, r0, r1, gn0, gn1)
            else:
                gt0 = 0.0

            dctrl = (
                tl.where(c_idx == 0, gt0, 0.0)
                + tl.where(c_idx == 1, gu0, 0.0) + tl.where(c_idx == 2, gu1, 0.0)
                + tl.where(c_idx == 3, gw0, 0.0) + tl.where(c_idx == 4, gw1, 0.0)
                + tl.where(c_idx == 5, gdr00, 0.0) + tl.where(c_idx == 6, gdr01, 0.0)
            )
            if R == 3:
                dctrl += (
                    tl.where(c_idx == 7, gdr10, 0.0) + tl.where(c_idx == 8, gdr11, 0.0)
                    + tl.where(c_idx == 9, gdr20, 0.0) + tl.where(c_idx == 10, gdr21, 0.0)
                )

            tl.store(DCTRL_G + cgb + c_idx, dctrl, mask=c_mask)
            if HAS_SEM:
                tl.store(DCTRL_SEM + cb + c_idx, dctrl.to(DCTRL_SEM.dtype.element_ty), mask=c_mask)

            ms_in = (tl.sum(r0 * r0, axis=0) + tl.sum(r1 * r1, axis=0)) * INV_2DH + 1e-6
            inv_in = tl.rsqrt(ms_in)
            s_in = 1.0 / inv_in
            xh0 = r0 * inv_in
            xh1 = r1 * inv_in

            if WRITE_REC:
                tl.store(SCALE_REC + bg, s_in)
                tl.store(X_HAT_REC + xb + 0 * DH + d, xh0.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 1 * DH + d, xh1.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")

            if HAS_GEO:
                e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
                e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
                rc0 = (e0 - 1.0) / (e0 + 1.0)
                rc1 = (e1 - 1.0) / (e1 + 1.0)
                g01 = tl.sum(xh0 * xh1, axis=0) * INV_DH
                f14 = (s_in - 16.0) / (s_in + 16.0)
                if USE_Y_FB:
                    ms_y = tl.sum(y * y, axis=0) * INV_DH + 0.01
                    inv_y = tl.rsqrt(ms_y)
                    s_y = 1.0 / inv_y
                    yh = y * inv_y
                    m0 = tl.sum(xh0 * yh, axis=0) * INV_DH
                    m1 = tl.sum(xh1 * yh, axis=0) * INV_DH
                    f15 = (s_y - s_in) / (s_y + s_in)
                else:
                    inv_y = 0.0; s_y = 0.0; yh = tl.zeros((DH,), dtype=tl.float32)
                    m0 = 0.0; m1 = 0.0; f15 = 0.0

                fb_g = (g64 * BT + t_idx) * 7
                tl.store(FEAT_G + fb_g + 0, m0);  tl.store(FEAT_G + fb_g + 1, m1)
                tl.store(FEAT_G + fb_g + 2, rc0); tl.store(FEAT_G + fb_g + 3, rc1)
                tl.store(FEAT_G + fb_g + 4, g01); tl.store(FEAT_G + fb_g + 5, f14); tl.store(FEAT_G + fb_g + 6, f15)

                dm0  = tl.sum(dctrl * tl.load(W_GEO + wb + 0 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                dm1  = tl.sum(dctrl * tl.load(W_GEO + wb + 1 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                drc0 = tl.sum(dctrl * tl.load(W_GEO + wb + 2 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                drc1 = tl.sum(dctrl * tl.load(W_GEO + wb + 3 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                dg01 = tl.sum(dctrl * tl.load(W_GEO + wb + 4 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                df14 = tl.sum(dctrl * tl.load(W_GEO + wb + 5 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
                df15 = tl.sum(dctrl * tl.load(W_GEO + wb + 6 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)

                de0 = drc0 * (2.0 / ((e0 + 1.0) * (e0 + 1.0)))
                de1 = drc1 * (2.0 / ((e1 + 1.0) * (e1 + 1.0)))

                gxh0 = ((2.0 * de0) * xh0 + dg01 * xh1) * INV_DH
                gxh1 = ((2.0 * de1) * xh1 + dg01 * xh0) * INV_DH
                if USE_Y_FB:
                    gxh0 += (dm0 * INV_DH) * yh
                    gxh1 += (dm1 * INV_DH) * yh
                    gyh = (dm0 * xh0 + dm1 * xh1) * INV_DH
                    dot_gyh = tl.sum(gyh * yh, axis=0) * INV_DH
                    sy_plus_sx = s_y + s_in
                    ds_y = df15 * (2.0 * s_in / (sy_plus_sx * sy_plus_sx))
                    gy += (gyh - dot_gyh * yh) * inv_y + (ds_y * INV_DH) * yh
                    ds_x = df14 * (32.0 / ((s_in + 16.0) * (s_in + 16.0))) - df15 * (2.0 * s_y / (sy_plus_sx * sy_plus_sx))
                else:
                    ds_x = df14 * (32.0 / ((s_in + 16.0) * (s_in + 16.0)))

                dot_gxh = (tl.sum(gxh0 * xh0, axis=0) + tl.sum(gxh1 * xh1, axis=0)) * INV_2DH
                gn0 += (gxh0 - dot_gxh * xh0) * inv_in + (ds_x * INV_2DH) * xh0
                gn1 += (gxh1 - dot_gxh * xh1) * inv_in + (ds_x * INV_2DH) * xh1

            tl.store(GY_OUT + db + d, gy.to(GY_OUT.dtype.element_ty))
            tl.store(GX_IN + xb + 0 * DH + d, gn0.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 1 * DH + d, gn1.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")

        r_base = chunk_id.to(tl.int64) * (R * gnd) + rc_g
        tl.store(GRC_PART + r_base + 0 * gnd + 0 * DH + d, grc0_0)
        tl.store(GRC_PART + r_base + 0 * gnd + 1 * DH + d, grc0_1)
        if R == 3:
            tl.store(GRC_PART + r_base + 1 * gnd + 0 * DH + d, grc1_0)
            tl.store(GRC_PART + r_base + 1 * gnd + 1 * DH + d, grc1_1)
            tl.store(GRC_PART + r_base + 2 * gnd + 0 * DH + d, grc2_0)
            tl.store(GRC_PART + r_base + 2 * gnd + 1 * DH + d, grc2_1)


class ReversibleCLBS2Box:
    """Reusable backward ping-pong scratch box for reversible S=2."""

    def __init__(self):
        self.x_hat: Optional[torch.Tensor] = None
        self.scale: Optional[torch.Tensor] = None
        self.gx: Optional[torch.Tensor] = None
        self._x_hat_buf: Optional[list[torch.Tensor]] = None
        self._scale_buf: Optional[list[torch.Tensor]] = None
        self._gx_buf: Optional[list[torch.Tensor]] = None
        self._slot: int = 0

    def next_bwd_buffers(self, like_x_hat: torch.Tensor, like_scale: torch.Tensor, grad_dtype: torch.dtype):
        if self._x_hat_buf is None:
            self._x_hat_buf = [
                torch.empty(like_x_hat.shape, device=like_x_hat.device, dtype=torch.float32),
                torch.empty(like_x_hat.shape, device=like_x_hat.device, dtype=torch.float32),
            ]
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
        self.x_hat = self.scale = self.gx = None
        self._x_hat_buf = self._scale_buf = self._gx_buf = None


class _CLBS2SeedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0: torch.Tensor, rc0: torch.Tensor, groups: int, box: ReversibleCLBS2Box):
        B, T, D = x0.shape
        G, Dh = groups, D // groups
        x0g = x0.contiguous().view(B, T, G, Dh)
        x0f = x0g.float()
        ms0 = x0f.square().mean(dim=-1, keepdim=True) + 1e-6
        inv0 = torch.rsqrt(ms0)
        box.scale = (1.0 / inv0.squeeze(-1)).float().contiguous()
        box.x_hat = (x0f * inv0).to(torch.float16).unsqueeze(3).expand(B, T, G, 2, Dh).contiguous()
        box.gx = None
        coeff = rc0.float().sum(dim=-2)
        u0 = (coeff.unsqueeze(1).unsqueeze(1) * x0f.unsqueeze(0)).to(x0.dtype).contiguous()
        tok = torch.empty((), device=x0.device, dtype=torch.float32, requires_grad=x0.requires_grad)
        ctx.save_for_backward(x0g, rc0)
        ctx.box = box
        return u0, tok

    @staticmethod
    def backward(ctx, du0, _gtok):
        x0g, rc0 = ctx.saved_tensors
        box = ctx.box
        B, T, G, Dh = x0g.shape
        coeff = rc0.float().sum(dim=-2)
        dx0 = (coeff.unsqueeze(1).unsqueeze(1) * du0.float()).sum(dim=0)
        if box.gx is not None:
            dx0 = dx0 + box.gx.float().sum(dim=3)
        drc0 = (du0.float() * x0g.float().unsqueeze(0)).sum(dim=(1, 2)).unsqueeze(-2).expand_as(rc0).to(rc0.dtype).contiguous()
        box.clear()
        return dx0.to(x0g.dtype).reshape(B, T, G * Dh), drc0, None, None


class _CLBS2StepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
        box: ReversibleCLBS2Box, is_anchor: bool,
        eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ):
        x_hat_in, scale_in = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        has_sem = ctrl_sem is not None
        has_geo = w_geo is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        wgc = w_geo.contiguous() if has_geo else yc
        cdc = ctrl_sem.contiguous() if has_sem else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=yc.device, dtype=yc.dtype)
        ctrl_out = torch.empty((B, T, G, c_dim), device=yc.device, dtype=torch.float16)

        _clb_s2_step_fwd_kernel[(B * T * G,)](
            x_hat_in, scale_in, yc, p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            B * T * G, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=16,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_SEM=has_sem, HAS_GEO=has_geo,
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            num_warps=1,
        )
        box.x_hat = x_hat_out
        box.scale = scale_out
        ctx.save_for_backward(
            x_hat_out if is_anchor else None,
            scale_out if is_anchor else None,
            yc, ctrl_out, rcc, wgc if has_geo else None,
        )
        ctx.box = box
        ctx.is_anchor = is_anchor
        ctx.has_sem = has_sem
        ctx.has_geo = has_geo
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.use_rot = bool(use_rot)
        ctx.use_damp = use_damp
        ctx.p0_dtype = p_0.dtype
        ctx.rc_dtype = rc_next.dtype
        ctx.wg_dtype = w_geo.dtype if has_geo else yc.dtype
        ctx.cd_dtype = ctrl_sem.dtype if has_sem else yc.dtype
        tok_out = torch.empty((), device=yc.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        return u_out, tok_out

    @staticmethod
    def backward(ctx, du_out, _gtok_out):
        anchor_x, anchor_s, yc, ctrl_out, rcc, wgc = ctx.saved_tensors
        box = ctx.box
        x_hat_out, scale_out = (anchor_x, anchor_s) if ctx.is_anchor else (box.x_hat, box.scale)
        has_gx_out = box.gx is not None
        gx_out = box.gx if has_gx_out else x_hat_out

        B, T, G, _, Dh = x_hat_out.shape
        R = rcc.shape[0]
        c_dim = 5 + 2 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        x_hat_rec, scale_rec, gx_in = box.next_bwd_buffers(x_hat_out, scale_out, yc.dtype)
        gy = torch.empty_like(yc)
        dctrl_g = torch.empty((G, BT, c_dim), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctx.cd_dtype) if ctx.has_sem else dctrl_g
        feat_g = torch.empty((G, BT, 7), device=yc.device, dtype=torch.float32) if ctx.has_geo else dctrl_g
        grc_part = torch.empty((n_chunks, R, G, 2, Dh), device=yc.device, dtype=torch.float32)

        _clb_s2_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out, rcc, wgc if ctx.has_geo else yc,
            gx_out, du_out.contiguous(),
            x_hat_rec, scale_rec, gx_in, gy,
            dctrl_g, dctrl_sem, feat_g, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=16, CHUNK_T=chunk_t,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=ctx.eps_pos, EPS_NEG=ctx.eps_neg,
            HAS_GX_OUT=has_gx_out, HAS_SEM=ctx.has_sem, HAS_GEO=ctx.has_geo,
            USE_Y_FB=ctx.use_y_fb, USE_ROT=ctx.use_rot, USE_DAMP=ctx.use_damp,
            WRITE_REC=True, num_warps=1,
        )
        box.x_hat = x_hat_rec
        box.scale = scale_rec
        box.gx = gx_in

        d_p0 = dctrl_g[:, :, :5].sum(dim=1).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_wg = torch.bmm(feat_g.transpose(1, 2), dctrl_g).to(ctx.wg_dtype) if ctx.has_geo else None
        return _gtok_out, gy, d_p0, d_rc, d_wg, (dctrl_sem if ctx.has_sem else None), None, None, None, None, None, None


class _CLBS2DirectStepFn(torch.autograd.Function):
    """Stateless non-reversible S=2 step (save_x_in=True, AC & FSDP2 safe, zero FP32 X_HAT_REC writes)."""

    @staticmethod
    def forward(
        ctx, x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        has_sem = ctrl_sem is not None
        has_geo = w_geo is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        wgc = w_geo.contiguous() if has_geo else yc
        cdc = ctrl_sem.contiguous() if has_sem else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=yc.device, dtype=yc.dtype)
        ctrl_out = torch.empty((B, T, G, c_dim), device=yc.device, dtype=torch.float16)

        _clb_s2_step_fwd_kernel[(B * T * G,)](
            x_hat_in.contiguous(), scale_in.contiguous(), yc, p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            B * T * G, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=16,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_SEM=has_sem, HAS_GEO=has_geo,
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            num_warps=1,
        )
        # Note: x_hat_out/scale_out are shared with next layer's input (zero extra VRAM duplication)
        ctx.save_for_backward(x_hat_out, scale_out, yc, ctrl_out, rcc, wgc if has_geo else None)
        ctx.mark_non_differentiable(scale_out)
        ctx.has_sem = has_sem
        ctx.has_geo = has_geo
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.use_rot = bool(use_rot)
        ctx.use_damp = use_damp
        ctx.p0_dtype = p_0.dtype
        ctx.rc_dtype = rc_next.dtype
        ctx.wg_dtype = w_geo.dtype if has_geo else yc.dtype
        ctx.cd_dtype = ctrl_sem.dtype if has_sem else yc.dtype
        return x_hat_out, scale_out, u_out

    @staticmethod
    def backward(ctx, gx_out, _gscale_out, du_out):
        x_hat_out, scale_out, yc, ctrl_out, rcc, wgc = ctx.saved_tensors
        B, T, G, _, Dh = x_hat_out.shape
        R = rcc.shape[0]
        c_dim = 5 + 2 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        has_gx_out = gx_out is not None
        gx_in = torch.empty((B, T, G, 2, Dh), device=yc.device, dtype=x_hat_out.dtype)
        gy = torch.empty_like(yc)
        dctrl_g = torch.empty((G, BT, c_dim), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctx.cd_dtype) if ctx.has_sem else dctrl_g
        feat_g = torch.empty((G, BT, 7), device=yc.device, dtype=torch.float32) if ctx.has_geo else dctrl_g
        grc_part = torch.empty((n_chunks, R, G, 2, Dh), device=yc.device, dtype=torch.float32)

        _clb_s2_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out, rcc, wgc if ctx.has_geo else yc,
            gx_out.contiguous() if has_gx_out else x_hat_out, du_out.contiguous(),
            x_hat_out, scale_out, gx_in, gy,
            dctrl_g, dctrl_sem, feat_g, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=16, CHUNK_T=chunk_t,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=ctx.eps_pos, EPS_NEG=ctx.eps_neg,
            HAS_GX_OUT=has_gx_out, HAS_SEM=ctx.has_sem, HAS_GEO=ctx.has_geo,
            USE_Y_FB=ctx.use_y_fb, USE_ROT=ctx.use_rot, USE_DAMP=ctx.use_damp,
            WRITE_REC=False, num_warps=1,
        )
        d_p0 = dctrl_g[:, :, :5].sum(dim=1).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_wg = torch.bmm(feat_g.transpose(1, 2), dctrl_g).to(ctx.wg_dtype) if ctx.has_geo else None
        return gx_in, None, gy, d_p0, d_rc, d_wg, (dctrl_sem if ctx.has_sem else None), None, None, None, None


@torch.compiler.disable
def triton_clb_s2_seed(x0, rc0, groups: int, box: ReversibleCLBS2Box):
    return _CLBS2SeedFn.apply(x0, rc0, groups, box)


@torch.compiler.disable
def triton_clb_s2_step(
    tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
    box: ReversibleCLBS2Box, is_anchor: bool,
    eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
):
    return _CLBS2StepFn.apply(
        tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
        box, is_anchor, eps_pos, eps_neg, use_y_fb, use_rot,
    )


def triton_clb_s2_direct_step(
    x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
    eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
):
    return _CLBS2DirectStepFn.apply(
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        eps_pos, eps_neg, use_y_fb, use_rot,
    )
