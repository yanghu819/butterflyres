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
    from .kernels_s4 import _clb_seed_bwd_kernel, _clb_seed_fwd_kernel, _control_value, _use_gather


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
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_2DH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        GATHER: tl.constexpr = False,
        NARROW: tl.constexpr = False,
    ):
        """v2 Register-Hoisted CHUNK_T-Tiled S=2 Forward Kernel."""
        index_type: tl.constexpr = tl.int32 if NARROW else tl.int64
        pid = tl.program_id(0)
        g = (pid % G).to(index_type)
        chunk_id = pid // G
        t_start = chunk_id.to(index_type) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT.to(index_type))
        role_stride = BT_GDH.to(index_type)

        d = tl.arange(0, DH)
        c_idx = tl.arange(0, C_PAD)
        c_mask = c_idx < C_DIM
        gnd = G * (2 * DH)
        rc_g = g * (2 * DH)
        wb = g * (7 * C_DIM)
        pb = g * 5

        p0_vec = tl.load(P0 + pb + c_idx, mask=(c_idx < 5), other=0.0, eviction_policy="evict_last").to(tl.float32)
        rc0_0 = tl.load(Rc_NEXT + 0 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_1 = tl.load(Rc_NEXT + 0 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        if R == 3:
            rc1_0 = tl.load(Rc_NEXT + 1 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc1_1 = tl.load(Rc_NEXT + 1 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc2_0 = tl.load(Rc_NEXT + 2 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc2_1 = tl.load(Rc_NEXT + 2 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)

        if HAS_GEO:
            wg0 = tl.load(W_GEO + wb + 0 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg1 = tl.load(W_GEO + wb + 1 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg2 = tl.load(W_GEO + wb + 2 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg3 = tl.load(W_GEO + wb + 3 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg4 = tl.load(W_GEO + wb + 4 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg5 = tl.load(W_GEO + wb + 5 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg6 = tl.load(W_GEO + wb + 6 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g
            xb = bg * (2 * DH)
            db = bg * DH
            cb = bg * C_DIM

            s_in = tl.load(SCALE_IN + bg).to(tl.float32)
            xh0 = tl.load(X_HAT_IN + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(X_HAT_IN + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            y = tl.load(Y + db + d).to(tl.float32)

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
                ctrl += rc0 * wg2 + rc1 * wg3 + g01 * wg4 + f14 * wg5
                if USE_Y_FB:
                    ms_y = tl.sum(y * y, axis=0) * INV_DH + 0.01
                    inv_y = tl.rsqrt(ms_y)
                    s_y = 1.0 / inv_y
                    yh = y * inv_y
                    m0 = tl.sum(xh0 * yh, axis=0) * INV_DH
                    m1 = tl.sum(xh1 * yh, axis=0) * INV_DH
                    f15 = (s_y - s_in) / (s_y + s_in)
                    ctrl += m0 * wg0 + m1 * wg1 + f15 * wg6

            tot = ctrl + p0_vec
            tl.store(CTRL_OUT + cb + c_idx, tot.to(tl.float16), mask=c_mask)

            raw_t = _control_value(tot, c_idx, 0, GATHER)
            u0 = _control_value(tot, c_idx, 1, GATHER)
            u1 = _control_value(tot, c_idx, 2, GATHER)
            w0 = _control_value(tot, c_idx, 3, GATHER)
            w1 = _control_value(tot, c_idx, 4, GATHER)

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
            tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")

            dr00 = _control_value(tot, c_idx, 5, GATHER)
            dr01 = _control_value(tot, c_idx, 6, GATHER)
            tl.store(U_OUT + 0 * role_stride + db + d, ((rc0_0 + dr00) * n0 + (rc0_1 + dr01) * n1).to(U_OUT.dtype.element_ty))
            if R == 3:
                dr10 = _control_value(tot, c_idx, 7, GATHER)
                dr11 = _control_value(tot, c_idx, 8, GATHER)
                tl.store(U_OUT + 1 * role_stride + db + d, ((rc1_0 + dr10) * n0 + (rc1_1 + dr11) * n1).to(U_OUT.dtype.element_ty))
                dr20 = _control_value(tot, c_idx, 9, GATHER)
                dr21 = _control_value(tot, c_idx, 10, GATHER)
                tl.store(U_OUT + 2 * role_stride + db + d, ((rc2_0 + dr20) * n0 + (rc2_1 + dr21) * n1).to(U_OUT.dtype.element_ty))

    @triton.jit
    def _clb_s2_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, Y, CTRL_OUT,
        Rc_NEXT, W_GEO, GX_OUT, DU_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY_OUT,
        DCTRL_SEM, GP0_PART, GWG_PART, GRC_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_2DH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        HAS_GX_OUT: tl.constexpr, HAS_SEM: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        WRITE_REC: tl.constexpr,
        GATHER: tl.constexpr = False,
        NARROW: tl.constexpr = False,
    ):
        """v2 Register-Hoisted S=2 Backward Kernel (eliminates DCTRL_G, FEAT_G & bmm)."""
        index_type: tl.constexpr = tl.int32 if NARROW else tl.int64
        pid = tl.program_id(0)
        g = (pid % G).to(index_type)
        chunk_id = (pid // G).to(index_type)
        t_start = chunk_id * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT.to(index_type))
        role_stride = BT_GDH.to(index_type)

        d = tl.arange(0, DH)
        c_idx = tl.arange(0, C_PAD)
        c_mask = c_idx < C_DIM
        gnd = G * (2 * DH)
        rc_g = g * (2 * DH)
        wb = g * (7 * C_DIM)
        pb = g * 5

        rc0_0 = tl.load(Rc_NEXT + 0 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_1 = tl.load(Rc_NEXT + 0 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        grc0_0 = tl.zeros((DH,), dtype=tl.float32)
        grc0_1 = tl.zeros((DH,), dtype=tl.float32)
        if R == 3:
            rc1_0 = tl.load(Rc_NEXT + 1 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc1_1 = tl.load(Rc_NEXT + 1 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc2_0 = tl.load(Rc_NEXT + 2 * gnd + rc_g + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc2_1 = tl.load(Rc_NEXT + 2 * gnd + rc_g + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            grc1_0 = tl.zeros((DH,), dtype=tl.float32); grc1_1 = tl.zeros((DH,), dtype=tl.float32)
            grc2_0 = tl.zeros((DH,), dtype=tl.float32); grc2_1 = tl.zeros((DH,), dtype=tl.float32)

        gp0_acc = tl.zeros((C_PAD,), dtype=tl.float32)
        if HAS_GEO:
            if GATHER:
                # Pad the 7x7 geometric projection locally. The last row and column contribute zero.
                row = tl.arange(0, 8)[:, None]
                col = tl.arange(0, 8)[None, :]
                wmat = tl.load(W_GEO + wb + row * C_DIM + col, mask=(row < 7) & (col < C_DIM), other=0.0).to(tl.float32)
            else:
                wg0 = tl.load(W_GEO + wb + 0 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg1 = tl.load(W_GEO + wb + 1 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg2 = tl.load(W_GEO + wb + 2 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg3 = tl.load(W_GEO + wb + 3 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg4 = tl.load(W_GEO + wb + 4 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg5 = tl.load(W_GEO + wb + 5 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg6 = tl.load(W_GEO + wb + 6 * C_DIM + c_idx, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            gwg0 = tl.zeros((C_PAD,), dtype=tl.float32); gwg1 = tl.zeros((C_PAD,), dtype=tl.float32)
            gwg2 = tl.zeros((C_PAD,), dtype=tl.float32); gwg3 = tl.zeros((C_PAD,), dtype=tl.float32)
            gwg4 = tl.zeros((C_PAD,), dtype=tl.float32); gwg5 = tl.zeros((C_PAD,), dtype=tl.float32)
            gwg6 = tl.zeros((C_PAD,), dtype=tl.float32)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g
            xb = bg * (2 * DH)
            db = bg * DH
            cb = bg * C_DIM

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

            du0 = tl.load(DU_OUT + 0 * role_stride + db + d).to(tl.float32)
            dr00 = _control_value(tot, c_idx, 5, GATHER)
            dr01 = _control_value(tot, c_idx, 6, GATHER)
            gn0 += (rc0_0 + dr00) * du0
            gn1 += (rc0_1 + dr01) * du0
            grc0_0 += du0 * r0; grc0_1 += du0 * r1
            gdr00 = tl.sum(du0 * r0, axis=0); gdr01 = tl.sum(du0 * r1, axis=0)

            gdr10 = 0.0; gdr11 = 0.0; gdr20 = 0.0; gdr21 = 0.0
            if R == 3:
                du1 = tl.load(DU_OUT + 1 * role_stride + db + d).to(tl.float32)
                dr10 = _control_value(tot, c_idx, 7, GATHER)
                dr11 = _control_value(tot, c_idx, 8, GATHER)
                gn0 += (rc1_0 + dr10) * du1
                gn1 += (rc1_1 + dr11) * du1
                grc1_0 += du1 * r0; grc1_1 += du1 * r1
                gdr10 = tl.sum(du1 * r0, axis=0); gdr11 = tl.sum(du1 * r1, axis=0)

                du2 = tl.load(DU_OUT + 2 * role_stride + db + d).to(tl.float32)
                dr20 = _control_value(tot, c_idx, 9, GATHER)
                dr21 = _control_value(tot, c_idx, 10, GATHER)
                gn0 += (rc2_0 + dr20) * du2
                gn1 += (rc2_1 + dr21) * du2
                grc2_0 += du2 * r0; grc2_1 += du2 * r1
                gdr20 = tl.sum(du2 * r0, axis=0); gdr21 = tl.sum(du2 * r1, axis=0)

            y = tl.load(Y + db + d).to(tl.float32)
            raw_t = _control_value(tot, c_idx, 0, GATHER)
            u0 = _control_value(tot, c_idx, 1, GATHER)
            u1 = _control_value(tot, c_idx, 2, GATHER)
            w0 = _control_value(tot, c_idx, 3, GATHER)
            w1 = _control_value(tot, c_idx, 4, GATHER)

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

            gp0_acc += dctrl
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
                gwg2 += rc0 * dctrl; gwg3 += rc1 * dctrl; gwg4 += g01 * dctrl; gwg5 += f14 * dctrl
                if USE_Y_FB:
                    ms_y = tl.sum(y * y, axis=0) * INV_DH + 0.01
                    inv_y = tl.rsqrt(ms_y)
                    s_y = 1.0 / inv_y
                    yh = y * inv_y
                    m0 = tl.sum(xh0 * yh, axis=0) * INV_DH
                    m1 = tl.sum(xh1 * yh, axis=0) * INV_DH
                    f15 = (s_y - s_in) / (s_y + s_in)
                    gwg0 += m0 * dctrl; gwg1 += m1 * dctrl; gwg6 += f15 * dctrl
                else:
                    inv_y = 0.0; s_y = 0.0; yh = tl.zeros((DH,), dtype=tl.float32)

                if GATHER:
                    dphi = tl.sum(wmat * dctrl[None, :], axis=1)
                    dm0 = _control_value(dphi, c_idx, 0, True)
                    dm1 = _control_value(dphi, c_idx, 1, True)
                    drc0 = _control_value(dphi, c_idx, 2, True)
                    drc1 = _control_value(dphi, c_idx, 3, True)
                    dg01 = _control_value(dphi, c_idx, 4, True)
                    df14 = _control_value(dphi, c_idx, 5, True)
                    df15 = _control_value(dphi, c_idx, 6, True)
                else:
                    dm0 = tl.sum(dctrl * wg0, axis=0)
                    dm1 = tl.sum(dctrl * wg1, axis=0)
                    drc0 = tl.sum(dctrl * wg2, axis=0)
                    drc1 = tl.sum(dctrl * wg3, axis=0)
                    dg01 = tl.sum(dctrl * wg4, axis=0)
                    df14 = tl.sum(dctrl * wg5, axis=0)
                    df15 = tl.sum(dctrl * wg6, axis=0)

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

        tl.store(GP0_PART + chunk_id * (G * 5) + pb + c_idx, gp0_acc, mask=(c_idx < 5))
        if HAS_GEO:
            gb = chunk_id * (G * 7 * C_DIM) + wb
            tl.store(GWG_PART + gb + 0 * C_DIM + c_idx, gwg0, mask=c_mask)
            tl.store(GWG_PART + gb + 1 * C_DIM + c_idx, gwg1, mask=c_mask)
            tl.store(GWG_PART + gb + 2 * C_DIM + c_idx, gwg2, mask=c_mask)
            tl.store(GWG_PART + gb + 3 * C_DIM + c_idx, gwg3, mask=c_mask)
            tl.store(GWG_PART + gb + 4 * C_DIM + c_idx, gwg4, mask=c_mask)
            tl.store(GWG_PART + gb + 5 * C_DIM + c_idx, gwg5, mask=c_mask)
            tl.store(GWG_PART + gb + 6 * C_DIM + c_idx, gwg6, mask=c_mask)

        r_base = chunk_id * (R * gnd) + rc_g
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
        R = rc0.shape[0]
        BT = B * T
        x0c = x0.contiguous()
        rc0c = rc0.contiguous()
        x_hat = torch.empty((B, T, G, 2, Dh), device=x0c.device, dtype=torch.float16)
        scale = torch.empty((B, T, G), device=x0c.device, dtype=torch.float32)
        u0 = torch.empty((R, B, T, G, Dh), device=x0c.device, dtype=x0c.dtype)
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_seed_fwd_kernel[(n_chunks * G,)](
            x0c, rc0c, x_hat, scale, u0, BT, BT * G * Dh,
            G=G, S=2, DH=Dh, R=R, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, num_warps=1,
        )
        box.x_hat = x_hat
        box.scale = scale
        box.gx = None
        tok = torch.empty((), device=x0c.device, dtype=torch.float32, requires_grad=x0.requires_grad)
        ctx.save_for_backward(x0c, rc0c)
        ctx.box = box
        ctx.G = G
        ctx.rc0_dtype = rc0.dtype
        return u0, tok

    @staticmethod
    def backward(ctx, du0, _gtok):
        x0c, rc0c = ctx.saved_tensors
        box = ctx.box
        B, T, D = x0c.shape
        G = ctx.G
        Dh = D // G
        R = rc0c.shape[0]
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        has_gx = box.gx is not None
        dx0 = torch.empty_like(x0c)
        grc_part = torch.empty((n_chunks, R, G, Dh), device=x0c.device, dtype=torch.float32)
        _clb_seed_bwd_kernel[(n_chunks * G,)](
            x0c, rc0c, du0.contiguous(),
            box.gx.contiguous() if has_gx else x0c,
            dx0, grc_part,
            BT, BT * G * Dh,
            G=G, S=2, DH=Dh, R=R, CHUNK_T=chunk_t, HAS_GX=has_gx, num_warps=1,
        )
        drc0 = grc_part.sum(dim=0).unsqueeze(-2).expand(R, G, 2, Dh).to(ctx.rc0_dtype).contiguous()
        box.clear()
        return dx0, drc0, None, None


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
        BT = B * T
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

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_s2_step_fwd_kernel[(n_chunks * G,)](
            x_hat_in, scale_in, yc, p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=16, CHUNK_T=chunk_t,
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
        gp0_part = torch.empty((n_chunks, G, 5), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctx.cd_dtype) if ctx.has_sem else gp0_part
        gwg_part = torch.empty((n_chunks, G, 7, c_dim), device=yc.device, dtype=torch.float32) if ctx.has_geo else gp0_part
        grc_part = torch.empty((n_chunks, R, G, 2, Dh), device=yc.device, dtype=torch.float32)

        _clb_s2_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out, rcc, wgc if ctx.has_geo else yc,
            gx_out, du_out.contiguous(),
            x_hat_rec, scale_rec, gx_in, gy,
            dctrl_sem, gp0_part, gwg_part, grc_part,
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

        d_p0 = gp0_part.sum(dim=0).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_wg = gwg_part.sum(dim=0).to(ctx.wg_dtype) if ctx.has_geo else None
        return _gtok_out, gy, d_p0, d_rc, d_wg, (dctrl_sem if ctx.has_sem else None), None, None, None, None, None, None


def _s2_launch_options(bt: int, groups: int, dh: int, roles: int) -> tuple[bool, bool]:
    # With one role, the largest per-group spans are the two streams and
    # the 7x7 geometry gradient. There are at most bt partial gradients.
    gather = _use_gather(roles)
    narrow = gather and bt * groups * max(2 * dh, 7 * 7) < 2**31
    return gather, narrow


if HAS_TRITON and not hasattr(getattr(torch.ops, "clean_clb", None), "s2_direct_step"):
    @torch.library.custom_op("clean_clb::s2_direct_step", mutates_args=())
    def _clb_s2_direct_step_op(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        w_geo: Optional[torch.Tensor], ctrl_sem: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        BT = B * T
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

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        gather, narrow = _s2_launch_options(BT, G, Dh, R)
        _clb_s2_step_fwd_kernel[(n_chunks * G,)](
            x_hat_in.contiguous(), scale_in.contiguous(), yc, p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=8 if gather else 16, CHUNK_T=chunk_t,
            GATHER=gather, NARROW=narrow,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_SEM=has_sem, HAS_GEO=has_geo,
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            num_warps=1,
        )
        return x_hat_out, scale_out, u_out, ctrl_out

    @_clb_s2_direct_step_op.register_fake
    def _clb_s2_direct_step_fake(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        w_geo: Optional[torch.Tensor], ctrl_sem: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        return (
            torch.empty_like(x_hat_in),
            torch.empty_like(scale_in),
            y.new_empty((R, B, T, G, Dh)),
            y.new_empty((B, T, G, c_dim), dtype=torch.float16),
        )

    @torch.library.custom_op("clean_clb::s2_direct_step_bwd", mutates_args=())
    def _clb_s2_direct_step_bwd_op(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor, ctrl_out: torch.Tensor,
        rc_next: torch.Tensor, w_geo: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        has_sem: bool, eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _, Dh = x_hat_out.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        yc = y.contiguous()
        rcc = rc_next.contiguous()
        has_geo = w_geo is not None
        has_gx_out = gx_out is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        gx_in = torch.empty((B, T, G, 2, Dh), device=yc.device, dtype=x_hat_out.dtype)
        gy = torch.empty_like(yc)
        gp0_part = torch.empty((n_chunks, G, 5), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=yc.dtype) if has_sem else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        gwg_part = torch.empty((n_chunks, G, 7, c_dim), device=yc.device, dtype=torch.float32) if has_geo else gp0_part
        grc_part = torch.empty((n_chunks, R, G, 2, Dh), device=yc.device, dtype=torch.float32)

        gather, narrow = _s2_launch_options(BT, G, Dh, R)
        _clb_s2_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out.contiguous(), scale_out.contiguous(), yc, ctrl_out.contiguous(),
            rcc, w_geo.contiguous() if has_geo else yc,
            gx_out.contiguous() if has_gx_out else x_hat_out, du_out.contiguous(),
            x_hat_out, scale_out, gx_in, gy,
            dctrl_sem if has_sem else gp0_part, gp0_part, gwg_part, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=8 if gather else 16, CHUNK_T=chunk_t,
            GATHER=gather, NARROW=narrow,
            INV_2DH=1.0 / (2 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
            HAS_GX_OUT=has_gx_out, HAS_SEM=bool(has_sem), HAS_GEO=has_geo,
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            WRITE_REC=False, num_warps=1,
        )
        d_p0 = gp0_part.sum(dim=0)
        d_rc = grc_part.sum(dim=0).to(rc_next.dtype)
        d_wg = gwg_part.sum(dim=0).to(w_geo.dtype) if has_geo else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        return gx_in.view_as(x_hat_out), gy, d_p0, d_rc, d_wg, dctrl_sem

    @_clb_s2_direct_step_bwd_op.register_fake
    def _clb_s2_direct_step_bwd_fake(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor, ctrl_out: torch.Tensor,
        rc_next: torch.Tensor, w_geo: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        has_sem: bool, eps_pos: float, eps_neg: float, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_out.shape
        R = rc_next.shape[0]
        c_dim = 5 + 2 * R
        d_wg = torch.empty_like(w_geo, memory_format=torch.contiguous_format) if w_geo is not None else y.new_empty((0,))
        d_sem = y.new_empty((B, T, G, c_dim)) if has_sem else y.new_empty((0,))
        return (
            torch.empty_like(x_hat_out, memory_format=torch.contiguous_format),
            torch.empty_like(y, memory_format=torch.contiguous_format),
            y.new_empty((G, 5), dtype=torch.float32),
            torch.empty_like(rc_next, memory_format=torch.contiguous_format),
            d_wg,
            d_sem,
        )

    def _clb_s2_direct_setup(ctx, inputs, output):
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem, eps_pos, eps_neg, use_y_fb, use_rot = inputs
        x_hat_out, scale_out, _u_out, ctrl_out = output
        ctx.save_for_backward(x_hat_out, scale_out, y, ctrl_out, rc_next, w_geo)
        ctx.has_sem = ctrl_sem is not None
        ctx.has_geo = w_geo is not None
        ctx.p0_dtype = p_0.dtype
        ctx.cd_dtype = ctrl_sem.dtype if ctrl_sem is not None else y.dtype
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.use_rot = bool(use_rot)

    def _clb_s2_direct_bwd(ctx, gx_out, _gscale_out, du_out, _gctrl_out):
        x_hat_out, scale_out, y, ctrl_out, rc_next, w_geo = ctx.saved_tensors
        if du_out is None:
            B, T, G, _, Dh = x_hat_out.shape
            du_out = torch.zeros((rc_next.shape[0], B, T, G, Dh), device=y.device, dtype=y.dtype)
        gx_in, gy, d_p0, d_rc, d_wg, d_sem = torch.ops.clean_clb.s2_direct_step_bwd(
            x_hat_out, scale_out, y, ctrl_out, rc_next, w_geo, gx_out, du_out,
            ctx.has_sem, ctx.eps_pos, ctx.eps_neg, ctx.use_y_fb, ctx.use_rot,
        )
        return (
            gx_in, None, gy,
            d_p0.to(ctx.p0_dtype), d_rc,
            d_wg if ctx.has_geo else None,
            d_sem.to(ctx.cd_dtype) if ctx.has_sem else None,
            None, None, None, None,
        )

    _clb_s2_direct_step_op.register_autograd(_clb_s2_direct_bwd, setup_context=_clb_s2_direct_setup)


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
    x_hat_out, scale_out, u_out, _ctrl_out = torch.ops.clean_clb.s2_direct_step(
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        float(eps_pos), float(eps_neg), bool(use_y_fb), bool(use_rot),
    )
    return x_hat_out, scale_out, u_out
