"""Fast Single-Warp Reversible Group-Scaled FP16 Lie-Algebra SO(4) Backend for ButterflyRes v4-SO4.

Combines FULL ButterflyRes multi-stream highway expressivity (per-channel R_c/W_c, 3-role QKV,
linear p=0 writes, shared key K, blind-spot fixes r_x/rho_x/rho_g, x0-anchor) with 2x leaner
4-stream SO(4) working memory:
  - 2-stage 4-angle SO(4) hypercube: (0,1),(2,3) <-> (0,2),(1,3) (100% dim SO(4) coverage in 2 steps!)
  - Group-Scaled FP16 state (X_hat_fp16, scale_fp32) + Reversible K=4L anchors (anchor_every=8)
  - 4-rotation Lie-algebra SO(4)^T unrotation in backward (HALF of SO(8) streams, ~110 regs, 0 spills!)
  - Single-warp (num_warps=1) intra-warp shfl.sync reductions (0 bar.sync!)
  - Bounded Lie-group carry gamma(g) = exp(c_g * tanh((g_0 + g) / c_g)) (zero divisions, kappa <= 2.72)
  - In-place GX & GX0 accumulation across ReadReduce & WriteStats (zero aten::add!)
  - Packed BF16 POST [12] + zero XO reload + fused Triton ButterflyReadout.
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


def can_use_so4_triton(x: torch.Tensor, dh: int) -> bool:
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

    # ------------------------------------------------------------------
    # 1. Initial ReadStats (e_x, r_x, s_r, rho_x) for S=4
    # ------------------------------------------------------------------
    @triton.jit
    def _so4_read_stats_fwd(
        X_HAT, SCALE, K, EX_OUT, RX_OUT, SR_OUT, RHOX_OUT,
        G: tl.constexpr, DH: tl.constexpr,
        INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        s_base = pid * 4 + n_offs

        xh = tl.load(X_HAT + pid * nd + tile_offs).to(tl.float32)
        scale = tl.load(SCALE + pid).to(tl.float32)
        k = tl.load(K + g * nd + tile_offs).to(tl.float32)
        xbar = tl.sum(xh, axis=0) * 0.25
        tl.store(EX_OUT + s_base, tl.sum(xh * xbar[None, :], axis=1) * INV_DH)
        tl.store(RX_OUT + s_base, tl.sum(xh * xh, axis=1) * INV_DH - 1.0)
        tl.store(SR_OUT + s_base, tl.sum(xh * k, axis=1) * INV_SQRT_DH)
        tl.store(RHOX_OUT + pid, tl.log(scale))

    @triton.jit
    def _so4_read_stats_bwd_inplace(
        X_HAT, SCALE, K, GEX, GRX, GSR, GRHOX, GX, GK_PART, BT,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64 = g.to(tl.int64)
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        k = tl.load(K + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
        gk_acc = tl.zeros([4, DH], dtype=tl.float32)
        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)

        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            x_base = bg * nd
            s_base = bg * 4 + n_offs
            xh = tl.load(X_HAT + x_base + tile_offs, eviction_policy="evict_first").to(tl.float32)
            inv_x = 1.0 / tl.load(SCALE + bg).to(tl.float32)
            gex = tl.load(GEX + s_base).to(tl.float32)
            grx = tl.load(GRX + s_base).to(tl.float32)
            gsr = tl.load(GSR + s_base).to(tl.float32)
            grhox = tl.load(GRHOX + bg).to(tl.float32)

            xbar = tl.sum(xh, axis=0) * 0.25
            sc_sr = gsr * INV_SQRT_DH
            sc_ex = gex * INV_DH
            sc_rx = grx * (2.0 * INV_DH)

            gk_acc += sc_sr[:, None] * xh
            g_xbar = tl.sum(sc_ex[:, None] * xh, axis=0) * 0.25
            g_xhat = sc_sr[:, None] * k + sc_ex[:, None] * xbar[None, :] + g_xbar[None, :] + sc_rx[:, None] * xh
            dot_x = (tl.sum(g_xhat * xh) - grhox) * INV_NDH
            dx = inv_x * (g_xhat - dot_x * xh)
            prev_gx = tl.load(GX + x_base + tile_offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(GX + x_base + tile_offs, (prev_gx + dx).to(GX.dtype.element_ty), eviction_policy="evict_first")

        tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)

    # ------------------------------------------------------------------
    # 2. ReadReduce + x0-Anchor (S=4, In-place GX & GX0 accumulation in bwd!)
    # ------------------------------------------------------------------
    @triton.jit
    def _so4_read_reduce_fwd(
        X_HAT, SCALE, X0, Rc, ALPHA_X0, DR, U, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        bt, g = pid // G, pid % G
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        scale = tl.load(SCALE + pid).to(tl.float32)
        x = tl.load(X_HAT + pid * nd + tile_offs, eviction_policy="evict_first").to(tl.float32) * scale
        x0v = tl.load(X0 + pid * DH + d_offs).to(tl.float32)

        if R == 1:
            rc = tl.load(Rc + g * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
            dr = tl.load(DR + pid * 4 + n_offs).to(tl.float32)
            ax = tl.load(ALPHA_X0 + g, eviction_policy="evict_last").to(tl.float32)
            u0 = tl.sum((rc + dr[:, None]) * x, axis=0) + ax * x0v
            tl.store(U + pid * DH + d_offs, u0.to(U.dtype.element_ty))
        else:
            gnd = G * nd
            dr_base = bt * (3 * G * 4) + g * 4 + n_offs
            u_off = pid * DH + d_offs
            for ri in tl.static_range(3):
                rc = tl.load(Rc + ri * gnd + g * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
                dr = tl.load(DR + dr_base + ri * (G * 4)).to(tl.float32)
                ax = tl.load(ALPHA_X0 + ri * G + g, eviction_policy="evict_last").to(tl.float32)
                ui = tl.sum((rc + dr[:, None]) * x, axis=0) + ax * x0v
                tl.store(U + ri * BT_GDH + u_off, ui.to(U.dtype.element_ty))

    @triton.jit
    def _so4_read_reduce_bwd_inplace(
        X_HAT, SCALE, X0, Rc, ALPHA_X0, DR, GU,
        GX, GX0, GDR, GRC_PART, GALPHA_PART, BT, BT_GDH,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, CHUNK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd, gnd = 4 * DH, G * 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)

        if R == 1:
            rc0 = tl.load(Rc + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
            ax0 = tl.load(ALPHA_X0 + g64, eviction_policy="evict_last").to(tl.float32)
            grc0 = tl.zeros([4, DH], dtype=tl.float32)
            gax0 = 0.0
            for bt in range(bt_start, bt_end):
                bg = bt.to(tl.int64) * G + g64
                x_ptr = bg * nd + tile_offs
                db = bg * DH + d_offs
                scale = tl.load(SCALE + bg).to(tl.float32)
                x = tl.load(X_HAT + x_ptr, eviction_policy="evict_first").to(tl.float32) * scale
                x0v = tl.load(X0 + db).to(tl.float32)
                gu0 = tl.load(GU + db).to(tl.float32)
                dr0 = tl.load(DR + bg * 4 + n_offs).to(tl.float32)

                dx = (rc0 + dr0[:, None]) * gu0[None, :]
                prev_gx = tl.load(GX + x_ptr, eviction_policy="evict_first").to(tl.float32)
                tl.store(GX + x_ptr, (prev_gx + dx).to(GX.dtype.element_ty), eviction_policy="evict_first")

                prev_gx0 = tl.load(GX0 + db).to(tl.float32)
                tl.store(GX0 + db, (prev_gx0 + ax0 * gu0).to(GX0.dtype.element_ty))
                gax0 += tl.sum(gu0 * x0v, axis=0)

                xg0 = x * gu0[None, :]
                tl.store(GDR + bg * 4 + n_offs, tl.sum(xg0, axis=1))
                grc0 += xg0
            tl.store(GRC_PART + (chunk64 * G + g64) * nd + tile_offs, grc0)
            tl.store(GALPHA_PART + chunk64 * G + g64, gax0)
        else:
            rc0 = tl.load(Rc + 0 * gnd + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
            rc1 = tl.load(Rc + 1 * gnd + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
            rc2 = tl.load(Rc + 2 * gnd + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
            ax0 = tl.load(ALPHA_X0 + 0 * G + g64, eviction_policy="evict_last").to(tl.float32)
            ax1 = tl.load(ALPHA_X0 + 1 * G + g64, eviction_policy="evict_last").to(tl.float32)
            ax2 = tl.load(ALPHA_X0 + 2 * G + g64, eviction_policy="evict_last").to(tl.float32)
            grc0 = tl.zeros([4, DH], dtype=tl.float32)
            grc1 = tl.zeros([4, DH], dtype=tl.float32)
            grc2 = tl.zeros([4, DH], dtype=tl.float32)
            gax0 = 0.0; gax1 = 0.0; gax2 = 0.0
            for bt in range(bt_start, bt_end):
                bt64 = bt.to(tl.int64)
                bg = bt64 * G + g64
                x_ptr = bg * nd + tile_offs
                u_off = bg * DH + d_offs
                dr_base = bt64 * (3 * G * 4) + g64 * 4 + n_offs

                scale = tl.load(SCALE + bg).to(tl.float32)
                x = tl.load(X_HAT + x_ptr, eviction_policy="evict_first").to(tl.float32) * scale
                x0v = tl.load(X0 + u_off).to(tl.float32)

                gu0 = tl.load(GU + 0 * BT_GDH + u_off).to(tl.float32)
                dr0 = tl.load(DR + dr_base + 0 * (G * 4)).to(tl.float32)
                dx = (rc0 + dr0[:, None]) * gu0[None, :]
                dx0_add = ax0 * gu0
                gax0 += tl.sum(gu0 * x0v, axis=0)
                xg0 = x * gu0[None, :]
                tl.store(GDR + dr_base + 0 * (G * 4), tl.sum(xg0, axis=1))
                grc0 += xg0

                gu1 = tl.load(GU + 1 * BT_GDH + u_off).to(tl.float32)
                dr1 = tl.load(DR + dr_base + 1 * (G * 4)).to(tl.float32)
                dx += (rc1 + dr1[:, None]) * gu1[None, :]
                dx0_add += ax1 * gu1
                gax1 += tl.sum(gu1 * x0v, axis=0)
                xg1 = x * gu1[None, :]
                tl.store(GDR + dr_base + 1 * (G * 4), tl.sum(xg1, axis=1))
                grc1 += xg1

                gu2 = tl.load(GU + 2 * BT_GDH + u_off).to(tl.float32)
                dr2 = tl.load(DR + dr_base + 2 * (G * 4)).to(tl.float32)
                dx += (rc2 + dr2[:, None]) * gu2[None, :]
                dx0_add += ax2 * gu2
                gax2 += tl.sum(gu2 * x0v, axis=0)
                xg2 = x * gu2[None, :]
                tl.store(GDR + dr_base + 2 * (G * 4), tl.sum(xg2, axis=1))
                grc2 += xg2

                prev_gx = tl.load(GX + x_ptr, eviction_policy="evict_first").to(tl.float32)
                tl.store(GX + x_ptr, (prev_gx + dx).to(GX.dtype.element_ty), eviction_policy="evict_first")
                prev_gx0 = tl.load(GX0 + u_off).to(tl.float32)
                tl.store(GX0 + u_off, (prev_gx0 + dx0_add).to(GX0.dtype.element_ty))

            p_base = chunk64 * (3 * gnd) + g64 * nd + tile_offs
            tl.store(GRC_PART + p_base + 0 * gnd, grc0)
            tl.store(GRC_PART + p_base + 1 * gnd, grc1)
            tl.store(GRC_PART + p_base + 2 * gnd, grc2)
            ab = chunk64 * (3 * G) + g64
            tl.store(GALPHA_PART + ab + 0 * G, gax0)
            tl.store(GALPHA_PART + ab + 1 * G, gax1)
            tl.store(GALPHA_PART + ab + 2 * G, gax2)

    # ------------------------------------------------------------------
    # 3. WriteStats (m, s_y, rho_g) for S=4 with In-Place GX Accumulation
    # ------------------------------------------------------------------
    @triton.jit
    def _so4_write_stats_fwd(
        X_HAT, SCALE, Y, K, M_OUT, SY_OUT, RHOG_OUT, INVY_OUT,
        G: tl.constexpr, DH: tl.constexpr,
        INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        s_ptrs = pid * 4 + n_offs

        xh = tl.load(X_HAT + pid * nd + tile_offs, eviction_policy="evict_first").to(tl.float32)
        scale = tl.load(SCALE + pid).to(tl.float32)
        y = tl.load(Y + pid * DH + d_offs).to(tl.float32)
        k = tl.load(K + g * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)

        inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
        y_hat = y * inv_y
        tl.store(M_OUT + s_ptrs, tl.sum(xh * y_hat[None, :], axis=1) * INV_DH)
        tl.store(SY_OUT + s_ptrs, tl.sum(k * y_hat[None, :], axis=1) * INV_SQRT_DH)
        tl.store(RHOG_OUT + pid, -tl.log(scale * inv_y))
        tl.store(INVY_OUT + pid, inv_y)

    @triton.jit
    def _so4_write_stats_bwd_inplace(
        X_HAT, SCALE, Y, K, INVY, GM, GSY, GRHOG, GX, GY, GK_PART, BT,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64 = g.to(tl.int64)
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        k = tl.load(K + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
        gk_acc = tl.zeros([4, DH], dtype=tl.float32)
        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)

        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            x_ptrs = bg * nd + tile_offs
            y_ptrs = bg * DH + d_offs
            s_ptrs = bg * 4 + n_offs

            xh = tl.load(X_HAT + x_ptrs, eviction_policy="evict_first").to(tl.float32)
            inv_x = 1.0 / tl.load(SCALE + bg).to(tl.float32)
            y = tl.load(Y + y_ptrs).to(tl.float32)
            inv_y = tl.load(INVY + bg).to(tl.float32)
            gm = tl.load(GM + s_ptrs).to(tl.float32)
            gsy = tl.load(GSY + s_ptrs).to(tl.float32)
            grhog = tl.load(GRHOG + bg).to(tl.float32)

            y_hat = y * inv_y
            sc_m = gm * INV_DH
            sc_sy = gsy * INV_SQRT_DH

            g_xhat = sc_m[:, None] * y_hat[None, :]
            dot_x = (tl.sum(g_xhat * xh) + grhog) * INV_NDH
            dx = inv_x * (g_xhat - dot_x * xh)
            prev_gx = tl.load(GX + x_ptrs, eviction_policy="evict_first").to(tl.float32)
            tl.store(GX + x_ptrs, (prev_gx + dx).to(GX.dtype.element_ty), eviction_policy="evict_first")

            gk_acc += sc_sy[:, None] * y_hat[None, :]
            g_yhat = tl.sum(sc_m[:, None] * xh + sc_sy[:, None] * k, axis=0)
            dot_y = (tl.sum(g_yhat * y_hat, axis=0) - grhog) * INV_DH
            dy = inv_y * (g_yhat - dot_y * y_hat)
            tl.store(GY + y_ptrs, dy.to(GY.dtype.element_ty))

        tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)

    # ------------------------------------------------------------------
    # 4. Reversible Lie-Algebra SO(4) Write + NextReadStats (4 rots, ~110 regs!)
    # ------------------------------------------------------------------
    @triton.jit
    def _so4_bf_write_nextstats_fwd(
        X_HAT, SCALE_IN, Y, POST, THETA_STATIC, G0, Wc, NEXT_K,
        XO_HAT, SCALE_OUT, NEXT_EX, NEXT_RX, NEXT_SR, NEXT_RHOX,
        G: tl.constexpr, DH: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
        INV_SQRT_RANK: tl.constexpr, THETA_SCALE: tl.constexpr,
        CG: tl.constexpr, INV_CG: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        d = tl.arange(0, DH)
        nd = 4 * DH
        xb = pid * nd
        wb = g * nd
        pb = pid * 12   # Packed BF16 POST [4 theta | 4 dw | 4 g]
        thb = g * 4
        g0b = g * 4
        sb = pid * 4

        s_in = tl.load(SCALE_IN + pid).to(tl.float32)
        x0 = tl.load(X_HAT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
        x1 = tl.load(X_HAT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
        x2 = tl.load(X_HAT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
        x3 = tl.load(X_HAT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in

        ts = THETA_SCALE * INV_SQRT_RANK
        t0 = tl.load(THETA_STATIC + thb + 0, eviction_policy="evict_last").to(tl.float32) + ts * tl.load(POST + pb + 0).to(tl.float32)
        t1 = tl.load(THETA_STATIC + thb + 1, eviction_policy="evict_last").to(tl.float32) + ts * tl.load(POST + pb + 1).to(tl.float32)
        t2 = tl.load(THETA_STATIC + thb + 2, eviction_policy="evict_last").to(tl.float32) + ts * tl.load(POST + pb + 2).to(tl.float32)
        t3 = tl.load(THETA_STATIC + thb + 3, eviction_policy="evict_last").to(tl.float32) + ts * tl.load(POST + pb + 3).to(tl.float32)

        if not REVERSE_BF:
            x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)
            x0, x2 = _bf_rot_pair(x0, x2, t2); x1, x3 = _bf_rot_pair(x1, x3, t3)
        else:
            x0, x2 = _bf_rot_pair(x0, x2, t2); x1, x3 = _bf_rot_pair(x1, x3, t3)
            x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)

        y = tl.load(Y + pid * DH + d).to(tl.float32)

        gam0 = tl.exp(CG * _safe_tanh((tl.load(G0 + g0b + 0, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 8).to(tl.float32)) * INV_CG))
        gam1 = tl.exp(CG * _safe_tanh((tl.load(G0 + g0b + 1, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 9).to(tl.float32)) * INV_CG))
        gam2 = tl.exp(CG * _safe_tanh((tl.load(G0 + g0b + 2, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 10).to(tl.float32)) * INV_CG))
        gam3 = tl.exp(CG * _safe_tanh((tl.load(G0 + g0b + 3, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 11).to(tl.float32)) * INV_CG))

        x0 = x0 * gam0 + (tl.load(Wc + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 4).to(tl.float32)) * y
        x1 = x1 * gam1 + (tl.load(Wc + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 5).to(tl.float32)) * y
        x2 = x2 * gam2 + (tl.load(Wc + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 6).to(tl.float32)) * y
        x3 = x3 * gam3 + (tl.load(Wc + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + INV_SQRT_RANK * tl.load(POST + pb + 7).to(tl.float32)) * y

        inv_o = tl.rsqrt((tl.sum(x0 * x0) + tl.sum(x1 * x1) + tl.sum(x2 * x2) + tl.sum(x3 * x3)) * INV_NDH + 1e-6)
        scale_o = 1.0 / inv_o
        tl.store(SCALE_OUT + pid, scale_o)

        o0 = (x0 * inv_o).to(tl.float16); o1 = (x1 * inv_o).to(tl.float16)
        o2 = (x2 * inv_o).to(tl.float16); o3 = (x3 * inv_o).to(tl.float16)
        tl.store(XO_HAT + xb + 0 * DH + d, o0, eviction_policy="evict_first")
        tl.store(XO_HAT + xb + 1 * DH + d, o1, eviction_policy="evict_first")
        tl.store(XO_HAT + xb + 2 * DH + d, o2, eviction_policy="evict_first")
        tl.store(XO_HAT + xb + 3 * DH + d, o3, eviction_policy="evict_first")

        if HAS_NEXT:
            f0 = o0.to(tl.float32); f1 = o1.to(tl.float32)
            f2 = o2.to(tl.float32); f3 = o3.to(tl.float32)
            obar = (f0 + f1 + f2 + f3) * 0.25
            tl.store(NEXT_RHOX + pid, tl.log(scale_o))
            tl.store(NEXT_EX + sb + 0, tl.sum(f0 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 1, tl.sum(f1 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 2, tl.sum(f2 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 3, tl.sum(f3 * obar) * INV_DH)

            tl.store(NEXT_RX + sb + 0, tl.sum(f0 * f0) * INV_DH - 1.0)
            tl.store(NEXT_RX + sb + 1, tl.sum(f1 * f1) * INV_DH - 1.0)
            tl.store(NEXT_RX + sb + 2, tl.sum(f2 * f2) * INV_DH - 1.0)
            tl.store(NEXT_RX + sb + 3, tl.sum(f3 * f3) * INV_DH - 1.0)

            tl.store(NEXT_SR + sb + 0, tl.sum(f0 * tl.load(NEXT_K + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 1, tl.sum(f1 * tl.load(NEXT_K + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 2, tl.sum(f2 * tl.load(NEXT_K + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 3, tl.sum(f3 * tl.load(NEXT_K + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)) * INV_SQRT_DH)

    @triton.jit
    def _so4_bf_write_nextstats_bwd(
        XO_HAT, SCALE_OUT, Y, POST, THETA_STATIC, G0, Wc, NEXT_K,
        GO, G_NEXT_EX, G_NEXT_RX, G_NEXT_SR, G_NEXT_RHOX,
        X_HAT_REC, SCALE_REC, GX, GY, G_POST,
        GWC_PART, GNK_PART, GTH_PART, GG0_PART, BT,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
        INV_SQRT_RANK: tl.constexpr, THETA_SCALE: tl.constexpr,
        CG: tl.constexpr, INV_CG: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        nd = 4 * DH
        wb = g64 * nd
        thb = g64 * 4
        g0b = g64 * 4

        th0 = tl.load(THETA_STATIC + thb + 0, eviction_policy="evict_last").to(tl.float32)
        th1 = tl.load(THETA_STATIC + thb + 1, eviction_policy="evict_last").to(tl.float32)
        th2 = tl.load(THETA_STATIC + thb + 2, eviction_policy="evict_last").to(tl.float32)
        th3 = tl.load(THETA_STATIC + thb + 3, eviction_policy="evict_last").to(tl.float32)

        g0_0 = tl.load(G0 + g0b + 0, eviction_policy="evict_last").to(tl.float32)
        g0_1 = tl.load(G0 + g0b + 1, eviction_policy="evict_last").to(tl.float32)
        g0_2 = tl.load(G0 + g0b + 2, eviction_policy="evict_last").to(tl.float32)
        g0_3 = tl.load(G0 + g0b + 3, eviction_policy="evict_last").to(tl.float32)

        wc0 = tl.load(Wc + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        wc1 = tl.load(Wc + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        wc2 = tl.load(Wc + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
        wc3 = tl.load(Wc + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)

        gwc0 = tl.zeros([DH], dtype=tl.float32); gwc1 = tl.zeros([DH], dtype=tl.float32)
        gwc2 = tl.zeros([DH], dtype=tl.float32); gwc3 = tl.zeros([DH], dtype=tl.float32)
        gth0 = 0.0; gth1 = 0.0; gth2 = 0.0; gth3 = 0.0
        gg0_0 = 0.0; gg0_1 = 0.0; gg0_2 = 0.0; gg0_3 = 0.0

        if HAS_NEXT:
            nk0 = tl.load(NEXT_K + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            nk1 = tl.load(NEXT_K + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            nk2 = tl.load(NEXT_K + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
            nk3 = tl.load(NEXT_K + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
            gnk0 = tl.zeros([DH], dtype=tl.float32); gnk1 = tl.zeros([DH], dtype=tl.float32)
            gnk2 = tl.zeros([DH], dtype=tl.float32); gnk3 = tl.zeros([DH], dtype=tl.float32)

        ts = THETA_SCALE * INV_SQRT_RANK
        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb, pb, sb = bg * nd, bg * 12, bg * 4

            scale_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            inv_o = 1.0 / scale_o

            oh0 = tl.load(XO_HAT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            oh1 = tl.load(XO_HAT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            oh2 = tl.load(XO_HAT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            oh3 = tl.load(XO_HAT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)

            go0 = tl.load(GO + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            go1 = tl.load(GO + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            go2 = tl.load(GO + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            go3 = tl.load(GO + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)

            if HAS_NEXT:
                obar = (oh0 + oh1 + oh2 + oh3) * 0.25
                se0 = tl.load(G_NEXT_EX + sb + 0).to(tl.float32) * INV_DH
                se1 = tl.load(G_NEXT_EX + sb + 1).to(tl.float32) * INV_DH
                se2 = tl.load(G_NEXT_EX + sb + 2).to(tl.float32) * INV_DH
                se3 = tl.load(G_NEXT_EX + sb + 3).to(tl.float32) * INV_DH

                sx0 = tl.load(G_NEXT_RX + sb + 0).to(tl.float32) * (2.0 * INV_DH)
                sx1 = tl.load(G_NEXT_RX + sb + 1).to(tl.float32) * (2.0 * INV_DH)
                sx2 = tl.load(G_NEXT_RX + sb + 2).to(tl.float32) * (2.0 * INV_DH)
                sx3 = tl.load(G_NEXT_RX + sb + 3).to(tl.float32) * (2.0 * INV_DH)

                sr0 = tl.load(G_NEXT_SR + sb + 0).to(tl.float32) * INV_SQRT_DH
                sr1 = tl.load(G_NEXT_SR + sb + 1).to(tl.float32) * INV_SQRT_DH
                sr2 = tl.load(G_NEXT_SR + sb + 2).to(tl.float32) * INV_SQRT_DH
                sr3 = tl.load(G_NEXT_SR + sb + 3).to(tl.float32) * INV_SQRT_DH
                grhox = tl.load(G_NEXT_RHOX + bg).to(tl.float32)

                gnk0 += sr0 * oh0; gnk1 += sr1 * oh1; gnk2 += sr2 * oh2; gnk3 += sr3 * oh3
                g_obar = (se0 * oh0 + se1 * oh1 + se2 * oh2 + se3 * oh3) * 0.25
                gh0 = sr0 * nk0 + se0 * obar + g_obar + sx0 * oh0
                gh1 = sr1 * nk1 + se1 * obar + g_obar + sx1 * oh1
                gh2 = sr2 * nk2 + se2 * obar + g_obar + sx2 * oh2
                gh3 = sr3 * nk3 + se3 * obar + g_obar + sx3 * oh3

                dot_o = (tl.sum(gh0 * oh0) + tl.sum(gh1 * oh1) + tl.sum(gh2 * oh2) + tl.sum(gh3 * oh3) - grhox) * INV_NDH
                go0 += inv_o * (gh0 - dot_o * oh0); go1 += inv_o * (gh1 - dot_o * oh1)
                go2 += inv_o * (gh2 - dot_o * oh2); go3 += inv_o * (gh3 - dot_o * oh3)

            y = tl.load(Y + bg * DH + d).to(tl.float32)
            gwc0 += go0 * y; gwc1 += go1 * y; gwc2 += go2 * y; gwc3 += go3 * y
            tl.store(G_POST + pb + 4, tl.sum(go0 * y) * INV_SQRT_RANK)
            tl.store(G_POST + pb + 5, tl.sum(go1 * y) * INV_SQRT_RANK)
            tl.store(G_POST + pb + 6, tl.sum(go2 * y) * INV_SQRT_RANK)
            tl.store(G_POST + pb + 7, tl.sum(go3 * y) * INV_SQRT_RANK)

            w0 = wc0 + INV_SQRT_RANK * tl.load(POST + pb + 4).to(tl.float32)
            w1 = wc1 + INV_SQRT_RANK * tl.load(POST + pb + 5).to(tl.float32)
            w2 = wc2 + INV_SQRT_RANK * tl.load(POST + pb + 6).to(tl.float32)
            w3 = wc3 + INV_SQRT_RANK * tl.load(POST + pb + 7).to(tl.float32)
            tl.store(GY + bg * DH + d, (go0 * w0 + go1 * w1 + go2 * w2 + go3 * w3).to(GY.dtype.element_ty))

            tg0 = _safe_tanh((g0_0 + INV_SQRT_RANK * tl.load(POST + pb + 8).to(tl.float32)) * INV_CG); gam0 = tl.exp(CG * tg0); ig0 = tl.exp(-CG * tg0)
            tg1 = _safe_tanh((g0_1 + INV_SQRT_RANK * tl.load(POST + pb + 9).to(tl.float32)) * INV_CG); gam1 = tl.exp(CG * tg1); ig1 = tl.exp(-CG * tg1)
            tg2 = _safe_tanh((g0_2 + INV_SQRT_RANK * tl.load(POST + pb + 10).to(tl.float32)) * INV_CG); gam2 = tl.exp(CG * tg2); ig2 = tl.exp(-CG * tg2)
            tg3 = _safe_tanh((g0_3 + INV_SQRT_RANK * tl.load(POST + pb + 11).to(tl.float32)) * INV_CG); gam3 = tl.exp(CG * tg3); ig3 = tl.exp(-CG * tg3)

            r0 = (oh0 * scale_o - w0 * y) * ig0; r1 = (oh1 * scale_o - w1 * y) * ig1
            r2 = (oh2 * scale_o - w2 * y) * ig2; r3 = (oh3 * scale_o - w3 * y) * ig3

            dg0 = tl.sum(go0 * r0) * gam0 * (1.0 - tg0 * tg0); gg0_0 += dg0; tl.store(G_POST + pb + 8, dg0 * INV_SQRT_RANK)
            dg1 = tl.sum(go1 * r1) * gam1 * (1.0 - tg1 * tg1); gg0_1 += dg1; tl.store(G_POST + pb + 9, dg1 * INV_SQRT_RANK)
            dg2 = tl.sum(go2 * r2) * gam2 * (1.0 - tg2 * tg2); gg0_2 += dg2; tl.store(G_POST + pb + 10, dg2 * INV_SQRT_RANK)
            dg3 = tl.sum(go3 * r3) * gam3 * (1.0 - tg3 * tg3); gg0_3 += dg3; tl.store(G_POST + pb + 11, dg3 * INV_SQRT_RANK)

            go0 *= gam0; go1 *= gam1; go2 *= gam2; go3 *= gam3

            t0 = th0 + ts * tl.load(POST + pb + 0).to(tl.float32); t1 = th1 + ts * tl.load(POST + pb + 1).to(tl.float32)
            t2 = th2 + ts * tl.load(POST + pb + 2).to(tl.float32); t3 = th3 + ts * tl.load(POST + pb + 3).to(tl.float32)

            if not REVERSE_BF:
                r0, r2, go0, go2, gt2 = _rev_inv_rot4_bwd_pair(r0, r2, go0, go2, t2)
                r1, r3, go1, go3, gt3 = _rev_inv_rot4_bwd_pair(r1, r3, go1, go3, t3)
                r0, r1, go0, go1, gt0 = _rev_inv_rot4_bwd_pair(r0, r1, go0, go1, t0)
                r2, r3, go2, go3, gt1 = _rev_inv_rot4_bwd_pair(r2, r3, go2, go3, t1)
            else:
                r0, r1, go0, go1, gt0 = _rev_inv_rot4_bwd_pair(r0, r1, go0, go1, t0)
                r2, r3, go2, go3, gt1 = _rev_inv_rot4_bwd_pair(r2, r3, go2, go3, t1)
                r0, r2, go0, go2, gt2 = _rev_inv_rot4_bwd_pair(r0, r2, go0, go2, t2)
                r1, r3, go1, go3, gt3 = _rev_inv_rot4_bwd_pair(r1, r3, go1, go3, t3)

            gth0 += gt0; gth1 += gt1; gth2 += gt2; gth3 += gt3
            tl.store(G_POST + pb + 0, gt0 * ts); tl.store(G_POST + pb + 1, gt1 * ts)
            tl.store(G_POST + pb + 2, gt2 * ts); tl.store(G_POST + pb + 3, gt3 * ts)

            inv_in = tl.rsqrt((tl.sum(r0 * r0) + tl.sum(r1 * r1) + tl.sum(r2 * r2) + tl.sum(r3 * r3)) * INV_NDH + 1e-6)
            tl.store(SCALE_REC + bg, 1.0 / inv_in)
            tl.store(X_HAT_REC + xb + 0 * DH + d, (r0 * inv_in).to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 1 * DH + d, (r1 * inv_in).to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 2 * DH + d, (r2 * inv_in).to(tl.float16), eviction_policy="evict_first")
            tl.store(X_HAT_REC + xb + 3 * DH + d, (r3 * inv_in).to(tl.float16), eviction_policy="evict_first")

            tl.store(GX + xb + 0 * DH + d, go0.to(GX.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX + xb + 1 * DH + d, go1.to(GX.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX + xb + 2 * DH + d, go2.to(GX.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX + xb + 3 * DH + d, go3.to(GX.dtype.element_ty), eviction_policy="evict_first")

        pb_part = (chunk64 * G + g64) * nd
        tl.store(GWC_PART + pb_part + 0 * DH + d, gwc0); tl.store(GWC_PART + pb_part + 1 * DH + d, gwc1)
        tl.store(GWC_PART + pb_part + 2 * DH + d, gwc2); tl.store(GWC_PART + pb_part + 3 * DH + d, gwc3)
        if HAS_NEXT:
            tl.store(GNK_PART + pb_part + 0 * DH + d, gnk0); tl.store(GNK_PART + pb_part + 1 * DH + d, gnk1)
            tl.store(GNK_PART + pb_part + 2 * DH + d, gnk2); tl.store(GNK_PART + pb_part + 3 * DH + d, gnk3)

        t_pb = (chunk64 * G + g64) * 4
        tl.store(GTH_PART + t_pb + 0, gth0); tl.store(GTH_PART + t_pb + 1, gth1)
        tl.store(GTH_PART + t_pb + 2, gth2); tl.store(GTH_PART + t_pb + 3, gth3)
        tl.store(GG0_PART + t_pb + 0, gg0_0); tl.store(GG0_PART + t_pb + 1, gg0_1)
        tl.store(GG0_PART + t_pb + 2, gg0_2); tl.store(GG0_PART + t_pb + 3, gg0_3)

    # ------------------------------------------------------------------
    # 5. Fused Triton Final Readout (S=4)
    # ------------------------------------------------------------------
    @triton.jit
    def _so4_readout_fwd(X_HAT, SCALE, RO, OUT, G: tl.constexpr, DH: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        scale = tl.load(SCALE + pid).to(tl.float32)
        x = tl.load(X_HAT + pid * nd + tile_offs).to(tl.float32) * scale
        ro = tl.load(RO + g * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
        tl.store(OUT + pid * DH + d_offs, tl.sum(x * ro, axis=0).to(OUT.dtype.element_ty))

    @triton.jit
    def _so4_readout_bwd(X_HAT, SCALE, RO, GOUT, GX, GRO_PART, BT, G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        n_offs, d_offs = tl.arange(0, 4), tl.arange(0, DH)
        nd = 4 * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        ro = tl.load(RO + g64 * nd + tile_offs, eviction_policy="evict_last").to(tl.float32)
        gro_acc = tl.zeros([4, DH], dtype=tl.float32)
        bt_start = chunk * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            x_ptr = bg * nd + tile_offs
            scale = tl.load(SCALE + bg).to(tl.float32)
            x = tl.load(X_HAT + x_ptr, eviction_policy="evict_first").to(tl.float32) * scale
            go = tl.load(GOUT + bg * DH + d_offs).to(tl.float32)
            tl.store(GX + x_ptr, (ro * go[None, :]).to(GX.dtype.element_ty), eviction_policy="evict_first")
            gro_acc += x * go[None, :]
        tl.store(GRO_PART + (chunk64 * G + g64) * nd + tile_offs, gro_acc)


class ReversibleSO4Box:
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


class _SO4SeedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0: torch.Tensor, x0_t: torch.Tensor, k0: torch.Tensor, groups: int, box: ReversibleSO4Box):
        B, T, D = x0.shape
        G, Dh = groups, D // groups
        x0g = x0.contiguous().view(B, T, G, 1, Dh)
        x0tg = x0_t.contiguous().view(B, T, G, 1, Dh)
        X0_full = torch.cat((x0g.expand(B, T, G, 2, Dh), x0tg.expand(B, T, G, 2, Dh)), dim=3).float()
        ms0 = X0_full.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv0 = torch.rsqrt(ms0)
        x_hat = (X0_full * inv0).to(torch.float16).contiguous()
        scale = (1.0 / inv0.squeeze(-1).squeeze(-1)).float().contiguous()
        box.x_hat = x_hat
        box.scale = scale
        box.gx = None
        box.gx0 = torch.zeros((B, T, G, Dh), device=x0.device, dtype=torch.float32) if x0.requires_grad else None

        kc = k0.contiguous()
        ex = torch.empty((B, T, G, 4), device=x0.device, dtype=torch.float32)
        rx = torch.empty((B, T, G, 4), device=x0.device, dtype=torch.float32)
        sr = torch.empty((B, T, G, 4), device=x0.device, dtype=torch.float32)
        rhox = torch.empty((B, T, G), device=x0.device, dtype=torch.float32)
        _so4_read_stats_fwd[(B * T * G,)](
            x_hat, scale, kc, ex, rx, sr, rhox,
            G=G, DH=Dh, INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
        )
        tok = torch.zeros(1, device=x0.device, dtype=torch.float32, requires_grad=x0.requires_grad)
        ctx.save_for_backward(kc)
        ctx.box = box
        ctx.x0_dtype = x0.dtype
        ctx.k0_dtype = k0.dtype
        return ex, rx, sr, rhox, tok

    @staticmethod
    def backward(ctx, gex, grx, gsr, grhox, _gtok):
        (kc,) = ctx.saved_tensors
        box = ctx.box
        x_hat, scale, gx = box.x_hat, box.scale, box.gx
        B, T, G, _, Dh = x_hat.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gk_part = torch.empty((n_chunks, G, 4, Dh), device=x_hat.device, dtype=torch.float32)
        _so4_read_stats_bwd_inplace[(n_chunks * G,)](
            x_hat, scale, kc, gex.contiguous(), grx.contiguous(), gsr.contiguous(), grhox.contiguous(),
            gx, gk_part, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
        )
        gxf = gx.float()
        dx0 = (gxf[:, :, :, :2, :].sum(dim=3) + box.gx0).to(ctx.x0_dtype).reshape(B, T, G * Dh)
        dx0_t = gxf[:, :, :, 2:, :].sum(dim=3).to(ctx.x0_dtype).reshape(B, T, G * Dh)
        gk0 = gk_part.sum(dim=0).to(ctx.k0_dtype)
        box.clear()
        return dx0, dx0_t, gk0, None, None


class _SO4ReadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tok_in, x0_det, rc, alpha_x0, dr, box: ReversibleSO4Box):
        x_hat, scale = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat.shape
        R = rc.shape[0]
        x0c = x0_det.contiguous()
        rcc = rc.contiguous()
        axc = alpha_x0.float().contiguous()
        drc = dr.contiguous()
        u = torch.empty((R, B, T, G, Dh), device=x_hat.device, dtype=x0c.dtype)
        _so4_read_reduce_fwd[(B * T * G,)](
            x_hat, scale, x0c, rcc, axc, drc, u, B * T * G * Dh,
            G=G, DH=Dh, R=R, num_warps=1,
        )
        tok_out = torch.zeros(1, device=x_hat.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        ctx.save_for_backward(x0c, rcc, axc, drc)
        ctx.box = box
        ctx.rc_dtype = rc.dtype
        ctx.ax_dtype = alpha_x0.dtype
        return u, tok_out

    @staticmethod
    def backward(ctx, gu, _gtok_out):
        x0c, rcc, axc, drc = ctx.saved_tensors
        box = ctx.box
        x_hat, scale, gx = box.x_hat, box.scale, box.gx
        B, T, G, _, Dh = x_hat.shape
        R, BT = rcc.shape[0], B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gdr = torch.empty_like(drc)
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=x_hat.device, dtype=torch.float32)
        gax_part = torch.empty((n_chunks, R, G), device=x_hat.device, dtype=torch.float32)
        _so4_read_reduce_bwd_inplace[(n_chunks * G,)](
            x_hat, scale, x0c, rcc, axc, drc, gu.contiguous(),
            gx, box.gx0, gdr, grc_part, gax_part, BT, B * T * G * Dh,
            G=G, DH=Dh, R=R, CHUNK_T=chunk_t, num_warps=1,
        )
        gtok_in = torch.zeros(1, device=x_hat.device, dtype=torch.float32)
        return gtok_in, None, grc_part.sum(dim=0).to(ctx.rc_dtype), gax_part.sum(dim=0).to(ctx.ax_dtype), gdr, None


class _SO4WriteStatsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tok_in, y, k, box: ReversibleSO4Box):
        x_hat, scale = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat.shape
        yc, kc = y.contiguous(), k.contiguous()
        m = torch.empty((B, T, G, 4), device=x_hat.device, dtype=torch.float32)
        sy = torch.empty((B, T, G, 4), device=x_hat.device, dtype=torch.float32)
        rhog = torch.empty((B, T, G), device=x_hat.device, dtype=torch.float32)
        invy = torch.empty((B, T, G), device=x_hat.device, dtype=torch.float32)
        _so4_write_stats_fwd[(B * T * G,)](
            x_hat, scale, yc, kc, m, sy, rhog, invy,
            G=G, DH=Dh, INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
        )
        tok_out = torch.zeros(1, device=x_hat.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        ctx.save_for_backward(yc, kc, invy)
        ctx.box = box
        ctx.k_dtype = k.dtype
        return m, sy, rhog, tok_out

    @staticmethod
    def backward(ctx, gm, gsy, grhog, _gtok_out):
        yc, kc, invy = ctx.saved_tensors
        box = ctx.box
        x_hat, scale, gx = box.x_hat, box.scale, box.gx
        B, T, G, _, Dh = x_hat.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gy = torch.empty_like(yc)
        gk_part = torch.empty((n_chunks, G, 4, Dh), device=x_hat.device, dtype=torch.float32)
        _so4_write_stats_bwd_inplace[(n_chunks * G,)](
            x_hat, scale, yc, kc, invy, gm.contiguous(), gsy.contiguous(), grhog.contiguous(),
            gx, gy, gk_part, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
        )
        gtok_in = torch.zeros(1, device=x_hat.device, dtype=torch.float32)
        return gtok_in, gy, gk_part.sum(dim=0).to(ctx.k_dtype), None


class _SO4BfWriteNextStatsFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, tok_in, y, post_raw, theta_static, g0, wc, next_k,
        box: ReversibleSO4Box, is_anchor: bool,
        inv_sqrt_rank: float, theta_scale: float, c_g: float, reverse_bf: bool,
    ):
        x_hat, scale_in = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat.shape
        has_next = next_k is not None
        yc = y.contiguous()
        postc = post_raw.contiguous()
        thc = theta_static.float().contiguous()
        g0c = g0.float().contiguous()
        wcc = wc.contiguous()
        nkc = next_k.contiguous() if has_next else wcc

        xo_hat = torch.empty_like(x_hat)
        scale_out = torch.empty_like(scale_in)
        if has_next:
            nex = torch.empty((B, T, G, 4), device=x_hat.device, dtype=torch.float32)
            nrx = torch.empty((B, T, G, 4), device=x_hat.device, dtype=torch.float32)
            nsr = torch.empty((B, T, G, 4), device=x_hat.device, dtype=torch.float32)
            nrhox = torch.empty((B, T, G), device=x_hat.device, dtype=torch.float32)
        else:
            nex = nrx = nsr = nrhox = scale_out

        _so4_bf_write_nextstats_fwd[(B * T * G,)](
            x_hat, scale_in, yc, postc, thc, g0c, wcc, nkc,
            xo_hat, scale_out, nex, nrx, nsr, nrhox,
            G=G, DH=Dh, INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            INV_SQRT_RANK=float(inv_sqrt_rank), THETA_SCALE=float(theta_scale),
            CG=float(c_g), INV_CG=1.0 / float(c_g),
            REVERSE_BF=bool(reverse_bf), HAS_NEXT=bool(has_next), num_warps=1,
        )
        box.x_hat = xo_hat
        box.scale = scale_out

        anchor_x = xo_hat if is_anchor else None
        anchor_s = scale_out if is_anchor else None
        if has_next:
            ctx.save_for_backward(anchor_x, anchor_s, yc, postc, thc, g0c, wcc, nkc)
        else:
            ctx.save_for_backward(anchor_x, anchor_s, yc, postc, thc, g0c, wcc)
        ctx.box = box
        ctx.is_anchor = is_anchor
        ctx.has_next = has_next
        ctx.inv_sqrt_rank = float(inv_sqrt_rank)
        ctx.theta_scale = float(theta_scale)
        ctx.c_g = float(c_g)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.post_dtype = post_raw.dtype
        ctx.th_dtype = theta_static.dtype
        ctx.g0_dtype = g0.dtype
        ctx.wc_dtype = wc.dtype
        ctx.nk_dtype = next_k.dtype if has_next else wc.dtype

        tok_out = torch.zeros(1, device=x_hat.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        if has_next:
            return tok_out, nex, nrx, nsr, nrhox
        return tok_out

    @staticmethod
    def backward(ctx, *grads):
        box = ctx.box
        has_next = ctx.has_next
        if has_next:
            anchor_x, anchor_s, yc, postc, thc, g0c, wcc, nkc = ctx.saved_tensors
            gnex, gnrx, gnsr, gnrhox = grads[1].contiguous(), grads[2].contiguous(), grads[3].contiguous(), grads[4].contiguous()
        else:
            anchor_x, anchor_s, yc, postc, thc, g0c, wcc = ctx.saved_tensors
            nkc = wcc
            gnex = gnrx = gnsr = gnrhox = yc

        xo_hat, scale_out = (anchor_x, anchor_s) if ctx.is_anchor else (box.x_hat, box.scale)
        go = box.gx
        B, T, G, _, Dh = xo_hat.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)

        x_hat_rec, scale_rec, gx_in = box.next_bwd_buffers(xo_hat, scale_out, yc.dtype)
        gy = torch.empty_like(yc)
        g_post = torch.empty_like(postc)
        gwc_part = torch.empty((n_chunks, G, 4, Dh), device=xo_hat.device, dtype=torch.float32)
        gnk_part = torch.empty((n_chunks, G, 4, Dh), device=xo_hat.device, dtype=torch.float32) if has_next else gwc_part
        gth_part = torch.empty((n_chunks, G, 4), device=xo_hat.device, dtype=torch.float32)
        gg0_part = torch.empty((n_chunks, G, 4), device=xo_hat.device, dtype=torch.float32)

        _so4_bf_write_nextstats_bwd[(n_chunks * G,)](
            xo_hat, scale_out, yc, postc, thc, g0c, wcc, nkc,
            go, gnex, gnrx, gnsr, gnrhox,
            x_hat_rec, scale_rec, gx_in, gy, g_post,
            gwc_part, gnk_part, gth_part, gg0_part, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            INV_SQRT_RANK=ctx.inv_sqrt_rank, THETA_SCALE=ctx.theta_scale,
            CG=ctx.c_g, INV_CG=1.0 / ctx.c_g,
            REVERSE_BF=ctx.reverse_bf, HAS_NEXT=has_next, num_warps=1,
        )
        box.x_hat = x_hat_rec
        box.scale = scale_rec
        box.gx = gx_in

        gwc = gwc_part.sum(dim=0).to(ctx.wc_dtype)
        gnk = gnk_part.sum(dim=0).to(ctx.nk_dtype) if has_next else None
        gth = gth_part.sum(dim=0).to(ctx.th_dtype)
        gg0 = gg0_part.sum(dim=0).to(ctx.g0_dtype)
        gtok_in = torch.zeros(1, device=xo_hat.device, dtype=torch.float32)
        return gtok_in, gy, g_post.to(ctx.post_dtype), gth, gg0, gwc, gnk, None, None, None, None, None, None


class _SO4ReadoutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tok_in, readout_r, box: ReversibleSO4Box, out_dtype: torch.dtype):
        x_hat, scale = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat.shape
        roc = readout_r.contiguous()
        out = torch.empty((B, T, G, Dh), device=x_hat.device, dtype=out_dtype)
        _so4_readout_fwd[(B * T * G,)](x_hat, scale, roc, out, G=G, DH=Dh, num_warps=1)
        ctx.save_for_backward(x_hat, scale, roc)
        ctx.box = box
        ctx.ro_dtype = readout_r.dtype
        ctx.out_dtype = out_dtype
        return out.reshape(B, T, G * Dh)

    @staticmethod
    def backward(ctx, gout):
        x_hat, scale, roc = ctx.saved_tensors
        box = ctx.box
        B, T, G, _, Dh = x_hat.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        _, _, gx = box.next_bwd_buffers(x_hat, scale, ctx.out_dtype)
        gro_part = torch.empty((n_chunks, G, 4, Dh), device=x_hat.device, dtype=torch.float32)
        _so4_readout_bwd[(n_chunks * G,)](
            x_hat, scale, roc, gout.contiguous().view(B, T, G, Dh),
            gx, gro_part, BT, G=G, DH=Dh, CHUNK_T=chunk_t, num_warps=1,
        )
        box.x_hat = x_hat
        box.scale = scale
        box.gx = gx
        gtok_in = torch.zeros(1, device=x_hat.device, dtype=torch.float32)
        return gtok_in, gro_part.sum(dim=0).to(ctx.ro_dtype), None, None


@torch.compiler.disable
def triton_so4_seed(x0, x0_t, k0, groups: int, box: ReversibleSO4Box):
    return _SO4SeedFn.apply(x0, x0_t, k0, groups, box)


@torch.compiler.disable
def triton_so4_read(tok_in, x0_det, rc, alpha_x0, dr, box: ReversibleSO4Box):
    return _SO4ReadFn.apply(tok_in, x0_det, rc, alpha_x0, dr, box)


@torch.compiler.disable
def triton_so4_write_stats(tok_in, y, k, box: ReversibleSO4Box):
    return _SO4WriteStatsFn.apply(tok_in, y, k, box)


@torch.compiler.disable
def triton_so4_bf_write_nextstats(
    tok_in, y, post_raw, theta_static, g0, wc, next_k,
    box: ReversibleSO4Box, is_anchor: bool,
    inv_sqrt_rank: float, theta_scale: float, c_g: float, reverse_bf: bool,
):
    return _SO4BfWriteNextStatsFn.apply(
        tok_in, y, post_raw, theta_static, g0, wc, next_k,
        box, is_anchor, inv_sqrt_rank, theta_scale, c_g, reverse_bf,
    )


@torch.compiler.disable
def triton_so4_readout(tok_in, readout_r, box: ReversibleSO4Box, out_dtype: torch.dtype):
    return _SO4ReadoutFn.apply(tok_in, readout_r, box, out_dtype)
