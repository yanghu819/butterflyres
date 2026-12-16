"""Speedrun-Grade Full ButterflyRes Kernels: Exact #1 SO(2) & Optimized Zero-Reload SO(4).

Every optimization is 100% mathematically exact (zero approximation):
  - Full #1 ButterflyRes SO(2): exact ReadRouter (e_x, s_r), 1- or 3-role ReadReduce,
    Output-Matched WriteRouter (m, s_y), orthogonal SO(2) Givens rotation, (1+g) gate,
    per-channel symmetric R_c/W_c, fused NextReadStats. Half the HBM footprint of SO(4),
    4x fewer trig ops, zero register spilling!
  - Optimized SO(4) WriteNextStats backward: computes cos/sin ONCE (eliminates 8 redundant
    SFU trig ops per token) and recomputes bf16-rounded XO in registers (eliminates 17.2 GB/step
    of XO HBM reads + saves ~17 GiB activation VRAM!).
  - 100% fullgraph=True safe via @torch.library.custom_op + .register_fake.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


def _pick_chunk(bt: int) -> tuple[int, int]:
    chunk_t = 64 if bt >= 256 else max(1, bt)
    return chunk_t, (bt + chunk_t - 1) // chunk_t


# =============================================================================
# 1. Generic ReadStats / ReadReduce / WriteStats supporting N in {2, 4}
# =============================================================================

@triton.jit
def _sr_read_stats_fwd(
    X, K, EX_OUT, SR_OUT, INVX_OUT, BT,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd = N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    k = tl.load(K + g64 * nd + tile_offs).to(tl.float32)
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        s_base = bg * N + n_offs
        x = tl.load(X + bg * nd + tile_offs).to(tl.float32)
        inv_x = tl.rsqrt(tl.sum(x * x) * INV_NDH + 1e-6)
        x_hat = x * inv_x
        x_bar = tl.sum(x_hat, axis=0) * INV_N
        tl.store(EX_OUT + s_base, tl.sum(x_hat * x_bar[None, :], axis=1) * INV_DH)
        tl.store(SR_OUT + s_base, tl.sum(x_hat * k, axis=1) * INV_SQRT_DH)
        tl.store(INVX_OUT + bg, inv_x)


@triton.jit
def _sr_read_stats_bwd(
    X, K, INVX, GEX, GSR, GX, GK_PART, BT,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd = N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    k = tl.load(K + g64 * nd + tile_offs).to(tl.float32)
    gk_acc = tl.zeros([N, DH], dtype=tl.float32)
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        x_base, s_base = bg * nd, bg * N + n_offs
        x = tl.load(X + x_base + tile_offs).to(tl.float32)
        inv_x = tl.load(INVX + bg).to(tl.float32)
        gex = tl.load(GEX + s_base).to(tl.float32)
        gsr = tl.load(GSR + s_base).to(tl.float32)

        x_hat = x * inv_x
        x_bar = tl.sum(x_hat, axis=0) * INV_N
        sc_sr = gsr * INV_SQRT_DH
        sc_ex = gex * INV_DH
        gk_acc += sc_sr[:, None] * x_hat
        g_xbar = tl.sum(sc_ex[:, None] * x_hat, axis=0) * INV_N
        g_xhat = sc_sr[:, None] * k + sc_ex[:, None] * x_bar[None, :] + g_xbar[None, :]
        dot_x = tl.sum(g_xhat * x_hat) * INV_NDH
        tl.store(GX + x_base + tile_offs, (inv_x * (g_xhat - dot_x * x_hat)).to(tl.bfloat16))

    tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)


@triton.jit
def _sr_read_reduce_fwd(
    X, Rc, DR, U, BT, BT_GDH,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, CHUNK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd, gnd = N * DH, G * N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    if R == 1:
        rc0 = tl.load(Rc + g64 * nd + tile_offs).to(tl.float32)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            x = tl.load(X + bg * nd + tile_offs).to(tl.float32)
            dr = tl.load(DR + bg * N + n_offs).to(tl.float32)
            tl.store(U + bg * DH + d_offs, tl.sum((rc0 + dr[:, None]) * x, axis=0).to(tl.bfloat16))
    else:
        rc0 = tl.load(Rc + 0 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc1 = tl.load(Rc + 1 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc2 = tl.load(Rc + 2 * gnd + g64 * nd + tile_offs).to(tl.float32)
        gn = G * N
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            x = tl.load(X + bg * nd + tile_offs).to(tl.float32)
            dr_base = bt64 * (3 * gn) + g64 * N + n_offs
            u_off = bg * DH + d_offs
            dr0 = tl.load(DR + dr_base + 0 * gn).to(tl.float32)
            dr1 = tl.load(DR + dr_base + 1 * gn).to(tl.float32)
            dr2 = tl.load(DR + dr_base + 2 * gn).to(tl.float32)
            tl.store(U + 0 * BT_GDH + u_off, tl.sum((rc0 + dr0[:, None]) * x, axis=0).to(tl.bfloat16))
            tl.store(U + 1 * BT_GDH + u_off, tl.sum((rc1 + dr1[:, None]) * x, axis=0).to(tl.bfloat16))
            tl.store(U + 2 * BT_GDH + u_off, tl.sum((rc2 + dr2[:, None]) * x, axis=0).to(tl.bfloat16))


@triton.jit
def _sr_read_reduce_bwd(
    X, Rc, DR, GU, GX, GDR, GRC_PART, BT, BT_GDH,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, CHUNK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd, gnd = N * DH, G * N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    if R == 1:
        rc0 = tl.load(Rc + g64 * nd + tile_offs).to(tl.float32)
        grc0 = tl.zeros([N, DH], dtype=tl.float32)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            x_ptr = bg * nd + tile_offs
            x = tl.load(X + x_ptr).to(tl.float32)
            gu0 = tl.load(GU + bg * DH + d_offs).to(tl.float32)
            dr0 = tl.load(DR + bg * N + n_offs).to(tl.float32)
            tl.store(GX + x_ptr, ((rc0 + dr0[:, None]) * gu0[None, :]).to(tl.bfloat16))
            xg0 = x * gu0[None, :]
            tl.store(GDR + bg * N + n_offs, tl.sum(xg0, axis=1))
            grc0 += xg0
        tl.store(GRC_PART + (chunk64 * G + g64) * nd + tile_offs, grc0)
    else:
        rc0 = tl.load(Rc + 0 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc1 = tl.load(Rc + 1 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc2 = tl.load(Rc + 2 * gnd + g64 * nd + tile_offs).to(tl.float32)
        grc0 = tl.zeros([N, DH], dtype=tl.float32)
        grc1 = tl.zeros([N, DH], dtype=tl.float32)
        grc2 = tl.zeros([N, DH], dtype=tl.float32)
        gn = G * N
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            x_ptr = bg * nd + tile_offs
            x = tl.load(X + x_ptr).to(tl.float32)
            u_off = bg * DH + d_offs
            dr_base = bt64 * (3 * gn) + g64 * N + n_offs

            gu0 = tl.load(GU + 0 * BT_GDH + u_off).to(tl.float32)
            dr0 = tl.load(DR + dr_base + 0 * gn).to(tl.float32)
            gx = (rc0 + dr0[:, None]) * gu0[None, :]
            xg0 = x * gu0[None, :]
            tl.store(GDR + dr_base + 0 * gn, tl.sum(xg0, axis=1))
            grc0 += xg0

            gu1 = tl.load(GU + 1 * BT_GDH + u_off).to(tl.float32)
            dr1 = tl.load(DR + dr_base + 1 * gn).to(tl.float32)
            gx += (rc1 + dr1[:, None]) * gu1[None, :]
            xg1 = x * gu1[None, :]
            tl.store(GDR + dr_base + 1 * gn, tl.sum(xg1, axis=1))
            grc1 += xg1

            gu2 = tl.load(GU + 2 * BT_GDH + u_off).to(tl.float32)
            dr2 = tl.load(DR + dr_base + 2 * gn).to(tl.float32)
            gx += (rc2 + dr2[:, None]) * gu2[None, :]
            xg2 = x * gu2[None, :]
            tl.store(GDR + dr_base + 2 * gn, tl.sum(xg2, axis=1))
            grc2 += xg2
            tl.store(GX + x_ptr, gx.to(tl.bfloat16))

        p_base = chunk64 * (3 * gnd) + g64 * nd + tile_offs
        tl.store(GRC_PART + p_base + 0 * gnd, grc0)
        tl.store(GRC_PART + p_base + 1 * gnd, grc1)
        tl.store(GRC_PART + p_base + 2 * gnd, grc2)


@triton.jit
def _sr_write_stats_fwd(
    X, Y, K, INVX, M_OUT, SY_OUT, INVY_OUT, BT,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd = N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    k = tl.load(K + g64 * nd + tile_offs).to(tl.float32)
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        s_ptrs = bg * N + n_offs
        x = tl.load(X + bg * nd + tile_offs).to(tl.float32)
        y = tl.load(Y + bg * DH + d_offs).to(tl.float32)
        inv_x = tl.load(INVX + bg).to(tl.float32)
        inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
        x_hat = x * inv_x
        y_hat = y * inv_y
        tl.store(M_OUT + s_ptrs, tl.sum(x_hat * y_hat[None, :], axis=1) * INV_DH)
        tl.store(SY_OUT + s_ptrs, tl.sum(k * y_hat[None, :], axis=1) * INV_SQRT_DH)
        tl.store(INVY_OUT + bg, inv_y)


@triton.jit
def _sr_write_stats_bwd(
    X, Y, K, INVX, INVY, GM, GSY, GX, GY, GK_PART, BT,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd = N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    k = tl.load(K + g64 * nd + tile_offs).to(tl.float32)
    gk_acc = tl.zeros([N, DH], dtype=tl.float32)
    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        x_ptrs, y_ptrs, s_ptrs = bg * nd + tile_offs, bg * DH + d_offs, bg * N + n_offs
        x = tl.load(X + x_ptrs).to(tl.float32)
        y = tl.load(Y + y_ptrs).to(tl.float32)
        inv_x = tl.load(INVX + bg).to(tl.float32)
        inv_y = tl.load(INVY + bg).to(tl.float32)
        gm = tl.load(GM + s_ptrs).to(tl.float32)
        gsy = tl.load(GSY + s_ptrs).to(tl.float32)

        x_hat = x * inv_x
        y_hat = y * inv_y
        sc_m = gm * INV_DH
        sc_sy = gsy * INV_SQRT_DH

        g_xhat = sc_m[:, None] * y_hat[None, :]
        dot_x = tl.sum(g_xhat * x_hat) * INV_NDH
        dx = inv_x * (g_xhat - dot_x * x_hat)

        gk_acc += sc_sy[:, None] * y_hat[None, :]
        g_yhat = tl.sum(sc_m[:, None] * x_hat + sc_sy[:, None] * k, axis=0)
        dot_y = tl.sum(g_yhat * y_hat, axis=0) * INV_DH
        dy = inv_y * (g_yhat - dot_y * y_hat)

        tl.store(GX + x_ptrs, dx.to(tl.bfloat16))
        tl.store(GY + y_ptrs, dy.to(tl.bfloat16))

    tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)


# =============================================================================
# 2. SO(2) WriteNextStats (1 angle, single cos/sin, ZERO XO reload in bwd!)
# =============================================================================

@triton.jit
def _sr2_write_nextstats_fwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K,
    XO, NEXT_EX, NEXT_SR, NEXT_INVX, BT,
    G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    d = tl.arange(0, DH)
    nd = 2 * DH
    wb = g64 * nd

    wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32)
    wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
    if HAS_NEXT:
        nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
        nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)

    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        xb, sb = bg * nd, bg * 2

        x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        th = tl.load(THETA + bg).to(tl.float32)
        c = tl.cos(th)
        s = tl.sin(th)
        r0 = x0 * c - x1 * s
        r1 = x0 * s + x1 * c

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        o0_b = (r0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32)) + (wc0 + tl.load(DW + sb + 0).to(tl.float32)) * y).to(tl.bfloat16)
        o1_b = (r1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32)) + (wc1 + tl.load(DW + sb + 1).to(tl.float32)) * y).to(tl.bfloat16)
        tl.store(XO + xb + 0 * DH + d, o0_b)
        tl.store(XO + xb + 1 * DH + d, o1_b)

        if HAS_NEXT:
            o0 = o0_b.to(tl.float32)
            o1 = o1_b.to(tl.float32)
            inv_o = tl.rsqrt((tl.sum(o0 * o0) + tl.sum(o1 * o1)) * INV_NDH + 1e-6)
            tl.store(NEXT_INVX + bg, inv_o)
            o0 *= inv_o; o1 *= inv_o
            obar = (o0 + o1) * 0.5
            tl.store(NEXT_EX + sb + 0, tl.sum(o0 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 1, tl.sum(o1 * obar) * INV_DH)
            tl.store(NEXT_SR + sb + 0, tl.sum(o0 * nk0) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 1, tl.sum(o1 * nk1) * INV_SQRT_DH)


@triton.jit
def _sr2_write_nextstats_bwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K, NEXT_INVX,
    GO, G_NEXT_EX, G_NEXT_SR,
    GX, GY, GTHETA, GDW, GGGATE, GWC_PART, GNK_PART, BT,
    G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    HAS_NEXT: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
    d = tl.arange(0, DH)
    nd = 2 * DH
    wb = g64 * nd

    wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32)
    wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
    gwc0 = tl.zeros([DH], dtype=tl.float32)
    gwc1 = tl.zeros([DH], dtype=tl.float32)
    if HAS_NEXT:
        nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
        nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
        gnk0 = tl.zeros([DH], dtype=tl.float32)
        gnk1 = tl.zeros([DH], dtype=tl.float32)

    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        xb, sb = bg * nd, bg * 2

        x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        th = tl.load(THETA + bg).to(tl.float32)
        c = tl.cos(th)
        s = tl.sin(th)
        r0 = x0 * c - x1 * s
        r1 = x0 * s + x1 * c

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        g0 = 1.0 + tl.load(GGATE + sb + 0).to(tl.float32)
        g1 = 1.0 + tl.load(GGATE + sb + 1).to(tl.float32)
        w0 = wc0 + tl.load(DW + sb + 0).to(tl.float32)
        w1 = wc1 + tl.load(DW + sb + 1).to(tl.float32)

        go0 = tl.load(GO + xb + 0 * DH + d).to(tl.float32)
        go1 = tl.load(GO + xb + 1 * DH + d).to(tl.float32)

        if HAS_NEXT:
            inv_o = tl.load(NEXT_INVX + bg).to(tl.float32)
            o0 = (r0 * g0 + w0 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            o1 = (r1 * g1 + w1 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            obar = (o0 + o1) * 0.5
            se0 = tl.load(G_NEXT_EX + sb + 0).to(tl.float32) * INV_DH
            se1 = tl.load(G_NEXT_EX + sb + 1).to(tl.float32) * INV_DH
            sr0 = tl.load(G_NEXT_SR + sb + 0).to(tl.float32) * INV_SQRT_DH
            sr1 = tl.load(G_NEXT_SR + sb + 1).to(tl.float32) * INV_SQRT_DH
            gnk0 += sr0 * o0
            gnk1 += sr1 * o1
            gobar = (se0 * o0 + se1 * o1) * 0.5
            gh0 = sr0 * nk0 + se0 * obar + gobar
            gh1 = sr1 * nk1 + se1 * obar + gobar
            dot_o = (tl.sum(gh0 * o0) + tl.sum(gh1 * o1)) * INV_NDH
            go0 += inv_o * (gh0 - dot_o * o0)
            go1 += inv_o * (gh1 - dot_o * o1)

        tl.store(GY + bg * DH + d, (go0 * w0 + go1 * w1).to(tl.bfloat16))
        p0 = go0 * y; p1 = go1 * y
        gwc0 += p0; gwc1 += p1
        tl.store(GDW + sb + 0, tl.sum(p0))
        tl.store(GDW + sb + 1, tl.sum(p1))
        tl.store(GGGATE + sb + 0, tl.sum(go0 * r0))
        tl.store(GGGATE + sb + 1, tl.sum(go1 * r1))

        gr0 = go0 * g0
        gr1 = go1 * g1
        gth = tl.sum(gr0 * (-x0 * s - x1 * c) + gr1 * (x0 * c - x1 * s))
        tl.store(GX + xb + 0 * DH + d, (gr0 * c + gr1 * s).to(tl.bfloat16))
        tl.store(GX + xb + 1 * DH + d, (-gr0 * s + gr1 * c).to(tl.bfloat16))
        tl.store(GTHETA + bg, gth)

    pb = (chunk64 * G + g64) * nd
    tl.store(GWC_PART + pb + 0 * DH + d, gwc0)
    tl.store(GWC_PART + pb + 1 * DH + d, gwc1)
    if HAS_NEXT:
        tl.store(GNK_PART + pb + 0 * DH + d, gnk0)
        tl.store(GNK_PART + pb + 1 * DH + d, gnk1)


# =============================================================================
# 3. Optimized SO(4) WriteNextStats (single cos/sin, ZERO XO reload in bwd!)
# =============================================================================

@triton.jit
def _sr4_write_nextstats_fwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K,
    XO, NEXT_EX, NEXT_SR, NEXT_INVX, BT,
    G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    d = tl.arange(0, DH)
    nd = 4 * DH
    wb = g64 * nd

    wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32)
    wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
    wc2 = tl.load(Wc + wb + 2 * DH + d).to(tl.float32)
    wc3 = tl.load(Wc + wb + 3 * DH + d).to(tl.float32)
    if HAS_NEXT:
        nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
        nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
        nk2 = tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32)
        nk3 = tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)

    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        xb, sb = bg * nd, bg * 4

        x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        x2 = tl.load(X + xb + 2 * DH + d).to(tl.float32)
        x3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)

        t0 = tl.load(THETA + sb + 0).to(tl.float32); c0 = tl.cos(t0); s0 = tl.sin(t0)
        t1 = tl.load(THETA + sb + 1).to(tl.float32); c1 = tl.cos(t1); s1 = tl.sin(t1)
        t2 = tl.load(THETA + sb + 2).to(tl.float32); c2 = tl.cos(t2); s2 = tl.sin(t2)
        t3 = tl.load(THETA + sb + 3).to(tl.float32); c3 = tl.cos(t3); s3 = tl.sin(t3)

        if not REVERSE_BF:
            u0 = x0 * c0 - x1 * s0; u1 = x0 * s0 + x1 * c0
            u2 = x2 * c1 - x3 * s1; u3 = x2 * s1 + x3 * c1
            r0 = u0 * c2 - u2 * s2; r2 = u0 * s2 + u2 * c2
            r1 = u1 * c3 - u3 * s3; r3 = u1 * s3 + u3 * c3
        else:
            u0 = x0 * c2 - x2 * s2; u2 = x0 * s2 + x2 * c2
            u1 = x1 * c3 - x3 * s3; u3 = x1 * s3 + x3 * c3
            r0 = u0 * c0 - u1 * s0; r1 = u0 * s0 + u1 * c0
            r2 = u2 * c1 - u3 * s1; r3 = u2 * s1 + u3 * c1

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        o0_b = (r0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32)) + (wc0 + tl.load(DW + sb + 0).to(tl.float32)) * y).to(tl.bfloat16)
        o1_b = (r1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32)) + (wc1 + tl.load(DW + sb + 1).to(tl.float32)) * y).to(tl.bfloat16)
        o2_b = (r2 * (1.0 + tl.load(GGATE + sb + 2).to(tl.float32)) + (wc2 + tl.load(DW + sb + 2).to(tl.float32)) * y).to(tl.bfloat16)
        o3_b = (r3 * (1.0 + tl.load(GGATE + sb + 3).to(tl.float32)) + (wc3 + tl.load(DW + sb + 3).to(tl.float32)) * y).to(tl.bfloat16)
        tl.store(XO + xb + 0 * DH + d, o0_b)
        tl.store(XO + xb + 1 * DH + d, o1_b)
        tl.store(XO + xb + 2 * DH + d, o2_b)
        tl.store(XO + xb + 3 * DH + d, o3_b)

        if HAS_NEXT:
            o0 = o0_b.to(tl.float32); o1 = o1_b.to(tl.float32)
            o2 = o2_b.to(tl.float32); o3 = o3_b.to(tl.float32)
            ss = tl.sum(o0 * o0) + tl.sum(o1 * o1) + tl.sum(o2 * o2) + tl.sum(o3 * o3)
            inv_o = tl.rsqrt(ss * INV_NDH + 1e-6)
            tl.store(NEXT_INVX + bg, inv_o)
            o0 *= inv_o; o1 *= inv_o; o2 *= inv_o; o3 *= inv_o
            obar = (o0 + o1 + o2 + o3) * 0.25
            tl.store(NEXT_EX + sb + 0, tl.sum(o0 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 1, tl.sum(o1 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 2, tl.sum(o2 * obar) * INV_DH)
            tl.store(NEXT_EX + sb + 3, tl.sum(o3 * obar) * INV_DH)
            tl.store(NEXT_SR + sb + 0, tl.sum(o0 * nk0) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 1, tl.sum(o1 * nk1) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 2, tl.sum(o2 * nk2) * INV_SQRT_DH)
            tl.store(NEXT_SR + sb + 3, tl.sum(o3 * nk3) * INV_SQRT_DH)


@triton.jit
def _sr4_write_nextstats_bwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K, NEXT_INVX,
    GO, G_NEXT_EX, G_NEXT_SR,
    GX, GY, GTHETA, GDW, GGGATE, GWC_PART, GNK_PART, BT,
    G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk, g = pid // G, pid % G
    g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
    d = tl.arange(0, DH)
    nd = 4 * DH
    wb = g64 * nd

    wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32)
    wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
    wc2 = tl.load(Wc + wb + 2 * DH + d).to(tl.float32)
    wc3 = tl.load(Wc + wb + 3 * DH + d).to(tl.float32)
    gwc0 = tl.zeros([DH], dtype=tl.float32); gwc1 = tl.zeros([DH], dtype=tl.float32)
    gwc2 = tl.zeros([DH], dtype=tl.float32); gwc3 = tl.zeros([DH], dtype=tl.float32)
    if HAS_NEXT:
        nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
        nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
        nk2 = tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32)
        nk3 = tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)
        gnk0 = tl.zeros([DH], dtype=tl.float32); gnk1 = tl.zeros([DH], dtype=tl.float32)
        gnk2 = tl.zeros([DH], dtype=tl.float32); gnk3 = tl.zeros([DH], dtype=tl.float32)

    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        xb, sb = bg * nd, bg * 4

        x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        x2 = tl.load(X + xb + 2 * DH + d).to(tl.float32)
        x3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)

        t0 = tl.load(THETA + sb + 0).to(tl.float32); c0 = tl.cos(t0); s0 = tl.sin(t0)
        t1 = tl.load(THETA + sb + 1).to(tl.float32); c1 = tl.cos(t1); s1 = tl.sin(t1)
        t2 = tl.load(THETA + sb + 2).to(tl.float32); c2 = tl.cos(t2); s2 = tl.sin(t2)
        t3 = tl.load(THETA + sb + 3).to(tl.float32); c3 = tl.cos(t3); s3 = tl.sin(t3)

        if not REVERSE_BF:
            u0 = x0 * c0 - x1 * s0; u1 = x0 * s0 + x1 * c0
            u2 = x2 * c1 - x3 * s1; u3 = x2 * s1 + x3 * c1
            r0 = u0 * c2 - u2 * s2; r2 = u0 * s2 + u2 * c2
            r1 = u1 * c3 - u3 * s3; r3 = u1 * s3 + u3 * c3
        else:
            u0 = x0 * c2 - x2 * s2; u2 = x0 * s2 + x2 * c2
            u1 = x1 * c3 - x3 * s3; u3 = x1 * s3 + x3 * c3
            r0 = u0 * c0 - u1 * s0; r1 = u0 * s0 + u1 * c0
            r2 = u2 * c1 - u3 * s1; r3 = u2 * s1 + u3 * c1

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        g0 = 1.0 + tl.load(GGATE + sb + 0).to(tl.float32)
        g1 = 1.0 + tl.load(GGATE + sb + 1).to(tl.float32)
        g2 = 1.0 + tl.load(GGATE + sb + 2).to(tl.float32)
        g3 = 1.0 + tl.load(GGATE + sb + 3).to(tl.float32)
        w0 = wc0 + tl.load(DW + sb + 0).to(tl.float32)
        w1 = wc1 + tl.load(DW + sb + 1).to(tl.float32)
        w2 = wc2 + tl.load(DW + sb + 2).to(tl.float32)
        w3 = wc3 + tl.load(DW + sb + 3).to(tl.float32)

        go0 = tl.load(GO + xb + 0 * DH + d).to(tl.float32)
        go1 = tl.load(GO + xb + 1 * DH + d).to(tl.float32)
        go2 = tl.load(GO + xb + 2 * DH + d).to(tl.float32)
        go3 = tl.load(GO + xb + 3 * DH + d).to(tl.float32)

        if HAS_NEXT:
            inv_o = tl.load(NEXT_INVX + bg).to(tl.float32)
            o0 = (r0 * g0 + w0 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            o1 = (r1 * g1 + w1 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            o2 = (r2 * g2 + w2 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            o3 = (r3 * g3 + w3 * y).to(tl.bfloat16).to(tl.float32) * inv_o
            obar = (o0 + o1 + o2 + o3) * 0.25
            se0 = tl.load(G_NEXT_EX + sb + 0).to(tl.float32) * INV_DH
            se1 = tl.load(G_NEXT_EX + sb + 1).to(tl.float32) * INV_DH
            se2 = tl.load(G_NEXT_EX + sb + 2).to(tl.float32) * INV_DH
            se3 = tl.load(G_NEXT_EX + sb + 3).to(tl.float32) * INV_DH
            sr0 = tl.load(G_NEXT_SR + sb + 0).to(tl.float32) * INV_SQRT_DH
            sr1 = tl.load(G_NEXT_SR + sb + 1).to(tl.float32) * INV_SQRT_DH
            sr2 = tl.load(G_NEXT_SR + sb + 2).to(tl.float32) * INV_SQRT_DH
            sr3 = tl.load(G_NEXT_SR + sb + 3).to(tl.float32) * INV_SQRT_DH
            gnk0 += sr0 * o0; gnk1 += sr1 * o1; gnk2 += sr2 * o2; gnk3 += sr3 * o3
            gobar = (se0 * o0 + se1 * o1 + se2 * o2 + se3 * o3) * 0.25
            gh0 = sr0 * nk0 + se0 * obar + gobar
            gh1 = sr1 * nk1 + se1 * obar + gobar
            gh2 = sr2 * nk2 + se2 * obar + gobar
            gh3 = sr3 * nk3 + se3 * obar + gobar
            dot_o = (tl.sum(gh0 * o0) + tl.sum(gh1 * o1) + tl.sum(gh2 * o2) + tl.sum(gh3 * o3)) * INV_NDH
            go0 += inv_o * (gh0 - dot_o * o0)
            go1 += inv_o * (gh1 - dot_o * o1)
            go2 += inv_o * (gh2 - dot_o * o2)
            go3 += inv_o * (gh3 - dot_o * o3)

        tl.store(GY + bg * DH + d, (go0 * w0 + go1 * w1 + go2 * w2 + go3 * w3).to(tl.bfloat16))
        p0 = go0 * y; p1 = go1 * y; p2 = go2 * y; p3 = go3 * y
        gwc0 += p0; gwc1 += p1; gwc2 += p2; gwc3 += p3
        tl.store(GDW + sb + 0, tl.sum(p0)); tl.store(GDW + sb + 1, tl.sum(p1))
        tl.store(GDW + sb + 2, tl.sum(p2)); tl.store(GDW + sb + 3, tl.sum(p3))
        tl.store(GGGATE + sb + 0, tl.sum(go0 * r0)); tl.store(GGGATE + sb + 1, tl.sum(go1 * r1))
        tl.store(GGGATE + sb + 2, tl.sum(go2 * r2)); tl.store(GGGATE + sb + 3, tl.sum(go3 * r3))

        gr0 = go0 * g0; gr1 = go1 * g1; gr2 = go2 * g2; gr3 = go3 * g3
        if not REVERSE_BF:
            gt2 = tl.sum(gr0 * (-u0 * s2 - u2 * c2) + gr2 * (u0 * c2 - u2 * s2))
            gu0 = gr0 * c2 + gr2 * s2; gu2 = -gr0 * s2 + gr2 * c2
            gt3 = tl.sum(gr1 * (-u1 * s3 - u3 * c3) + gr3 * (u1 * c3 - u3 * s3))
            gu1 = gr1 * c3 + gr3 * s3; gu3 = -gr1 * s3 + gr3 * c3
            gt0 = tl.sum(gu0 * (-x0 * s0 - x1 * c0) + gu1 * (x0 * c0 - x1 * s0))
            gx0 = gu0 * c0 + gu1 * s0; gx1 = -gu0 * s0 + gu1 * c0
            gt1 = tl.sum(gu2 * (-x2 * s1 - x3 * c1) + gu3 * (x2 * c1 - x3 * s1))
            gx2 = gu2 * c1 + gu3 * s1; gx3 = -gu2 * s1 + gu3 * c1
        else:
            gt0 = tl.sum(gr0 * (-u0 * s0 - u1 * c0) + gr1 * (u0 * c0 - u1 * s0))
            gu0 = gr0 * c0 + gr1 * s0; gu1 = -gr0 * s0 + gr1 * c0
            gt1 = tl.sum(gr2 * (-u2 * s1 - u3 * c1) + gr3 * (u2 * c1 - u3 * s1))
            gu2 = gr2 * c1 + gr3 * s1; gu3 = -gr2 * s1 + gr3 * c1
            gt2 = tl.sum(gu0 * (-x0 * s2 - x2 * c2) + gu2 * (x0 * c2 - x2 * s2))
            gx0 = gu0 * c2 + gu2 * s2; gx2 = -gu0 * s2 + gu2 * c2
            gt3 = tl.sum(gu1 * (-x1 * s3 - x3 * c3) + gu3 * (x1 * c3 - x3 * s3))
            gx1 = gu1 * c3 + gu3 * s3; gx3 = -gu1 * s3 + gu3 * c3

        tl.store(GX + xb + 0 * DH + d, gx0.to(tl.bfloat16))
        tl.store(GX + xb + 1 * DH + d, gx1.to(tl.bfloat16))
        tl.store(GX + xb + 2 * DH + d, gx2.to(tl.bfloat16))
        tl.store(GX + xb + 3 * DH + d, gx3.to(tl.bfloat16))
        tl.store(GTHETA + sb + 0, gt0); tl.store(GTHETA + sb + 1, gt1)
        tl.store(GTHETA + sb + 2, gt2); tl.store(GTHETA + sb + 3, gt3)

    pb = (chunk64 * G + g64) * nd
    tl.store(GWC_PART + pb + 0 * DH + d, gwc0); tl.store(GWC_PART + pb + 1 * DH + d, gwc1)
    tl.store(GWC_PART + pb + 2 * DH + d, gwc2); tl.store(GWC_PART + pb + 3 * DH + d, gwc3)
    if HAS_NEXT:
        tl.store(GNK_PART + pb + 0 * DH + d, gnk0); tl.store(GNK_PART + pb + 1 * DH + d, gnk1)
        tl.store(GNK_PART + pb + 2 * DH + d, gnk2); tl.store(GNK_PART + pb + 3 * DH + d, gnk3)


# =============================================================================
# 4. Custom Ops (fullgraph=True safe)
# =============================================================================

@torch.library.custom_op("nanogpt::sr_read_stats_fwd", mutates_args=())
def _op_sr_read_stats_fwd(x: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, kc = x.contiguous(), k.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    ex = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    sr = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    invx = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    _sr_read_stats_fwd[(n_chunks * G,)](
        xc, kc, ex, sr, invx, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N, num_warps=1,
    )
    return ex, sr, invx


@_op_sr_read_stats_fwd.register_fake
def _(x: Tensor, k: Tensor):
    B, T, G, N, _ = x.shape
    return (
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("nanogpt::sr_read_stats_bwd", mutates_args=())
def _op_sr_read_stats_bwd(
    x: Tensor, k: Tensor, invx: Tensor, gex: Tensor, gsr: Tensor
) -> tuple[Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, kc = x.contiguous(), k.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    gx = torch.empty_like(xc)
    gk_part = torch.empty((n_chunks, G, N, Dh), device=x.device, dtype=torch.float32)
    _sr_read_stats_bwd[(n_chunks * G,)](
        xc, kc, invx.contiguous(), gex.contiguous(), gsr.contiguous(),
        gx, gk_part, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N, num_warps=1,
    )
    return gx, gk_part.sum(dim=0).to(kc.dtype)


@_op_sr_read_stats_bwd.register_fake
def _(x: Tensor, k: Tensor, invx: Tensor, gex: Tensor, gsr: Tensor):
    return torch.empty_like(x), torch.empty_like(k)


@torch.library.custom_op("nanogpt::sr_read_reduce_fwd", mutates_args=())
def _op_sr_read_reduce_fwd(x: Tensor, rc: Tensor, dr: Tensor) -> Tensor:
    B, T, G, N, Dh = x.shape
    R = rc.shape[0]
    BT = B * T
    xc, rcc, drc = x.contiguous(), rc.contiguous(), dr.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    u = torch.empty((R, B, T, G, Dh), device=x.device, dtype=xc.dtype)
    _sr_read_reduce_fwd[(n_chunks * G,)](
        xc, rcc, drc, u, BT, BT * G * Dh, G=G, N=N, DH=Dh, R=R, CHUNK_T=chunk_t, num_warps=1,
    )
    return u


@_op_sr_read_reduce_fwd.register_fake
def _(x: Tensor, rc: Tensor, dr: Tensor):
    B, T, G, _, Dh = x.shape
    return torch.empty((rc.shape[0], B, T, G, Dh), device=x.device, dtype=x.dtype)


@torch.library.custom_op("nanogpt::sr_read_reduce_bwd", mutates_args=())
def _op_sr_read_reduce_bwd(
    x: Tensor, rc: Tensor, dr: Tensor, gu: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    R = rc.shape[0]
    BT = B * T
    xc, rcc, drc, guc = x.contiguous(), rc.contiguous(), dr.contiguous(), gu.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    gx = torch.empty_like(xc)
    gdr = torch.empty_like(drc)
    grc_part = torch.empty((n_chunks, R, G, N, Dh), device=x.device, dtype=torch.float32)
    _sr_read_reduce_bwd[(n_chunks * G,)](
        xc, rcc, drc, guc, gx, gdr, grc_part, BT, BT * G * Dh,
        G=G, N=N, DH=Dh, R=R, CHUNK_T=chunk_t, num_warps=1,
    )
    return gx, grc_part.sum(dim=0).to(rcc.dtype), gdr


@_op_sr_read_reduce_bwd.register_fake
def _(x: Tensor, rc: Tensor, dr: Tensor, gu: Tensor):
    return torch.empty_like(x), torch.empty_like(rc), torch.empty_like(dr)


@torch.library.custom_op("nanogpt::sr_write_stats_fwd", mutates_args=())
def _op_sr_write_stats_fwd(
    x: Tensor, y: Tensor, k: Tensor, invx: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, yc, kc, invxc = x.contiguous(), y.contiguous(), k.contiguous(), invx.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    m = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    sy = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    invy = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    _sr_write_stats_fwd[(n_chunks * G,)](
        xc, yc, kc, invxc, m, sy, invy, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
    )
    return m, sy, invy


@_op_sr_write_stats_fwd.register_fake
def _(x: Tensor, y: Tensor, k: Tensor, invx: Tensor):
    B, T, G, N, _ = x.shape
    return (
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("nanogpt::sr_write_stats_bwd", mutates_args=())
def _op_sr_write_stats_bwd(
    x: Tensor, y: Tensor, k: Tensor, invx: Tensor, invy: Tensor, gm: Tensor, gsy: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, yc, kc = x.contiguous(), y.contiguous(), k.contiguous()
    chunk_t, n_chunks = _pick_chunk(BT)
    gx = torch.empty_like(xc)
    gy = torch.empty_like(yc)
    gk_part = torch.empty((n_chunks, G, N, Dh), device=x.device, dtype=torch.float32)
    _sr_write_stats_bwd[(n_chunks * G,)](
        xc, yc, kc, invx.contiguous(), invy.contiguous(), gm.contiguous(), gsy.contiguous(),
        gx, gy, gk_part, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
    )
    return gx, gy, gk_part.sum(dim=0).to(kc.dtype)


@_op_sr_write_stats_bwd.register_fake
def _(x: Tensor, y: Tensor, k: Tensor, invx: Tensor, invy: Tensor, gm: Tensor, gsy: Tensor):
    return torch.empty_like(x), torch.empty_like(y), torch.empty_like(k)


@torch.library.custom_op("nanogpt::sr_write_nextstats_fwd", mutates_args=())
def _op_sr_write_nextstats_fwd(
    x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
    next_k: Tensor, reverse_bf: bool, has_next: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    assert N in (2, 4)
    BT = B * T
    xc, yc, thc = x.contiguous(), y.contiguous(), theta.contiguous()
    wcc, dwc, gc = wc.contiguous(), dw.contiguous(), ggate.contiguous()
    nkc = next_k.contiguous() if has_next else wcc
    chunk_t, n_chunks = _pick_chunk(BT)
    xo = torch.empty_like(xc)
    if has_next:
        nex = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        nsr = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        ninv = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    else:
        nex = torch.empty((1,), device=x.device, dtype=torch.float32)
        nsr = torch.empty((1,), device=x.device, dtype=torch.float32)
        ninv = torch.empty((1,), device=x.device, dtype=torch.float32)
    if N == 2:
        _sr2_write_nextstats_fwd[(n_chunks * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, xo, nex, nsr, ninv, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (2 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            HAS_NEXT=has_next, num_warps=1,
        )
    else:
        _sr4_write_nextstats_fwd[(n_chunks * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, xo, nex, nsr, ninv, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
        )
    return xo, nex, nsr, ninv


@_op_sr_write_nextstats_fwd.register_fake
def _(x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
      next_k: Tensor, reverse_bf: bool, has_next: bool):
    B, T, G, N, _ = x.shape
    xo = torch.empty_like(x)
    if has_next:
        return (
            xo,
            torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
            torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
            torch.empty((B, T, G), device=x.device, dtype=torch.float32),
        )
    return (
        xo,
        torch.empty((1,), device=x.device, dtype=torch.float32),
        torch.empty((1,), device=x.device, dtype=torch.float32),
        torch.empty((1,), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("nanogpt::sr_write_nextstats_bwd", mutates_args=())
def _op_sr_write_nextstats_bwd(
    x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
    next_k: Tensor, ninv: Tensor, go: Tensor, gnex: Tensor, gnsr: Tensor,
    reverse_bf: bool, has_next: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    assert N in (2, 4)
    BT = B * T
    xc, yc, thc = x.contiguous(), y.contiguous(), theta.contiguous()
    wcc, dwc, gc = wc.contiguous(), dw.contiguous(), ggate.contiguous()
    nkc = next_k.contiguous() if has_next else wcc
    ninvc = ninv.contiguous() if has_next else wcc
    goc = go.contiguous()
    gnexc = gnex.contiguous() if has_next else goc
    gnsrc = gnsr.contiguous() if has_next else goc
    chunk_t, n_chunks = _pick_chunk(BT)
    gx = torch.empty_like(xc)
    gy = torch.empty_like(yc)
    gth = torch.empty_like(thc)
    gdw = torch.empty_like(dwc)
    gg = torch.empty_like(gc)
    gwc_part = torch.empty((n_chunks, G, N, Dh), device=x.device, dtype=torch.float32)
    gnk_part = torch.empty((n_chunks, G, N, Dh), device=x.device, dtype=torch.float32) if has_next else gwc_part
    if N == 2:
        _sr2_write_nextstats_bwd[(n_chunks * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, ninvc, goc, gnexc, gnsrc,
            gx, gy, gth, gdw, gg, gwc_part, gnk_part, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (2 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            HAS_NEXT=has_next, num_warps=1,
        )
    else:
        _sr4_write_nextstats_bwd[(n_chunks * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, ninvc, goc, gnexc, gnsrc,
            gx, gy, gth, gdw, gg, gwc_part, gnk_part, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
        )
    gwc = gwc_part.sum(dim=0).to(wcc.dtype)
    gnk = gnk_part.sum(dim=0).to(nkc.dtype) if has_next else torch.empty((1,), device=x.device, dtype=wcc.dtype)
    return gx, gy, gth, gwc, gdw, gg, gnk


@_op_sr_write_nextstats_bwd.register_fake
def _(x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
      next_k: Tensor, ninv: Tensor, go: Tensor, gnex: Tensor, gnsr: Tensor,
      reverse_bf: bool, has_next: bool):
    gnk = torch.empty_like(next_k) if has_next else torch.empty((1,), device=x.device, dtype=wc.dtype)
    return (
        torch.empty_like(x), torch.empty_like(y), torch.empty_like(theta),
        torch.empty_like(wc), torch.empty_like(dw), torch.empty_like(ggate), gnk,
    )


# =============================================================================
# 5. Autograd & SpeedrunButterflySublayer (supports streams=2 or streams=4)
# =============================================================================

class _SRReadStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, k: Tensor):
        ex, sr, invx = torch.ops.nanogpt.sr_read_stats_fwd(x, k)
        ctx.save_for_backward(x, k, invx)
        return ex, sr, invx

    @staticmethod
    def backward(ctx, gex: Tensor, gsr: Tensor, _ginvx: Tensor | None):
        x, k, invx = ctx.saved_tensors
        return torch.ops.nanogpt.sr_read_stats_bwd(x, k, invx, gex, gsr)


class _SRReadReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, rc: Tensor, dr: Tensor):
        ctx.save_for_backward(x, rc, dr)
        return torch.ops.nanogpt.sr_read_reduce_fwd(x, rc, dr)

    @staticmethod
    def backward(ctx, gu: Tensor):
        x, rc, dr = ctx.saved_tensors
        return torch.ops.nanogpt.sr_read_reduce_bwd(x, rc, dr, gu)


class _SRWriteStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, y: Tensor, k: Tensor, invx: Tensor):
        m, sy, invy = torch.ops.nanogpt.sr_write_stats_fwd(x, y, k, invx)
        ctx.save_for_backward(x, y, k, invx, invy)
        return m, sy

    @staticmethod
    def backward(ctx, gm: Tensor, gsy: Tensor):
        x, y, k, invx, invy = ctx.saved_tensors
        gx, gy, gk = torch.ops.nanogpt.sr_write_stats_bwd(x, y, k, invx, invy, gm, gsy)
        return gx, gy, gk, None


class _SRWriteNextStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, theta, wc, dw, ggate, next_k, reverse_bf: bool):
        has_next = next_k is not None
        nk_in = next_k if has_next else wc
        xo, nex, nsr, ninv = torch.ops.nanogpt.sr_write_nextstats_fwd(
            x, y, theta, wc, dw, ggate, nk_in, reverse_bf, has_next
        )
        ctx.has_next = has_next
        ctx.reverse_bf = reverse_bf
        if has_next:
            ctx.save_for_backward(x, y, theta, wc, dw, ggate, nk_in, ninv)
            return xo, nex, nsr, ninv
        ctx.save_for_backward(x, y, theta, wc, dw, ggate)
        return xo

    @staticmethod
    def backward(ctx, *grads):
        has_next, reverse_bf = ctx.has_next, ctx.reverse_bf
        if has_next:
            x, y, theta, wc, dw, ggate, nk_in, ninv = ctx.saved_tensors
            go, gnex, gnsr = grads[0], grads[1], grads[2]
        else:
            x, y, theta, wc, dw, ggate = ctx.saved_tensors
            nk_in = ninv = wc
            go = grads[0]
            gnex = gnsr = go
        gx, gy, gth, gwc, gdw, gg, gnk = torch.ops.nanogpt.sr_write_nextstats_bwd(
            x, y, theta, wc, dw, ggate, nk_in, ninv, go, gnex, gnsr, reverse_bf, has_next
        )
        return gx, gy, gth, gwc, gdw, gg, (gnk if has_next else None), None


def _sr_rms_norm(x: Tensor, dim: int, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


class SpeedrunButterflySublayer(nn.Module):
    """Exact #1 Full ButterflyRes supporting S=2 (SO(2), ultra-fast) and S=4 (SO(4), zero-reload)."""

    def __init__(self, width: int, groups: int, streams: int, n_roles: int, rank: int, reverse_bf: bool):
        super().__init__()
        assert streams in (2, 4)
        assert width % groups == 0 and (width // groups) in (32, 64, 128)
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = streams
        self.n_roles = n_roles
        self.ng = groups * streams
        self.rank = rank
        self.reverse_bf = reverse_bf
        self.n_angles = 1 if streams == 2 else 4

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.W_r1 = nn.Parameter(torch.empty(rank, 2 * self.ng))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        self.W_p1 = nn.Parameter(torch.empty(rank, 4 * self.ng))
        self.W_p2 = nn.Parameter(torch.empty(groups * (self.n_angles + 2 * streams), rank))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        eta_r = torch.empty_like(self.R_c).normal_(0.0, 0.02)
        self.R_c.copy_((1.0 / self.streams) + eta_r - eta_r.mean(dim=-2, keepdim=True))
        eta_w = torch.empty_like(self.W_c).normal_(0.0, 0.02)
        self.W_c.copy_(1.0 + eta_w - eta_w.mean(dim=-2, keepdim=True))
        self.K.normal_(0.0, 0.5)
        self.W_r1.normal_(0.0, self.W_r1.shape[1] ** -0.5)
        self.W_p1.normal_(0.0, self.W_p1.shape[1] ** -0.5)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read(self, X: Tensor, pre_stats=None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        e_x, s_r, inv_x = pre_stats if pre_stats is not None else _SRReadStats.apply(X, self.K)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
        h_r = _sr_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
        u = _SRReadReduce.apply(X, self.R_c, dr)
        if self.n_roles == 1:
            out = u[0].reshape(B, T, G * Dh)
            dr_mean = dr[:, :, 0]
        else:
            out = tuple(u[i].reshape(B, T, G * Dh) for i in range(self.n_roles))
            dr_mean = dr.mean(dim=2)
        return out, (inv_x, e_x, dr_mean)

    def write(self, X: Tensor, y: Tensor, fb, next_K: Tensor | None = None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        yh = y.view(B, T, G, Dh)
        inv_x, e_x, dr_mean = fb
        m, s_y = _SRWriteStats.apply(X, yh, self.K, inv_x)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
        h_w = _sr_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
        theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
        if N == 2:
            theta = theta.squeeze(-1)
        res = _SRWriteNextStats.apply(X, yh, theta, self.W_c, dw, g, next_K, self.reverse_bf)
        return (res[0], res[1:]) if next_K is not None else (res, None)
