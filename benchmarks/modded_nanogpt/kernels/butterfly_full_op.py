"""Fullgraph-safe Single-Warp Triton Backend for Full ButterflyRes (SO(4) & SO(8)).

Exact numerical match to our #1 NextTransformer and #1 SWE-PreTrain ButterflyRes
(ReadRouter + 3-role decoupled Q/K/V read + Output-Matched WriteRouter +
exact alternating hypercube Butterfly-Givens SO(4)/SO(8) + (1+g) gate + fused
NextReadStats), wrapped with `@torch.library.custom_op` + `.register_fake` so it
compiles cleanly under `torch.compile(model, dynamic=False, fullgraph=True)`
with ZERO graph breaks and ZERO atomics.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


def _pick_bwd_chunk(bt: int) -> tuple[int, int]:
    chunk_t = 64 if bt >= 256 else max(1, bt)
    return chunk_t, (bt + chunk_t - 1) // chunk_t


# =============================================================================
# 1. Group-RMS ReadStats (e_x, s_r, inv_x) — supports N in {4, 8}
# =============================================================================

@triton.jit
def _bf_read_stats_fwd(
    X, K, EX_OUT, SR_OUT, INVX_OUT,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g = pid % G
    n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
    nd = N * DH
    tile_offs = n_offs[:, None] * DH + d_offs[None, :]
    s_base = pid * N + n_offs

    x = tl.load(X + pid * nd + tile_offs).to(tl.float32)
    k = tl.load(K + g * nd + tile_offs).to(tl.float32)
    inv_x = tl.rsqrt(tl.sum(x * x) * INV_NDH + 1e-6)
    x_hat = x * inv_x
    x_bar = tl.sum(x_hat, axis=0) * INV_N
    tl.store(EX_OUT + s_base, tl.sum(x_hat * x_bar[None, :], axis=1) * INV_DH)
    tl.store(SR_OUT + s_base, tl.sum(x_hat * k, axis=1) * INV_SQRT_DH)
    tl.store(INVX_OUT + pid, inv_x)


@triton.jit
def _bf_read_stats_bwd(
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
        dx = inv_x * (g_xhat - dot_x * x_hat)
        tl.store(GX + x_base + tile_offs, dx)

    tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)


# =============================================================================
# 2. ReadReduce ((R_c + dr) * X) — supports N in {4, 8}, R in {1, 3}
# =============================================================================

@triton.jit
def _bf_read_reduce_fwd(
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
            tl.store(U + bg * DH + d_offs, tl.sum((rc0 + dr[:, None]) * x, axis=0))
    else:
        rc0 = tl.load(Rc + 0 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc1 = tl.load(Rc + 1 * gnd + g64 * nd + tile_offs).to(tl.float32)
        rc2 = tl.load(Rc + 2 * gnd + g64 * nd + tile_offs).to(tl.float32)
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            x = tl.load(X + bg * nd + tile_offs).to(tl.float32)
            dr_base = bt64 * (3 * G * N) + g64 * N + n_offs
            u_off = bg * DH + d_offs
            dr0 = tl.load(DR + dr_base + 0 * (G * N)).to(tl.float32)
            dr1 = tl.load(DR + dr_base + 1 * (G * N)).to(tl.float32)
            dr2 = tl.load(DR + dr_base + 2 * (G * N)).to(tl.float32)
            tl.store(U + 0 * BT_GDH + u_off, tl.sum((rc0 + dr0[:, None]) * x, axis=0))
            tl.store(U + 1 * BT_GDH + u_off, tl.sum((rc1 + dr1[:, None]) * x, axis=0))
            tl.store(U + 2 * BT_GDH + u_off, tl.sum((rc2 + dr2[:, None]) * x, axis=0))


@triton.jit
def _bf_read_reduce_bwd(
    X, Rc, DR, GU, GX, GDR, GRC_PART, BT, BT_GDH,
    G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr,
    R: tl.constexpr, CHUNK_T: tl.constexpr,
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
            tl.store(GX + x_ptr, (rc0 + dr0[:, None]) * gu0[None, :])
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
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            x_ptr = bg * nd + tile_offs
            x = tl.load(X + x_ptr).to(tl.float32)
            u_off = bg * DH + d_offs
            dr_base = bt64 * (3 * G * N) + g64 * N + n_offs

            gu0 = tl.load(GU + 0 * BT_GDH + u_off).to(tl.float32)
            dr0 = tl.load(DR + dr_base + 0 * (G * N)).to(tl.float32)
            gx = (rc0 + dr0[:, None]) * gu0[None, :]
            xg0 = x * gu0[None, :]
            tl.store(GDR + dr_base + 0 * (G * N), tl.sum(xg0, axis=1))
            grc0 += xg0

            gu1 = tl.load(GU + 1 * BT_GDH + u_off).to(tl.float32)
            dr1 = tl.load(DR + dr_base + 1 * (G * N)).to(tl.float32)
            gx += (rc1 + dr1[:, None]) * gu1[None, :]
            xg1 = x * gu1[None, :]
            tl.store(GDR + dr_base + 1 * (G * N), tl.sum(xg1, axis=1))
            grc1 += xg1

            gu2 = tl.load(GU + 2 * BT_GDH + u_off).to(tl.float32)
            dr2 = tl.load(DR + dr_base + 2 * (G * N)).to(tl.float32)
            gx += (rc2 + dr2[:, None]) * gu2[None, :]
            xg2 = x * gu2[None, :]
            tl.store(GDR + dr_base + 2 * (G * N), tl.sum(xg2, axis=1))
            grc2 += xg2
            tl.store(GX + x_ptr, gx)

        p_base = chunk64 * (3 * gnd) + g64 * nd + tile_offs
        tl.store(GRC_PART + p_base + 0 * gnd, grc0)
        tl.store(GRC_PART + p_base + 1 * gnd, grc1)
        tl.store(GRC_PART + p_base + 2 * gnd, grc2)


# =============================================================================
# 3. WriteStats (m, s_y) — supports N in {4, 8}
# =============================================================================

@triton.jit
def _bf_write_stats_fwd(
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
def _bf_write_stats_bwd(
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

        tl.store(GX + x_ptrs, dx)
        tl.store(GY + y_ptrs, dy)

    tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)


# =============================================================================
# 4. Single-Warp Butterfly-Givens SO(4) & SO(8) Write + Optional NextReadStats
# =============================================================================

@triton.jit
def _bf_rot_pair(a, b, th):
    c = tl.cos(th)
    s = tl.sin(th)
    return a * c - b * s, a * s + b * c


@triton.jit
def _bf_bwd_pair(a_in, b_in, ga_out, gb_out, th):
    c = tl.cos(th)
    s = tl.sin(th)
    gth = tl.sum(ga_out * (-a_in * s - b_in * c) + gb_out * (a_in * c - b_in * s), axis=0)
    ga_in = ga_out * c + gb_out * s
    gb_in = -ga_out * s + gb_out * c
    return ga_in, gb_in, gth


@triton.jit
def _bf4_write_nextstats_fwd(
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
        xb, tb, sb = bg * nd, bg * 4, bg * 4

        x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        x2 = tl.load(X + xb + 2 * DH + d).to(tl.float32)
        x3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)

        t0 = tl.load(THETA + tb + 0).to(tl.float32)
        t1 = tl.load(THETA + tb + 1).to(tl.float32)
        t2 = tl.load(THETA + tb + 2).to(tl.float32)
        t3 = tl.load(THETA + tb + 3).to(tl.float32)

        if not REVERSE_BF:
            x0, x1 = _bf_rot_pair(x0, x1, t0)
            x2, x3 = _bf_rot_pair(x2, x3, t1)
            x0, x2 = _bf_rot_pair(x0, x2, t2)
            x1, x3 = _bf_rot_pair(x1, x3, t3)
        else:
            x0, x2 = _bf_rot_pair(x0, x2, t2)
            x1, x3 = _bf_rot_pair(x1, x3, t3)
            x0, x1 = _bf_rot_pair(x0, x1, t0)
            x2, x3 = _bf_rot_pair(x2, x3, t1)

        y = tl.load(Y + bg * DH + d).to(tl.float32)

        x0 = x0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32)) + (wc0 + tl.load(DW + sb + 0).to(tl.float32)) * y
        x1 = x1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32)) + (wc1 + tl.load(DW + sb + 1).to(tl.float32)) * y
        x2 = x2 * (1.0 + tl.load(GGATE + sb + 2).to(tl.float32)) + (wc2 + tl.load(DW + sb + 2).to(tl.float32)) * y
        x3 = x3 * (1.0 + tl.load(GGATE + sb + 3).to(tl.float32)) + (wc3 + tl.load(DW + sb + 3).to(tl.float32)) * y

        o0_b = x0.to(tl.bfloat16)
        o1_b = x1.to(tl.bfloat16)
        o2_b = x2.to(tl.bfloat16)
        o3_b = x3.to(tl.bfloat16)
        tl.store(XO + xb + 0 * DH + d, o0_b)
        tl.store(XO + xb + 1 * DH + d, o1_b)
        tl.store(XO + xb + 2 * DH + d, o2_b)
        tl.store(XO + xb + 3 * DH + d, o3_b)

        if HAS_NEXT:
            # Cast in registers instead of reloading from HBM!
            o0 = o0_b.to(tl.float32)
            o1 = o1_b.to(tl.float32)
            o2 = o2_b.to(tl.float32)
            o3 = o3_b.to(tl.float32)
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
def _bf4_write_nextstats_bwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K, XO, NEXT_INVX,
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
        xb, tb, sb = bg * nd, bg * 4, bg * 4

        go0 = tl.load(GO + xb + 0 * DH + d).to(tl.float32)
        go1 = tl.load(GO + xb + 1 * DH + d).to(tl.float32)
        go2 = tl.load(GO + xb + 2 * DH + d).to(tl.float32)
        go3 = tl.load(GO + xb + 3 * DH + d).to(tl.float32)

        if HAS_NEXT:
            inv_o = tl.load(NEXT_INVX + bg).to(tl.float32)
            o0 = tl.load(XO + xb + 0 * DH + d).to(tl.float32) * inv_o
            o1 = tl.load(XO + xb + 1 * DH + d).to(tl.float32) * inv_o
            o2 = tl.load(XO + xb + 2 * DH + d).to(tl.float32) * inv_o
            o3 = tl.load(XO + xb + 3 * DH + d).to(tl.float32) * inv_o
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
            g_obar = (se0 * o0 + se1 * o1 + se2 * o2 + se3 * o3) * 0.25
            gh0 = sr0 * nk0 + se0 * obar + g_obar
            gh1 = sr1 * nk1 + se1 * obar + g_obar
            gh2 = sr2 * nk2 + se2 * obar + g_obar
            gh3 = sr3 * nk3 + se3 * obar + g_obar

            dot_o = (tl.sum(gh0 * o0) + tl.sum(gh1 * o1) + tl.sum(gh2 * o2) + tl.sum(gh3 * o3)) * INV_NDH
            go0 += inv_o * (gh0 - dot_o * o0); go1 += inv_o * (gh1 - dot_o * o1)
            go2 += inv_o * (gh2 - dot_o * o2); go3 += inv_o * (gh3 - dot_o * o3)

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        gwc0 += go0 * y; gwc1 += go1 * y; gwc2 += go2 * y; gwc3 += go3 * y
        tl.store(GDW + sb + 0, tl.sum(go0 * y)); tl.store(GDW + sb + 1, tl.sum(go1 * y))
        tl.store(GDW + sb + 2, tl.sum(go2 * y)); tl.store(GDW + sb + 3, tl.sum(go3 * y))

        gy = (go0 * (wc0 + tl.load(DW + sb + 0).to(tl.float32))
              + go1 * (wc1 + tl.load(DW + sb + 1).to(tl.float32))
              + go2 * (wc2 + tl.load(DW + sb + 2).to(tl.float32))
              + go3 * (wc3 + tl.load(DW + sb + 3).to(tl.float32)))
        tl.store(GY + bg * DH + d, gy)

        a0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
        a1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        a2 = tl.load(X + xb + 2 * DH + d).to(tl.float32)
        a3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)
        t0 = tl.load(THETA + tb + 0).to(tl.float32); t1 = tl.load(THETA + tb + 1).to(tl.float32)
        t2 = tl.load(THETA + tb + 2).to(tl.float32); t3 = tl.load(THETA + tb + 3).to(tl.float32)

        if not REVERSE_BF:
            b0, b1 = _bf_rot_pair(a0, a1, t0); b2, b3 = _bf_rot_pair(a2, a3, t1)
            r0, r2 = _bf_rot_pair(b0, b2, t2); r1, r3 = _bf_rot_pair(b1, b3, t3)
        else:
            b0, b2 = _bf_rot_pair(a0, a2, t2); b1, b3 = _bf_rot_pair(a1, a3, t3)
            r0, r1 = _bf_rot_pair(b0, b1, t0); r2, r3 = _bf_rot_pair(b2, b3, t1)

        tl.store(GGGATE + sb + 0, tl.sum(go0 * r0)); tl.store(GGGATE + sb + 1, tl.sum(go1 * r1))
        tl.store(GGGATE + sb + 2, tl.sum(go2 * r2)); tl.store(GGGATE + sb + 3, tl.sum(go3 * r3))

        g0 = go0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32))
        g1 = go1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32))
        g2 = go2 * (1.0 + tl.load(GGATE + sb + 2).to(tl.float32))
        g3 = go3 * (1.0 + tl.load(GGATE + sb + 3).to(tl.float32))

        if not REVERSE_BF:
            g0, g2, gt2 = _bf_bwd_pair(b0, b2, g0, g2, t2)
            g1, g3, gt3 = _bf_bwd_pair(b1, b3, g1, g3, t3)
            g0, g1, gt0 = _bf_bwd_pair(a0, a1, g0, g1, t0)
            g2, g3, gt1 = _bf_bwd_pair(a2, a3, g2, g3, t1)
        else:
            g0, g1, gt0 = _bf_bwd_pair(b0, b1, g0, g1, t0)
            g2, g3, gt1 = _bf_bwd_pair(b2, b3, g2, g3, t1)
            g0, g2, gt2 = _bf_bwd_pair(a0, a2, g0, g2, t2)
            g1, g3, gt3 = _bf_bwd_pair(a1, a3, g1, g3, t3)

        tl.store(GTHETA + tb + 0, gt0); tl.store(GTHETA + tb + 1, gt1)
        tl.store(GTHETA + tb + 2, gt2); tl.store(GTHETA + tb + 3, gt3)
        tl.store(GX + xb + 0 * DH + d, g0); tl.store(GX + xb + 1 * DH + d, g1)
        tl.store(GX + xb + 2 * DH + d, g2); tl.store(GX + xb + 3 * DH + d, g3)

    pb = (chunk64 * G + g64) * nd
    tl.store(GWC_PART + pb + 0 * DH + d, gwc0); tl.store(GWC_PART + pb + 1 * DH + d, gwc1)
    tl.store(GWC_PART + pb + 2 * DH + d, gwc2); tl.store(GWC_PART + pb + 3 * DH + d, gwc3)
    if HAS_NEXT:
        tl.store(GNK_PART + pb + 0 * DH + d, gnk0); tl.store(GNK_PART + pb + 1 * DH + d, gnk1)
        tl.store(GNK_PART + pb + 2 * DH + d, gnk2); tl.store(GNK_PART + pb + 3 * DH + d, gnk3)


@triton.jit
def _bf8_write_nextstats_fwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K,
    XO, NEXT_EX, NEXT_SR, NEXT_INVX,
    G: tl.constexpr, DH: tl.constexpr,
    INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    g = pid % G
    d = tl.arange(0, DH)
    nd = 8 * DH
    xb = pid * nd
    wb = g * nd
    tb = pid * 12
    sb = pid * 8

    x0 = tl.load(X + xb + 0 * DH + d).to(tl.float32)
    x1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
    x2 = tl.load(X + xb + 2 * DH + d).to(tl.float32)
    x3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)
    x4 = tl.load(X + xb + 4 * DH + d).to(tl.float32)
    x5 = tl.load(X + xb + 5 * DH + d).to(tl.float32)
    x6 = tl.load(X + xb + 6 * DH + d).to(tl.float32)
    x7 = tl.load(X + xb + 7 * DH + d).to(tl.float32)

    t0 = tl.load(THETA + tb + 0).to(tl.float32); t1 = tl.load(THETA + tb + 1).to(tl.float32)
    t2 = tl.load(THETA + tb + 2).to(tl.float32); t3 = tl.load(THETA + tb + 3).to(tl.float32)
    t4 = tl.load(THETA + tb + 4).to(tl.float32); t5 = tl.load(THETA + tb + 5).to(tl.float32)
    t6 = tl.load(THETA + tb + 6).to(tl.float32); t7 = tl.load(THETA + tb + 7).to(tl.float32)
    t8 = tl.load(THETA + tb + 8).to(tl.float32); t9 = tl.load(THETA + tb + 9).to(tl.float32)
    t10 = tl.load(THETA + tb + 10).to(tl.float32); t11 = tl.load(THETA + tb + 11).to(tl.float32)

    if not REVERSE_BF:
        x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)
        x4, x5 = _bf_rot_pair(x4, x5, t2); x6, x7 = _bf_rot_pair(x6, x7, t3)
        x0, x2 = _bf_rot_pair(x0, x2, t4); x1, x3 = _bf_rot_pair(x1, x3, t5)
        x4, x6 = _bf_rot_pair(x4, x6, t6); x5, x7 = _bf_rot_pair(x5, x7, t7)
        x0, x4 = _bf_rot_pair(x0, x4, t8); x1, x5 = _bf_rot_pair(x1, x5, t9)
        x2, x6 = _bf_rot_pair(x2, x6, t10); x3, x7 = _bf_rot_pair(x3, x7, t11)
    else:
        x0, x4 = _bf_rot_pair(x0, x4, t8); x1, x5 = _bf_rot_pair(x1, x5, t9)
        x2, x6 = _bf_rot_pair(x2, x6, t10); x3, x7 = _bf_rot_pair(x3, x7, t11)
        x0, x2 = _bf_rot_pair(x0, x2, t4); x1, x3 = _bf_rot_pair(x1, x3, t5)
        x4, x6 = _bf_rot_pair(x4, x6, t6); x5, x7 = _bf_rot_pair(x5, x7, t7)
        x0, x1 = _bf_rot_pair(x0, x1, t0); x2, x3 = _bf_rot_pair(x2, x3, t1)
        x4, x5 = _bf_rot_pair(x4, x5, t2); x6, x7 = _bf_rot_pair(x6, x7, t3)

    y = tl.load(Y + pid * DH + d).to(tl.float32)

    x0 = x0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32)) + (tl.load(Wc + wb + 0 * DH + d).to(tl.float32) + tl.load(DW + sb + 0).to(tl.float32)) * y
    x1 = x1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32)) + (tl.load(Wc + wb + 1 * DH + d).to(tl.float32) + tl.load(DW + sb + 1).to(tl.float32)) * y
    x2 = x2 * (1.0 + tl.load(GGATE + sb + 2).to(tl.float32)) + (tl.load(Wc + wb + 2 * DH + d).to(tl.float32) + tl.load(DW + sb + 2).to(tl.float32)) * y
    x3 = x3 * (1.0 + tl.load(GGATE + sb + 3).to(tl.float32)) + (tl.load(Wc + wb + 3 * DH + d).to(tl.float32) + tl.load(DW + sb + 3).to(tl.float32)) * y
    x4 = x4 * (1.0 + tl.load(GGATE + sb + 4).to(tl.float32)) + (tl.load(Wc + wb + 4 * DH + d).to(tl.float32) + tl.load(DW + sb + 4).to(tl.float32)) * y
    x5 = x5 * (1.0 + tl.load(GGATE + sb + 5).to(tl.float32)) + (tl.load(Wc + wb + 5 * DH + d).to(tl.float32) + tl.load(DW + sb + 5).to(tl.float32)) * y
    x6 = x6 * (1.0 + tl.load(GGATE + sb + 6).to(tl.float32)) + (tl.load(Wc + wb + 6 * DH + d).to(tl.float32) + tl.load(DW + sb + 6).to(tl.float32)) * y
    x7 = x7 * (1.0 + tl.load(GGATE + sb + 7).to(tl.float32)) + (tl.load(Wc + wb + 7 * DH + d).to(tl.float32) + tl.load(DW + sb + 7).to(tl.float32)) * y

    tl.store(XO + xb + 0 * DH + d, x0); tl.store(XO + xb + 1 * DH + d, x1)
    tl.store(XO + xb + 2 * DH + d, x2); tl.store(XO + xb + 3 * DH + d, x3)
    tl.store(XO + xb + 4 * DH + d, x4); tl.store(XO + xb + 5 * DH + d, x5)
    tl.store(XO + xb + 6 * DH + d, x6); tl.store(XO + xb + 7 * DH + d, x7)

    if HAS_NEXT:
        o0 = tl.load(XO + xb + 0 * DH + d).to(tl.float32); o1 = tl.load(XO + xb + 1 * DH + d).to(tl.float32)
        o2 = tl.load(XO + xb + 2 * DH + d).to(tl.float32); o3 = tl.load(XO + xb + 3 * DH + d).to(tl.float32)
        o4 = tl.load(XO + xb + 4 * DH + d).to(tl.float32); o5 = tl.load(XO + xb + 5 * DH + d).to(tl.float32)
        o6 = tl.load(XO + xb + 6 * DH + d).to(tl.float32); o7 = tl.load(XO + xb + 7 * DH + d).to(tl.float32)
        ss = (tl.sum(o0 * o0) + tl.sum(o1 * o1) + tl.sum(o2 * o2) + tl.sum(o3 * o3)
              + tl.sum(o4 * o4) + tl.sum(o5 * o5) + tl.sum(o6 * o6) + tl.sum(o7 * o7))
        inv_o = tl.rsqrt(ss * INV_NDH + 1e-6)
        tl.store(NEXT_INVX + pid, inv_o)
        o0 *= inv_o; o1 *= inv_o; o2 *= inv_o; o3 *= inv_o
        o4 *= inv_o; o5 *= inv_o; o6 *= inv_o; o7 *= inv_o
        obar = (o0 + o1 + o2 + o3 + o4 + o5 + o6 + o7) * 0.125
        tl.store(NEXT_EX + sb + 0, tl.sum(o0 * obar) * INV_DH); tl.store(NEXT_EX + sb + 1, tl.sum(o1 * obar) * INV_DH)
        tl.store(NEXT_EX + sb + 2, tl.sum(o2 * obar) * INV_DH); tl.store(NEXT_EX + sb + 3, tl.sum(o3 * obar) * INV_DH)
        tl.store(NEXT_EX + sb + 4, tl.sum(o4 * obar) * INV_DH); tl.store(NEXT_EX + sb + 5, tl.sum(o5 * obar) * INV_DH)
        tl.store(NEXT_EX + sb + 6, tl.sum(o6 * obar) * INV_DH); tl.store(NEXT_EX + sb + 7, tl.sum(o7 * obar) * INV_DH)
        tl.store(NEXT_SR + sb + 0, tl.sum(o0 * tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 1, tl.sum(o1 * tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 2, tl.sum(o2 * tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 3, tl.sum(o3 * tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 4, tl.sum(o4 * tl.load(NEXT_K + wb + 4 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 5, tl.sum(o5 * tl.load(NEXT_K + wb + 5 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 6, tl.sum(o6 * tl.load(NEXT_K + wb + 6 * DH + d).to(tl.float32)) * INV_SQRT_DH)
        tl.store(NEXT_SR + sb + 7, tl.sum(o7 * tl.load(NEXT_K + wb + 7 * DH + d).to(tl.float32)) * INV_SQRT_DH)


@triton.jit
def _bf8_write_nextstats_bwd(
    X, Y, THETA, Wc, DW, GGATE, NEXT_K, XO, NEXT_INVX,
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
    nd = 8 * DH
    wb = g64 * nd

    wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32); wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
    wc2 = tl.load(Wc + wb + 2 * DH + d).to(tl.float32); wc3 = tl.load(Wc + wb + 3 * DH + d).to(tl.float32)
    wc4 = tl.load(Wc + wb + 4 * DH + d).to(tl.float32); wc5 = tl.load(Wc + wb + 5 * DH + d).to(tl.float32)
    wc6 = tl.load(Wc + wb + 6 * DH + d).to(tl.float32); wc7 = tl.load(Wc + wb + 7 * DH + d).to(tl.float32)

    gwc0 = tl.zeros([DH], dtype=tl.float32); gwc1 = tl.zeros([DH], dtype=tl.float32)
    gwc2 = tl.zeros([DH], dtype=tl.float32); gwc3 = tl.zeros([DH], dtype=tl.float32)
    gwc4 = tl.zeros([DH], dtype=tl.float32); gwc5 = tl.zeros([DH], dtype=tl.float32)
    gwc6 = tl.zeros([DH], dtype=tl.float32); gwc7 = tl.zeros([DH], dtype=tl.float32)

    if HAS_NEXT:
        nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32); nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
        nk2 = tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32); nk3 = tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)
        nk4 = tl.load(NEXT_K + wb + 4 * DH + d).to(tl.float32); nk5 = tl.load(NEXT_K + wb + 5 * DH + d).to(tl.float32)
        nk6 = tl.load(NEXT_K + wb + 6 * DH + d).to(tl.float32); nk7 = tl.load(NEXT_K + wb + 7 * DH + d).to(tl.float32)
        gnk0 = tl.zeros([DH], dtype=tl.float32); gnk1 = tl.zeros([DH], dtype=tl.float32)
        gnk2 = tl.zeros([DH], dtype=tl.float32); gnk3 = tl.zeros([DH], dtype=tl.float32)
        gnk4 = tl.zeros([DH], dtype=tl.float32); gnk5 = tl.zeros([DH], dtype=tl.float32)
        gnk6 = tl.zeros([DH], dtype=tl.float32); gnk7 = tl.zeros([DH], dtype=tl.float32)

    bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
    for bt in range(bt_start, bt_end):
        bg = bt.to(tl.int64) * G + g64
        xb, tb, sb = bg * nd, bg * 12, bg * 8

        go0 = tl.load(GO + xb + 0 * DH + d).to(tl.float32); go1 = tl.load(GO + xb + 1 * DH + d).to(tl.float32)
        go2 = tl.load(GO + xb + 2 * DH + d).to(tl.float32); go3 = tl.load(GO + xb + 3 * DH + d).to(tl.float32)
        go4 = tl.load(GO + xb + 4 * DH + d).to(tl.float32); go5 = tl.load(GO + xb + 5 * DH + d).to(tl.float32)
        go6 = tl.load(GO + xb + 6 * DH + d).to(tl.float32); go7 = tl.load(GO + xb + 7 * DH + d).to(tl.float32)

        if HAS_NEXT:
            inv_o = tl.load(NEXT_INVX + bg).to(tl.float32)
            o0 = tl.load(XO + xb + 0 * DH + d).to(tl.float32) * inv_o; o1 = tl.load(XO + xb + 1 * DH + d).to(tl.float32) * inv_o
            o2 = tl.load(XO + xb + 2 * DH + d).to(tl.float32) * inv_o; o3 = tl.load(XO + xb + 3 * DH + d).to(tl.float32) * inv_o
            o4 = tl.load(XO + xb + 4 * DH + d).to(tl.float32) * inv_o; o5 = tl.load(XO + xb + 5 * DH + d).to(tl.float32) * inv_o
            o6 = tl.load(XO + xb + 6 * DH + d).to(tl.float32) * inv_o; o7 = tl.load(XO + xb + 7 * DH + d).to(tl.float32) * inv_o
            obar = (o0 + o1 + o2 + o3 + o4 + o5 + o6 + o7) * 0.125

            se0 = tl.load(G_NEXT_EX + sb + 0).to(tl.float32) * INV_DH; se1 = tl.load(G_NEXT_EX + sb + 1).to(tl.float32) * INV_DH
            se2 = tl.load(G_NEXT_EX + sb + 2).to(tl.float32) * INV_DH; se3 = tl.load(G_NEXT_EX + sb + 3).to(tl.float32) * INV_DH
            se4 = tl.load(G_NEXT_EX + sb + 4).to(tl.float32) * INV_DH; se5 = tl.load(G_NEXT_EX + sb + 5).to(tl.float32) * INV_DH
            se6 = tl.load(G_NEXT_EX + sb + 6).to(tl.float32) * INV_DH; se7 = tl.load(G_NEXT_EX + sb + 7).to(tl.float32) * INV_DH

            sr0 = tl.load(G_NEXT_SR + sb + 0).to(tl.float32) * INV_SQRT_DH; sr1 = tl.load(G_NEXT_SR + sb + 1).to(tl.float32) * INV_SQRT_DH
            sr2 = tl.load(G_NEXT_SR + sb + 2).to(tl.float32) * INV_SQRT_DH; sr3 = tl.load(G_NEXT_SR + sb + 3).to(tl.float32) * INV_SQRT_DH
            sr4 = tl.load(G_NEXT_SR + sb + 4).to(tl.float32) * INV_SQRT_DH; sr5 = tl.load(G_NEXT_SR + sb + 5).to(tl.float32) * INV_SQRT_DH
            sr6 = tl.load(G_NEXT_SR + sb + 6).to(tl.float32) * INV_SQRT_DH; sr7 = tl.load(G_NEXT_SR + sb + 7).to(tl.float32) * INV_SQRT_DH

            gnk0 += sr0 * o0; gnk1 += sr1 * o1; gnk2 += sr2 * o2; gnk3 += sr3 * o3
            gnk4 += sr4 * o4; gnk5 += sr5 * o5; gnk6 += sr6 * o6; gnk7 += sr7 * o7

            g_obar = (se0 * o0 + se1 * o1 + se2 * o2 + se3 * o3 + se4 * o4 + se5 * o5 + se6 * o6 + se7 * o7) * 0.125
            gh0 = sr0 * nk0 + se0 * obar + g_obar; gh1 = sr1 * nk1 + se1 * obar + g_obar
            gh2 = sr2 * nk2 + se2 * obar + g_obar; gh3 = sr3 * nk3 + se3 * obar + g_obar
            gh4 = sr4 * nk4 + se4 * obar + g_obar; gh5 = sr5 * nk5 + se5 * obar + g_obar
            gh6 = sr6 * nk6 + se6 * obar + g_obar; gh7 = sr7 * nk7 + se7 * obar + g_obar

            dot_o = (tl.sum(gh0 * o0) + tl.sum(gh1 * o1) + tl.sum(gh2 * o2) + tl.sum(gh3 * o3)
                     + tl.sum(gh4 * o4) + tl.sum(gh5 * o5) + tl.sum(gh6 * o6) + tl.sum(gh7 * o7)) * INV_NDH
            go0 += inv_o * (gh0 - dot_o * o0); go1 += inv_o * (gh1 - dot_o * o1)
            go2 += inv_o * (gh2 - dot_o * o2); go3 += inv_o * (gh3 - dot_o * o3)
            go4 += inv_o * (gh4 - dot_o * o4); go5 += inv_o * (gh5 - dot_o * o5)
            go6 += inv_o * (gh6 - dot_o * o6); go7 += inv_o * (gh7 - dot_o * o7)

        y = tl.load(Y + bg * DH + d).to(tl.float32)
        gwc0 += go0 * y; gwc1 += go1 * y; gwc2 += go2 * y; gwc3 += go3 * y
        gwc4 += go4 * y; gwc5 += go5 * y; gwc6 += go6 * y; gwc7 += go7 * y
        tl.store(GDW + sb + 0, tl.sum(go0 * y)); tl.store(GDW + sb + 1, tl.sum(go1 * y))
        tl.store(GDW + sb + 2, tl.sum(go2 * y)); tl.store(GDW + sb + 3, tl.sum(go3 * y))
        tl.store(GDW + sb + 4, tl.sum(go4 * y)); tl.store(GDW + sb + 5, tl.sum(go5 * y))
        tl.store(GDW + sb + 6, tl.sum(go6 * y)); tl.store(GDW + sb + 7, tl.sum(go7 * y))

        gy = (go0 * (wc0 + tl.load(DW + sb + 0).to(tl.float32)) + go1 * (wc1 + tl.load(DW + sb + 1).to(tl.float32))
              + go2 * (wc2 + tl.load(DW + sb + 2).to(tl.float32)) + go3 * (wc3 + tl.load(DW + sb + 3).to(tl.float32))
              + go4 * (wc4 + tl.load(DW + sb + 4).to(tl.float32)) + go5 * (wc5 + tl.load(DW + sb + 5).to(tl.float32))
              + go6 * (wc6 + tl.load(DW + sb + 6).to(tl.float32)) + go7 * (wc7 + tl.load(DW + sb + 7).to(tl.float32)))
        tl.store(GY + bg * DH + d, gy)

        a0 = tl.load(X + xb + 0 * DH + d).to(tl.float32); a1 = tl.load(X + xb + 1 * DH + d).to(tl.float32)
        a2 = tl.load(X + xb + 2 * DH + d).to(tl.float32); a3 = tl.load(X + xb + 3 * DH + d).to(tl.float32)
        a4 = tl.load(X + xb + 4 * DH + d).to(tl.float32); a5 = tl.load(X + xb + 5 * DH + d).to(tl.float32)
        a6 = tl.load(X + xb + 6 * DH + d).to(tl.float32); a7 = tl.load(X + xb + 7 * DH + d).to(tl.float32)

        t0 = tl.load(THETA + tb + 0).to(tl.float32); t1 = tl.load(THETA + tb + 1).to(tl.float32)
        t2 = tl.load(THETA + tb + 2).to(tl.float32); t3 = tl.load(THETA + tb + 3).to(tl.float32)
        t4 = tl.load(THETA + tb + 4).to(tl.float32); t5 = tl.load(THETA + tb + 5).to(tl.float32)
        t6 = tl.load(THETA + tb + 6).to(tl.float32); t7 = tl.load(THETA + tb + 7).to(tl.float32)
        t8 = tl.load(THETA + tb + 8).to(tl.float32); t9 = tl.load(THETA + tb + 9).to(tl.float32)
        t10 = tl.load(THETA + tb + 10).to(tl.float32); t11 = tl.load(THETA + tb + 11).to(tl.float32)

        if not REVERSE_BF:
            b0, b1 = _bf_rot_pair(a0, a1, t0); b2, b3 = _bf_rot_pair(a2, a3, t1)
            b4, b5 = _bf_rot_pair(a4, a5, t2); b6, b7 = _bf_rot_pair(a6, a7, t3)
            c0, c2 = _bf_rot_pair(b0, b2, t4); c1, c3 = _bf_rot_pair(b1, b3, t5)
            c4, c6 = _bf_rot_pair(b4, b6, t6); c5, c7 = _bf_rot_pair(b5, b7, t7)
            r0, r4 = _bf_rot_pair(c0, c4, t8); r1, r5 = _bf_rot_pair(c1, c5, t9)
            r2, r6 = _bf_rot_pair(c2, c6, t10); r3, r7 = _bf_rot_pair(c3, c7, t11)
        else:
            b0, b4 = _bf_rot_pair(a0, a4, t8); b1, b5 = _bf_rot_pair(a1, a5, t9)
            b2, b6 = _bf_rot_pair(a2, a6, t10); b3, b7 = _bf_rot_pair(a3, a7, t11)
            c0, c2 = _bf_rot_pair(b0, b2, t4); c1, c3 = _bf_rot_pair(b1, b3, t5)
            c4, c6 = _bf_rot_pair(b4, b6, t6); c5, c7 = _bf_rot_pair(b5, b7, t7)
            r0, r1 = _bf_rot_pair(c0, c1, t0); r2, r3 = _bf_rot_pair(c2, c3, t1)
            r4, r5 = _bf_rot_pair(c4, c5, t2); r6, r7 = _bf_rot_pair(c6, c7, t3)

        tl.store(GGGATE + sb + 0, tl.sum(go0 * r0)); tl.store(GGGATE + sb + 1, tl.sum(go1 * r1))
        tl.store(GGGATE + sb + 2, tl.sum(go2 * r2)); tl.store(GGGATE + sb + 3, tl.sum(go3 * r3))
        tl.store(GGGATE + sb + 4, tl.sum(go4 * r4)); tl.store(GGGATE + sb + 5, tl.sum(go5 * r5))
        tl.store(GGGATE + sb + 6, tl.sum(go6 * r6)); tl.store(GGGATE + sb + 7, tl.sum(go7 * r7))

        g0 = go0 * (1.0 + tl.load(GGATE + sb + 0).to(tl.float32)); g1 = go1 * (1.0 + tl.load(GGATE + sb + 1).to(tl.float32))
        g2 = go2 * (1.0 + tl.load(GGATE + sb + 2).to(tl.float32)); g3 = go3 * (1.0 + tl.load(GGATE + sb + 3).to(tl.float32))
        g4 = go4 * (1.0 + tl.load(GGATE + sb + 4).to(tl.float32)); g5 = go5 * (1.0 + tl.load(GGATE + sb + 5).to(tl.float32))
        g6 = go6 * (1.0 + tl.load(GGATE + sb + 6).to(tl.float32)); g7 = go7 * (1.0 + tl.load(GGATE + sb + 7).to(tl.float32))

        if not REVERSE_BF:
            g0, g4, gt8 = _bf_bwd_pair(c0, c4, g0, g4, t8); g1, g5, gt9 = _bf_bwd_pair(c1, c5, g1, g5, t9)
            g2, g6, gt10 = _bf_bwd_pair(c2, c6, g2, g6, t10); g3, g7, gt11 = _bf_bwd_pair(c3, c7, g3, g7, t11)
            g0, g2, gt4 = _bf_bwd_pair(b0, b2, g0, g2, t4); g1, g3, gt5 = _bf_bwd_pair(b1, b3, g1, g3, t5)
            g4, g6, gt6 = _bf_bwd_pair(b4, b6, g4, g6, t6); g5, g7, gt7 = _bf_bwd_pair(b5, b7, g5, g7, t7)
            g0, g1, gt0 = _bf_bwd_pair(a0, a1, g0, g1, t0); g2, g3, gt1 = _bf_bwd_pair(a2, a3, g2, g3, t1)
            g4, g5, gt2 = _bf_bwd_pair(a4, a5, g4, g5, t2); g6, g7, gt3 = _bf_bwd_pair(a6, a7, g6, g7, t3)
        else:
            g0, g1, gt0 = _bf_bwd_pair(c0, c1, g0, g1, t0); g2, g3, gt1 = _bf_bwd_pair(c2, c3, g2, g3, t1)
            g4, g5, gt2 = _bf_bwd_pair(c4, c5, g4, g5, t2); g6, g7, gt3 = _bf_bwd_pair(c6, c7, g6, g7, t3)
            g0, g2, gt4 = _bf_bwd_pair(b0, b2, g0, g2, t4); g1, g3, gt5 = _bf_bwd_pair(b1, b3, g1, g3, t5)
            g4, g6, gt6 = _bf_bwd_pair(b4, b6, g4, g6, t6); g5, g7, gt7 = _bf_bwd_pair(b5, b7, g5, g7, t7)
            g0, g4, gt8 = _bf_bwd_pair(a0, a4, g0, g4, t8); g1, g5, gt9 = _bf_bwd_pair(a1, a5, g1, g5, t9)
            g2, g6, gt10 = _bf_bwd_pair(a2, a6, g2, g6, t10); g3, g7, gt11 = _bf_bwd_pair(a3, a7, g3, g7, t11)

        tl.store(GTHETA + tb + 0, gt0); tl.store(GTHETA + tb + 1, gt1); tl.store(GTHETA + tb + 2, gt2); tl.store(GTHETA + tb + 3, gt3)
        tl.store(GTHETA + tb + 4, gt4); tl.store(GTHETA + tb + 5, gt5); tl.store(GTHETA + tb + 6, gt6); tl.store(GTHETA + tb + 7, gt7)
        tl.store(GTHETA + tb + 8, gt8); tl.store(GTHETA + tb + 9, gt9); tl.store(GTHETA + tb + 10, gt10); tl.store(GTHETA + tb + 11, gt11)

        tl.store(GX + xb + 0 * DH + d, g0); tl.store(GX + xb + 1 * DH + d, g1)
        tl.store(GX + xb + 2 * DH + d, g2); tl.store(GX + xb + 3 * DH + d, g3)
        tl.store(GX + xb + 4 * DH + d, g4); tl.store(GX + xb + 5 * DH + d, g5)
        tl.store(GX + xb + 6 * DH + d, g6); tl.store(GX + xb + 7 * DH + d, g7)

    pb = (chunk64 * G + g64) * nd
    tl.store(GWC_PART + pb + 0 * DH + d, gwc0); tl.store(GWC_PART + pb + 1 * DH + d, gwc1)
    tl.store(GWC_PART + pb + 2 * DH + d, gwc2); tl.store(GWC_PART + pb + 3 * DH + d, gwc3)
    tl.store(GWC_PART + pb + 4 * DH + d, gwc4); tl.store(GWC_PART + pb + 5 * DH + d, gwc5)
    tl.store(GWC_PART + pb + 6 * DH + d, gwc6); tl.store(GWC_PART + pb + 7 * DH + d, gwc7)
    if HAS_NEXT:
        tl.store(GNK_PART + pb + 0 * DH + d, gnk0); tl.store(GNK_PART + pb + 1 * DH + d, gnk1)
        tl.store(GNK_PART + pb + 2 * DH + d, gnk2); tl.store(GNK_PART + pb + 3 * DH + d, gnk3)
        tl.store(GNK_PART + pb + 4 * DH + d, gnk4); tl.store(GNK_PART + pb + 5 * DH + d, gnk5)
        tl.store(GNK_PART + pb + 6 * DH + d, gnk6); tl.store(GNK_PART + pb + 7 * DH + d, gnk7)


# =============================================================================
# 5. @torch.library.custom_op Wrappers (100% fullgraph=True + CUDA-Graph safe)
# =============================================================================

@torch.library.custom_op("nanogpt::bf_read_stats_fwd", mutates_args=())
def _op_read_stats_fwd(x: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    xc, kc = x.contiguous(), k.contiguous()
    ex = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    sr = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    invx = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    _bf_read_stats_fwd[(B * T * G,)](
        xc, kc, ex, sr, invx,
        G=G, N=N, DH=Dh, INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh,
        INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N, num_warps=1,
    )
    return ex, sr, invx


@_op_read_stats_fwd.register_fake
def _(x: Tensor, k: Tensor):
    B, T, G, N, _ = x.shape
    return (
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("nanogpt::bf_read_stats_bwd", mutates_args=())
def _op_read_stats_bwd(x: Tensor, k: Tensor, invx: Tensor, gex: Tensor, gsr: Tensor) -> tuple[Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, kc = x.contiguous(), k.contiguous()
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    gx = torch.empty_like(xc)
    gk_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
    _bf_read_stats_bwd[(n_chunks * G,)](
        xc, kc, invx.contiguous(), gex.contiguous(), gsr.contiguous(), gx, gk_part, BT,
        G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N,
        num_warps=1,
    )
    return gx, gk_part.sum(dim=0).to(kc.dtype)


@_op_read_stats_bwd.register_fake
def _(x: Tensor, k: Tensor, invx: Tensor, gex: Tensor, gsr: Tensor):
    return torch.empty_like(x), torch.empty_like(k)


@torch.library.custom_op("nanogpt::bf_read_reduce_fwd", mutates_args=())
def _op_read_reduce_fwd(x: Tensor, rc: Tensor, dr: Tensor) -> Tensor:
    B, T, G, N, Dh = x.shape
    R, BT = rc.shape[0], B * T
    xc, rcc, drc = x.contiguous(), rc.contiguous(), dr.contiguous()
    u = torch.empty((R, B, T, G, Dh), device=x.device, dtype=x.dtype)
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    _bf_read_reduce_fwd[(n_chunks * G,)](
        xc, rcc, drc, u, BT, B * T * G * Dh, G=G, N=N, DH=Dh, R=R, CHUNK_T=chunk_t, num_warps=1,
    )
    return u


@_op_read_reduce_fwd.register_fake
def _(x: Tensor, rc: Tensor, dr: Tensor):
    B, T, G, _, Dh = x.shape
    R = rc.shape[0]
    return torch.empty((R, B, T, G, Dh), device=x.device, dtype=x.dtype)


@torch.library.custom_op("nanogpt::bf_read_reduce_bwd", mutates_args=())
def _op_read_reduce_bwd(x: Tensor, rc: Tensor, dr: Tensor, gu: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    R, BT = rc.shape[0], B * T
    xc, rcc, drc = x.contiguous(), rc.contiguous(), dr.contiguous()
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    gx = torch.empty_like(xc)
    gdr = torch.empty_like(drc)
    grc_part = torch.empty((n_chunks, R, G, N, Dh), device=xc.device, dtype=torch.float32)
    _bf_read_reduce_bwd[(n_chunks * G,)](
        xc, rcc, drc, gu.contiguous(), gx, gdr, grc_part, BT, B * T * G * Dh,
        G=G, N=N, DH=Dh, R=R, CHUNK_T=chunk_t, num_warps=1,
    )
    return gx, grc_part.sum(dim=0).to(rcc.dtype), gdr


@_op_read_reduce_bwd.register_fake
def _(x: Tensor, rc: Tensor, dr: Tensor, gu: Tensor):
    return torch.empty_like(x), torch.empty_like(rc), torch.empty_like(dr)


@torch.library.custom_op("nanogpt::bf_write_stats_fwd", mutates_args=())
def _op_write_stats_fwd(x: Tensor, y: Tensor, k: Tensor, invx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, yc, kc, invxc = x.contiguous(), y.contiguous(), k.contiguous(), invx.contiguous()
    m = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    sy = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
    invy = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    _bf_write_stats_fwd[(n_chunks * G,)](
        xc, yc, kc, invxc, m, sy, invy, BT,
        G=G, N=N, DH=Dh, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
    )
    return m, sy, invy


@_op_write_stats_fwd.register_fake
def _(x: Tensor, y: Tensor, k: Tensor, invx: Tensor):
    B, T, G, N, _ = x.shape
    return (
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G, N), device=x.device, dtype=torch.float32),
        torch.empty((B, T, G), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("nanogpt::bf_write_stats_bwd", mutates_args=())
def _op_write_stats_bwd(
    x: Tensor, y: Tensor, k: Tensor, invx: Tensor, invy: Tensor, gm: Tensor, gsy: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    BT = B * T
    xc, yc, kc = x.contiguous(), y.contiguous(), k.contiguous()
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    gx = torch.empty_like(xc)
    gy = torch.empty_like(yc)
    gk_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
    _bf_write_stats_bwd[(n_chunks * G,)](
        xc, yc, kc, invx.contiguous(), invy.contiguous(), gm.contiguous(), gsy.contiguous(),
        gx, gy, gk_part, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
    )
    return gx, gy, gk_part.sum(dim=0).to(kc.dtype)


@_op_write_stats_bwd.register_fake
def _(x: Tensor, y: Tensor, k: Tensor, invx: Tensor, invy: Tensor, gm: Tensor, gsy: Tensor):
    return torch.empty_like(x), torch.empty_like(y), torch.empty_like(k)


@torch.library.custom_op("nanogpt::bf_write_nextstats_fwd", mutates_args=())
def _op_write_nextstats_fwd(
    x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
    next_k: Tensor, reverse_bf: bool, has_next: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    assert N in (4, 8)
    xc, yc = x.contiguous(), y.contiguous()
    thc = theta.contiguous()
    wcc, dwc, gc = wc.contiguous(), dw.contiguous(), ggate.contiguous()
    nkc = next_k.contiguous() if has_next else wcc
    xo = torch.empty_like(xc)
    if has_next:
        nex = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        nsr = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        ninv = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
    else:
        nex = torch.empty((1,), device=x.device, dtype=torch.float32)
        nsr = torch.empty((1,), device=x.device, dtype=torch.float32)
        ninv = torch.empty((1,), device=x.device, dtype=torch.float32)
    if N == 4:
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        _bf4_write_nextstats_fwd[(n_chunks * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, xo, nex, nsr, ninv, BT,
            G=G, DH=Dh, CHUNK_T=chunk_t, INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
        )
    else:
        _bf8_write_nextstats_fwd[(B * T * G,)](
            xc, yc, thc, wcc, dwc, gc, nkc, xo, nex, nsr, ninv,
            G=G, DH=Dh, INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
        )
    return xo, nex, nsr, ninv


@_op_write_nextstats_fwd.register_fake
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


@torch.library.custom_op("nanogpt::bf_write_nextstats_bwd", mutates_args=())
def _op_write_nextstats_bwd(
    x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
    next_k: Tensor, xo: Tensor, ninv: Tensor, go: Tensor, gnex: Tensor, gnsr: Tensor,
    reverse_bf: bool, has_next: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, G, N, Dh = x.shape
    assert N in (4, 8)
    BT = B * T
    xc, yc = x.contiguous(), y.contiguous()
    thc = theta.contiguous()
    wcc, dwc, gc = wc.contiguous(), dw.contiguous(), ggate.contiguous()
    nkc = next_k.contiguous() if has_next else wcc
    xoc = xo.contiguous() if has_next else wcc
    ninvc = ninv.contiguous() if has_next else wcc
    goc = go.contiguous()
    gnexc = gnex.contiguous() if has_next else goc
    gnsrc = gnsr.contiguous() if has_next else goc
    chunk_t, n_chunks = _pick_bwd_chunk(BT)
    gx = torch.empty_like(xc)
    gy = torch.empty_like(yc)
    gth = torch.empty_like(thc)
    gdw = torch.empty_like(dwc)
    gg = torch.empty_like(gc)
    gwc_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
    gnk_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32) if has_next else gwc_part
    kernel = _bf4_write_nextstats_bwd if N == 4 else _bf8_write_nextstats_bwd
    kernel[(n_chunks * G,)](
        xc, yc, thc, wcc, dwc, gc, nkc, xoc, ninvc,
        goc, gnexc, gnsrc,
        gx, gy, gth, gdw, gg, gwc_part, gnk_part, BT,
        G=G, DH=Dh, CHUNK_T=chunk_t,
        INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
        REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
    )
    gwc = gwc_part.sum(dim=0).to(wcc.dtype)
    gnk = gnk_part.sum(dim=0).to(nkc.dtype) if has_next else torch.empty((1,), device=xc.device, dtype=wcc.dtype)
    return gx, gy, gth, gwc, gdw, gg, gnk


@_op_write_nextstats_bwd.register_fake
def _(x: Tensor, y: Tensor, theta: Tensor, wc: Tensor, dw: Tensor, ggate: Tensor,
      next_k: Tensor, xo: Tensor, ninv: Tensor, go: Tensor, gnex: Tensor, gnsr: Tensor,
      reverse_bf: bool, has_next: bool):
    gnk = torch.empty_like(next_k) if has_next else torch.empty((1,), device=x.device, dtype=wc.dtype)
    return (
        torch.empty_like(x), torch.empty_like(y), torch.empty_like(theta),
        torch.empty_like(wc), torch.empty_like(dw), torch.empty_like(ggate), gnk,
    )


# =============================================================================
# 6. Autograd Functions & Reusable ButterflySublayer Module
# =============================================================================

class _ReadStatsAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, k: Tensor):
        ex, sr, invx = torch.ops.nanogpt.bf_read_stats_fwd(x, k)
        ctx.save_for_backward(x, k, invx)
        return ex, sr, invx

    @staticmethod
    def backward(ctx, gex: Tensor, gsr: Tensor, _ginvx: Tensor | None):
        x, k, invx = ctx.saved_tensors
        gx, gk = torch.ops.nanogpt.bf_read_stats_bwd(x, k, invx, gex, gsr)
        return gx, gk


class _ReadReduceAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, rc: Tensor, dr: Tensor):
        ctx.save_for_backward(x, rc, dr)
        return torch.ops.nanogpt.bf_read_reduce_fwd(x, rc, dr)

    @staticmethod
    def backward(ctx, gu: Tensor):
        x, rc, dr = ctx.saved_tensors
        return torch.ops.nanogpt.bf_read_reduce_bwd(x, rc, dr, gu)


class _WriteStatsAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, y: Tensor, k: Tensor, invx: Tensor):
        m, sy, invy = torch.ops.nanogpt.bf_write_stats_fwd(x, y, k, invx)
        ctx.save_for_backward(x, y, k, invx, invy)
        return m, sy

    @staticmethod
    def backward(ctx, gm: Tensor, gsy: Tensor):
        x, y, k, invx, invy = ctx.saved_tensors
        gx, gy, gk = torch.ops.nanogpt.bf_write_stats_bwd(x, y, k, invx, invy, gm, gsy)
        return gx, gy, gk, None


class _WriteNextStatsAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, theta, wc, dw, ggate, next_k, reverse_bf: bool):
        has_next = next_k is not None
        nk_in = next_k if has_next else wc
        xo, nex, nsr, ninv = torch.ops.nanogpt.bf_write_nextstats_fwd(
            x, y, theta, wc, dw, ggate, nk_in, reverse_bf, has_next
        )
        ctx.has_next = has_next
        ctx.reverse_bf = reverse_bf
        if has_next:
            ctx.save_for_backward(x, y, theta, wc, dw, ggate, nk_in, xo, ninv)
            return xo, nex, nsr, ninv
        ctx.save_for_backward(x, y, theta, wc, dw, ggate)
        return xo

    @staticmethod
    def backward(ctx, *grads):
        has_next, reverse_bf = ctx.has_next, ctx.reverse_bf
        if has_next:
            x, y, theta, wc, dw, ggate, nk_in, xo, ninv = ctx.saved_tensors
            go, gnex, gnsr = grads[0], grads[1], grads[2]
        else:
            x, y, theta, wc, dw, ggate = ctx.saved_tensors
            nk_in = xo = ninv = wc
            go = grads[0]
            gnex = gnsr = go
        gx, gy, gth, gwc, gdw, gg, gnk = torch.ops.nanogpt.bf_write_nextstats_bwd(
            x, y, theta, wc, dw, ggate, nk_in, xo, ninv, go, gnex, gnsr, reverse_bf, has_next
        )
        return gx, gy, gth, gwc, gdw, gg, (gnk if has_next else None), None


def _bf_rms_norm(x: Tensor, dim: int, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


class FullButterflySublayer(nn.Module):
    """Exact #1 NextTransformer / #1 SWE-PreTrain ButterflyRes sublayer, fullgraph=True safe."""

    def __init__(self, width: int, groups: int, streams: int, n_roles: int, rank: int, reverse_bf: bool):
        super().__init__()
        assert streams in (4, 8)
        assert width % groups == 0 and (width // groups) in (32, 64, 128)
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = streams
        self.n_roles = n_roles
        self.ng = groups * streams
        self.rank = rank
        self.reverse_bf = reverse_bf
        self.n_angles = 4 if streams == 4 else 12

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
        e_x, s_r, inv_x = pre_stats if pre_stats is not None else _ReadStatsAutograd.apply(X, self.K)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
        h_r = _bf_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
        u = _ReadReduceAutograd.apply(X, self.R_c, dr)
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
        m, s_y = _WriteStatsAutograd.apply(X, yh, self.K, inv_x)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
        h_w = _bf_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
        theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
        res = _WriteNextStatsAutograd.apply(X, yh, theta, self.W_c, dw, g, next_K, self.reverse_bf)
        return (res[0], res[1:]) if next_K is not None else (res, None)
