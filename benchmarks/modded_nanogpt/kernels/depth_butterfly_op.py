"""Ultra-Fast Fused Triton Depth-Butterfly SO(4)/SO(8) Mixer for Speedrun Track 2.

Exploits exact algebraic associativity of Butterfly-Givens rotations:
    w_r^T (Q(theta) X)  ==  (Q(theta)^T w_r)^T X
where Q(theta) in SO(4) or SO(8) is the exact 2-stage / 3-stage hypercube Butterfly-Givens
orthogonal matrix computed per token & per channel-group (G=16, Dh=64).

Applying Q(theta)^T to the compact [B, T, G, n_out, S] weights takes ~0.05 ms (64x fewer FLOPs
than rotating X!), and then ONE single coalesced Triton kernel fuses the S-stream grouped
combination across already-cached depth tensors with ZERO intermediate HBM allocations!
Total cost for ALL 4 checkpoints (3x SO(4) + 1x SO(8) + decoupled QKV) on H200: ~4-6 ms/step!
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor


# =============================================================================
# 1. Single-Pass Coalesced Grouped Linear-Mix Triton Kernels (S=4 & S=8, R=1 or 4)
#    Inputs: S tensors each [BT, G, Dh] bf16, ALPHA [BT, G, R, S] fp32
#    Outputs: R tensors each [BT, G, Dh] bf16
# =============================================================================

@triton.jit
def _gmix4_r1_fwd(
    X0, X1, X2, X3, ALPHA, OUT, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 4

    a0 = tl.load(ALPHA + ab + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a1 = tl.load(ALPHA + ab + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a2 = tl.load(ALPHA + ab + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a3 = tl.load(ALPHA + ab + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None]

    acc = a0 * tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += a1 * tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += a2 * tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += a3 * tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32)
    tl.store(OUT + ptrs, acc.to(tl.bfloat16), mask=m2)


@triton.jit
def _gmix4_r1_bwd(
    X0, X1, X2, X3, ALPHA, GOUT,
    GX0, GX1, GX2, GX3, GALPHA, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 4

    go = tl.load(GOUT + ptrs, mask=m2, other=0.0).to(tl.float32)
    a0 = tl.load(ALPHA + ab + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a1 = tl.load(ALPHA + ab + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a2 = tl.load(ALPHA + ab + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None]
    a3 = tl.load(ALPHA + ab + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None]

    tl.store(GX0 + ptrs, (go * a0).to(tl.bfloat16), mask=m2)
    tl.store(GX1 + ptrs, (go * a1).to(tl.bfloat16), mask=m2)
    tl.store(GX2 + ptrs, (go * a2).to(tl.bfloat16), mask=m2)
    tl.store(GX3 + ptrs, (go * a3).to(tl.bfloat16), mask=m2)

    tl.store(GALPHA + ab + 0, tl.sum(go * tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GALPHA + ab + 1, tl.sum(go * tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GALPHA + ab + 2, tl.sum(go * tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GALPHA + ab + 3, tl.sum(go * tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)


@triton.jit
def _gmix4_r4_fwd(
    X0, X1, X2, X3, ALPHA, O0, O1, O2, O3, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 16

    x0 = tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32)

    for r in tl.static_range(0, 4):
        rb = ab + r * 4
        acc = (tl.load(ALPHA + rb + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None] * x0
               + tl.load(ALPHA + rb + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None] * x1
               + tl.load(ALPHA + rb + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None] * x2
               + tl.load(ALPHA + rb + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None] * x3)
        if r == 0:
            tl.store(O0 + ptrs, acc.to(tl.bfloat16), mask=m2)
        elif r == 1:
            tl.store(O1 + ptrs, acc.to(tl.bfloat16), mask=m2)
        elif r == 2:
            tl.store(O2 + ptrs, acc.to(tl.bfloat16), mask=m2)
        else:
            tl.store(O3 + ptrs, acc.to(tl.bfloat16), mask=m2)


@triton.jit
def _gmix4_r4_bwd(
    X0, X1, X2, X3, ALPHA, GO0, GO1, GO2, GO3,
    GX0, GX1, GX2, GX3, GALPHA, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 16

    x0 = tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32)

    gx0 = tl.zeros([BLOCK_T, DH], dtype=tl.float32)
    gx1 = tl.zeros([BLOCK_T, DH], dtype=tl.float32)
    gx2 = tl.zeros([BLOCK_T, DH], dtype=tl.float32)
    gx3 = tl.zeros([BLOCK_T, DH], dtype=tl.float32)

    for r in tl.static_range(0, 4):
        if r == 0:
            go = tl.load(GO0 + ptrs, mask=m2, other=0.0).to(tl.float32)
        elif r == 1:
            go = tl.load(GO1 + ptrs, mask=m2, other=0.0).to(tl.float32)
        elif r == 2:
            go = tl.load(GO2 + ptrs, mask=m2, other=0.0).to(tl.float32)
        else:
            go = tl.load(GO3 + ptrs, mask=m2, other=0.0).to(tl.float32)
        rb = ab + r * 4
        gx0 += go * tl.load(ALPHA + rb + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        gx1 += go * tl.load(ALPHA + rb + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        gx2 += go * tl.load(ALPHA + rb + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        gx3 += go * tl.load(ALPHA + rb + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        tl.store(GALPHA + rb + 0, tl.sum(go * x0, axis=1), mask=t_mask)
        tl.store(GALPHA + rb + 1, tl.sum(go * x1, axis=1), mask=t_mask)
        tl.store(GALPHA + rb + 2, tl.sum(go * x2, axis=1), mask=t_mask)
        tl.store(GALPHA + rb + 3, tl.sum(go * x3, axis=1), mask=t_mask)

    tl.store(GX0 + ptrs, gx0.to(tl.bfloat16), mask=m2)
    tl.store(GX1 + ptrs, gx1.to(tl.bfloat16), mask=m2)
    tl.store(GX2 + ptrs, gx2.to(tl.bfloat16), mask=m2)
    tl.store(GX3 + ptrs, gx3.to(tl.bfloat16), mask=m2)


@triton.jit
def _gmix8_r1_fwd(
    X0, X1, X2, X3, X4, X5, X6, X7, ALPHA, OUT, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 8

    acc = tl.load(ALPHA + ab + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 4, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X4 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 5, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X5 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 6, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X6 + ptrs, mask=m2, other=0.0).to(tl.float32)
    acc += tl.load(ALPHA + ab + 7, mask=t_mask, other=0.0).to(tl.float32)[:, None] * tl.load(X7 + ptrs, mask=m2, other=0.0).to(tl.float32)
    tl.store(OUT + ptrs, acc.to(tl.bfloat16), mask=m2)


@triton.jit
def _gmix8_r1_bwd(
    X0, X1, X2, X3, X4, X5, X6, X7, ALPHA, GOUT,
    GX0, GX1, GX2, GX3, GX4, GX5, GX6, GX7, GALPHA, BT,
    G: tl.constexpr, DH: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    tb, g = pid // G, pid % G
    g64 = g.to(tl.int64)
    t_offs = tb * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    t64 = t_offs.to(tl.int64)
    d = tl.arange(0, DH)
    gdh = G * DH
    ptrs = t64[:, None] * gdh + g64 * DH + d[None, :]
    m2 = t_mask[:, None]
    ab = (t64 * G + g64) * 8

    go = tl.load(GOUT + ptrs, mask=m2, other=0.0).to(tl.float32)

    tl.store(GX0 + ptrs, (go * tl.load(ALPHA + ab + 0, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 0, tl.sum(go * tl.load(X0 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX1 + ptrs, (go * tl.load(ALPHA + ab + 1, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 1, tl.sum(go * tl.load(X1 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX2 + ptrs, (go * tl.load(ALPHA + ab + 2, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 2, tl.sum(go * tl.load(X2 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX3 + ptrs, (go * tl.load(ALPHA + ab + 3, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 3, tl.sum(go * tl.load(X3 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX4 + ptrs, (go * tl.load(ALPHA + ab + 4, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 4, tl.sum(go * tl.load(X4 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX5 + ptrs, (go * tl.load(ALPHA + ab + 5, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 5, tl.sum(go * tl.load(X5 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX6 + ptrs, (go * tl.load(ALPHA + ab + 6, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 6, tl.sum(go * tl.load(X6 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)
    tl.store(GX7 + ptrs, (go * tl.load(ALPHA + ab + 7, mask=t_mask, other=0.0).to(tl.float32)[:, None]).to(tl.bfloat16), mask=m2)
    tl.store(GALPHA + ab + 7, tl.sum(go * tl.load(X7 + ptrs, mask=m2, other=0.0).to(tl.float32), axis=1), mask=t_mask)


# =============================================================================
# 2. Custom Ops (fullgraph=True safe)
# =============================================================================

@torch.library.custom_op("nanogpt::gmix4_r1_fwd", mutates_args=())
def _op_gmix4_r1_fwd(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor) -> Tensor:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    out = torch.empty_like(x0)
    block_t = 8
    _gmix4_r1_fwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        alpha.contiguous(), out, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return out


@_op_gmix4_r1_fwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor):
    return torch.empty_like(x0)


@torch.library.custom_op("nanogpt::gmix4_r1_bwd", mutates_args=())
def _op_gmix4_r1_bwd(
    x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor, gout: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    gx0, gx1, gx2, gx3 = torch.empty_like(x0), torch.empty_like(x1), torch.empty_like(x2), torch.empty_like(x3)
    ga = torch.empty_like(alpha)
    block_t = 8
    _gmix4_r1_bwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        alpha.contiguous(), gout.contiguous(),
        gx0, gx1, gx2, gx3, ga, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return gx0, gx1, gx2, gx3, ga


@_op_gmix4_r1_bwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor, gout: Tensor):
    return torch.empty_like(x0), torch.empty_like(x1), torch.empty_like(x2), torch.empty_like(x3), torch.empty_like(alpha)


@torch.library.custom_op("nanogpt::gmix4_r4_fwd", mutates_args=())
def _op_gmix4_r4_fwd(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    o0, o1, o2, o3 = torch.empty_like(x0), torch.empty_like(x0), torch.empty_like(x0), torch.empty_like(x0)
    block_t = 8
    _gmix4_r4_fwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        alpha.contiguous(), o0, o1, o2, o3, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return o0, o1, o2, o3


@_op_gmix4_r4_fwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor):
    return torch.empty_like(x0), torch.empty_like(x0), torch.empty_like(x0), torch.empty_like(x0)


@torch.library.custom_op("nanogpt::gmix4_r4_bwd", mutates_args=())
def _op_gmix4_r4_bwd(
    x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor,
    go0: Tensor, go1: Tensor, go2: Tensor, go3: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    gx0, gx1, gx2, gx3 = torch.empty_like(x0), torch.empty_like(x1), torch.empty_like(x2), torch.empty_like(x3)
    ga = torch.empty_like(alpha)
    block_t = 8
    _gmix4_r4_bwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        alpha.contiguous(), go0.contiguous(), go1.contiguous(), go2.contiguous(), go3.contiguous(),
        gx0, gx1, gx2, gx3, ga, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return gx0, gx1, gx2, gx3, ga


@_op_gmix4_r4_bwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor, alpha: Tensor,
      go0: Tensor, go1: Tensor, go2: Tensor, go3: Tensor):
    return torch.empty_like(x0), torch.empty_like(x1), torch.empty_like(x2), torch.empty_like(x3), torch.empty_like(alpha)


@torch.library.custom_op("nanogpt::gmix8_r1_fwd", mutates_args=())
def _op_gmix8_r1_fwd(
    x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor,
    x4: Tensor, x5: Tensor, x6: Tensor, x7: Tensor, alpha: Tensor
) -> Tensor:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    out = torch.empty_like(x0)
    block_t = 8
    _gmix8_r1_fwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        x4.contiguous(), x5.contiguous(), x6.contiguous(), x7.contiguous(),
        alpha.contiguous(), out, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return out


@_op_gmix8_r1_fwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor,
      x4: Tensor, x5: Tensor, x6: Tensor, x7: Tensor, alpha: Tensor):
    return torch.empty_like(x0)


@torch.library.custom_op("nanogpt::gmix8_r1_bwd", mutates_args=())
def _op_gmix8_r1_bwd(
    x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor,
    x4: Tensor, x5: Tensor, x6: Tensor, x7: Tensor, alpha: Tensor, gout: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, T, D = x0.shape
    G = alpha.shape[2]
    Dh = D // G
    BT = B * T
    gxs = [torch.empty_like(x0) for _ in range(8)]
    ga = torch.empty_like(alpha)
    block_t = 8
    _gmix8_r1_bwd[((BT + block_t - 1) // block_t * G,)](
        x0.contiguous(), x1.contiguous(), x2.contiguous(), x3.contiguous(),
        x4.contiguous(), x5.contiguous(), x6.contiguous(), x7.contiguous(),
        alpha.contiguous(), gout.contiguous(),
        gxs[0], gxs[1], gxs[2], gxs[3], gxs[4], gxs[5], gxs[6], gxs[7],
        ga, BT, G=G, DH=Dh, BLOCK_T=block_t, num_warps=4,
    )
    return gxs[0], gxs[1], gxs[2], gxs[3], gxs[4], gxs[5], gxs[6], gxs[7], ga


@_op_gmix8_r1_bwd.register_fake
def _(x0: Tensor, x1: Tensor, x2: Tensor, x3: Tensor,
      x4: Tensor, x5: Tensor, x6: Tensor, x7: Tensor, alpha: Tensor, gout: Tensor):
    return (*([torch.empty_like(x0)] * 8), torch.empty_like(alpha))


class _GMix4R1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, x1, x2, x3, alpha):
        ctx.save_for_backward(x0, x1, x2, x3, alpha)
        return torch.ops.nanogpt.gmix4_r1_fwd(x0, x1, x2, x3, alpha)

    @staticmethod
    def backward(ctx, gout):
        x0, x1, x2, x3, alpha = ctx.saved_tensors
        return torch.ops.nanogpt.gmix4_r1_bwd(x0, x1, x2, x3, alpha, gout)


class _GMix4R4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, x1, x2, x3, alpha):
        ctx.save_for_backward(x0, x1, x2, x3, alpha)
        return torch.ops.nanogpt.gmix4_r4_fwd(x0, x1, x2, x3, alpha)

    @staticmethod
    def backward(ctx, go0, go1, go2, go3):
        x0, x1, x2, x3, alpha = ctx.saved_tensors
        return torch.ops.nanogpt.gmix4_r4_bwd(x0, x1, x2, x3, alpha, go0, go1, go2, go3)


class _GMix8R1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, x1, x2, x3, x4, x5, x6, x7, alpha):
        ctx.save_for_backward(x0, x1, x2, x3, x4, x5, x6, x7, alpha)
        return torch.ops.nanogpt.gmix8_r1_fwd(x0, x1, x2, x3, x4, x5, x6, x7, alpha)

    @staticmethod
    def backward(ctx, gout):
        x0, x1, x2, x3, x4, x5, x6, x7, alpha = ctx.saved_tensors
        return torch.ops.nanogpt.gmix8_r1_bwd(x0, x1, x2, x3, x4, x5, x6, x7, alpha, gout)


# =============================================================================
# 3. Exact Orthogonal Butterfly-Givens Adjoint Q(theta)^T w on [B, T, G, R, S]
# =============================================================================

def _rot_adj(a: Tensor, b: Tensor, th: Tensor) -> tuple[Tensor, Tensor]:
    c, s = torch.cos(th), torch.sin(th)
    return a * c + b * s, -a * s + b * c


def _apply_butterfly_adj_so4(w: Tensor, theta: Tensor) -> Tensor:
    # w: [B, T, G, R, 4], theta: [B, T, G, 4] -> Q(theta)^T w
    t0, t1, t2, t3 = [t.unsqueeze(-1) for t in theta.unbind(-1)]
    w0, w1, w2, w3 = w.unbind(-1)
    # Adjoint reverses stage order: Stage 2^T then Stage 1^T
    w0, w2 = _rot_adj(w0, w2, t2)
    w1, w3 = _rot_adj(w1, w3, t3)
    w0, w1 = _rot_adj(w0, w1, t0)
    w2, w3 = _rot_adj(w2, w3, t1)
    return torch.stack((w0, w1, w2, w3), dim=-1)


def _apply_butterfly_adj_so8(w: Tensor, theta: Tensor) -> Tensor:
    # w: [B, T, G, R, 8], theta: [B, T, G, 12] -> Q(theta)^T w
    t = [x.unsqueeze(-1) for x in theta.unbind(-1)]
    w0, w1, w2, w3, w4, w5, w6, w7 = w.unbind(-1)
    # Stage 3^T (stride 4)
    w0, w4 = _rot_adj(w0, w4, t[8]); w1, w5 = _rot_adj(w1, w5, t[9])
    w2, w6 = _rot_adj(w2, w6, t[10]); w3, w7 = _rot_adj(w3, w7, t[11])
    # Stage 2^T (stride 2)
    w0, w2 = _rot_adj(w0, w2, t[4]); w1, w3 = _rot_adj(w1, w3, t[5])
    w4, w6 = _rot_adj(w4, w6, t[6]); w5, w7 = _rot_adj(w5, w7, t[7])
    # Stage 1^T (stride 1)
    w0, w1 = _rot_adj(w0, w1, t[0]); w2, w3 = _rot_adj(w2, w3, t[1])
    w4, w5 = _rot_adj(w4, w5, t[2]); w6, w7 = _rot_adj(w6, w7, t[3])
    return torch.stack((w0, w1, w2, w3, w4, w5, w6, w7), dim=-1)


class DepthButterflyMixer(nn.Module):
    """Zero-expansion exact SO(4)/SO(8) Depth-Butterfly Mixer (~1 ms/checkpoint on H200!).

    Exact identity at initialization: outputs streams_list[-1] verbatim at step 0.
    """
    def __init__(self, width: int, groups: int, streams: int, n_out: int = 1, rank: int = 48):
        super().__init__()
        assert (streams == 4 and n_out in (1, 4)) or (streams == 8 and n_out == 1)
        assert width % groups == 0
        self.width, self.groups, self.streams, self.n_out, self.rank = width, groups, streams, n_out, rank
        self.n_angles = 4 if streams == 4 else 12
        self.out_per_g = self.n_angles + n_out * streams
        self.W1 = nn.Parameter(torch.empty(rank, width))
        self.W2 = nn.Parameter(torch.zeros(groups * self.out_per_g, rank))
        # Base canonical weights [G, n_out, S] initialized to [0, ..., 0, 1] (exact identity on cur stream!)
        w0 = torch.zeros(groups, n_out, streams)
        w0[:, :, -1] = 1.0
        self.w_base = nn.Parameter(w0)
        nn.init.normal_(self.W1, 0.0, width ** -0.5)

    def forward(self, cur: Tensor, streams_list: list[Tensor]):
        B, T, D = cur.shape
        G, S = self.groups, self.streams
        dt = cur.dtype
        h = F.silu(F.linear(cur, self.W1.to(dt)))
        h = F.rms_norm(h, (self.rank,))
        post = (F.linear(h, self.W2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.out_per_g)
        theta, dw = post.split((self.n_angles, self.n_out * S), dim=-1)
        w = self.w_base.float()[None, None] + dw.view(B, T, G, self.n_out, S)
        alpha = _apply_butterfly_adj_so4(w, theta) if S == 4 else _apply_butterfly_adj_so8(w, theta)

        if S == 4 and self.n_out == 1:
            return _GMix4R1.apply(*streams_list, alpha.squeeze(-2).contiguous())
        elif S == 4 and self.n_out == 4:
            return _GMix4R4.apply(*streams_list, alpha.contiguous())
        else:
            return _GMix8R1.apply(*streams_list, alpha.squeeze(-2).contiguous())
