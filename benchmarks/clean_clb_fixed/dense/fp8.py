# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dynamic-scale FP8 for shared attention and MLP weights."""

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _pack(x, row, col, scale, m, n: tl.constexpr, limit: tl.constexpr):
    pid = tl.program_id(0)
    i = pid // (n // 128) * 64 + tl.arange(0, 64)
    j = pid % (n // 128) * 128 + tl.arange(0, 128)
    inds = i[:, None] * n + j[None, :]
    values = tl.load(x + inds).to(tl.float32) / tl.load(scale)
    q = tl.maximum(-limit, tl.minimum(limit, values)).to(row.dtype.element_ty)
    tl.store(row + inds, q)
    tl.store(col + j[:, None] * m + i[None, :], tl.trans(q))


@torch.library.custom_op("bf_p0::pack", mutates_args=())
def pack(x: Tensor, backward: bool) -> tuple[Tensor, Tensor, Tensor]:
    dt = torch.float8_e5m2 if backward else torch.float8_e4m3fn
    limit = torch.finfo(dt).max
    m, n = x.shape
    assert m % 64 == n % 128 == 0
    x = x.contiguous()
    scale = (torch.linalg.vector_norm(x, ord=float("inf")).float() / limit).clamp_min(1e-12).view(1)
    # Both layouts share the same scale. Saving the transpose here avoids
    # re-quantizing activations and weights when forming dW and dX.
    row = torch.empty_like(x, dtype=dt)
    col = x.new_empty((n, m), dtype=dt)
    _pack[(m // 64 * (n // 128),)](x, row, col, scale, m, n, limit, num_warps=4)
    return row, col, scale


@pack.register_fake
def _fake(x, backward):
    dt = torch.float8_e5m2 if backward else torch.float8_e4m3fn
    return (
        x.new_empty(x.shape, dtype=dt),
        x.new_empty(x.T.shape, dtype=dt),
        x.new_empty((1,), dtype=torch.float32),
    )


def mm(a: Tensor, bt: Tensor, sa: Tensor, sb: Tensor) -> Tensor:
    return torch._scaled_mm(a, bt.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=False)


class FP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor) -> Tensor:
        a, at, sa = pack(x, False)
        b, bt, sb = pack(w, False)
        ctx.save_for_backward(at, bt, sa, sb)
        return mm(a, b, sa, sb)

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        at, bt, sa, sb = ctx.saved_tensors
        g, gt, sg = pack(grad, True)
        return mm(g, bt, sg, sb), mm(gt, at, sg, sa)


def project(x: Tensor, w: Tensor, fp8: bool) -> Tensor:
    if not fp8:
        return torch.nn.functional.linear(x, w)
    return FP8.apply(x.flatten(0, 1), w).view(*x.shape[:2], w.shape[0])


def check_fp8() -> list[float]:
    torch.manual_seed(998)
    x, w, g = [
        torch.randn(*s, dtype=torch.bfloat16, device="cuda")
        for s in ((1, 512, 1024), (2048, 1024), (1, 512, 2048))
    ]
    x.requires_grad_()
    w.requires_grad_()

    def run(low):
        y = project(x, w, low)
        return (y, *torch.autograd.grad(y, (x, w), g))

    errs = [(a.float() - b.float()).norm() / b.float().norm() for a, b in zip(run(True), run(False))]
    assert max(errs).item() < 0.09, errs
    return torch.stack(errs).tolist()
