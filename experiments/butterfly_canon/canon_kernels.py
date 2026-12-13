"""Fused Triton 4-tap causal depthwise residual convolution (Canon layer) in native [B, T, C] layout.

Computes y[b, t, c] = x[b, t, c] + sum_{k=0..3} w[c, k] * x[b, t - (3 - k), c] (zero-padded for t < 3 - k),
eliminating transpose(1, 2), F.pad, and cuDNN depthwise conv launch overhead across 161 Canon sites per pass.
Falls back cleanly to pure PyTorch F.conv1d on CPU, FakeTensor, or non-4-tap kernels for exact cost auditing.
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils._python_dispatch import _len_torch_dispatch_stack

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def can_use_canon_triton(x: torch.Tensor, size: int) -> bool:
    return (
        HAS_TRITON
        and size == 4
        and os.environ.get("BUTTERFLY_CANON_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and x.ndim == 3
        and _len_torch_dispatch_stack() == 0
    )


if HAS_TRITON:
    @triton.jit
    def _canon4_fwd_kernel(
        X_ptr, W_ptr, Y_ptr,
        stride_xb, stride_xt, stride_xc,
        stride_yb, stride_yt, stride_yc,
        B, T, C,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T

        # w layout: [C, 4] where k=0 is lag 3 (t-3), k=1 is lag 2 (t-2), k=2 is lag 1 (t-1), k=3 is lag 0 (t)
        w0 = tl.load(W_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        base_x = X_ptr + pid_b * stride_xb
        t0 = offs_t[:, None]
        c0 = offs_c[None, :]

        m0 = mask_t[:, None] & mask_c[None, :]
        x_cur = tl.load(base_x + t0 * stride_xt + c0 * stride_xc, mask=m0, other=0.0).to(tl.float32)

        t_m1 = t0 - 1
        x_m1 = tl.load(base_x + t_m1 * stride_xt + c0 * stride_xc, mask=(t_m1 >= 0) & m0, other=0.0).to(tl.float32)
        t_m2 = t0 - 2
        x_m2 = tl.load(base_x + t_m2 * stride_xt + c0 * stride_xc, mask=(t_m2 >= 0) & m0, other=0.0).to(tl.float32)
        t_m3 = t0 - 3
        x_m3 = tl.load(base_x + t_m3 * stride_xt + c0 * stride_xc, mask=(t_m3 >= 0) & m0, other=0.0).to(tl.float32)

        y = x_cur + w3[None, :] * x_cur + w2[None, :] * x_m1 + w1[None, :] * x_m2 + w0[None, :] * x_m3
        tl.store(Y_ptr + pid_b * stride_yb + t0 * stride_yt + c0 * stride_yc, y.to(Y_ptr.dtype.element_ty), mask=m0)

    @triton.jit
    def _canon4_bwd_kernel(
        DY_ptr, X_ptr, W_ptr, DX_ptr, DW_partial_ptr,
        stride_dyb, stride_dyt, stride_dyc,
        stride_xb, stride_xt, stride_xc,
        stride_dxb, stride_dxt, stride_dxc,
        B, T, C, N_TBLOCKS,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_b = tl.program_id(2)

        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_t = offs_t < T
        m0 = mask_t[:, None] & mask_c[None, :]

        w0 = tl.load(W_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        base_dy = DY_ptr + pid_b * stride_dyb
        base_x = X_ptr + pid_b * stride_xb
        t0 = offs_t[:, None]
        c0 = offs_c[None, :]

        dy0 = tl.load(base_dy + t0 * stride_dyt + c0 * stride_dyc, mask=m0, other=0.0).to(tl.float32)
        t_p1 = t0 + 1
        dy1 = tl.load(base_dy + t_p1 * stride_dyt + c0 * stride_dyc, mask=(t_p1 < T) & m0, other=0.0).to(tl.float32)
        t_p2 = t0 + 2
        dy2 = tl.load(base_dy + t_p2 * stride_dyt + c0 * stride_dyc, mask=(t_p2 < T) & m0, other=0.0).to(tl.float32)
        t_p3 = t0 + 3
        dy3 = tl.load(base_dy + t_p3 * stride_dyt + c0 * stride_dyc, mask=(t_p3 < T) & m0, other=0.0).to(tl.float32)

        dx = dy0 + w3[None, :] * dy0 + w2[None, :] * dy1 + w1[None, :] * dy2 + w0[None, :] * dy3
        tl.store(DX_ptr + pid_b * stride_dxb + t0 * stride_dxt + c0 * stride_dxc, dx.to(DX_ptr.dtype.element_ty), mask=m0)

        # Partial dW for this (b, pid_t) tile: shape [B * N_TBLOCKS, C, 4]
        x0 = tl.load(base_x + t0 * stride_xt + c0 * stride_xc, mask=m0, other=0.0).to(tl.float32)
        dw3 = tl.sum(dy0 * x0, axis=0)
        dw2 = tl.sum(dy1 * x0, axis=0)
        dw1 = tl.sum(dy2 * x0, axis=0)
        dw0 = tl.sum(dy3 * x0, axis=0)

        row_id = pid_b * N_TBLOCKS + pid_t
        base_dw = DW_partial_ptr + row_id * (C * 4) + offs_c * 4
        tl.store(base_dw + 0, dw0, mask=mask_c)
        tl.store(base_dw + 1, dw1, mask=mask_c)
        tl.store(base_dw + 2, dw2, mask=mask_c)
        tl.store(base_dw + 3, dw3, mask=mask_c)


class _Canon4TritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        # weight: [C, 1, 4]
        x_c = x.contiguous()
        w_flat = weight.to(x_c.dtype).reshape(-1, 4).contiguous()
        B, T, C = x_c.shape
        y = torch.empty_like(x_c)
        BLOCK_T, BLOCK_C = 32, 64
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(T, BLOCK_T), B)
        _canon4_fwd_kernel[grid](
            x_c, w_flat, y,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            y.stride(0), y.stride(1), y.stride(2),
            B, T, C,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(x_c, w_flat)
        ctx.weight_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_flat = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, T, C = x_c.shape
        dx = torch.empty_like(x_c)
        BLOCK_T, BLOCK_C = 32, 64
        n_tblocks = triton.cdiv(T, BLOCK_T)
        dw_partial = torch.empty((B * n_tblocks, C, 4), device=x_c.device, dtype=torch.float32)
        grid = (triton.cdiv(C, BLOCK_C), n_tblocks, B)
        _canon4_bwd_kernel[grid](
            dy_c, x_c, w_flat, dx, dw_partial,
            dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2),
            B, T, C, n_tblocks,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dw = dw_partial.sum(dim=0).view(C, 1, 4).to(ctx.weight_dtype)
        return dx, dw


def triton_canon4(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _Canon4TritonFn.apply(x, weight)
