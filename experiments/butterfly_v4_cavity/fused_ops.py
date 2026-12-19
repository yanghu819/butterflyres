"""Fused Triton primitives for Scalable ButterflyRes v4:
  1. temporal_mix_past3: Strictly-past 3-tap causal depthwise residual mix on [B, T, C]:
         y_t = x_t + w2 * x_{t-1} + w1 * x_{t-2} + w0 * x_{t-3}
     Drops collinear zero-lag w3 (which acted as an unbounded gain multiplier under wd=0.0).
  2. silu_rmsnorm: Single-launch fused SiLU + FP32 RMSNorm for low-rank router bottlenecks [B, T, R].

Both primitives fall back automatically to exact pure-PyTorch ops on CPU, FakeTensor, or active
TorchDispatchMode (e.g., NextTransformer cost ledger / FakeTensor calibration audits).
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


def can_use_v4_fused(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("BUTTERFLY_V4_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
    )


def ref_silu_rmsnorm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = F.silu(z).float()
    return (a * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + eps)).to(z.dtype)


def ref_temporal_mix_past3(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Strictly-past causal depthwise residual mix: y_t = x_t + sum_{k=1..K} w_{K-k} * x_{t-k}.

    weight: [C, 1, K] where weight[:, 0, K-1] multiplies x_{t-1} and weight[:, 0, 0] multiplies x_{t-K}.
    """
    k = weight.shape[-1]
    # Pad left by k, drop last element -> length T + k - 1 -> conv1d(kernel=k) produces length T with strictly past taps!
    x_past = F.pad(x.transpose(1, 2), (k, 0))[:, :, :-1]
    y = F.conv1d(x_past, weight.to(x.dtype), groups=x.shape[-1])
    return x + y.transpose(1, 2)


if HAS_TRITON:
    @triton.jit
    def _past3_fwd_kernel(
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

        w0 = tl.load(W_ptr + offs_c * 3 + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * 3 + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * 3 + 2, mask=mask_c, other=0.0).to(tl.float32)

        base_x = X_ptr + pid_b * stride_xb
        t0 = offs_t[:, None]
        c0 = offs_c[None, :]
        m0 = mask_t[:, None] & mask_c[None, :]

        x_cur = tl.load(base_x + t0 * stride_xt + c0 * stride_xc, mask=m0, other=0.0).to(tl.float32)
        x_m1 = tl.load(base_x + (t0 - 1) * stride_xt + c0 * stride_xc, mask=(t0 >= 1) & m0, other=0.0).to(tl.float32)
        x_m2 = tl.load(base_x + (t0 - 2) * stride_xt + c0 * stride_xc, mask=(t0 >= 2) & m0, other=0.0).to(tl.float32)
        x_m3 = tl.load(base_x + (t0 - 3) * stride_xt + c0 * stride_xc, mask=(t0 >= 3) & m0, other=0.0).to(tl.float32)

        y = x_cur + w2[None, :] * x_m1 + w1[None, :] * x_m2 + w0[None, :] * x_m3
        tl.store(Y_ptr + pid_b * stride_yb + t0 * stride_yt + c0 * stride_yc, y.to(Y_ptr.dtype.element_ty), mask=m0)

    @triton.jit
    def _past3_bwd_kernel(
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

        w0 = tl.load(W_ptr + offs_c * 3 + 0, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + offs_c * 3 + 1, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + offs_c * 3 + 2, mask=mask_c, other=0.0).to(tl.float32)

        base_dy = DY_ptr + pid_b * stride_dyb
        base_x = X_ptr + pid_b * stride_xb
        t0 = offs_t[:, None]
        c0 = offs_c[None, :]

        dy0 = tl.load(base_dy + t0 * stride_dyt + c0 * stride_dyc, mask=m0, other=0.0).to(tl.float32)
        dy1 = tl.load(base_dy + (t0 + 1) * stride_dyt + c0 * stride_dyc, mask=(t0 + 1 < T) & m0, other=0.0).to(tl.float32)
        dy2 = tl.load(base_dy + (t0 + 2) * stride_dyt + c0 * stride_dyc, mask=(t0 + 2 < T) & m0, other=0.0).to(tl.float32)
        dy3 = tl.load(base_dy + (t0 + 3) * stride_dyt + c0 * stride_dyc, mask=(t0 + 3 < T) & m0, other=0.0).to(tl.float32)

        dx = dy0 + w2[None, :] * dy1 + w1[None, :] * dy2 + w0[None, :] * dy3
        tl.store(DX_ptr + pid_b * stride_dxb + t0 * stride_dxt + c0 * stride_dxc, dx.to(DX_ptr.dtype.element_ty), mask=m0)

        x0 = tl.load(base_x + t0 * stride_xt + c0 * stride_xc, mask=m0, other=0.0).to(tl.float32)
        row_id = pid_b * N_TBLOCKS + pid_t
        base_dw = DW_partial_ptr + row_id * (C * 3) + offs_c * 3
        tl.store(base_dw + 0, tl.sum(dy3 * x0, axis=0), mask=mask_c)
        tl.store(base_dw + 1, tl.sum(dy2 * x0, axis=0), mask=mask_c)
        tl.store(base_dw + 2, tl.sum(dy1 * x0, axis=0), mask=mask_c)

    @triton.jit
    def _silu_rmsnorm_fwd_kernel(
        Z_ptr, Y_ptr, R_ptr,
        N_rows, R, eps,
        BLOCK_R: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N_rows:
            return
        offs = tl.arange(0, BLOCK_R)
        mask = offs < R
        z = tl.load(Z_ptr + row * R + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(z)
        a = z * sig
        a_masked = tl.where(mask, a, 0.0)
        mean_sq = tl.sum(a_masked * a_masked, axis=0) / R
        r = tl.rsqrt(mean_sq + eps)
        y = a * r
        tl.store(Y_ptr + row * R + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)
        tl.store(R_ptr + row, r)

    @triton.jit
    def _silu_rmsnorm_bwd_kernel(
        Z_ptr, DY_ptr, R_ptr, DZ_ptr,
        N_rows, R,
        BLOCK_R: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N_rows:
            return
        offs = tl.arange(0, BLOCK_R)
        mask = offs < R
        z = tl.load(Z_ptr + row * R + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * R + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R_ptr + row).to(tl.float32)

        sig = tl.sigmoid(z)
        a = z * sig
        y = a * r
        dot = tl.sum(tl.where(mask, dy * y, 0.0), axis=0)
        da = r * (dy - (dot / R) * y)
        dsilu = sig * (1.0 + z * (1.0 - sig))
        dz = da * dsilu
        tl.store(DZ_ptr + row * R + offs, dz.to(DZ_ptr.dtype.element_ty), mask=mask)


class _Past3TritonFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        x_c = x.contiguous()
        w_flat = weight.to(x_c.dtype).reshape(-1, 3).contiguous()
        B, T, C = x_c.shape
        y = torch.empty_like(x_c)
        BLOCK_T, BLOCK_C = 64, 128
        grid = (triton.cdiv(C, BLOCK_C), triton.cdiv(T, BLOCK_T), B)
        _past3_fwd_kernel[grid](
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
        BLOCK_T, BLOCK_C = 64, 128
        n_tblocks = triton.cdiv(T, BLOCK_T)
        dw_partial = torch.empty((B * n_tblocks, C, 3), device=x_c.device, dtype=torch.float32)
        grid = (triton.cdiv(C, BLOCK_C), n_tblocks, B)
        _past3_bwd_kernel[grid](
            dy_c, x_c, w_flat, dx, dw_partial,
            dy_c.stride(0), dy_c.stride(1), dy_c.stride(2),
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            dx.stride(0), dx.stride(1), dx.stride(2),
            B, T, C, n_tblocks,
            BLOCK_T=BLOCK_T, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dw = dw_partial.sum(dim=0).view(C, 1, 3).to(ctx.weight_dtype)
        return dx, dw


class _SiLURMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, eps: float):
        z_c = z.contiguous()
        orig_shape = z_c.shape
        R = orig_shape[-1]
        N_rows = z_c.numel() // R
        BLOCK_R = triton.next_power_of_2(R)
        y = torch.empty_like(z_c)
        r = torch.empty((N_rows,), device=z_c.device, dtype=torch.float32)
        _silu_rmsnorm_fwd_kernel[(N_rows,)](z_c, y, r, N_rows, R, eps, BLOCK_R=BLOCK_R, num_warps=2)
        ctx.save_for_backward(z_c, r)
        ctx.R = R
        ctx.BLOCK_R = BLOCK_R
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        z_c, r = ctx.saved_tensors
        dy_c = dy.contiguous()
        R = ctx.R
        N_rows = z_c.numel() // R
        dz = torch.empty_like(z_c)
        _silu_rmsnorm_bwd_kernel[(N_rows,)](z_c, dy_c, r, dz, N_rows, R, BLOCK_R=ctx.BLOCK_R, num_warps=2)
        return dz, None


@torch.compiler.disable
def temporal_mix_past3(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if weight.shape[-1] == 3 and x.ndim == 3 and can_use_v4_fused(x):
        return _Past3TritonFn.apply(x, weight)
    return ref_temporal_mix_past3(x, weight)


@torch.compiler.disable
def silu_rmsnorm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if z.shape[-1] <= 256 and can_use_v4_fused(z):
        return _SiLURMSNormFn.apply(z, eps)
    return ref_silu_rmsnorm(z, eps)
