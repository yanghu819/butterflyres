"""Fused single-launch SiLU + FP32 RMSNorm Triton primitive for ButterflyRes v2 routers."""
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


def _can_use_fused(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("BUTTERFLY_V2_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
    )


def ref_silu_rmsnorm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = F.silu(z).float()
    return (a * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + eps)).to(z.dtype)


if HAS_TRITON:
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
        r = tl.rsqrt(tl.sum(a_masked * a_masked, axis=0) / R + eps)
        tl.store(Y_ptr + row * R + offs, (a * r).to(Y_ptr.dtype.element_ty), mask=mask)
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
        tl.store(DZ_ptr + row * R + offs, (da * dsilu).to(DZ_ptr.dtype.element_ty), mask=mask)


class _SiLURMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, eps: float):
        z_c = z.contiguous()
        R = z_c.shape[-1]
        N_rows = z_c.numel() // R
        BLOCK_R = triton.next_power_of_2(R)
        y = torch.empty_like(z_c)
        r = torch.empty((N_rows,), device=z_c.device, dtype=torch.float32)
        _silu_rmsnorm_fwd_kernel[(N_rows,)](z_c, y, r, N_rows, R, eps, BLOCK_R=BLOCK_R, num_warps=1)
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
        _silu_rmsnorm_bwd_kernel[(N_rows,)](z_c, dy_c, r, dz, N_rows, R, BLOCK_R=ctx.BLOCK_R, num_warps=1)
        return dz, None


@torch.compiler.disable
def silu_rmsnorm(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if z.shape[-1] <= 256 and _can_use_fused(z):
        return _SiLURMSNormFn.apply(z, eps)
    return ref_silu_rmsnorm(z, eps)
