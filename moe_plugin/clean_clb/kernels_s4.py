"""Self-contained Pure-Rational S=4 Direct Triton Kernels & Exact PyTorch Reference for MoE Clean-CLB v3.

Zero transcendentals (zero sin/cos/exp/log/tanh), exact lossless Cayley SO(4) isometry (det = +1):
    X_{l+1} = B_Cayley(alpha_rot * t_l) X_l + w_l * Y_l

Unified pure-rational sigmoid primitive:
    sig_rat(v) = 0.5 * (1 + v / sqrt(1 + v^2)) in (0, 1),   d/dv sig_rat(v) = 0.5 * (1 + v^2)^(-3/2)
  1. Selective write:     w_l  = 2 * sig_rat(u_w0 + dw_l) in (0, 2),   w_l(0) === 1.0
  2. Per-channel+dyn read: R_l = sig_rat(v_0(S) + r_c + dr_l) in (0, 1), v_0(S) = (2 - S) / (2*sqrt(S - 1))
                           => sig_rat(v_0(S)) === 1/S identically for all S >= 2!

Single-warp (num_warps=1) CHUNK_T-tiled Triton kernels for S=4, Dh=64, 1-Role stateless direct mode:
  - s4_seed:   x0 -> (X_hat_fp16, scale_fp32, u0)
  - s4_feat16: (X_hat, scale, y) -> (f16_g [G, BT, 16], phi_flat [BT, G*16]) with S_REF = 1.0
  - s4_step:   (X_hat, scale, y, p_0[10], rc[G,4,64], ctrl[14]) -> (X_hat_out, scale_out, u_next)
"""
from __future__ import annotations

import math
import os

import torch
import torch._C as _C
from torch._subclasses.fake_tensor import FakeTensor

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
USE_TRITON = os.environ.get("CLB_TRITON", "1") != "0"
S_REF = 0.18
Y_EPS = 1e-4
V0_S4 = -1.0 / math.sqrt(3.0)  # sig_rat(V0_S4) === 0.250000


def v0_for_streams(streams: int) -> float:
    return (2.0 - float(streams)) / (2.0 * math.sqrt(float(streams - 1)))


def can_use_moe_clb_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
    if not (
        HAS_TRITON
        and USE_TRITON
        and x.is_cuda
        and streams == 4
        and dh == 64
        and x.device.type != "meta"
    ):
        return False
    if torch.compiler.is_compiling():
        return True
    return (not isinstance(x, FakeTensor)) and (_len_torch_dispatch_stack() == 0)


def _pick_chunk(bt: int, g: int = 1, max_c: int = 32) -> tuple[int, int]:
    for c in (32, 16, 8, 4, 1):
        if c <= max_c and bt >= c and ((bt + c - 1) // c) * max(1, g) >= 4096:
            return c, (bt + c - 1) // c
    for c in (32, 16, 8, 4, 1):
        if c <= max_c and bt >= c:
            return c, (bt + c - 1) // c
    return 1, max(1, bt)


# ------------------------------------------------------------------
# Pure-Rational PyTorch Reference (S in {2, 4}, CPU/FakeTensor/CUDA)
# ------------------------------------------------------------------
def sig_rat_ref(v: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + v * torch.rsqrt(1.0 + v * v))


def _cayley_wing_ref(raw: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    t = 0.5 * raw
    inv = 1.0 / (1.0 + t * t)
    c = (1.0 - t * t) * inv
    s = (2.0 * t) * inv
    return c * a - s * b, s * a + c * b


def cayley_so_ref(x: torch.Tensor, raw_t: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    S = x.size(-2)
    if S == 2:
        x0, x1 = x.unbind(dim=-2)
        t0 = raw_t[..., 0].unsqueeze(-1)
        x0, x1 = _cayley_wing_ref(t0, x0, x1)
        return torch.stack((x0, x1), dim=-2)
    x0, x1, x2, x3 = x.unbind(dim=-2)
    t0, t1, t2, t3, t4, t5 = raw_t.unsqueeze(-1).unbind(dim=-2)
    if not reverse:
        x0, x1 = _cayley_wing_ref(t0, x0, x1); x2, x3 = _cayley_wing_ref(t1, x2, x3)
        x0, x2 = _cayley_wing_ref(t2, x0, x2); x1, x3 = _cayley_wing_ref(t3, x1, x3)
        x0, x3 = _cayley_wing_ref(t4, x0, x3); x1, x2 = _cayley_wing_ref(t5, x1, x2)
    else:
        x0, x3 = _cayley_wing_ref(t4, x0, x3); x1, x2 = _cayley_wing_ref(t5, x1, x2)
        x0, x2 = _cayley_wing_ref(t2, x0, x2); x1, x3 = _cayley_wing_ref(t3, x1, x3)
        x0, x1 = _cayley_wing_ref(t0, x0, x1); x2, x3 = _cayley_wing_ref(t1, x2, x3)
    return torch.stack((x0, x1, x2, x3), dim=-2)


def ref_clb_feat(x_in: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (feat [B, T, G, 16 or 7], xh [B, T, G, S, Dh])."""
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    S = xf.size(-2)

    ms_x = xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
    inv_x = torch.rsqrt(ms_x)
    s_in = 1.0 / inv_x.squeeze(-1).squeeze(-1)
    xh = xf * inv_x

    e_x = xh.square().mean(dim=-1)
    r_cay = (e_x - 1.0) / (e_x + 1.0)
    if S == 4:
        xh0, xh1, xh2, xh3 = xh.unbind(dim=-2)
        gram = torch.stack((
            (xh0 * xh1).mean(dim=-1),
            (xh0 * xh2).mean(dim=-1),
            (xh0 * xh3).mean(dim=-1),
            (xh1 * xh2).mean(dim=-1),
            (xh1 * xh3).mean(dim=-1),
            (xh2 * xh3).mean(dim=-1),
        ), dim=-1)
    else:
        xh0, xh1 = xh.unbind(dim=-2)
        gram = (xh0 * xh1).mean(dim=-1, keepdim=True)

    f14 = ((s_in - S_REF) / (s_in + S_REF)).unsqueeze(-1)
    inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + Y_EPS)
    yh = yf * inv_y
    m = (xh * yh.unsqueeze(-2)).mean(dim=-1)
    sp = s_in * inv_y.squeeze(-1)
    f15 = ((1.0 - sp) / (1.0 + sp)).unsqueeze(-1)
    return torch.cat((m, r_cay, gram, f14, f15), dim=-1), xh


def phi_rat_ref(u: torch.Tensor, c: float) -> torch.Tensor:
    cf = float(c)
    if cf <= 0.0:
        return u
    return (cf * u) * torch.rsqrt(cf * cf + u * u)


def ref_clb_step(
    x_in: torch.Tensor,
    y: torch.Tensor,
    p_0: torch.Tensor,
    rc_raw: torch.Tensor,
    ctrl: torch.Tensor,
    alpha_rot: float,
    c_t: float,
    reverse_bf: bool,
    direct_w: bool = False,
    sub_groups: int = 1,
    read_softmax: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, S, Dh = xf.shape
    n_wings = 6 if S == 4 else 1
    K = int(sub_groups)
    v0 = v0_for_streams(S)

    raw_t = p_0.to(acc_dt)[None, None, :, :n_wings] + ctrl[..., :n_wings].to(acc_dt)
    t_eff = phi_rat_ref(raw_t * float(alpha_rot), c_t)
    b = cayley_so_ref(xf, t_eff, reverse=reverse_bf)

    if K == 1:
        u_w = p_0.to(acc_dt)[None, None, :, n_wings:] + ctrl[..., n_wings:n_wings + S].to(acc_dt)
        w = u_w if direct_w else 2.0 * sig_rat_ref(u_w)
        x_out = b + w.unsqueeze(-1) * yf.unsqueeze(-2)
        dr = ctrl[..., n_wings + S:].to(acc_dt)
        v = v0 + rc_raw.to(acc_dt)[None, None, :, :, :] + dr.unsqueeze(-1)
    else:
        u_w = ctrl[..., n_wings:n_wings + K * S].to(acc_dt).view(B, T, G, K, S)
        w_k = u_w if direct_w else 2.0 * sig_rat_ref(u_w)
        w_full = w_k.permute(0, 1, 2, 4, 3).unsqueeze(-1).expand(B, T, G, S, K, Dh // K).reshape(B, T, G, S, Dh)
        x_out = b + w_full * yf.unsqueeze(-2)
        dr_k = ctrl[..., n_wings + K * S:].to(acc_dt).view(B, T, G, K, S)
        dr_full = dr_k.permute(0, 1, 2, 4, 3).unsqueeze(-1).expand(B, T, G, S, K, Dh // K).reshape(B, T, G, S, Dh)
        v = v0 + rc_raw.to(acc_dt)[None, None, :, :, :] + dr_full

    r_eff = torch.softmax(v, dim=-2) if read_softmax else sig_rat_ref(v)
    u_next = (r_eff * x_out).sum(dim=-2).to(dt)
    return x_out, u_next


def silu_rmsnorm_ref(z: torch.Tensor, scale: float, eps: float = 1e-6) -> torch.Tensor:
    h = torch.nn.functional.silu(z.float())
    return (h * (torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps) * scale)).to(z.dtype)


# ------------------------------------------------------------------
# Single-Warp CHUNK_T-Tiled Triton Kernels (S=4, Dh=64, 1-Role)
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _moe_silu_rmsnorm_fwd_k(Z, Y, R, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        z = tl.load(Z + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        h = z * tl.sigmoid(z)
        inv = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
        tl.store(R + pid, inv)
        tl.store(Y + pid * D + offs, (h * (inv * SCALE)).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_silu_rmsnorm_bwd_k(Z, DY, R, DZ, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        z = tl.load(Z + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + pid * D + offs, mask=mask, other=0.0).to(tl.float32) * SCALE
        inv = tl.load(R + pid).to(tl.float32)
        sig = tl.sigmoid(z)
        h = z * sig
        yh = h * inv
        dot = tl.sum(dy * yh, axis=0) / D
        dh = inv * (dy - dot * yh)
        dz = dh * (sig * (1.0 + z * (1.0 - sig)))
        tl.store(DZ + pid * D + offs, dz.to(DZ.dtype.element_ty), mask=mask)

    class _MoESiLURMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z: torch.Tensor, scale: float, eps: float):
            zc = z.contiguous()
            D = zc.shape[-1]
            N = zc.numel() // D
            y = torch.empty_like(zc)
            r = torch.empty((N,), device=zc.device, dtype=torch.float32)
            BD = triton.next_power_of_2(D)
            _moe_silu_rmsnorm_fwd_k[(N,)](zc, y, r, D=D, BD=BD, EPS=float(eps), SCALE=float(scale), num_warps=1 if BD <= 64 else 2)
            ctx.save_for_backward(zc, r)
            ctx.eps = float(eps)
            ctx.scale = float(scale)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            zc, r = ctx.saved_tensors
            D = zc.shape[-1]
            N = zc.numel() // D
            dz = torch.empty_like(zc)
            BD = triton.next_power_of_2(D)
            _moe_silu_rmsnorm_bwd_k[(N,)](zc, dy.contiguous(), r, dz, D=D, BD=BD, EPS=ctx.eps, SCALE=ctx.scale, num_warps=1 if BD <= 64 else 2)
            return dz, None, None


def silu_rmsnorm(z: torch.Tensor, scale: float, eps: float = 1e-6) -> torch.Tensor:
    if (
        HAS_TRITON
        and z.is_cuda
        and not torch.compiler.is_compiling()
        and not isinstance(z, FakeTensor)
        and z.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _MoESiLURMSNormFn.apply(z, scale, eps)
    return silu_rmsnorm_ref(z, scale, eps)


if HAS_TRITON:
    @triton.jit
    def _sig_rat_fwd(v):
        inv_r = tl.rsqrt(1.0 + v * v)
        return 0.5 * (1.0 + v * inv_r), inv_r

    @triton.jit
    def _phi_rat_fwd(u, CT: tl.constexpr):
        if CT > 0.0:
            inv = tl.rsqrt(CT * CT + u * u)
            return CT * u * inv, inv
        return u, 1.0

    @triton.jit
    def _cayley_wing(raw, a, b):
        t = 0.5 * raw
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        c = (1.0 - t2) * inv
        s = (2.0 * t) * inv
        return c * a - s * b, s * a + c * b

    @triton.jit
    def _cayley_wing_bwd(raw, a_in, b_in, da_out, db_out):
        t = 0.5 * raw
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        c = (1.0 - t2) * inv
        s = (2.0 * t) * inv
        da_in = c * da_out + s * db_out
        db_in = -s * da_out + c * db_out
        dc_dr = -2.0 * t * inv * inv
        ds_dr = (1.0 - t2) * inv * inv
        dt = tl.sum(da_out * (dc_dr * a_in - ds_dr * b_in) + db_out * (ds_dr * a_in + dc_dr * b_in), axis=0)
        return da_in, db_in, dt

    @triton.jit
    def _s4_direct_seed_fwd_k(X0, RC0, XH, SC, U0, BT, G: tl.constexpr, CHUNK_T: tl.constexpr, V0: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        rc_base = RC0 + g * 256
        r0, _ = _sig_rat_fwd(V0 + tl.load(rc_base + 0 * 64 + d).to(tl.float32))
        r1, _ = _sig_rat_fwd(V0 + tl.load(rc_base + 1 * 64 + d).to(tl.float32))
        r2, _ = _sig_rat_fwd(V0 + tl.load(rc_base + 2 * 64 + d).to(tl.float32))
        r3, _ = _sig_rat_fwd(V0 + tl.load(rc_base + 3 * 64 + d).to(tl.float32))
        rsum = r0 + r1 + r2 + r3
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                x = tl.load(X0 + tg * 64 + d).to(tl.float32)
                inv = tl.rsqrt(tl.sum(x * x, axis=0) / 64.0 + 1e-6)
                sc = 1.0 / inv
                xh = (x * inv).to(tl.float16)
                tl.store(SC + tg, sc)
                xb = XH + tg * 256
                tl.store(xb + 0 * 64 + d, xh)
                tl.store(xb + 1 * 64 + d, xh)
                tl.store(xb + 2 * 64 + d, xh)
                tl.store(xb + 3 * 64 + d, xh)
                tl.store(U0 + tg * 64 + d, (rsum * x).to(U0.dtype.element_ty))

    @triton.jit
    def _s4_direct_seed_bwd_k(X0, RC0, DXH, DSC, DU0, DX0, DRC0, BT, G: tl.constexpr, CHUNK_T: tl.constexpr, V0: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        rc_base = RC0 + g * 256
        r0, ir0 = _sig_rat_fwd(V0 + tl.load(rc_base + 0 * 64 + d).to(tl.float32))
        r1, ir1 = _sig_rat_fwd(V0 + tl.load(rc_base + 1 * 64 + d).to(tl.float32))
        r2, ir2 = _sig_rat_fwd(V0 + tl.load(rc_base + 2 * 64 + d).to(tl.float32))
        r3, ir3 = _sig_rat_fwd(V0 + tl.load(rc_base + 3 * 64 + d).to(tl.float32))
        rsum = r0 + r1 + r2 + r3
        drc_acc = tl.zeros([64], dtype=tl.float32)
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                x = tl.load(X0 + tg * 64 + d).to(tl.float32)
                du = tl.load(DU0 + tg * 64 + d).to(tl.float32)
                inv = tl.rsqrt(tl.sum(x * x, axis=0) / 64.0 + 1e-6)
                xh = x * inv
                xb = DXH + tg * 256
                gxh = (
                    tl.load(xb + 0 * 64 + d).to(tl.float32)
                    + tl.load(xb + 1 * 64 + d).to(tl.float32)
                    + tl.load(xb + 2 * 64 + d).to(tl.float32)
                    + tl.load(xb + 3 * 64 + d).to(tl.float32)
                )
                gsc = tl.load(DSC + tg).to(tl.float32)
                dot = tl.sum(gxh * xh, axis=0) / 64.0
                dx = (gxh - dot * xh) * inv + (gsc / 64.0) * xh + rsum * du
                tl.store(DX0 + tg * 64 + d, dx.to(DX0.dtype.element_ty))
                drc_acc += du * x
        drc_base = DRC0 + g * 256
        tl.atomic_add(drc_base + 0 * 64 + d, drc_acc * (0.5 * ir0 * ir0 * ir0))
        tl.atomic_add(drc_base + 1 * 64 + d, drc_acc * (0.5 * ir1 * ir1 * ir1))
        tl.atomic_add(drc_base + 2 * 64 + d, drc_acc * (0.5 * ir2 * ir2 * ir2))
        tl.atomic_add(drc_base + 3 * 64 + d, drc_acc * (0.5 * ir3 * ir3 * ir3))

    @triton.jit
    def _s4_feat16_fwd_k(XH, SC, Y, F16G, PFLAT, BT, G: tl.constexpr, CHUNK_T: tl.constexpr, WRITE_FLAT: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                xb = XH + tg * 256
                x0 = tl.load(xb + 0 * 64 + d).to(tl.float32)
                x1 = tl.load(xb + 1 * 64 + d).to(tl.float32)
                x2 = tl.load(xb + 2 * 64 + d).to(tl.float32)
                x3 = tl.load(xb + 3 * 64 + d).to(tl.float32)
                s_in = tl.load(SC + tg).to(tl.float32)
                y = tl.load(Y + tg * 64 + d).to(tl.float32)
                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) / 64.0 + 1e-4)
                yh = y * inv_y

                m0 = tl.sum(x0 * yh, axis=0) / 64.0
                m1 = tl.sum(x1 * yh, axis=0) / 64.0
                m2 = tl.sum(x2 * yh, axis=0) / 64.0
                m3 = tl.sum(x3 * yh, axis=0) / 64.0

                e0 = tl.sum(x0 * x0, axis=0) / 64.0
                e1 = tl.sum(x1 * x1, axis=0) / 64.0
                e2 = tl.sum(x2 * x2, axis=0) / 64.0
                e3 = tl.sum(x3 * x3, axis=0) / 64.0
                r0 = (e0 - 1.0) / (e0 + 1.0)
                r1 = (e1 - 1.0) / (e1 + 1.0)
                r2 = (e2 - 1.0) / (e2 + 1.0)
                r3 = (e3 - 1.0) / (e3 + 1.0)

                g01 = tl.sum(x0 * x1, axis=0) / 64.0
                g02 = tl.sum(x0 * x2, axis=0) / 64.0
                g03 = tl.sum(x0 * x3, axis=0) / 64.0
                g12 = tl.sum(x1 * x2, axis=0) / 64.0
                g13 = tl.sum(x1 * x3, axis=0) / 64.0
                g23 = tl.sum(x2 * x3, axis=0) / 64.0

                f14 = (s_in - 0.18) / (s_in + 0.18)
                sp = s_in * inv_y
                f15 = (1.0 - sp) / (1.0 + sp)

                ob = F16G + (g * BT + t) * 16
                dt = F16G.dtype.element_ty
                tl.store(ob + 0, m0.to(dt)); tl.store(ob + 1, m1.to(dt)); tl.store(ob + 2, m2.to(dt)); tl.store(ob + 3, m3.to(dt))
                tl.store(ob + 4, r0.to(dt)); tl.store(ob + 5, r1.to(dt)); tl.store(ob + 6, r2.to(dt)); tl.store(ob + 7, r3.to(dt))
                tl.store(ob + 8, g01.to(dt)); tl.store(ob + 9, g02.to(dt)); tl.store(ob + 10, g03.to(dt))
                tl.store(ob + 11, g12.to(dt)); tl.store(ob + 12, g13.to(dt)); tl.store(ob + 13, g23.to(dt))
                tl.store(ob + 14, f14.to(dt)); tl.store(ob + 15, f15.to(dt))
                if WRITE_FLAT:
                    fb = PFLAT + tg * 16
                    fdt = PFLAT.dtype.element_ty
                    tl.store(fb + 0, m0.to(fdt)); tl.store(fb + 1, m1.to(fdt)); tl.store(fb + 2, m2.to(fdt)); tl.store(fb + 3, m3.to(fdt))
                    tl.store(fb + 4, r0.to(fdt)); tl.store(fb + 5, r1.to(fdt)); tl.store(fb + 6, r2.to(fdt)); tl.store(fb + 7, r3.to(fdt))
                    tl.store(fb + 8, g01.to(fdt)); tl.store(fb + 9, g02.to(fdt)); tl.store(fb + 10, g03.to(fdt))
                    tl.store(fb + 11, g12.to(fdt)); tl.store(fb + 12, g13.to(fdt)); tl.store(fb + 13, g23.to(fdt))
                    tl.store(fb + 14, f14.to(fdt)); tl.store(fb + 15, f15.to(fdt))

    @triton.jit
    def _s4_feat16_bwd_k(XH, SC, Y, DF16G, DPFLAT, DXH, DSC, DY, BT, G: tl.constexpr, CHUNK_T: tl.constexpr, READ_FLAT: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                xb = XH + tg * 256
                x0 = tl.load(xb + 0 * 64 + d).to(tl.float32)
                x1 = tl.load(xb + 1 * 64 + d).to(tl.float32)
                x2 = tl.load(xb + 2 * 64 + d).to(tl.float32)
                x3 = tl.load(xb + 3 * 64 + d).to(tl.float32)
                s_in = tl.load(SC + tg).to(tl.float32)
                y = tl.load(Y + tg * 64 + d).to(tl.float32)
                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) / 64.0 + 1e-4)
                yh = y * inv_y

                gb = DF16G + (g * BT + t) * 16
                gm0 = tl.load(gb + 0).to(tl.float32); gm1 = tl.load(gb + 1).to(tl.float32)
                gm2 = tl.load(gb + 2).to(tl.float32); gm3 = tl.load(gb + 3).to(tl.float32)
                gr0 = tl.load(gb + 4).to(tl.float32); gr1 = tl.load(gb + 5).to(tl.float32)
                gr2 = tl.load(gb + 6).to(tl.float32); gr3 = tl.load(gb + 7).to(tl.float32)
                gg01 = tl.load(gb + 8).to(tl.float32); gg02 = tl.load(gb + 9).to(tl.float32); gg03 = tl.load(gb + 10).to(tl.float32)
                gg12 = tl.load(gb + 11).to(tl.float32); gg13 = tl.load(gb + 12).to(tl.float32); gg23 = tl.load(gb + 13).to(tl.float32)
                gf14 = tl.load(gb + 14).to(tl.float32); gf15 = tl.load(gb + 15).to(tl.float32)
                if READ_FLAT:
                    fb = DPFLAT + tg * 16
                    gm0 += tl.load(fb + 0).to(tl.float32); gm1 += tl.load(fb + 1).to(tl.float32)
                    gm2 += tl.load(fb + 2).to(tl.float32); gm3 += tl.load(fb + 3).to(tl.float32)
                    gr0 += tl.load(fb + 4).to(tl.float32); gr1 += tl.load(fb + 5).to(tl.float32)
                    gr2 += tl.load(fb + 6).to(tl.float32); gr3 += tl.load(fb + 7).to(tl.float32)
                    gg01 += tl.load(fb + 8).to(tl.float32); gg02 += tl.load(fb + 9).to(tl.float32); gg03 += tl.load(fb + 10).to(tl.float32)
                    gg12 += tl.load(fb + 11).to(tl.float32); gg13 += tl.load(fb + 12).to(tl.float32); gg23 += tl.load(fb + 13).to(tl.float32)
                    gf14 += tl.load(fb + 14).to(tl.float32); gf15 += tl.load(fb + 15).to(tl.float32)

                e0 = tl.sum(x0 * x0, axis=0) / 64.0
                e1 = tl.sum(x1 * x1, axis=0) / 64.0
                e2 = tl.sum(x2 * x2, axis=0) / 64.0
                e3 = tl.sum(x3 * x3, axis=0) / 64.0
                kr0 = (gr0 * 4.0) / (64.0 * (e0 + 1.0) * (e0 + 1.0))
                kr1 = (gr1 * 4.0) / (64.0 * (e1 + 1.0) * (e1 + 1.0))
                kr2 = (gr2 * 4.0) / (64.0 * (e2 + 1.0) * (e2 + 1.0))
                kr3 = (gr3 * 4.0) / (64.0 * (e3 + 1.0) * (e3 + 1.0))

                dx0 = (gm0 / 64.0) * yh + kr0 * x0 + (gg01 * x1 + gg02 * x2 + gg03 * x3) / 64.0
                dx1 = (gm1 / 64.0) * yh + kr1 * x1 + (gg01 * x0 + gg12 * x2 + gg13 * x3) / 64.0
                dx2 = (gm2 / 64.0) * yh + kr2 * x2 + (gg02 * x0 + gg12 * x1 + gg23 * x3) / 64.0
                dx3 = (gm3 / 64.0) * yh + kr3 * x3 + (gg03 * x0 + gg13 * x1 + gg23 * x2) / 64.0

                sp = s_in * inv_y
                df15_dsp = -2.0 / ((1.0 + sp) * (1.0 + sp))
                dsc = gf14 * (0.36 / ((s_in + 0.18) * (s_in + 0.18))) + gf15 * df15_dsp * inv_y
                g_yh = (gm0 * x0 + gm1 * x1 + gm2 * x2 + gm3 * x3) / 64.0
                g_inv_y = gf15 * df15_dsp * s_in + tl.sum(g_yh * y, axis=0)
                dy = g_yh * inv_y - (g_inv_y * inv_y * inv_y * inv_y / 64.0) * y

                oxb = DXH + tg * 256
                tl.store(oxb + 0 * 64 + d, dx0.to(DXH.dtype.element_ty))
                tl.store(oxb + 1 * 64 + d, dx1.to(DXH.dtype.element_ty))
                tl.store(oxb + 2 * 64 + d, dx2.to(DXH.dtype.element_ty))
                tl.store(oxb + 3 * 64 + d, dx3.to(DXH.dtype.element_ty))
                tl.store(DSC + tg, dsc)
                tl.store(DY + tg * 64 + d, dy.to(DY.dtype.element_ty))

    @triton.jit
    def _s4_direct_step_fwd_k(
        XH, SC, Y, P0, RC, CTRL, XHO, SCO, UO,
        BT, G: tl.constexpr, CHUNK_T: tl.constexpr,
        AROT: tl.constexpr, CT: tl.constexpr, V0: tl.constexpr, REV: tl.constexpr,
        DIRECT_W: tl.constexpr, SUB_G: tl.constexpr, SOFTMAX_R: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)

        p0b = P0 + g * 10
        p0_0 = tl.load(p0b + 0).to(tl.float32); p0_1 = tl.load(p0b + 1).to(tl.float32)
        p0_2 = tl.load(p0b + 2).to(tl.float32); p0_3 = tl.load(p0b + 3).to(tl.float32)
        p0_4 = tl.load(p0b + 4).to(tl.float32); p0_5 = tl.load(p0b + 5).to(tl.float32)
        p0_6 = tl.load(p0b + 6).to(tl.float32); p0_7 = tl.load(p0b + 7).to(tl.float32)
        p0_8 = tl.load(p0b + 8).to(tl.float32); p0_9 = tl.load(p0b + 9).to(tl.float32)

        rcb = RC + g * 256
        rc0 = V0 + tl.load(rcb + 0 * 64 + d).to(tl.float32)
        rc1 = V0 + tl.load(rcb + 1 * 64 + d).to(tl.float32)
        rc2 = V0 + tl.load(rcb + 2 * 64 + d).to(tl.float32)
        rc3 = V0 + tl.load(rcb + 3 * 64 + d).to(tl.float32)

        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                s_in = tl.load(SC + tg).to(tl.float32)
                xb = XH + tg * 256
                x0 = tl.load(xb + 0 * 64 + d).to(tl.float32) * s_in
                x1 = tl.load(xb + 1 * 64 + d).to(tl.float32) * s_in
                x2 = tl.load(xb + 2 * 64 + d).to(tl.float32) * s_in
                x3 = tl.load(xb + 3 * 64 + d).to(tl.float32) * s_in
                y = tl.load(Y + tg * 64 + d).to(tl.float32)

                cb = CTRL + tg * (6 + 8 * SUB_G)
                t0, _ = _phi_rat_fwd(AROT * (p0_0 + tl.load(cb + 0).to(tl.float32)), CT)
                t1, _ = _phi_rat_fwd(AROT * (p0_1 + tl.load(cb + 1).to(tl.float32)), CT)
                t2, _ = _phi_rat_fwd(AROT * (p0_2 + tl.load(cb + 2).to(tl.float32)), CT)
                t3, _ = _phi_rat_fwd(AROT * (p0_3 + tl.load(cb + 3).to(tl.float32)), CT)
                t4, _ = _phi_rat_fwd(AROT * (p0_4 + tl.load(cb + 4).to(tl.float32)), CT)
                t5, _ = _phi_rat_fwd(AROT * (p0_5 + tl.load(cb + 5).to(tl.float32)), CT)
                if SUB_G == 1:
                    uw0 = p0_6 + tl.load(cb + 6).to(tl.float32)
                    uw1 = p0_7 + tl.load(cb + 7).to(tl.float32)
                    uw2 = p0_8 + tl.load(cb + 8).to(tl.float32)
                    uw3 = p0_9 + tl.load(cb + 9).to(tl.float32)
                    dr0 = tl.load(cb + 10).to(tl.float32); dr1 = tl.load(cb + 11).to(tl.float32)
                    dr2 = tl.load(cb + 12).to(tl.float32); dr3 = tl.load(cb + 13).to(tl.float32)
                else:
                    sub = d // (64 // SUB_G)
                    uw0 = tl.load(cb + 6 + sub * 4 + 0).to(tl.float32)
                    uw1 = tl.load(cb + 6 + sub * 4 + 1).to(tl.float32)
                    uw2 = tl.load(cb + 6 + sub * 4 + 2).to(tl.float32)
                    uw3 = tl.load(cb + 6 + sub * 4 + 3).to(tl.float32)
                    dr_off = 6 + 4 * SUB_G
                    dr0 = tl.load(cb + dr_off + sub * 4 + 0).to(tl.float32)
                    dr1 = tl.load(cb + dr_off + sub * 4 + 1).to(tl.float32)
                    dr2 = tl.load(cb + dr_off + sub * 4 + 2).to(tl.float32)
                    dr3 = tl.load(cb + dr_off + sub * 4 + 3).to(tl.float32)

                if not REV:
                    x0, x1 = _cayley_wing(t0, x0, x1); x2, x3 = _cayley_wing(t1, x2, x3)
                    x0, x2 = _cayley_wing(t2, x0, x2); x1, x3 = _cayley_wing(t3, x1, x3)
                    x0, x3 = _cayley_wing(t4, x0, x3); x1, x2 = _cayley_wing(t5, x1, x2)
                else:
                    x0, x3 = _cayley_wing(t4, x0, x3); x1, x2 = _cayley_wing(t5, x1, x2)
                    x0, x2 = _cayley_wing(t2, x0, x2); x1, x3 = _cayley_wing(t3, x1, x3)
                    x0, x1 = _cayley_wing(t0, x0, x1); x2, x3 = _cayley_wing(t1, x2, x3)

                if DIRECT_W:
                    w0 = uw0; w1 = uw1; w2 = uw2; w3 = uw3
                else:
                    sw0, _ = _sig_rat_fwd(uw0); sw1, _ = _sig_rat_fwd(uw1)
                    sw2, _ = _sig_rat_fwd(uw2); sw3, _ = _sig_rat_fwd(uw3)
                    w0 = 2.0 * sw0; w1 = 2.0 * sw1; w2 = 2.0 * sw2; w3 = 2.0 * sw3
                o0 = x0 + w0 * y
                o1 = x1 + w1 * y
                o2 = x2 + w2 * y
                o3 = x3 + w3 * y

                ss = tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3, axis=0) / 256.0 + 1e-6
                inv_o = tl.rsqrt(ss)
                sc_o = 1.0 / inv_o
                tl.store(SCO + tg, sc_o)
                oxb = XHO + tg * 256
                tl.store(oxb + 0 * 64 + d, (o0 * inv_o).to(tl.float16))
                tl.store(oxb + 1 * 64 + d, (o1 * inv_o).to(tl.float16))
                tl.store(oxb + 2 * 64 + d, (o2 * inv_o).to(tl.float16))
                tl.store(oxb + 3 * 64 + d, (o3 * inv_o).to(tl.float16))

                if SOFTMAX_R:
                    vr0 = rc0 + dr0; vr1 = rc1 + dr1; vr2 = rc2 + dr2; vr3 = rc3 + dr3
                    vm = tl.maximum(tl.maximum(vr0, vr1), tl.maximum(vr2, vr3))
                    e0 = tl.exp(vr0 - vm); e1 = tl.exp(vr1 - vm); e2 = tl.exp(vr2 - vm); e3 = tl.exp(vr3 - vm)
                    inve = 1.0 / (e0 + e1 + e2 + e3)
                    r0 = e0 * inve; r1 = e1 * inve; r2 = e2 * inve; r3 = e3 * inve
                else:
                    r0, _ = _sig_rat_fwd(rc0 + dr0); r1, _ = _sig_rat_fwd(rc1 + dr1)
                    r2, _ = _sig_rat_fwd(rc2 + dr2); r3, _ = _sig_rat_fwd(rc3 + dr3)
                u = r0 * o0 + r1 * o1 + r2 * o2 + r3 * o3
                tl.store(UO + tg * 64 + d, u.to(UO.dtype.element_ty))

    @triton.jit
    def _s4_direct_step_bwd_k(
        XH, SC, Y, P0, RC, CTRL, DXHO, DSCO, DUO,
        DXH, DSC, DY, DP0, DRC, DCTRL,
        BT, G: tl.constexpr, CHUNK_T: tl.constexpr,
        AROT: tl.constexpr, CT: tl.constexpr, V0: tl.constexpr, REV: tl.constexpr,
        DIRECT_W: tl.constexpr, SUB_G: tl.constexpr, SOFTMAX_R: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)

        p0b = P0 + g * 10
        p0_0 = tl.load(p0b + 0).to(tl.float32); p0_1 = tl.load(p0b + 1).to(tl.float32)
        p0_2 = tl.load(p0b + 2).to(tl.float32); p0_3 = tl.load(p0b + 3).to(tl.float32)
        p0_4 = tl.load(p0b + 4).to(tl.float32); p0_5 = tl.load(p0b + 5).to(tl.float32)
        p0_6 = tl.load(p0b + 6).to(tl.float32); p0_7 = tl.load(p0b + 7).to(tl.float32)
        p0_8 = tl.load(p0b + 8).to(tl.float32); p0_9 = tl.load(p0b + 9).to(tl.float32)

        rcb = RC + g * 256
        rc0 = V0 + tl.load(rcb + 0 * 64 + d).to(tl.float32)
        rc1 = V0 + tl.load(rcb + 1 * 64 + d).to(tl.float32)
        rc2 = V0 + tl.load(rcb + 2 * 64 + d).to(tl.float32)
        rc3 = V0 + tl.load(rcb + 3 * 64 + d).to(tl.float32)

        drc0 = tl.zeros([64], dtype=tl.float32); drc1 = tl.zeros([64], dtype=tl.float32)
        drc2 = tl.zeros([64], dtype=tl.float32); drc3 = tl.zeros([64], dtype=tl.float32)
        dp0_0 = 0.0; dp0_1 = 0.0; dp0_2 = 0.0; dp0_3 = 0.0; dp0_4 = 0.0; dp0_5 = 0.0
        dp0_6 = 0.0; dp0_7 = 0.0; dp0_8 = 0.0; dp0_9 = 0.0

        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                s_in = tl.load(SC + tg).to(tl.float32)
                xb = XH + tg * 256
                xh0 = tl.load(xb + 0 * 64 + d).to(tl.float32)
                xh1 = tl.load(xb + 1 * 64 + d).to(tl.float32)
                xh2 = tl.load(xb + 2 * 64 + d).to(tl.float32)
                xh3 = tl.load(xb + 3 * 64 + d).to(tl.float32)
                a0 = xh0 * s_in; a1 = xh1 * s_in; a2 = xh2 * s_in; a3 = xh3 * s_in
                y = tl.load(Y + tg * 64 + d).to(tl.float32)

                cb = CTRL + tg * (6 + 8 * SUB_G)
                t0, irt0 = _phi_rat_fwd(AROT * (p0_0 + tl.load(cb + 0).to(tl.float32)), CT)
                t1, irt1 = _phi_rat_fwd(AROT * (p0_1 + tl.load(cb + 1).to(tl.float32)), CT)
                t2, irt2 = _phi_rat_fwd(AROT * (p0_2 + tl.load(cb + 2).to(tl.float32)), CT)
                t3, irt3 = _phi_rat_fwd(AROT * (p0_3 + tl.load(cb + 3).to(tl.float32)), CT)
                t4, irt4 = _phi_rat_fwd(AROT * (p0_4 + tl.load(cb + 4).to(tl.float32)), CT)
                t5, irt5 = _phi_rat_fwd(AROT * (p0_5 + tl.load(cb + 5).to(tl.float32)), CT)
                if SUB_G == 1:
                    uw0 = p0_6 + tl.load(cb + 6).to(tl.float32)
                    uw1 = p0_7 + tl.load(cb + 7).to(tl.float32)
                    uw2 = p0_8 + tl.load(cb + 8).to(tl.float32)
                    uw3 = p0_9 + tl.load(cb + 9).to(tl.float32)
                    dr0 = tl.load(cb + 10).to(tl.float32); dr1 = tl.load(cb + 11).to(tl.float32)
                    dr2 = tl.load(cb + 12).to(tl.float32); dr3 = tl.load(cb + 13).to(tl.float32)
                else:
                    sub = d // (64 // SUB_G)
                    uw0 = tl.load(cb + 6 + sub * 4 + 0).to(tl.float32)
                    uw1 = tl.load(cb + 6 + sub * 4 + 1).to(tl.float32)
                    uw2 = tl.load(cb + 6 + sub * 4 + 2).to(tl.float32)
                    uw3 = tl.load(cb + 6 + sub * 4 + 3).to(tl.float32)
                    dr_off = 6 + 4 * SUB_G
                    dr0 = tl.load(cb + dr_off + sub * 4 + 0).to(tl.float32)
                    dr1 = tl.load(cb + dr_off + sub * 4 + 1).to(tl.float32)
                    dr2 = tl.load(cb + dr_off + sub * 4 + 2).to(tl.float32)
                    dr3 = tl.load(cb + dr_off + sub * 4 + 3).to(tl.float32)

                if not REV:
                    s1_0, s1_1 = _cayley_wing(t0, a0, a1); s1_2, s1_3 = _cayley_wing(t1, a2, a3)
                    s2_0, s2_2 = _cayley_wing(t2, s1_0, s1_2); s2_1, s2_3 = _cayley_wing(t3, s1_1, s1_3)
                    b0, b3 = _cayley_wing(t4, s2_0, s2_3); b1, b2 = _cayley_wing(t5, s2_1, s2_2)
                else:
                    s1_0, s1_3 = _cayley_wing(t4, a0, a3); s1_1, s1_2 = _cayley_wing(t5, a1, a2)
                    s2_0, s2_2 = _cayley_wing(t2, s1_0, s1_2); s2_1, s2_3 = _cayley_wing(t3, s1_1, s1_3)
                    b0, b1 = _cayley_wing(t0, s2_0, s2_1); b2, b3 = _cayley_wing(t1, s2_2, s2_3)

                if DIRECT_W:
                    w0 = uw0; w1 = uw1; w2 = uw2; w3 = uw3
                    irw0 = 1.0; irw1 = 1.0; irw2 = 1.0; irw3 = 1.0
                else:
                    sw0, irw0 = _sig_rat_fwd(uw0); sw1, irw1 = _sig_rat_fwd(uw1)
                    sw2, irw2 = _sig_rat_fwd(uw2); sw3, irw3 = _sig_rat_fwd(uw3)
                    w0 = 2.0 * sw0; w1 = 2.0 * sw1; w2 = 2.0 * sw2; w3 = 2.0 * sw3
                o0 = b0 + w0 * y; o1 = b1 + w1 * y; o2 = b2 + w2 * y; o3 = b3 + w3 * y

                ss = tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3, axis=0) / 256.0 + 1e-6
                inv_o = tl.rsqrt(ss)
                oh0 = o0 * inv_o; oh1 = o1 * inv_o; oh2 = o2 * inv_o; oh3 = o3 * inv_o

                if SOFTMAX_R:
                    vr0 = rc0 + dr0; vr1 = rc1 + dr1; vr2 = rc2 + dr2; vr3 = rc3 + dr3
                    vm = tl.maximum(tl.maximum(vr0, vr1), tl.maximum(vr2, vr3))
                    e0 = tl.exp(vr0 - vm); e1 = tl.exp(vr1 - vm); e2 = tl.exp(vr2 - vm); e3 = tl.exp(vr3 - vm)
                    inve = 1.0 / (e0 + e1 + e2 + e3)
                    r0 = e0 * inve; r1 = e1 * inve; r2 = e2 * inve; r3 = e3 * inve
                    irv0 = 0.0; irv1 = 0.0; irv2 = 0.0; irv3 = 0.0
                else:
                    r0, irv0 = _sig_rat_fwd(rc0 + dr0); r1, irv1 = _sig_rat_fwd(rc1 + dr1)
                    r2, irv2 = _sig_rat_fwd(rc2 + dr2); r3, irv3 = _sig_rat_fwd(rc3 + dr3)

                dxb = DXHO + tg * 256
                goh0 = tl.load(dxb + 0 * 64 + d).to(tl.float32)
                goh1 = tl.load(dxb + 1 * 64 + d).to(tl.float32)
                goh2 = tl.load(dxb + 2 * 64 + d).to(tl.float32)
                goh3 = tl.load(dxb + 3 * 64 + d).to(tl.float32)
                gsc_o = tl.load(DSCO + tg).to(tl.float32)
                du = tl.load(DUO + tg * 64 + d).to(tl.float32)

                dot_o = tl.sum(goh0 * oh0 + goh1 * oh1 + goh2 * oh2 + goh3 * oh3, axis=0) / 256.0
                do0 = (goh0 - dot_o * oh0) * inv_o + (gsc_o / 256.0) * oh0 + du * r0
                do1 = (goh1 - dot_o * oh1) * inv_o + (gsc_o / 256.0) * oh1 + du * r1
                do2 = (goh2 - dot_o * oh2) * inv_o + (gsc_o / 256.0) * oh2 + du * r2
                do3 = (goh3 - dot_o * oh3) * inv_o + (gsc_o / 256.0) * oh3 + du * r3

                if SOFTMAX_R:
                    u_val = r0 * o0 + r1 * o1 + r2 * o2 + r3 * o3
                    gv0 = du * r0 * (o0 - u_val)
                    gv1 = du * r1 * (o1 - u_val)
                    gv2 = du * r2 * (o2 - u_val)
                    gv3 = du * r3 * (o3 - u_val)
                else:
                    gv0 = du * o0 * (0.5 * irv0 * irv0 * irv0)
                    gv1 = du * o1 * (0.5 * irv1 * irv1 * irv1)
                    gv2 = du * o2 * (0.5 * irv2 * irv2 * irv2)
                    gv3 = du * o3 * (0.5 * irv3 * irv3 * irv3)
                drc0 += gv0; drc1 += gv1; drc2 += gv2; drc3 += gv3
                if SUB_G == 1:
                    ddr0 = tl.sum(gv0, axis=0); ddr1 = tl.sum(gv1, axis=0)
                    ddr2 = tl.sum(gv2, axis=0); ddr3 = tl.sum(gv3, axis=0)
                    if DIRECT_W:
                        duw0 = tl.sum(do0 * y, axis=0)
                        duw1 = tl.sum(do1 * y, axis=0)
                        duw2 = tl.sum(do2 * y, axis=0)
                        duw3 = tl.sum(do3 * y, axis=0)
                    else:
                        duw0 = tl.sum(do0 * y, axis=0) * (irw0 * irw0 * irw0)
                        duw1 = tl.sum(do1 * y, axis=0) * (irw1 * irw1 * irw1)
                        duw2 = tl.sum(do2 * y, axis=0) * (irw2 * irw2 * irw2)
                        duw3 = tl.sum(do3 * y, axis=0) * (irw3 * irw3 * irw3)
                else:
                    ddr0 = tl.sum(tl.reshape(gv0, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr1 = tl.sum(tl.reshape(gv1, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr2 = tl.sum(tl.reshape(gv2, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr3 = tl.sum(tl.reshape(gv3, (SUB_G, 64 // SUB_G)), axis=1)
                    if DIRECT_W:
                        duw0 = tl.sum(tl.reshape(do0 * y, (SUB_G, 64 // SUB_G)), axis=1)
                        duw1 = tl.sum(tl.reshape(do1 * y, (SUB_G, 64 // SUB_G)), axis=1)
                        duw2 = tl.sum(tl.reshape(do2 * y, (SUB_G, 64 // SUB_G)), axis=1)
                        duw3 = tl.sum(tl.reshape(do3 * y, (SUB_G, 64 // SUB_G)), axis=1)
                    else:
                        duw0 = tl.sum(tl.reshape(do0 * y * (irw0 * irw0 * irw0), (SUB_G, 64 // SUB_G)), axis=1)
                        duw1 = tl.sum(tl.reshape(do1 * y * (irw1 * irw1 * irw1), (SUB_G, 64 // SUB_G)), axis=1)
                        duw2 = tl.sum(tl.reshape(do2 * y * (irw2 * irw2 * irw2), (SUB_G, 64 // SUB_G)), axis=1)
                        duw3 = tl.sum(tl.reshape(do3 * y * (irw3 * irw3 * irw3), (SUB_G, 64 // SUB_G)), axis=1)

                dy = w0 * do0 + w1 * do1 + w2 * do2 + w3 * do3
                tl.store(DY + tg * 64 + d, dy.to(DY.dtype.element_ty))

                if not REV:
                    ds2_0, ds2_3, dt4 = _cayley_wing_bwd(t4, s2_0, s2_3, do0, do3)
                    ds2_1, ds2_2, dt5 = _cayley_wing_bwd(t5, s2_1, s2_2, do1, do2)
                    ds1_0, ds1_2, dt2 = _cayley_wing_bwd(t2, s1_0, s1_2, ds2_0, ds2_2)
                    ds1_1, ds1_3, dt3 = _cayley_wing_bwd(t3, s1_1, s1_3, ds2_1, ds2_3)
                    da0, da1, dt0 = _cayley_wing_bwd(t0, a0, a1, ds1_0, ds1_1)
                    da2, da3, dt1 = _cayley_wing_bwd(t1, a2, a3, ds1_2, ds1_3)
                else:
                    ds2_0, ds2_1, dt0 = _cayley_wing_bwd(t0, s2_0, s2_1, do0, do1)
                    ds2_2, ds2_3, dt1 = _cayley_wing_bwd(t1, s2_2, s2_3, do2, do3)
                    ds1_0, ds1_2, dt2 = _cayley_wing_bwd(t2, s1_0, s1_2, ds2_0, ds2_2)
                    ds1_1, ds1_3, dt3 = _cayley_wing_bwd(t3, s1_1, s1_3, ds2_1, ds2_3)
                    da0, da3, dt4 = _cayley_wing_bwd(t4, a0, a3, ds1_0, ds1_3)
                    da1, da2, dt5 = _cayley_wing_bwd(t5, a1, a2, ds1_1, ds1_2)

                if CT > 0.0:
                    ct3a = AROT * CT * CT * CT
                    dt0 *= ct3a * (irt0 * irt0 * irt0)
                    dt1 *= ct3a * (irt1 * irt1 * irt1)
                    dt2 *= ct3a * (irt2 * irt2 * irt2)
                    dt3 *= ct3a * (irt3 * irt3 * irt3)
                    dt4 *= ct3a * (irt4 * irt4 * irt4)
                    dt5 *= ct3a * (irt5 * irt5 * irt5)
                else:
                    dt0 *= AROT; dt1 *= AROT; dt2 *= AROT; dt3 *= AROT; dt4 *= AROT; dt5 *= AROT

                oxb = DXH + tg * 256
                tl.store(oxb + 0 * 64 + d, (da0 * s_in).to(DXH.dtype.element_ty))
                tl.store(oxb + 1 * 64 + d, (da1 * s_in).to(DXH.dtype.element_ty))
                tl.store(oxb + 2 * 64 + d, (da2 * s_in).to(DXH.dtype.element_ty))
                tl.store(oxb + 3 * 64 + d, (da3 * s_in).to(DXH.dtype.element_ty))
                tl.store(DSC + tg, tl.sum(da0 * xh0 + da1 * xh1 + da2 * xh2 + da3 * xh3, axis=0))

                dcb = DCTRL + tg * (6 + 8 * SUB_G)
                cdt = DCTRL.dtype.element_ty
                tl.store(dcb + 0, dt0.to(cdt)); tl.store(dcb + 1, dt1.to(cdt))
                tl.store(dcb + 2, dt2.to(cdt)); tl.store(dcb + 3, dt3.to(cdt))
                tl.store(dcb + 4, dt4.to(cdt)); tl.store(dcb + 5, dt5.to(cdt))
                if SUB_G == 1:
                    tl.store(dcb + 6, duw0.to(cdt)); tl.store(dcb + 7, duw1.to(cdt))
                    tl.store(dcb + 8, duw2.to(cdt)); tl.store(dcb + 9, duw3.to(cdt))
                    tl.store(dcb + 10, ddr0.to(cdt)); tl.store(dcb + 11, ddr1.to(cdt))
                    tl.store(dcb + 12, ddr2.to(cdt)); tl.store(dcb + 13, ddr3.to(cdt))
                    dp0_6 += duw0; dp0_7 += duw1; dp0_8 += duw2; dp0_9 += duw3
                else:
                    sub_i = tl.arange(0, SUB_G)
                    tl.store(dcb + 6 + sub_i * 4 + 0, duw0.to(cdt))
                    tl.store(dcb + 6 + sub_i * 4 + 1, duw1.to(cdt))
                    tl.store(dcb + 6 + sub_i * 4 + 2, duw2.to(cdt))
                    tl.store(dcb + 6 + sub_i * 4 + 3, duw3.to(cdt))
                    dr_off = 6 + 4 * SUB_G
                    tl.store(dcb + dr_off + sub_i * 4 + 0, ddr0.to(cdt))
                    tl.store(dcb + dr_off + sub_i * 4 + 1, ddr1.to(cdt))
                    tl.store(dcb + dr_off + sub_i * 4 + 2, ddr2.to(cdt))
                    tl.store(dcb + dr_off + sub_i * 4 + 3, ddr3.to(cdt))

                dp0_0 += dt0; dp0_1 += dt1; dp0_2 += dt2; dp0_3 += dt3; dp0_4 += dt4; dp0_5 += dt5

        dp0b = DP0 + g * 10
        tl.atomic_add(dp0b + 0, dp0_0); tl.atomic_add(dp0b + 1, dp0_1)
        tl.atomic_add(dp0b + 2, dp0_2); tl.atomic_add(dp0b + 3, dp0_3)
        tl.atomic_add(dp0b + 4, dp0_4); tl.atomic_add(dp0b + 5, dp0_5)
        tl.atomic_add(dp0b + 6, dp0_6); tl.atomic_add(dp0b + 7, dp0_7)
        tl.atomic_add(dp0b + 8, dp0_8); tl.atomic_add(dp0b + 9, dp0_9)

        drcb = DRC + g * 256
        tl.atomic_add(drcb + 0 * 64 + d, drc0)
        tl.atomic_add(drcb + 1 * 64 + d, drc1)
        tl.atomic_add(drcb + 2 * 64 + d, drc2)
        tl.atomic_add(drcb + 3 * 64 + d, drc3)


    @torch.library.custom_op("moe_clean_clb_v3::s4_seed", mutates_args=())
    def _op_s4_seed(x0: torch.Tensor, rc0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x0.shape
        BT = B * T
        x0c = x0.contiguous().view(BT, g, 64)
        rc0c = rc0.contiguous().float()
        xh = torch.empty((BT, g, 4, 64), device=x0.device, dtype=torch.float16)
        sc = torch.empty((BT, g), device=x0.device, dtype=torch.float32)
        u0 = torch.empty((BT, g, 64), device=x0.device, dtype=x0.dtype)
        ct, nc = _pick_chunk(BT, g, max_c=16)
        _s4_direct_seed_fwd_k[(g, nc)](x0c, rc0c, xh, sc, u0, BT, G=g, CHUNK_T=ct, V0=V0_S4, num_warps=1)
        return xh, sc, u0.view(B, T, D)

    @_op_s4_seed.register_fake
    def _op_s4_seed_fake(x0: torch.Tensor, rc0: torch.Tensor, g: int):
        B, T, D = x0.shape
        return (
            torch.empty((B * T, g, 4, 64), device=x0.device, dtype=torch.float16),
            torch.empty((B * T, g), device=x0.device, dtype=torch.float32),
            torch.empty((B, T, D), device=x0.device, dtype=x0.dtype),
        )

    @torch.library.custom_op("moe_clean_clb_v3::s4_seed_bwd", mutates_args=())
    def _op_s4_seed_bwd(
        x0: torch.Tensor, rc0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, du0: torch.Tensor, g: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x0.shape
        BT = B * T
        dx0 = torch.empty((BT, g, 64), device=x0.device, dtype=x0.dtype)
        drc0 = torch.zeros((g, 4, 64), device=x0.device, dtype=torch.float32)
        ct, nc = _pick_chunk(BT, g, max_c=16)
        _s4_direct_seed_bwd_k[(g, nc)](
            x0.contiguous().view(BT, g, 64), rc0.contiguous().float(),
            dxh.contiguous(), dsc.contiguous(), du0.contiguous().view(BT, g, 64),
            dx0, drc0, BT, G=g, CHUNK_T=ct, V0=V0_S4, num_warps=1,
        )
        return dx0.view(B, T, D), drc0.to(rc0.dtype)

    @_op_s4_seed_bwd.register_fake
    def _op_s4_seed_bwd_fake(x0, rc0, dxh, dsc, du0, g: int):
        return torch.empty_like(x0), torch.empty_like(rc0)

    def _s4_seed_setup(ctx, inputs, output):
        x0, rc0, g = inputs
        ctx.save_for_backward(x0, rc0)
        ctx.g = g

    def _s4_seed_bwd_hook(ctx, dxh, dsc, du0):
        x0, rc0 = ctx.saved_tensors
        dxh = torch.zeros((x0.shape[0] * x0.shape[1], ctx.g, 4, 64), device=x0.device, dtype=torch.float32) if dxh is None else dxh
        dsc = torch.zeros((x0.shape[0] * x0.shape[1], ctx.g), device=x0.device, dtype=torch.float32) if dsc is None else dsc
        du0 = torch.zeros_like(x0) if du0 is None else du0
        dx0, drc0 = _op_s4_seed_bwd(x0, rc0, dxh, dsc, du0, ctx.g)
        return dx0, drc0, None

    _op_s4_seed.register_autograd(_s4_seed_bwd_hook, setup_context=_s4_seed_setup)


    @torch.library.custom_op("moe_clean_clb_v3::s4_feat16", mutates_args=())
    def _op_s4_feat16(xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor, need_flat: bool) -> tuple[torch.Tensor, torch.Tensor]:
        BT, G = sc.shape
        f16g = torch.empty((G, BT, 16), device=yg.device, dtype=yg.dtype)
        pflat = torch.empty((BT, G * 16), device=yg.device, dtype=yg.dtype) if need_flat else torch.empty((1,), device=yg.device, dtype=yg.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=32)
        _s4_feat16_fwd_k[(G, nc)](xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64), f16g, pflat, BT, G=G, CHUNK_T=ct, WRITE_FLAT=need_flat, num_warps=1)
        return f16g, pflat

    @_op_s4_feat16.register_fake
    def _op_s4_feat16_fake(xh, sc, yg, need_flat: bool):
        BT, G = sc.shape
        return (
            torch.empty((G, BT, 16), device=yg.device, dtype=yg.dtype),
            torch.empty((BT, G * 16), device=yg.device, dtype=yg.dtype) if need_flat else torch.empty((1,), device=yg.device, dtype=yg.dtype),
        )

    @torch.library.custom_op("moe_clean_clb_v3::s4_feat16_bwd", mutates_args=())
    def _op_s4_feat16_bwd(
        xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor, df16g: torch.Tensor, dpflat: torch.Tensor, read_flat: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        BT, G = sc.shape
        dxh = torch.empty((BT, G, 4, 64), device=yg.device, dtype=torch.float32)
        dsc = torch.empty((BT, G), device=yg.device, dtype=torch.float32)
        dy = torch.empty((BT, G, 64), device=yg.device, dtype=yg.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=32)
        _s4_feat16_bwd_k[(G, nc)](
            xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64),
            df16g.contiguous(), dpflat.contiguous(), dxh, dsc, dy, BT, G=G, CHUNK_T=ct, READ_FLAT=read_flat, num_warps=1,
        )
        return dxh.to(xh.dtype), dsc, dy.view_as(yg)

    @_op_s4_feat16_bwd.register_fake
    def _op_s4_feat16_bwd_fake(xh, sc, yg, df16g, dpflat, read_flat: bool):
        return torch.empty_like(xh), torch.empty_like(sc), torch.empty_like(yg)

    def _s4_feat16_setup(ctx, inputs, output):
        xh, sc, yg, need_flat = inputs
        ctx.save_for_backward(xh, sc, yg)
        ctx.need_flat = need_flat

    def _s4_feat16_bwd_hook(ctx, df16g, dpflat):
        xh, sc, yg = ctx.saved_tensors
        BT, G = sc.shape
        df16g = torch.zeros((G, BT, 16), device=yg.device, dtype=yg.dtype) if df16g is None else df16g
        read_flat = bool(ctx.need_flat and dpflat is not None)
        if not read_flat:
            dpflat = torch.empty((1,), device=yg.device, dtype=yg.dtype)
        dxh, dsc, dy = _op_s4_feat16_bwd(xh, sc, yg, df16g, dpflat, read_flat)
        return dxh, dsc, dy, None

    _op_s4_feat16.register_autograd(_s4_feat16_bwd_hook, setup_context=_s4_feat16_setup)


    @torch.library.custom_op("moe_clean_clb_v10::s4_step", mutates_args=())
    def _op_s4_step(
        xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
        p_0: torch.Tensor, rc_raw: torch.Tensor, ctrl: torch.Tensor,
        alpha_rot: float, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int, read_softmax: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _ = yg.shape
        BT = B * T
        cdim = 6 + 8 * int(sub_groups)
        xho = torch.empty((BT, G, 4, 64), device=yg.device, dtype=torch.float16)
        sco = torch.empty((BT, G), device=yg.device, dtype=torch.float32)
        uo = torch.empty((BT, G, 64), device=yg.device, dtype=yg.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=16)
        _s4_direct_step_fwd_k[(G, nc)](
            xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64),
            p_0.contiguous().float(), rc_raw.contiguous().float(), ctrl.contiguous().view(BT, G, cdim),
            xho, sco, uo, BT, G=G, CHUNK_T=ct,
            AROT=float(alpha_rot), CT=float(c_t), V0=V0_S4, REV=bool(reverse_bf),
            DIRECT_W=bool(direct_w), SUB_G=int(sub_groups), SOFTMAX_R=bool(read_softmax),
            num_warps=1,
        )
        return xho, sco, uo.view(B, T, G * 64)

    @_op_s4_step.register_fake
    def _op_s4_step_fake(xh, sc, yg, p_0, rc_raw, ctrl, alpha_rot: float, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int, read_softmax: bool):
        B, T, G, _ = yg.shape
        return (
            torch.empty((B * T, G, 4, 64), device=yg.device, dtype=torch.float16),
            torch.empty((B * T, G), device=yg.device, dtype=torch.float32),
            torch.empty((B, T, G * 64), device=yg.device, dtype=yg.dtype),
        )

    @torch.library.custom_op("moe_clean_clb_v10::s4_step_bwd", mutates_args=())
    def _op_s4_step_bwd(
        xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
        p_0: torch.Tensor, rc_raw: torch.Tensor, ctrl: torch.Tensor,
        dxho: torch.Tensor, dsco: torch.Tensor, duo: torch.Tensor,
        alpha_rot: float, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int, read_softmax: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _ = yg.shape
        BT = B * T
        cdim = 6 + 8 * int(sub_groups)
        dxh = torch.empty((BT, G, 4, 64), device=yg.device, dtype=torch.float32)
        dsc = torch.empty((BT, G), device=yg.device, dtype=torch.float32)
        dy = torch.empty((BT, G, 64), device=yg.device, dtype=yg.dtype)
        dp0 = torch.zeros((G, 10), device=yg.device, dtype=torch.float32)
        drc = torch.zeros((G, 4, 64), device=yg.device, dtype=torch.float32)
        dctrl = torch.empty((BT, G, cdim), device=yg.device, dtype=ctrl.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=16)
        _s4_direct_step_bwd_k[(G, nc)](
            xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64),
            p_0.contiguous().float(), rc_raw.contiguous().float(), ctrl.contiguous().view(BT, G, cdim),
            dxho.contiguous(), dsco.contiguous(), duo.contiguous().view(BT, G, 64),
            dxh, dsc, dy, dp0, drc, dctrl, BT, G=G, CHUNK_T=ct,
            AROT=float(alpha_rot), CT=float(c_t), V0=V0_S4, REV=bool(reverse_bf),
            DIRECT_W=bool(direct_w), SUB_G=int(sub_groups), SOFTMAX_R=bool(read_softmax),
            num_warps=1,
        )
        return dxh.to(xh.dtype), dsc, dy.view_as(yg), dp0.to(p_0.dtype), drc.to(rc_raw.dtype), dctrl.view_as(ctrl)

    @_op_s4_step_bwd.register_fake
    def _op_s4_step_bwd_fake(xh, sc, yg, p_0, rc_raw, ctrl, dxho, dsco, duo, alpha_rot: float, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int, read_softmax: bool):
        return (
            torch.empty_like(xh), torch.empty_like(sc), torch.empty_like(yg),
            torch.empty_like(p_0), torch.empty_like(rc_raw), torch.empty_like(ctrl),
        )

    def _s4_step_setup(ctx, inputs, output):
        xh, sc, yg, p_0, rc_raw, ctrl, alpha_rot, c_t, reverse_bf, direct_w, sub_groups, read_softmax = inputs
        ctx.save_for_backward(xh, sc, yg, p_0, rc_raw, ctrl)
        ctx.meta = (alpha_rot, c_t, reverse_bf, direct_w, sub_groups, read_softmax)

    def _s4_step_bwd_hook(ctx, dxho, dsco, duo):
        xh, sc, yg, p_0, rc_raw, ctrl = ctx.saved_tensors
        B, T, G, _ = yg.shape
        dxho = torch.zeros((B * T, G, 4, 64), device=yg.device, dtype=torch.float32) if dxho is None else dxho
        dsco = torch.zeros((B * T, G), device=yg.device, dtype=torch.float32) if dsco is None else dsco
        duo = torch.zeros((B, T, G * 64), device=yg.device, dtype=yg.dtype) if duo is None else duo
        alpha_rot, c_t, reverse_bf, direct_w, sub_groups, read_softmax = ctx.meta
        dxh, dsc, dy, dp0, drc, dctrl = _op_s4_step_bwd(
            xh, sc, yg, p_0, rc_raw, ctrl, dxho, dsco, duo,
            alpha_rot, c_t, reverse_bf, direct_w, sub_groups, read_softmax,
        )
        return dxh, dsc, dy, dp0, drc, dctrl, None, None, None, None, None, None

    _op_s4_step.register_autograd(_s4_step_bwd_hook, setup_context=_s4_step_setup)


def triton_s4_seed(x0: torch.Tensor, rc0_raw: torch.Tensor, g: int):
    return _op_s4_seed(x0, rc0_raw, int(g))


def triton_s4_feat16(xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor, need_flat: bool):
    return _op_s4_feat16(xh, sc, yg, bool(need_flat))


def triton_s4_step(
    xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
    p_0: torch.Tensor, rc_raw: torch.Tensor, ctrl: torch.Tensor,
    alpha_rot: float, c_t: float, reverse_bf: bool, direct_w: bool = False,
    sub_groups: int = 1, read_softmax: bool = False,
):
    return _op_s4_step(
        xh, sc, yg, p_0, rc_raw, ctrl,
        float(alpha_rot), float(c_t), bool(reverse_bf), bool(direct_w), int(sub_groups), bool(read_softmax),
    )
