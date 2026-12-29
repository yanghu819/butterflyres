"""Pure-Rational State Dynamics & Geometric Invariants — 4-Stream Reversible Triton Kernels (S=4).

Zero x0/alpha_x0, zero W_c bloat, zero sin/cos/exp/log/tanh in state transitions & geometric features.
Scalar write prior w_0 folded directly into p_0 = [t_0(6), u_0(4), w_0(4)].
All energy & scale invariants share ONE unified Inverse-Cayley map (a - b) / (a + b) in [-1, 1]:
  phi_16 = [m(4), r_cay(4), g_ij(6), f14, f15]
Piecewise-Symmetric C^2 Zero-Curvature Rational Carry:
  gamma(u) = 1 + c(u) * u / sqrt(c(u)^2 + u^2),  c(u) = c_+ (u>=0) else c_-,
  satisfying gamma(0)=1, gamma'(0)=1, gamma''(0)=0 strictly at u=0 for all c_+, c_- > 0.
"""
from __future__ import annotations

import os
from typing import Optional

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
# Geometric midpoint sqrt(1 * 256) between embedding RMS (~1) and deep highway RMS (~256)
S_REF = 16.0


def can_use_clb_triton(x: torch.Tensor, dh: int, streams: int, direct: bool = False) -> bool:
    if not (
        HAS_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and streams in (2, 4, 8)
        and dh in (32, 64)
        and x.device.type != "meta"
    ):
        return False
    # Under torch.compile (Dynamo/Inductor), FakeTensor tracing is expected for our torch.library.custom_op
    # direct kernels (zero graph breaks). Outside torch.compile (e.g. FlopCounterMode), route FakeTensors
    # to the exact pure-PyTorch reference so FLOP calibration counts 100% of ops cleanly.
    if torch.compiler.is_compiling():
        return bool(direct)
    return (not isinstance(x, FakeTensor)) and (_len_torch_dispatch_stack() == 0)


def _use_gather(roles: int) -> bool:
    """Only specialize the direct, single-readout shape measured in the dense runs."""
    return HAS_TRITON and roles == 1 and os.environ.get("CLB_GATHER") == "1" and hasattr(tl, "gather")


def _pick_bwd_chunk(bt: int, g: int = 1) -> tuple[int, int]:
    """Pick backward CHUNK_T to saturate Hopper/Blackwell SMs (>= 4096 warps when possible).

    Avoids the CHUNK_T=256 single-wave occupancy collapse (e.g. BT=8192, G=16 -> 512 warps = 5% on GB300).
    """
    env_c = os.environ.get("CLB_BWD_CHUNK_T", "")
    if env_c.isdigit() and int(env_c) > 0:
        c = min(int(env_c), max(1, bt))
        return c, (bt + c - 1) // c
    for c in (64, 32, 16, 8, 4, 1):
        if bt >= c and ((bt + c - 1) // c) * max(1, g) >= 4096:
            return c, (bt + c - 1) // c
    for c in (32, 16, 8, 4, 1):
        if bt >= c:
            return c, (bt + c - 1) // c
    return 1, max(1, bt)


# ------------------------------------------------------------------
# Pure-Rational PyTorch Reference (Exact FP32/FP64 Spec & G=1 Path)
# ------------------------------------------------------------------
def _cayley_wing_ref(raw: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    t = 0.5 * raw
    inv = 1.0 / (1.0 + t * t)
    c = (1.0 - t * t) * inv
    s = (2.0 * t) * inv
    return c * a - s * b, s * a + c * b


def cayley_so4_ref(x: torch.Tensor, raw_t: torch.Tensor, reverse: bool = False) -> torch.Tensor:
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


def carry_gamma_ref(u: torch.Tensor, eps_pos: float, eps_neg: float = 0.0) -> torch.Tensor:
    if eps_pos <= 0.0 and eps_neg <= 0.0:
        return torch.ones_like(u)
    ep = float(eps_pos)
    en = float(eps_neg) if eps_neg > 0.0 else ep
    if ep == en:
        q = torch.rsqrt(ep * ep + u * u)
        return 1.0 + ep * u * q
    # Uses ge/where/full_like (all Ledger.ZERO) for exact C^2 asymmetric rational carry
    c = torch.where(u >= 0.0, torch.full_like(u, ep), torch.full_like(u, en))
    q = torch.rsqrt(c * c + u * u)
    return 1.0 + c * u * q


def ref_clb_s4_step(
    x_in: torch.Tensor,
    y: torch.Tensor,
    p_0: torch.Tensor,
    rc_next: torch.Tensor,
    w_geo: Optional[torch.Tensor],
    ctrl_sem: Optional[torch.Tensor],
    eps_pos: float,
    eps_neg: float,
    reverse_bf: bool,
    use_y_fb: bool,
    use_rot: bool,
):
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, _, _ = xf.shape
    R = rc_next.shape[0]
    c_dim = 14 + 4 * R

    ctrl = ctrl_sem.to(acc_dt) if ctrl_sem is not None else xf.new_zeros((B, T, G, c_dim))
    if w_geo is not None:
        ms_x = xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv_x = torch.rsqrt(ms_x)
        s_in = 1.0 / inv_x.squeeze(-1).squeeze(-1)
        xh = xf * inv_x

        e_x = xh.square().mean(dim=-1)
        r_cay = (e_x - 1.0) / (e_x + 1.0)
        xh0, xh1, xh2, xh3 = xh.unbind(dim=-2)
        gram = torch.stack((
            (xh0 * xh1).mean(dim=-1),
            (xh0 * xh2).mean(dim=-1),
            (xh0 * xh3).mean(dim=-1),
            (xh1 * xh2).mean(dim=-1),
            (xh1 * xh3).mean(dim=-1),
            (xh2 * xh3).mean(dim=-1),
        ), dim=-1)
        f14 = ((s_in - S_REF) / (s_in + S_REF)).unsqueeze(-1)
        if use_y_fb:
            # +0.01 enforces a 0.1 soft RMS floor on 64-D group slices y_g so quiet ReLU^2 groups have bounded Jacobian <= 10
            inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.01)
            y_hat = yf * inv_y
            m = (xh * y_hat.unsqueeze(-2)).mean(dim=-1)
            s_prod = s_in * inv_y.squeeze(-1)
            f15 = ((1.0 - s_prod) / (1.0 + s_prod)).unsqueeze(-1)
        else:
            m = torch.zeros_like(r_cay)
            f15 = torch.zeros_like(f14)
        feat = torch.cat((m, r_cay, gram, f14, f15), dim=-1)
        ctrl = ctrl + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    tuw = p_0.to(acc_dt)[None, None, :, :] + ctrl[..., :14]
    raw_t, u_g, w_g = tuw.split((6, 4, 4), dim=-1)
    b = cayley_so4_ref(xf, raw_t, reverse=reverse_bf) if use_rot else xf
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    x_out = gam.unsqueeze(-1) * b + w_g.unsqueeze(-1) * yf.unsqueeze(-2)

    rcf = rc_next.to(acc_dt)
    u_list = []
    for ri in range(R):
        dr_ri = ctrl[..., 14 + 4 * ri : 18 + 4 * ri]
        u_ri = ((rcf[ri] + dr_ri.unsqueeze(-1)) * x_out).sum(dim=-2)
        u_list.append(u_ri.to(dt))
    return x_out, torch.stack(u_list, dim=0)


# ------------------------------------------------------------------
# Fused Scaled SiLU-RMSNorm Triton Kernel
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _silu_rmsnorm_fwd_kernel(Z, Y, R, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        z = tl.load(Z + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        h = z * tl.sigmoid(z)
        inv = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
        tl.store(R + pid, inv)
        tl.store(Y + pid * D + offs, (h * (inv * SCALE)).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_rmsnorm_bwd_kernel(Z, DY, R, DZ, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr):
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

    class _SiLURMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, z: torch.Tensor, eps: float, scale: float):
            zc = z.contiguous()
            D = zc.shape[-1]
            N = zc.numel() // D
            y = torch.empty_like(zc)
            r = torch.empty((N,), device=zc.device, dtype=torch.float32)
            BD = triton.next_power_of_2(D)
            _silu_rmsnorm_fwd_kernel[(N,)](zc, y, r, D=D, BD=BD, EPS=float(eps), SCALE=float(scale), num_warps=2 if BD <= 128 else 4)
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
            _silu_rmsnorm_bwd_kernel[(N,)](zc, dy.contiguous(), r, dz, D=D, BD=BD, EPS=ctx.eps, SCALE=ctx.scale, num_warps=2 if BD <= 128 else 4)
            return dz, None, None


def silu_rmsnorm(z: torch.Tensor, eps: float = 1e-6, scale: float = 1.0) -> torch.Tensor:
    if (
        HAS_TRITON
        and z.is_cuda
        and not torch.compiler.is_compiling()
        and not isinstance(z, FakeTensor)
        and z.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _SiLURMSNormFn.apply(z, eps, scale)
    h = torch.nn.functional.silu(z.float())
    return (h * (torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + eps) * scale)).to(z.dtype)


if HAS_TRITON:
    @triton.jit
    def _fast_rmsnorm_fwd_kernel(X, Y, R, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        tl.store(R + pid, inv)
        tl.store(Y + pid * D + offs, (x * inv).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _fast_rmsnorm_bwd_kernel(X, DY, R, DX, D: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(R + pid).to(tl.float32)
        xh = x * inv
        dot = tl.sum(dy * xh, axis=0) / D
        tl.store(DX + pid * D + offs, (inv * (dy - dot * xh)).to(DX.dtype.element_ty), mask=mask)

    class _FastRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, eps: float):
            xc = x.contiguous()
            D = xc.shape[-1]
            N = xc.numel() // D
            y = torch.empty_like(xc)
            r = torch.empty((N,), device=xc.device, dtype=torch.float32)
            BD = triton.next_power_of_2(D)
            _fast_rmsnorm_fwd_kernel[(N,)](xc, y, r, D=D, BD=BD, EPS=float(eps), num_warps=4 if BD >= 1024 else 2)
            ctx.save_for_backward(xc, r)
            return y

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            xc, r = ctx.saved_tensors
            D = xc.shape[-1]
            N = xc.numel() // D
            dx = torch.empty_like(xc)
            BD = triton.next_power_of_2(D)
            _fast_rmsnorm_bwd_kernel[(N,)](xc, dy.contiguous(), r, dx, D=D, BD=BD, num_warps=4 if BD >= 1024 else 2)
            return dx, None

    @triton.jit
    def _fast_inv_rms_fwd_kernel(X, INV_OUT, D: tl.constexpr, BD: tl.constexpr, EPS: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
        tl.store(INV_OUT + pid, inv)

    @triton.jit
    def _fast_inv_rms_bwd_kernel(X, INV_R, G_INV, DX, D: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BD)
        mask = offs < D
        x = tl.load(X + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
        inv = tl.load(INV_R + pid).to(tl.float32)
        ginv = tl.load(G_INV + pid).to(tl.float32)
        coeff = -(ginv * inv * inv * inv) / D
        tl.store(DX + pid * D + offs, (x * coeff).to(DX.dtype.element_ty), mask=mask)

    class _FastInvRMSFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, eps: float):
            xc = x.contiguous()
            D = xc.shape[-1]
            N = xc.numel() // D
            inv = torch.empty((*xc.shape[:-1], 1), device=xc.device, dtype=torch.float32)
            BD = triton.next_power_of_2(D)
            _fast_inv_rms_fwd_kernel[(N,)](xc, inv, D=D, BD=BD, EPS=float(eps), num_warps=4 if BD >= 1024 else 2)
            ctx.save_for_backward(xc, inv)
            return inv

        @staticmethod
        def backward(ctx, g_inv: torch.Tensor):
            xc, inv = ctx.saved_tensors
            D = xc.shape[-1]
            N = xc.numel() // D
            dx = torch.empty_like(xc)
            BD = triton.next_power_of_2(D)
            _fast_inv_rms_bwd_kernel[(N,)](xc, inv, g_inv.contiguous(), dx, D=D, BD=BD, num_warps=4 if BD >= 1024 else 2)
            return dx, None

    @triton.jit
    def _clb_seed_fwd_kernel(
        X0, RC0, X_HAT_OUT, SCALE_OUT, U0_OUT,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, S: tl.constexpr, DH: tl.constexpr, R: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_DH: tl.constexpr,
    ):
        """CHUNK_T-tiled single-warp seed kernel for S in {2, 4, 8}: hoists RC0 sums once per chunk."""
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        gnd = G * (S * DH)
        wb = g64 * (S * DH)

        c0 = tl.zeros((DH,), dtype=tl.float32)
        for si in tl.static_range(S):
            c0 += tl.load(RC0 + 0 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
        if R == 3:
            c1 = tl.zeros((DH,), dtype=tl.float32)
            c2 = tl.zeros((DH,), dtype=tl.float32)
            for si in tl.static_range(S):
                c1 += tl.load(RC0 + 1 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
                c2 += tl.load(RC0 + 2 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)

        t_start = chunk64 * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        for bt in range(t_start, t_end):
            bg = bt * G + g64
            db = bg * DH
            xb = bg * (S * DH)
            x = tl.load(X0 + db + d).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) * INV_DH + 1e-6)
            tl.store(SCALE_OUT + bg, 1.0 / inv)
            xh = (x * inv).to(X_HAT_OUT.dtype.element_ty)
            for si in tl.static_range(S):
                tl.store(X_HAT_OUT + xb + si * DH + d, xh, eviction_policy="evict_first")
            tl.store(U0_OUT + 0 * BT_GDH + db + d, (c0 * x).to(U0_OUT.dtype.element_ty))
            if R == 3:
                tl.store(U0_OUT + 1 * BT_GDH + db + d, (c1 * x).to(U0_OUT.dtype.element_ty))
                tl.store(U0_OUT + 2 * BT_GDH + db + d, (c2 * x).to(U0_OUT.dtype.element_ty))

    @triton.jit
    def _clb_seed_bwd_kernel(
        X0, RC0, DU0, GX_OUT, DX0_OUT, GRC0_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, S: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, CHUNK_T: tl.constexpr,
        HAS_GX: tl.constexpr,
    ):
        """Fused seed backward (avoids allocating 268 MB FP32 box.gx.float().sum())."""
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        gnd = G * (S * DH)
        wb = g64 * (S * DH)

        c0 = tl.zeros((DH,), dtype=tl.float32)
        for si in tl.static_range(S):
            c0 += tl.load(RC0 + 0 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
        grc0 = tl.zeros((DH,), dtype=tl.float32)
        if R == 3:
            c1 = tl.zeros((DH,), dtype=tl.float32)
            c2 = tl.zeros((DH,), dtype=tl.float32)
            for si in tl.static_range(S):
                c1 += tl.load(RC0 + 1 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
                c2 += tl.load(RC0 + 2 * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
            grc1 = tl.zeros((DH,), dtype=tl.float32)
            grc2 = tl.zeros((DH,), dtype=tl.float32)

        t_start = chunk64 * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        for bt in range(t_start, t_end):
            bg = bt * G + g64
            db = bg * DH
            xb = bg * (S * DH)
            x = tl.load(X0 + db + d).to(tl.float32)
            du0 = tl.load(DU0 + 0 * BT_GDH + db + d).to(tl.float32)
            dx = c0 * du0
            grc0 += du0 * x
            if R == 3:
                du1 = tl.load(DU0 + 1 * BT_GDH + db + d).to(tl.float32)
                du2 = tl.load(DU0 + 2 * BT_GDH + db + d).to(tl.float32)
                dx += c1 * du1 + c2 * du2
                grc1 += du1 * x
                grc2 += du2 * x
            if HAS_GX:
                for si in tl.static_range(S):
                    dx += tl.load(GX_OUT + xb + si * DH + d, eviction_policy="evict_first").to(tl.float32)
            tl.store(DX0_OUT + db + d, dx.to(DX0_OUT.dtype.element_ty))

        rb = chunk64 * (R * G * DH) + g64 * DH
        tl.store(GRC0_PART + rb + 0 * (G * DH) + d, grc0)
        if R == 3:
            tl.store(GRC0_PART + rb + 1 * (G * DH) + d, grc1)
            tl.store(GRC0_PART + rb + 2 * (G * DH) + d, grc2)

    if not hasattr(getattr(torch.ops, "clean_clb", None), "direct_seed"):
        @torch.library.custom_op("clean_clb::direct_seed", mutates_args=())
        def _clb_direct_seed_op(
            x0: torch.Tensor, rc0: torch.Tensor, groups: int, streams: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, D = x0.shape
            Dh = D // groups
            R = rc0.shape[0]
            BT = B * T
            x0c = x0.contiguous()
            rc0c = rc0.contiguous()
            x_hat = torch.empty((B, T, groups, streams, Dh), device=x0c.device, dtype=x0c.dtype)
            scale = torch.empty((B, T, groups), device=x0c.device, dtype=torch.float32)
            u0 = torch.empty((R, B, T, groups, Dh), device=x0c.device, dtype=x0c.dtype)
            chunk_t, n_chunks = _pick_bwd_chunk(BT, groups)
            _clb_seed_fwd_kernel[(n_chunks * groups,)](
                x0c, rc0c, x_hat, scale, u0, BT, BT * groups * Dh,
                G=groups, S=streams, DH=Dh, R=R, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, num_warps=1,
            )
            return x_hat, scale, u0

        @_clb_direct_seed_op.register_fake
        def _clb_direct_seed_fake(x0: torch.Tensor, rc0: torch.Tensor, groups: int, streams: int):
            B, T, D = x0.shape
            Dh = D // groups
            R = rc0.shape[0]
            return (
                x0.new_empty((B, T, groups, streams, Dh)),
                x0.new_empty((B, T, groups), dtype=torch.float32),
                x0.new_empty((R, B, T, groups, Dh)),
            )

        @torch.library.custom_op("clean_clb::direct_seed_bwd", mutates_args=())
        def _clb_direct_seed_bwd_op(
            x0: torch.Tensor, rc0: torch.Tensor, du0: torch.Tensor,
            gx_out: Optional[torch.Tensor], groups: int, streams: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            B, T, D = x0.shape
            Dh = D // groups
            R = rc0.shape[0]
            BT = B * T
            x0c = x0.contiguous()
            rc0c = rc0.contiguous()
            chunk_t, n_chunks = _pick_bwd_chunk(BT, groups)
            has_gx = gx_out is not None
            dx0 = torch.empty_like(x0c)
            grc_part = torch.empty((n_chunks, R, groups, Dh), device=x0c.device, dtype=torch.float32)
            _clb_seed_bwd_kernel[(n_chunks * groups,)](
                x0c, rc0c, du0.contiguous(),
                gx_out.contiguous() if has_gx else x0c,
                dx0, grc_part,
                BT, BT * groups * Dh,
                G=groups, S=streams, DH=Dh, R=R, CHUNK_T=chunk_t, HAS_GX=has_gx, num_warps=1,
            )
            drc0 = grc_part.sum(dim=0).unsqueeze(-2).expand(R, groups, streams, Dh).to(rc0.dtype).contiguous()
            return dx0, drc0

        @_clb_direct_seed_bwd_op.register_fake
        def _clb_direct_seed_bwd_fake(
            x0: torch.Tensor, rc0: torch.Tensor, du0: torch.Tensor,
            gx_out: Optional[torch.Tensor], groups: int, streams: int,
        ):
            return torch.empty_like(x0), torch.empty_like(rc0)

        def _clb_direct_seed_setup(ctx, inputs, output):
            x0, rc0, groups, streams = inputs
            ctx.save_for_backward(x0, rc0)
            ctx.groups = groups
            ctx.streams = streams

        def _clb_direct_seed_bwd(ctx, gx_out, _gscale, du0):
            x0, rc0 = ctx.saved_tensors
            if du0 is None:
                B, T, D = x0.shape
                du0 = torch.zeros((rc0.shape[0], B, T, ctx.groups, D // ctx.groups), device=x0.device, dtype=x0.dtype)
            dx0, drc0 = torch.ops.clean_clb.direct_seed_bwd(x0, rc0, du0, gx_out, ctx.groups, ctx.streams)
            return dx0, drc0, None, None

        _clb_direct_seed_op.register_autograd(_clb_direct_seed_bwd, setup_context=_clb_direct_seed_setup)


def fast_inv_rms_y(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Returns scalar inverse RMS [..., 1] in FP32 without materializing a full [B, T, D] normalized tensor."""
    if (
        HAS_TRITON
        and y.is_cuda
        and y.shape[-1] <= 8192
        and not torch.compiler.is_compiling()
        and not isinstance(y, FakeTensor)
        and y.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _FastInvRMSFn.apply(y, eps)
    yf = y.float()
    return torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)


def fast_rms_norm_y(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused single-pass RMSNorm (no affine weight) avoiding aten::linalg_vector_norm overhead."""
    if (
        HAS_TRITON
        and y.is_cuda
        and y.shape[-1] <= 8192
        and not torch.compiler.is_compiling()
        and not isinstance(y, FakeTensor)
        and y.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _FastRMSNormFn.apply(y, eps)
    yf = y.float()
    return (yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)).to(y.dtype)


def triton_clb_direct_seed_generic(x0: torch.Tensor, rc0: torch.Tensor, groups: int, streams: int):
    return torch.ops.clean_clb.direct_seed(x0, rc0, int(groups), int(streams))


def triton_clb_s4_direct_seed(x0: torch.Tensor, rc0: torch.Tensor, groups: int):
    return torch.ops.clean_clb.direct_seed(x0, rc0, int(groups), 4)


# ------------------------------------------------------------------
# Single-Warp Reversible S=4 Triton Kernels
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _cayley_wing_fwd(raw, a, b):
        t = 0.5 * raw
        inv = 1.0 / (1.0 + t * t)
        c = (1.0 - t * t) * inv
        s = (2.0 * t) * inv
        return c * a - s * b, s * a + c * b

    @triton.jit
    def _rev_inv_cayley_wing_bwd(raw, ro_a, ro_b, go_a, go_b):
        t = 0.5 * raw
        inv = 1.0 / (1.0 + t * t)
        c = (1.0 - t * t) * inv
        s = (2.0 * t) * inv
        graw = inv * tl.sum(go_b * ro_a - go_a * ro_b, axis=0)
        return c * ro_a + s * ro_b, -s * ro_a + c * ro_b, c * go_a + s * go_b, -s * go_a + c * go_b, graw

    @triton.jit
    def _carry_gamma_fwd(u, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, USE_DAMP: tl.constexpr):
        if USE_DAMP:
            c = tl.where(u >= 0.0, EPS_POS, EPS_NEG)
            q = tl.rsqrt(c * c + u * u)
            return 1.0 + c * u * q
        return u * 0.0 + 1.0

    @triton.jit
    def _carry_gamma_inv_and_deriv(u, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, USE_DAMP: tl.constexpr):
        if USE_DAMP:
            c = tl.where(u >= 0.0, EPS_POS, EPS_NEG)
            q = tl.rsqrt(c * c + u * u)
            gam = 1.0 + c * u * q
            igam = 1.0 / gam
            cq = c * q
            dgam_du = cq * cq * cq
            return gam, igam, dgam_du
        one = u * 0.0 + 1.0
        return one, one, u * 0.0

    @triton.jit
    def _to_fp16_safe(val):
        return tl.minimum(tl.maximum(val, -65000.0), 65000.0).to(tl.float16)

    @triton.jit
    def _control_value(values, offsets, lane: tl.constexpr, GATHER: tl.constexpr):
        # The controls already live in registers. A one-element gather replaces
        # a masked warp reduction per scalar. The final sum only unboxes that element.
        if GATHER:
            return tl.sum(tl.gather(values, tl.full((1,), lane, tl.int32), axis=0), axis=0)
        else:
            return tl.sum(tl.where(offsets == lane, values, 0.0), axis=0)

    @triton.jit
    def _clb_s4_step_fwd_kernel(
        X_HAT_IN, SCALE_IN, Y,
        P0, Rc_NEXT, W_GEO, CTRL_SEM,
        X_HAT_OUT, SCALE_OUT, U_OUT, CTRL_OUT,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_DYN: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        GATHER: tl.constexpr = False,
    ):
        """v2 Register-Hoisted CHUNK_T-Tiled S=4 Forward Kernel.
        Hoists P0, Rc_NEXT, and all 16 W_GEO rows into registers ONCE per CHUNK_T tokens (zero per-token weight loads).
        """
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        c_offs = tl.arange(0, C_PAD)
        c_mask = c_offs < C_DIM
        nd = 4 * DH
        gnd = G * nd
        wb = g64 * nd
        wg_b = g64 * (16 * C_DIM)
        pb = g64 * 14

        # Hoist P0 (14 scalars), Rc_NEXT, and W_GEO (16 vectorized rows) ONCE before the CHUNK_T loop
        p0_0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32)
        p0_1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32)
        p0_2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32)
        p0_3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32)
        p0_4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32)
        p0_5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32)
        p0_6 = tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32)
        p0_7 = tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32)
        p0_8 = tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32)
        p0_9 = tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32)
        p0_10 = tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32)
        p0_11 = tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32)
        p0_12 = tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32)
        p0_13 = tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32)

        rc00 = tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc01 = tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc02 = tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc03 = tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
        if R == 3:
            rc10 = tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc11 = tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc12 = tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc13 = tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc20 = tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc21 = tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc22 = tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc23 = tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)

        if HAS_GEO:
            wg0 = tl.load(W_GEO + wg_b + 0 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg1 = tl.load(W_GEO + wg_b + 1 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg2 = tl.load(W_GEO + wg_b + 2 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg3 = tl.load(W_GEO + wg_b + 3 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg4 = tl.load(W_GEO + wg_b + 4 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg5 = tl.load(W_GEO + wg_b + 5 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg6 = tl.load(W_GEO + wg_b + 6 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg7 = tl.load(W_GEO + wg_b + 7 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg8 = tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg9 = tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg10 = tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg11 = tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg12 = tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg13 = tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg14 = tl.load(W_GEO + wg_b + 14 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg15 = tl.load(W_GEO + wg_b + 15 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * nd
            db = bg * DH
            cb = bg * C_DIM

            s_in = tl.load(SCALE_IN + bg).to(tl.float32)
            xh0 = tl.load(X_HAT_IN + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(X_HAT_IN + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh2 = tl.load(X_HAT_IN + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh3 = tl.load(X_HAT_IN + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            y = tl.load(Y + db + d).to(tl.float32)

            if HAS_DYN:
                ctrl = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            else:
                ctrl = tl.zeros((C_PAD,), dtype=tl.float32)

            if HAS_GEO:
                e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
                e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
                e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
                e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
                ctrl += ((e0 - 1.0) / (e0 + 1.0)) * wg4
                ctrl += ((e1 - 1.0) / (e1 + 1.0)) * wg5
                ctrl += ((e2 - 1.0) / (e2 + 1.0)) * wg6
                ctrl += ((e3 - 1.0) / (e3 + 1.0)) * wg7
                ctrl += (tl.sum(xh0 * xh1, axis=0) * INV_DH) * wg8
                ctrl += (tl.sum(xh0 * xh2, axis=0) * INV_DH) * wg9
                ctrl += (tl.sum(xh0 * xh3, axis=0) * INV_DH) * wg10
                ctrl += (tl.sum(xh1 * xh2, axis=0) * INV_DH) * wg11
                ctrl += (tl.sum(xh1 * xh3, axis=0) * INV_DH) * wg12
                ctrl += (tl.sum(xh2 * xh3, axis=0) * INV_DH) * wg13
                ctrl += ((s_in - 16.0) / (s_in + 16.0)) * wg14
                if USE_Y_FB:
                    inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                    y_hat = y * inv_y
                    s_prod = s_in * inv_y
                    ctrl += (tl.sum(xh0 * y_hat, axis=0) * INV_DH) * wg0
                    ctrl += (tl.sum(xh1 * y_hat, axis=0) * INV_DH) * wg1
                    ctrl += (tl.sum(xh2 * y_hat, axis=0) * INV_DH) * wg2
                    ctrl += (tl.sum(xh3 * y_hat, axis=0) * INV_DH) * wg3
                    ctrl += ((1.0 - s_prod) / (1.0 + s_prod)) * wg15

            if not USE_ROT:
                ctrl = tl.where(c_offs < 6, 0.0, ctrl)
            ctrl16 = _to_fp16_safe(ctrl)
            tl.store(CTRL_OUT + cb + c_offs, ctrl16, mask=c_mask)
            cf = ctrl16.to(tl.float32)

            x0 = xh0 * s_in; x1 = xh1 * s_in; x2 = xh2 * s_in; x3 = xh3 * s_in
            if USE_ROT:
                t0 = p0_0 + _control_value(cf, c_offs, 0, GATHER)
                t1 = p0_1 + _control_value(cf, c_offs, 1, GATHER)
                t2 = p0_2 + _control_value(cf, c_offs, 2, GATHER)
                t3 = p0_3 + _control_value(cf, c_offs, 3, GATHER)
                t4 = p0_4 + _control_value(cf, c_offs, 4, GATHER)
                t5 = p0_5 + _control_value(cf, c_offs, 5, GATHER)
                if not REVERSE_BF:
                    x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)
                    x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                    x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
                else:
                    x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
                    x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                    x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)

            gam0 = _carry_gamma_fwd(p0_6 + _control_value(cf, c_offs, 6, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam1 = _carry_gamma_fwd(p0_7 + _control_value(cf, c_offs, 7, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam2 = _carry_gamma_fwd(p0_8 + _control_value(cf, c_offs, 8, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam3 = _carry_gamma_fwd(p0_9 + _control_value(cf, c_offs, 9, GATHER), EPS_POS, EPS_NEG, USE_DAMP)

            n0 = x0 * gam0 + (p0_10 + _control_value(cf, c_offs, 10, GATHER)) * y
            n1 = x1 * gam1 + (p0_11 + _control_value(cf, c_offs, 11, GATHER)) * y
            n2 = x2 * gam2 + (p0_12 + _control_value(cf, c_offs, 12, GATHER)) * y
            n3 = x3 * gam3 + (p0_13 + _control_value(cf, c_offs, 13, GATHER)) * y

            inv_o = tl.rsqrt((tl.sum(n0 * n0) + tl.sum(n1 * n1) + tl.sum(n2 * n2) + tl.sum(n3 * n3)) * INV_NDH + 1e-6)
            tl.store(SCALE_OUT + bg, 1.0 / inv_o)
            tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 2 * DH + d, (n2 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 3 * DH + d, (n3 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")

            r00 = _control_value(cf, c_offs, 14, GATHER)
            r01 = _control_value(cf, c_offs, 15, GATHER)
            r02 = _control_value(cf, c_offs, 16, GATHER)
            r03 = _control_value(cf, c_offs, 17, GATHER)
            u0 = (rc00 + r00) * n0 + (rc01 + r01) * n1 + (rc02 + r02) * n2 + (rc03 + r03) * n3
            tl.store(U_OUT + 0 * BT_GDH + db + d, u0.to(U_OUT.dtype.element_ty))

            if R == 3:
                r10 = _control_value(cf, c_offs, 18, GATHER)
                r11 = _control_value(cf, c_offs, 19, GATHER)
                r12 = _control_value(cf, c_offs, 20, GATHER)
                r13 = _control_value(cf, c_offs, 21, GATHER)
                u1 = (rc10 + r10) * n0 + (rc11 + r11) * n1 + (rc12 + r12) * n2 + (rc13 + r13) * n3
                tl.store(U_OUT + 1 * BT_GDH + db + d, u1.to(U_OUT.dtype.element_ty))

                r20 = _control_value(cf, c_offs, 22, GATHER)
                r21 = _control_value(cf, c_offs, 23, GATHER)
                r22 = _control_value(cf, c_offs, 24, GATHER)
                r23 = _control_value(cf, c_offs, 25, GATHER)
                u2 = (rc20 + r20) * n0 + (rc21 + r21) * n1 + (rc22 + r22) * n2 + (rc23 + r23) * n3
                tl.store(U_OUT + 2 * BT_GDH + db + d, u2.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _clb_s4_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, Y, CTRL,
        P0, Rc_NEXT, W_GEO,
        GX_OUT, DU_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY,
        DCTRL_SEM, GP0_PART, GWG_PART, GRC_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_GX_OUT: tl.constexpr, HAS_DYN: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        WRITE_REC: tl.constexpr = True,
        GATHER: tl.constexpr = False,
    ):
        """v2 Register-Hoisted S=4 Backward Kernel:
        Hoists P0, Rc_NEXT, W_GEO once per chunk; accumulates gp0 & gW_geo in registers (eliminates DCTRL_G, FEAT_G & bmm).
        """
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        c_offs = tl.arange(0, C_PAD)
        c_mask = c_offs < C_DIM
        nd = 4 * DH
        gnd = G * nd
        wb = g64 * nd
        pb = g64 * 14
        wg_b = g64 * (16 * C_DIM)

        p0_0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32)
        p0_1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32)
        p0_2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32)
        p0_3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32)
        p0_4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32)
        p0_5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32)
        p0_6 = tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32)
        p0_7 = tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32)
        p0_8 = tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32)
        p0_9 = tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32)
        p0_10 = tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32)
        p0_11 = tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32)
        p0_12 = tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32)
        p0_13 = tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32)

        rc00 = tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc01 = tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc02 = tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc03 = tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
        grc00 = tl.zeros([DH], dtype=tl.float32); grc01 = tl.zeros([DH], dtype=tl.float32)
        grc02 = tl.zeros([DH], dtype=tl.float32); grc03 = tl.zeros([DH], dtype=tl.float32)
        if R == 3:
            rc10 = tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc11 = tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc12 = tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc13 = tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc20 = tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc21 = tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc22 = tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
            rc23 = tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
            grc10 = tl.zeros([DH], dtype=tl.float32); grc11 = tl.zeros([DH], dtype=tl.float32)
            grc12 = tl.zeros([DH], dtype=tl.float32); grc13 = tl.zeros([DH], dtype=tl.float32)
            grc20 = tl.zeros([DH], dtype=tl.float32); grc21 = tl.zeros([DH], dtype=tl.float32)
            grc22 = tl.zeros([DH], dtype=tl.float32); grc23 = tl.zeros([DH], dtype=tl.float32)

        gp0_acc = tl.zeros([C_PAD], dtype=tl.float32)
        if HAS_GEO:
            if GATHER:
                # Load W_geo[feature, control] once per tile. Put the 18 controls
                # on the reduction axis so one reduction returns all 16 dphi values.
                # Only the register tile is padded. The stored weights stay compact.
                row = tl.arange(0, 16)[None, :]
                col = tl.arange(0, C_PAD)[:, None]
                wmat = tl.load(W_GEO + wg_b + row * C_DIM + col, mask=col < C_DIM, other=0.0).to(tl.float32)
            else:
                wg0 = tl.load(W_GEO + wg_b + 0 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg1 = tl.load(W_GEO + wg_b + 1 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg2 = tl.load(W_GEO + wg_b + 2 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg3 = tl.load(W_GEO + wg_b + 3 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg4 = tl.load(W_GEO + wg_b + 4 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg5 = tl.load(W_GEO + wg_b + 5 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg6 = tl.load(W_GEO + wg_b + 6 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg7 = tl.load(W_GEO + wg_b + 7 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg8 = tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg9 = tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg10 = tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg11 = tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg12 = tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg13 = tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg14 = tl.load(W_GEO + wg_b + 14 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                wg15 = tl.load(W_GEO + wg_b + 15 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

            gwg0 = tl.zeros([C_PAD], dtype=tl.float32); gwg1 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg2 = tl.zeros([C_PAD], dtype=tl.float32); gwg3 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg4 = tl.zeros([C_PAD], dtype=tl.float32); gwg5 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg6 = tl.zeros([C_PAD], dtype=tl.float32); gwg7 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg8 = tl.zeros([C_PAD], dtype=tl.float32); gwg9 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg10 = tl.zeros([C_PAD], dtype=tl.float32); gwg11 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg12 = tl.zeros([C_PAD], dtype=tl.float32); gwg13 = tl.zeros([C_PAD], dtype=tl.float32)
            gwg14 = tl.zeros([C_PAD], dtype=tl.float32); gwg15 = tl.zeros([C_PAD], dtype=tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            xb = bg * nd
            db = bg * DH
            cb = bg * C_DIM

            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            zero_b = s_o * 0.0
            n0 = tl.load(X_HAT_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n1 = tl.load(X_HAT_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n2 = tl.load(X_HAT_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n3 = tl.load(X_HAT_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            ctrl_v = tl.load(CTRL + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)

            if HAS_GX_OUT:
                gn0 = tl.load(GX_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(GX_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn2 = tl.load(GX_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn3 = tl.load(GX_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros([DH], dtype=tl.float32); gn1 = tl.zeros([DH], dtype=tl.float32)
                gn2 = tl.zeros([DH], dtype=tl.float32); gn3 = tl.zeros([DH], dtype=tl.float32)

            du = tl.load(DU_OUT + 0 * BT_GDH + db + d).to(tl.float32)
            gn0 += (rc00 + _control_value(ctrl_v, c_offs, 14, GATHER)) * du
            gn1 += (rc01 + _control_value(ctrl_v, c_offs, 15, GATHER)) * du
            gn2 += (rc02 + _control_value(ctrl_v, c_offs, 16, GATHER)) * du
            gn3 += (rc03 + _control_value(ctrl_v, c_offs, 17, GATHER)) * du
            du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
            grc00 += du_n0; grc01 += du_n1; grc02 += du_n2; grc03 += du_n3
            gdr00 = tl.sum(du_n0, axis=0); gdr01 = tl.sum(du_n1, axis=0)
            gdr02 = tl.sum(du_n2, axis=0); gdr03 = tl.sum(du_n3, axis=0)

            gdr10 = zero_b; gdr11 = zero_b; gdr12 = zero_b; gdr13 = zero_b
            gdr20 = zero_b; gdr21 = zero_b; gdr22 = zero_b; gdr23 = zero_b
            if R == 3:
                du = tl.load(DU_OUT + 1 * BT_GDH + db + d).to(tl.float32)
                gn0 += (rc10 + _control_value(ctrl_v, c_offs, 18, GATHER)) * du
                gn1 += (rc11 + _control_value(ctrl_v, c_offs, 19, GATHER)) * du
                gn2 += (rc12 + _control_value(ctrl_v, c_offs, 20, GATHER)) * du
                gn3 += (rc13 + _control_value(ctrl_v, c_offs, 21, GATHER)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc10 += du_n0; grc11 += du_n1; grc12 += du_n2; grc13 += du_n3
                gdr10 = tl.sum(du_n0, axis=0); gdr11 = tl.sum(du_n1, axis=0)
                gdr12 = tl.sum(du_n2, axis=0); gdr13 = tl.sum(du_n3, axis=0)

                du = tl.load(DU_OUT + 2 * BT_GDH + db + d).to(tl.float32)
                gn0 += (rc20 + _control_value(ctrl_v, c_offs, 22, GATHER)) * du
                gn1 += (rc21 + _control_value(ctrl_v, c_offs, 23, GATHER)) * du
                gn2 += (rc22 + _control_value(ctrl_v, c_offs, 24, GATHER)) * du
                gn3 += (rc23 + _control_value(ctrl_v, c_offs, 25, GATHER)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc20 += du_n0; grc21 += du_n1; grc22 += du_n2; grc23 += du_n3
                gdr20 = tl.sum(du_n0, axis=0); gdr21 = tl.sum(du_n1, axis=0)
                gdr22 = tl.sum(du_n2, axis=0); gdr23 = tl.sum(du_n3, axis=0)

            y = tl.load(Y + db + d).to(tl.float32)
            gw0 = tl.sum(gn0 * y, axis=0); gw1 = tl.sum(gn1 * y, axis=0)
            gw2 = tl.sum(gn2 * y, axis=0); gw3 = tl.sum(gn3 * y, axis=0)

            w0 = p0_10 + _control_value(ctrl_v, c_offs, 10, GATHER)
            w1 = p0_11 + _control_value(ctrl_v, c_offs, 11, GATHER)
            w2 = p0_12 + _control_value(ctrl_v, c_offs, 12, GATHER)
            w3 = p0_13 + _control_value(ctrl_v, c_offs, 13, GATHER)
            gy_lin = gn0 * w0 + gn1 * w1 + gn2 * w2 + gn3 * w3

            gam0, ig0, dg0 = _carry_gamma_inv_and_deriv(p0_6 + _control_value(ctrl_v, c_offs, 6, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, ig1, dg1 = _carry_gamma_inv_and_deriv(p0_7 + _control_value(ctrl_v, c_offs, 7, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, ig2, dg2 = _carry_gamma_inv_and_deriv(p0_8 + _control_value(ctrl_v, c_offs, 8, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, ig3, dg3 = _carry_gamma_inv_and_deriv(p0_9 + _control_value(ctrl_v, c_offs, 9, GATHER), EPS_POS, EPS_NEG, USE_DAMP)

            r0 = (n0 - w0 * y) * ig0; r1 = (n1 - w1 * y) * ig1
            r2 = (n2 - w2 * y) * ig2; r3 = (n3 - w3 * y) * ig3

            gu0 = tl.sum(gn0 * r0, axis=0) * dg0; gu1 = tl.sum(gn1 * r1, axis=0) * dg1
            gu2 = tl.sum(gn2 * r2, axis=0) * dg2; gu3 = tl.sum(gn3 * r3, axis=0) * dg3
            gn0 *= gam0; gn1 *= gam1; gn2 *= gam2; gn3 *= gam3

            if USE_ROT:
                t0 = p0_0 + _control_value(ctrl_v, c_offs, 0, GATHER)
                t1 = p0_1 + _control_value(ctrl_v, c_offs, 1, GATHER)
                t2 = p0_2 + _control_value(ctrl_v, c_offs, 2, GATHER)
                t3 = p0_3 + _control_value(ctrl_v, c_offs, 3, GATHER)
                t4 = p0_4 + _control_value(ctrl_v, c_offs, 4, GATHER)
                t5 = p0_5 + _control_value(ctrl_v, c_offs, 5, GATHER)
                if not REVERSE_BF:
                    r0, r3, gn0, gn3, gt4 = _rev_inv_cayley_wing_bwd(t4, r0, r3, gn0, gn3)
                    r1, r2, gn1, gn2, gt5 = _rev_inv_cayley_wing_bwd(t5, r1, r2, gn1, gn2)
                    r0, r2, gn0, gn2, gt2 = _rev_inv_cayley_wing_bwd(t2, r0, r2, gn0, gn2)
                    r1, r3, gn1, gn3, gt3 = _rev_inv_cayley_wing_bwd(t3, r1, r3, gn1, gn3)
                    r0, r1, gn0, gn1, gt0 = _rev_inv_cayley_wing_bwd(t0, r0, r1, gn0, gn1)
                    r2, r3, gn2, gn3, gt1 = _rev_inv_cayley_wing_bwd(t1, r2, r3, gn2, gn3)
                else:
                    r0, r1, gn0, gn1, gt0 = _rev_inv_cayley_wing_bwd(t0, r0, r1, gn0, gn1)
                    r2, r3, gn2, gn3, gt1 = _rev_inv_cayley_wing_bwd(t1, r2, r3, gn2, gn3)
                    r0, r2, gn0, gn2, gt2 = _rev_inv_cayley_wing_bwd(t2, r0, r2, gn0, gn2)
                    r1, r3, gn1, gn3, gt3 = _rev_inv_cayley_wing_bwd(t3, r1, r3, gn1, gn3)
                    r0, r3, gn0, gn3, gt4 = _rev_inv_cayley_wing_bwd(t4, r0, r3, gn0, gn3)
                    r1, r2, gn1, gn2, gt5 = _rev_inv_cayley_wing_bwd(t5, r1, r2, gn1, gn2)
            else:
                gt0 = zero_b; gt1 = zero_b; gt2 = zero_b; gt3 = zero_b; gt4 = zero_b; gt5 = zero_b

            dctrl_v = (
                tl.where(c_offs == 0, gt0, 0.0) + tl.where(c_offs == 1, gt1, 0.0)
                + tl.where(c_offs == 2, gt2, 0.0) + tl.where(c_offs == 3, gt3, 0.0)
                + tl.where(c_offs == 4, gt4, 0.0) + tl.where(c_offs == 5, gt5, 0.0)
                + tl.where(c_offs == 6, gu0, 0.0) + tl.where(c_offs == 7, gu1, 0.0)
                + tl.where(c_offs == 8, gu2, 0.0) + tl.where(c_offs == 9, gu3, 0.0)
                + tl.where(c_offs == 10, gw0, 0.0) + tl.where(c_offs == 11, gw1, 0.0)
                + tl.where(c_offs == 12, gw2, 0.0) + tl.where(c_offs == 13, gw3, 0.0)
                + tl.where(c_offs == 14, gdr00, 0.0) + tl.where(c_offs == 15, gdr01, 0.0)
                + tl.where(c_offs == 16, gdr02, 0.0) + tl.where(c_offs == 17, gdr03, 0.0)
            )
            if R == 3:
                dctrl_v += (
                    tl.where(c_offs == 18, gdr10, 0.0) + tl.where(c_offs == 19, gdr11, 0.0)
                    + tl.where(c_offs == 20, gdr12, 0.0) + tl.where(c_offs == 21, gdr13, 0.0)
                    + tl.where(c_offs == 22, gdr20, 0.0) + tl.where(c_offs == 23, gdr21, 0.0)
                    + tl.where(c_offs == 24, gdr22, 0.0) + tl.where(c_offs == 25, gdr23, 0.0)
                )
            gp0_acc += dctrl_v
            if HAS_DYN:
                tl.store(DCTRL_SEM + cb + c_offs, dctrl_v.to(DCTRL_SEM.dtype.element_ty), mask=c_mask)

            # Sum the streams per lane before the warp reduction. This changes
            # FP32 addition order, so the default path keeps its original reductions.
            if GATHER:
                inv_in = tl.rsqrt(tl.sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) * INV_NDH + 1e-6)
            else:
                inv_in = tl.rsqrt((tl.sum(r0 * r0) + tl.sum(r1 * r1) + tl.sum(r2 * r2) + tl.sum(r3 * r3)) * INV_NDH + 1e-6)
            s_in = 1.0 / inv_in
            xh0 = r0 * inv_in; xh1 = r1 * inv_in; xh2 = r2 * inv_in; xh3 = r3 * inv_in
            if WRITE_REC:
                tl.store(SCALE_REC + bg, s_in)
                tl.store(X_HAT_REC + xb + 0 * DH + d, xh0.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 1 * DH + d, xh1.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 2 * DH + d, xh2.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 3 * DH + d, xh3.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")

            if HAS_GEO:
                f14 = (s_in - 16.0) / (s_in + 16.0)
                if USE_Y_FB:
                    inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                    y_hat = y * inv_y
                    s_prod = s_in * inv_y
                    f15 = (1.0 - s_prod) / (1.0 + s_prod)
                    f0 = tl.sum(xh0 * y_hat, axis=0) * INV_DH
                    f1 = tl.sum(xh1 * y_hat, axis=0) * INV_DH
                    f2 = tl.sum(xh2 * y_hat, axis=0) * INV_DH
                    f3 = tl.sum(xh3 * y_hat, axis=0) * INV_DH
                    gwg0 += f0 * dctrl_v; gwg1 += f1 * dctrl_v
                    gwg2 += f2 * dctrl_v; gwg3 += f3 * dctrl_v
                    gwg15 += f15 * dctrl_v
                e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
                e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
                e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
                e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
                gwg4 += ((e0 - 1.0) / (e0 + 1.0)) * dctrl_v
                gwg5 += ((e1 - 1.0) / (e1 + 1.0)) * dctrl_v
                gwg6 += ((e2 - 1.0) / (e2 + 1.0)) * dctrl_v
                gwg7 += ((e3 - 1.0) / (e3 + 1.0)) * dctrl_v
                gwg8 += (tl.sum(xh0 * xh1, axis=0) * INV_DH) * dctrl_v
                gwg9 += (tl.sum(xh0 * xh2, axis=0) * INV_DH) * dctrl_v
                gwg10 += (tl.sum(xh0 * xh3, axis=0) * INV_DH) * dctrl_v
                gwg11 += (tl.sum(xh1 * xh2, axis=0) * INV_DH) * dctrl_v
                gwg12 += (tl.sum(xh1 * xh3, axis=0) * INV_DH) * dctrl_v
                gwg13 += (tl.sum(xh2 * xh3, axis=0) * INV_DH) * dctrl_v
                gwg14 += f14 * dctrl_v

                if GATHER:
                    dphi = tl.sum(wmat * dctrl_v[:, None], axis=0)
                    df0 = _control_value(dphi, c_offs, 0, True)
                    df1 = _control_value(dphi, c_offs, 1, True)
                    df2 = _control_value(dphi, c_offs, 2, True)
                    df3 = _control_value(dphi, c_offs, 3, True)
                    df4 = _control_value(dphi, c_offs, 4, True)
                    df5 = _control_value(dphi, c_offs, 5, True)
                    df6 = _control_value(dphi, c_offs, 6, True)
                    df7 = _control_value(dphi, c_offs, 7, True)
                    df8 = _control_value(dphi, c_offs, 8, True)
                    df9 = _control_value(dphi, c_offs, 9, True)
                    df10 = _control_value(dphi, c_offs, 10, True)
                    df11 = _control_value(dphi, c_offs, 11, True)
                    df12 = _control_value(dphi, c_offs, 12, True)
                    df13 = _control_value(dphi, c_offs, 13, True)
                    df14 = _control_value(dphi, c_offs, 14, True)
                    df15 = _control_value(dphi, c_offs, 15, True)
                else:
                    df0 = tl.sum(dctrl_v * wg0, axis=0)
                    df1 = tl.sum(dctrl_v * wg1, axis=0)
                    df2 = tl.sum(dctrl_v * wg2, axis=0)
                    df3 = tl.sum(dctrl_v * wg3, axis=0)
                    df4 = tl.sum(dctrl_v * wg4, axis=0)
                    df5 = tl.sum(dctrl_v * wg5, axis=0)
                    df6 = tl.sum(dctrl_v * wg6, axis=0)
                    df7 = tl.sum(dctrl_v * wg7, axis=0)
                    df8 = tl.sum(dctrl_v * wg8, axis=0)
                    df9 = tl.sum(dctrl_v * wg9, axis=0)
                    df10 = tl.sum(dctrl_v * wg10, axis=0)
                    df11 = tl.sum(dctrl_v * wg11, axis=0)
                    df12 = tl.sum(dctrl_v * wg12, axis=0)
                    df13 = tl.sum(dctrl_v * wg13, axis=0)
                    df14 = tl.sum(dctrl_v * wg14, axis=0)
                    df15 = tl.sum(dctrl_v * wg15, axis=0)

                gh0 = (df4 * (4.0 * INV_DH / ((e0 + 1.0) * (e0 + 1.0)))) * xh0
                gh1 = (df5 * (4.0 * INV_DH / ((e1 + 1.0) * (e1 + 1.0)))) * xh1
                gh2 = (df6 * (4.0 * INV_DH / ((e2 + 1.0) * (e2 + 1.0)))) * xh2
                gh3 = (df7 * (4.0 * INV_DH / ((e3 + 1.0) * (e3 + 1.0)))) * xh3

                sg = df8 * INV_DH
                gh0 += sg * xh1; gh1 += sg * xh0
                sg = df9 * INV_DH
                gh0 += sg * xh2; gh2 += sg * xh0
                sg = df10 * INV_DH
                gh0 += sg * xh3; gh3 += sg * xh0
                sg = df11 * INV_DH
                gh1 += sg * xh2; gh2 += sg * xh1
                sg = df12 * INV_DH
                gh1 += sg * xh3; gh3 += sg * xh1
                sg = df13 * INV_DH
                gh2 += sg * xh3; gh3 += sg * xh2

                grhox = df14 * (0.5 * (1.0 - f14 * f14))
                if USE_Y_FB:
                    gm0 = df0 * INV_DH
                    gm1 = df1 * INV_DH
                    gm2 = df2 * INV_DH
                    gm3 = df3 * INV_DH
                    gh0 += gm0 * y_hat; gh1 += gm1 * y_hat; gh2 += gm2 * y_hat; gh3 += gm3 * y_hat
                    grhog = df15 * (0.5 * (1.0 - f15 * f15))
                    g_yhat = gm0 * xh0 + gm1 * xh1 + gm2 * xh2 + gm3 * xh3
                    dot_y = (tl.sum(g_yhat * y_hat, axis=0) - grhog) * INV_DH
                    gy_lin += inv_y * (g_yhat - dot_y * y_hat)
                else:
                    grhog = zero_b

                if GATHER:
                    dot_x = (tl.sum(gh0 * xh0 + gh1 * xh1 + gh2 * xh2 + gh3 * xh3) - grhox + grhog) * INV_NDH
                else:
                    dot_x = (tl.sum(gh0 * xh0) + tl.sum(gh1 * xh1) + tl.sum(gh2 * xh2) + tl.sum(gh3 * xh3) - grhox + grhog) * INV_NDH
                gn0 += inv_in * (gh0 - dot_x * xh0)
                gn1 += inv_in * (gh1 - dot_x * xh1)
                gn2 += inv_in * (gh2 - dot_x * xh2)
                gn3 += inv_in * (gh3 - dot_x * xh3)

            tl.store(GX_IN + xb + 0 * DH + d, gn0.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 1 * DH + d, gn1.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 2 * DH + d, gn2.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 3 * DH + d, gn3.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GY + db + d, gy_lin.to(GY.dtype.element_ty))

        tl.store(GP0_PART + chunk64 * (G * 14) + pb + c_offs, gp0_acc, mask=(c_offs < 14))
        if HAS_GEO:
            gb = chunk64 * (G * 16 * C_DIM) + wg_b
            tl.store(GWG_PART + gb + 0 * C_DIM + c_offs, gwg0, mask=c_mask)
            tl.store(GWG_PART + gb + 1 * C_DIM + c_offs, gwg1, mask=c_mask)
            tl.store(GWG_PART + gb + 2 * C_DIM + c_offs, gwg2, mask=c_mask)
            tl.store(GWG_PART + gb + 3 * C_DIM + c_offs, gwg3, mask=c_mask)
            tl.store(GWG_PART + gb + 4 * C_DIM + c_offs, gwg4, mask=c_mask)
            tl.store(GWG_PART + gb + 5 * C_DIM + c_offs, gwg5, mask=c_mask)
            tl.store(GWG_PART + gb + 6 * C_DIM + c_offs, gwg6, mask=c_mask)
            tl.store(GWG_PART + gb + 7 * C_DIM + c_offs, gwg7, mask=c_mask)
            tl.store(GWG_PART + gb + 8 * C_DIM + c_offs, gwg8, mask=c_mask)
            tl.store(GWG_PART + gb + 9 * C_DIM + c_offs, gwg9, mask=c_mask)
            tl.store(GWG_PART + gb + 10 * C_DIM + c_offs, gwg10, mask=c_mask)
            tl.store(GWG_PART + gb + 11 * C_DIM + c_offs, gwg11, mask=c_mask)
            tl.store(GWG_PART + gb + 12 * C_DIM + c_offs, gwg12, mask=c_mask)
            tl.store(GWG_PART + gb + 13 * C_DIM + c_offs, gwg13, mask=c_mask)
            tl.store(GWG_PART + gb + 14 * C_DIM + c_offs, gwg14, mask=c_mask)
            tl.store(GWG_PART + gb + 15 * C_DIM + c_offs, gwg15, mask=c_mask)

        r_base = chunk64 * (R * gnd) + wb
        tl.store(GRC_PART + r_base + 0 * gnd + 0 * DH + d, grc00); tl.store(GRC_PART + r_base + 0 * gnd + 1 * DH + d, grc01)
        tl.store(GRC_PART + r_base + 0 * gnd + 2 * DH + d, grc02); tl.store(GRC_PART + r_base + 0 * gnd + 3 * DH + d, grc03)
        if R == 3:
            tl.store(GRC_PART + r_base + 1 * gnd + 0 * DH + d, grc10); tl.store(GRC_PART + r_base + 1 * gnd + 1 * DH + d, grc11)
            tl.store(GRC_PART + r_base + 1 * gnd + 2 * DH + d, grc12); tl.store(GRC_PART + r_base + 1 * gnd + 3 * DH + d, grc13)
            tl.store(GRC_PART + r_base + 2 * gnd + 0 * DH + d, grc20); tl.store(GRC_PART + r_base + 2 * gnd + 1 * DH + d, grc21)
            tl.store(GRC_PART + r_base + 2 * gnd + 2 * DH + d, grc22); tl.store(GRC_PART + r_base + 2 * gnd + 3 * DH + d, grc23)


class ReversibleCLBS4Box:
    __slots__ = ("x_hat", "scale", "gx", "_x_hat_buf", "_scale_buf", "_gx_buf", "_slot")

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
        self.x_hat = None
        self.scale = None
        self.gx = None
        self._x_hat_buf = None
        self._scale_buf = None
        self._gx_buf = None


class _CLBS4SeedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0: torch.Tensor, rc0: torch.Tensor, groups: int, box: ReversibleCLBS4Box):
        B, T, D = x0.shape
        G, Dh = groups, D // groups
        R = rc0.shape[0]
        BT = B * T
        x0c = x0.contiguous()
        rc0c = rc0.contiguous()
        x_hat = torch.empty((B, T, G, 4, Dh), device=x0c.device, dtype=torch.float16)
        scale = torch.empty((B, T, G), device=x0c.device, dtype=torch.float32)
        u0 = torch.empty((R, B, T, G, Dh), device=x0c.device, dtype=x0c.dtype)
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_seed_fwd_kernel[(n_chunks * G,)](
            x0c, rc0c, x_hat, scale, u0, BT, BT * G * Dh,
            G=G, S=4, DH=Dh, R=R, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, num_warps=1,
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
            G=G, S=4, DH=Dh, R=R, CHUNK_T=chunk_t, HAS_GX=has_gx, num_warps=1,
        )
        drc0 = grc_part.sum(dim=0).unsqueeze(-2).expand(R, G, 4, Dh).to(ctx.rc0_dtype).contiguous()
        box.clear()
        return dx0, drc0, None, None


class _CLBS4StepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
        box: ReversibleCLBS4Box, is_anchor: bool,
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ):
        x_hat_in, scale_in = box.x_hat, box.scale
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
        BT = B * T
        has_dyn = ctrl_sem is not None
        has_geo = w_geo is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        wgc = w_geo.contiguous() if has_geo else yc
        cdc = ctrl_sem.contiguous() if has_dyn else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=x_hat_in.device, dtype=yc.dtype)
        ctrl_out = torch.empty((B, T, G, c_dim), device=x_hat_in.device, dtype=torch.float16)

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_s4_step_fwd_kernel[(n_chunks * G,)](
            x_hat_in, scale_in, yc,
            p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=32, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_DYN=bool(has_dyn), HAS_GEO=bool(has_geo),
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=bool(use_damp),
            num_warps=1,
        )
        box.x_hat = x_hat_out
        box.scale = scale_out

        anchor_x = x_hat_out if is_anchor else None
        anchor_s = scale_out if is_anchor else None
        ctx.save_for_backward(
            anchor_x, anchor_s,
            yc, ctrl_out, p0c, rcc,
            wgc if has_geo else None,
        )
        ctx.box = box
        ctx.is_anchor = is_anchor
        ctx.has_dyn = has_dyn
        ctx.has_geo = has_geo
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.use_rot = bool(use_rot)
        ctx.use_damp = bool(use_damp)
        ctx.p0_dtype = p_0.dtype
        ctx.rc_dtype = rc_next.dtype
        ctx.wg_dtype = w_geo.dtype if has_geo else yc.dtype
        ctx.cd_dtype = ctrl_sem.dtype if has_dyn else yc.dtype

        tok_out = torch.empty((), device=x_hat_in.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
        return u_out, tok_out

    @staticmethod
    def backward(ctx, du_out, _gtok_out):
        anchor_x, anchor_s, yc, ctrl_out, p0c, rcc, wgc = ctx.saved_tensors
        box = ctx.box
        x_hat_out, scale_out = (anchor_x, anchor_s) if ctx.is_anchor else (box.x_hat, box.scale)
        has_gx_out = box.gx is not None
        gx_out = box.gx if has_gx_out else x_hat_out

        B, T, G, _, Dh = x_hat_out.shape
        R = rcc.shape[0]
        c_dim = 14 + 4 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        x_hat_rec, scale_rec, gx_in = box.next_bwd_buffers(x_hat_out, scale_out, yc.dtype)
        gy = torch.empty_like(yc)
        gp0_part = torch.empty((n_chunks, G, 14), device=x_hat_out.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=x_hat_out.device, dtype=ctx.cd_dtype) if ctx.has_dyn else gp0_part
        gwg_part = torch.empty((n_chunks, G, 16, c_dim), device=x_hat_out.device, dtype=torch.float32) if ctx.has_geo else gp0_part
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=x_hat_out.device, dtype=torch.float32)

        _clb_s4_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out,
            p0c, rcc, wgc if ctx.has_geo else yc,
            gx_out, du_out.contiguous(),
            x_hat_rec, scale_rec, gx_in, gy,
            dctrl_sem, gp0_part, gwg_part, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=32, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=ctx.eps_pos, EPS_NEG=ctx.eps_neg, REVERSE_BF=ctx.reverse_bf,
            HAS_GX_OUT=has_gx_out, HAS_DYN=ctx.has_dyn, HAS_GEO=ctx.has_geo,
            USE_Y_FB=ctx.use_y_fb, USE_ROT=ctx.use_rot, USE_DAMP=ctx.use_damp,
            WRITE_REC=True,
            num_warps=1,
        )
        box.x_hat = x_hat_rec
        box.scale = scale_rec
        box.gx = gx_in

        d_p0 = gp0_part.sum(dim=0).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_w_geo = gwg_part.sum(dim=0).to(ctx.wg_dtype) if ctx.has_geo else None
        d_cd = dctrl_sem if ctx.has_dyn else None
        return _gtok_out, gy, d_p0, d_rc, d_w_geo, d_cd, None, None, None, None, None, None, None


if HAS_TRITON and not hasattr(getattr(torch.ops, "clean_clb", None), "s4_direct_step"):
    @torch.library.custom_op("clean_clb::s4_direct_step", mutates_args=())
    def _clb_s4_direct_step_op(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        w_geo: Optional[torch.Tensor], ctrl_sem: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
        BT = B * T
        has_dyn = ctrl_sem is not None
        has_geo = w_geo is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        wgc = w_geo.contiguous() if has_geo else yc
        cdc = ctrl_sem.contiguous() if has_dyn else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=yc.device, dtype=yc.dtype)
        ctrl_out = torch.empty((B, T, G, c_dim), device=yc.device, dtype=torch.float16)

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_s4_step_fwd_kernel[(n_chunks * G,)](
            x_hat_in.contiguous(), scale_in.contiguous(), yc,
            p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=32, CHUNK_T=chunk_t,
            GATHER=_use_gather(R),
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_DYN=bool(has_dyn), HAS_GEO=bool(has_geo),
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=bool(use_damp),
            num_warps=1,
        )
        return x_hat_out, scale_out, u_out, ctrl_out

    @_clb_s4_direct_step_op.register_fake
    def _clb_s4_direct_step_fake(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        w_geo: Optional[torch.Tensor], ctrl_sem: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
        return (
            torch.empty_like(x_hat_in),
            torch.empty_like(scale_in),
            y.new_empty((R, B, T, G, Dh)),
            y.new_empty((B, T, G, c_dim), dtype=torch.float16),
        )

    @torch.library.custom_op("clean_clb::s4_direct_step_bwd", mutates_args=())
    def _clb_s4_direct_step_bwd_op(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor, ctrl_out: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor, w_geo: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        has_dyn: bool, eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _, Dh = x_hat_out.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        has_geo = w_geo is not None
        has_gx_out = gx_out is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        gx_in = torch.empty((B, T, G, 4, Dh), device=yc.device, dtype=x_hat_out.dtype)
        gy = torch.empty_like(yc)
        gp0_part = torch.empty((n_chunks, G, 14), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=yc.dtype) if has_dyn else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        gwg_part = torch.empty((n_chunks, G, 16, c_dim), device=yc.device, dtype=torch.float32) if has_geo else gp0_part
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=yc.device, dtype=torch.float32)

        _clb_s4_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out.contiguous(), scale_out.contiguous(), yc, ctrl_out.contiguous(),
            p0c, rcc, w_geo.contiguous() if has_geo else yc,
            gx_out.contiguous() if has_gx_out else x_hat_out, du_out.contiguous(),
            x_hat_out, scale_out, gx_in, gy,
            dctrl_sem if has_dyn else gp0_part, gp0_part, gwg_part, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=32, CHUNK_T=chunk_t,
            GATHER=_use_gather(R),
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_GX_OUT=has_gx_out, HAS_DYN=bool(has_dyn), HAS_GEO=has_geo,
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            WRITE_REC=False,
            num_warps=1,
        )
        d_p0 = gp0_part.sum(dim=0).to(p_0.dtype)
        d_rc = grc_part.sum(dim=0).to(rc_next.dtype)
        d_w_geo = gwg_part.sum(dim=0).to(w_geo.dtype) if has_geo else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        return gx_in.view_as(x_hat_out), gy, d_p0, d_rc, d_w_geo, dctrl_sem

    @_clb_s4_direct_step_bwd_op.register_fake
    def _clb_s4_direct_step_bwd_fake(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor, ctrl_out: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor, w_geo: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        has_dyn: bool, eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_out.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
        d_wg = torch.empty_like(w_geo, memory_format=torch.contiguous_format) if w_geo is not None else y.new_empty((0,))
        d_sem = y.new_empty((B, T, G, c_dim)) if has_dyn else y.new_empty((0,))
        return (
            torch.empty_like(x_hat_out, memory_format=torch.contiguous_format),
            torch.empty_like(y, memory_format=torch.contiguous_format),
            torch.empty_like(p_0, memory_format=torch.contiguous_format),
            torch.empty_like(rc_next, memory_format=torch.contiguous_format),
            d_wg,
            d_sem,
        )

    def _clb_s4_direct_setup(ctx, inputs, output):
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem, eps_pos, eps_neg, reverse_bf, use_y_fb, use_rot = inputs
        x_hat_out, scale_out, _u_out, ctrl_out = output
        ctx.save_for_backward(x_hat_out, scale_out, y, ctrl_out, p_0, rc_next, w_geo)
        ctx.has_dyn = ctrl_sem is not None
        ctx.has_geo = w_geo is not None
        ctx.cd_dtype = ctrl_sem.dtype if ctrl_sem is not None else y.dtype
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.use_rot = bool(use_rot)

    def _clb_s4_direct_bwd(ctx, gx_out, _gscale_out, du_out, _gctrl_out):
        x_hat_out, scale_out, y, ctrl_out, p_0, rc_next, w_geo = ctx.saved_tensors
        if du_out is None:
            B, T, G, _, Dh = x_hat_out.shape
            du_out = torch.zeros((rc_next.shape[0], B, T, G, Dh), device=y.device, dtype=y.dtype)
        gx_in, gy, d_p0, d_rc, d_w_geo, d_cd = torch.ops.clean_clb.s4_direct_step_bwd(
            x_hat_out, scale_out, y, ctrl_out, p_0, rc_next, w_geo, gx_out, du_out,
            ctx.has_dyn, ctx.eps_pos, ctx.eps_neg, ctx.reverse_bf, ctx.use_y_fb, ctx.use_rot,
        )
        return (
            gx_in, None, gy, d_p0, d_rc,
            d_w_geo if ctx.has_geo else None,
            d_cd.to(ctx.cd_dtype) if ctx.has_dyn else None,
            None, None, None, None, None,
        )

    _clb_s4_direct_step_op.register_autograd(_clb_s4_direct_bwd, setup_context=_clb_s4_direct_setup)


@torch.compiler.disable
def triton_clb_s4_seed(x0, rc0, groups: int, box: ReversibleCLBS4Box):
    return _CLBS4SeedFn.apply(x0, rc0, groups, box)


@torch.compiler.disable
def triton_clb_s4_step(
    tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
    box: ReversibleCLBS4Box, is_anchor: bool,
    eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
):
    return _CLBS4StepFn.apply(
        tok_in, y, p_0, rc_next, w_geo, ctrl_sem,
        box, is_anchor, eps_pos, eps_neg, reverse_bf, use_y_fb, use_rot,
    )


def triton_clb_s4_direct_step(
    x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
    eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
):
    x_hat_out, scale_out, u_out, _ctrl_out = torch.ops.clean_clb.s4_direct_step(
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        float(eps_pos), float(eps_neg), bool(reverse_bf), bool(use_y_fb), bool(use_rot),
    )
    return x_hat_out, scale_out, u_out
