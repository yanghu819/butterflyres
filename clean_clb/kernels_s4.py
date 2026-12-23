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


def can_use_clb_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and x.is_cuda
        and streams in (2, 4, 8)
        and dh in (32, 64)
        and not isinstance(x, FakeTensor)
        and x.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    )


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
    def _clb_seed_fwd_kernel(
        X0, RC0, X_HAT_OUT, SCALE_OUT, U0_OUT,
        BT_GDH: tl.int64,
        G: tl.constexpr, S: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, INV_DH: tl.constexpr,
    ):
        """Fused single-warp seed kernel for S in {2, 4, 8} (eliminates ~18 eager FP32 kernels)."""
        bg = tl.program_id(0).to(tl.int64)
        g = bg % G
        d = tl.arange(0, DH)
        db = bg * DH
        xb = bg * (S * DH)

        x = tl.load(X0 + db + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, axis=0) * INV_DH + 1e-6)
        tl.store(SCALE_OUT + bg, 1.0 / inv)
        xh = (x * inv).to(X_HAT_OUT.dtype.element_ty)
        for si in tl.static_range(S):
            tl.store(X_HAT_OUT + xb + si * DH + d, xh)

        gnd = G * (S * DH)
        wb = g * (S * DH)
        for ri in tl.static_range(R):
            c_sum = tl.zeros((DH,), dtype=tl.float32)
            for si in tl.static_range(S):
                c_sum += tl.load(RC0 + ri * gnd + wb + si * DH + d, eviction_policy="evict_last").to(tl.float32)
            tl.store(U0_OUT + ri * BT_GDH + db + d, (c_sum * x).to(U0_OUT.dtype.element_ty))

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

    class _CLBDirectSeedFn(torch.autograd.Function):
        """Stateless fused Triton seed for save_x_in=True (x_hat stored in x0.dtype to match autograd gx)."""
        @staticmethod
        def forward(ctx, x0: torch.Tensor, rc0: torch.Tensor, G: int, S: int):
            B, T, D = x0.shape
            Dh = D // G
            R = rc0.shape[0]
            BT = B * T
            x0c = x0.contiguous()
            rc0c = rc0.contiguous()
            x_hat = torch.empty((B, T, G, S, Dh), device=x0c.device, dtype=x0c.dtype)
            scale = torch.empty((B, T, G), device=x0c.device, dtype=torch.float32)
            u0 = torch.empty((R, B, T, G, Dh), device=x0c.device, dtype=x0c.dtype)
            _clb_seed_fwd_kernel[(BT * G,)](
                x0c, rc0c, x_hat, scale, u0, BT * G * Dh,
                G=G, S=S, DH=Dh, R=R, INV_DH=1.0 / Dh, num_warps=1,
            )
            ctx.save_for_backward(x0c, rc0c)
            ctx.mark_non_differentiable(scale)
            ctx.G = G
            ctx.S = S
            ctx.rc0_dtype = rc0.dtype
            return x_hat, scale, u0

        @staticmethod
        def backward(ctx, gx_out, _gscale, du0):
            x0c, rc0c = ctx.saved_tensors
            B, T, D = x0c.shape
            G, S = ctx.G, ctx.S
            Dh = D // G
            R = rc0c.shape[0]
            BT = B * T
            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            has_gx = gx_out is not None
            dx0 = torch.empty_like(x0c)
            grc_part = torch.empty((n_chunks, R, G, Dh), device=x0c.device, dtype=torch.float32)
            _clb_seed_bwd_kernel[(n_chunks * G,)](
                x0c, rc0c, du0.contiguous(),
                gx_out.contiguous() if has_gx else x0c,
                dx0, grc_part,
                BT, BT * G * Dh,
                G=G, S=S, DH=Dh, R=R, CHUNK_T=chunk_t, HAS_GX=has_gx, num_warps=1,
            )
            drc0 = grc_part.sum(dim=0).unsqueeze(-2).expand(R, G, S, Dh).to(ctx.rc0_dtype).contiguous()
            return dx0, drc0, None, None


def fast_rms_norm_y(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused single-pass RMSNorm (no affine weight) avoiding aten::linalg_vector_norm overhead."""
    if (
        HAS_TRITON
        and y.is_cuda
        and y.shape[-1] <= 8192
        and not isinstance(y, FakeTensor)
        and y.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _FastRMSNormFn.apply(y, eps)
    yf = y.float()
    return (yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)).to(y.dtype)


def triton_clb_direct_seed_generic(x0: torch.Tensor, rc0: torch.Tensor, groups: int, streams: int):
    return _CLBDirectSeedFn.apply(x0, rc0, groups, streams)


def triton_clb_s4_direct_seed(x0: torch.Tensor, rc0: torch.Tensor, groups: int):
    return _CLBDirectSeedFn.apply(x0, rc0, groups, 4)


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
    def _eval_ctrl16_j(
        CTRL_SEM, W_GEO, cb, wg_b,
        f0, f1, f2, f3, f4, f5, f6, f7,
        f8, f9, f10, f11, f12, f13, f14, f15,
        j: tl.constexpr, C_DIM: tl.constexpr, HAS_DYN: tl.constexpr, HAS_GEO: tl.constexpr,
    ):
        val = tl.load(CTRL_SEM + cb + j).to(tl.float32) if HAS_DYN else (f14 * 0.0)
        if HAS_GEO:
            val += f0 * tl.load(W_GEO + wg_b + 0 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f1 * tl.load(W_GEO + wg_b + 1 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f2 * tl.load(W_GEO + wg_b + 2 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f3 * tl.load(W_GEO + wg_b + 3 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f4 * tl.load(W_GEO + wg_b + 4 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f5 * tl.load(W_GEO + wg_b + 5 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f6 * tl.load(W_GEO + wg_b + 6 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f7 * tl.load(W_GEO + wg_b + 7 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f8 * tl.load(W_GEO + wg_b + 8 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f9 * tl.load(W_GEO + wg_b + 9 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f10 * tl.load(W_GEO + wg_b + 10 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f11 * tl.load(W_GEO + wg_b + 11 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f12 * tl.load(W_GEO + wg_b + 12 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f13 * tl.load(W_GEO + wg_b + 13 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f14 * tl.load(W_GEO + wg_b + 14 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
            val += f15 * tl.load(W_GEO + wg_b + 15 * C_DIM + j, eviction_policy="evict_last").to(tl.float32)
        return val

    @triton.jit
    def _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, f: tl.constexpr, C_DIM: tl.constexpr):
        w = tl.load(W_GEO + wg_b + f * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        return tl.sum(dctrl_v * w, axis=0)

    @triton.jit
    def _clb_s4_step_fwd_kernel(
        X_HAT_IN, SCALE_IN, Y,
        P0, Rc_NEXT, W_GEO, CTRL_SEM,
        X_HAT_OUT, SCALE_OUT, U_OUT, CTRL_OUT,
        BT_G: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_DYN: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        if pid >= BT_G:
            return
        g = pid % G
        d = tl.arange(0, DH)
        nd = 4 * DH
        gnd = G * nd
        xb = pid * nd
        wb = g * nd
        db = pid * DH
        cb = pid * C_DIM
        wg_b = g * (16 * C_DIM)
        pb = g * 14

        s_in = tl.load(SCALE_IN + pid).to(tl.float32)
        xh0 = tl.load(X_HAT_IN + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh1 = tl.load(X_HAT_IN + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh2 = tl.load(X_HAT_IN + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
        xh3 = tl.load(X_HAT_IN + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
        y = tl.load(Y + db + d).to(tl.float32)

        zero_s = s_in * 0.0
        if HAS_GEO:
            if USE_Y_FB:
                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                y_hat = y * inv_y
                f0 = tl.sum(xh0 * y_hat, axis=0) * INV_DH
                f1 = tl.sum(xh1 * y_hat, axis=0) * INV_DH
                f2 = tl.sum(xh2 * y_hat, axis=0) * INV_DH
                f3 = tl.sum(xh3 * y_hat, axis=0) * INV_DH
                s_prod = s_in * inv_y
                f15 = (1.0 - s_prod) / (1.0 + s_prod)
            else:
                f0 = zero_s; f1 = zero_s; f2 = zero_s; f3 = zero_s; f15 = zero_s

            e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
            e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
            e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
            e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
            f4 = (e0 - 1.0) / (e0 + 1.0)
            f5 = (e1 - 1.0) / (e1 + 1.0)
            f6 = (e2 - 1.0) / (e2 + 1.0)
            f7 = (e3 - 1.0) / (e3 + 1.0)

            f8 = tl.sum(xh0 * xh1, axis=0) * INV_DH
            f9 = tl.sum(xh0 * xh2, axis=0) * INV_DH
            f10 = tl.sum(xh0 * xh3, axis=0) * INV_DH
            f11 = tl.sum(xh1 * xh2, axis=0) * INV_DH
            f12 = tl.sum(xh1 * xh3, axis=0) * INV_DH
            f13 = tl.sum(xh2 * xh3, axis=0) * INV_DH
            f14 = (s_in - 16.0) / (s_in + 16.0)
        else:
            f0 = zero_s; f1 = zero_s; f2 = zero_s; f3 = zero_s
            f4 = zero_s; f5 = zero_s; f6 = zero_s; f7 = zero_s
            f8 = zero_s; f9 = zero_s; f10 = zero_s; f11 = zero_s
            f12 = zero_s; f13 = zero_s; f14 = zero_s; f15 = zero_s

        if USE_ROT:
            ct0 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 0, C_DIM, HAS_DYN, HAS_GEO))
            ct1 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 1, C_DIM, HAS_DYN, HAS_GEO))
            ct2 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 2, C_DIM, HAS_DYN, HAS_GEO))
            ct3 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 3, C_DIM, HAS_DYN, HAS_GEO))
            ct4 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 4, C_DIM, HAS_DYN, HAS_GEO))
            ct5 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 5, C_DIM, HAS_DYN, HAS_GEO))
        else:
            z16 = zero_s.to(tl.float16)
            ct0 = z16; ct1 = z16; ct2 = z16; ct3 = z16; ct4 = z16; ct5 = z16

        cu0 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 6, C_DIM, HAS_DYN, HAS_GEO))
        cu1 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 7, C_DIM, HAS_DYN, HAS_GEO))
        cu2 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 8, C_DIM, HAS_DYN, HAS_GEO))
        cu3 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 9, C_DIM, HAS_DYN, HAS_GEO))
        dw0 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 10, C_DIM, HAS_DYN, HAS_GEO))
        dw1 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 11, C_DIM, HAS_DYN, HAS_GEO))
        dw2 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 12, C_DIM, HAS_DYN, HAS_GEO))
        dw3 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 13, C_DIM, HAS_DYN, HAS_GEO))

        tl.store(CTRL_OUT + cb + 0, ct0); tl.store(CTRL_OUT + cb + 1, ct1); tl.store(CTRL_OUT + cb + 2, ct2)
        tl.store(CTRL_OUT + cb + 3, ct3); tl.store(CTRL_OUT + cb + 4, ct4); tl.store(CTRL_OUT + cb + 5, ct5)
        tl.store(CTRL_OUT + cb + 6, cu0); tl.store(CTRL_OUT + cb + 7, cu1); tl.store(CTRL_OUT + cb + 8, cu2); tl.store(CTRL_OUT + cb + 9, cu3)
        tl.store(CTRL_OUT + cb + 10, dw0); tl.store(CTRL_OUT + cb + 11, dw1); tl.store(CTRL_OUT + cb + 12, dw2); tl.store(CTRL_OUT + cb + 13, dw3)

        x0 = xh0 * s_in; x1 = xh1 * s_in; x2 = xh2 * s_in; x3 = xh3 * s_in
        if USE_ROT:
            t0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32) + ct0.to(tl.float32)
            t1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32) + ct1.to(tl.float32)
            t2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32) + ct2.to(tl.float32)
            t3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32) + ct3.to(tl.float32)
            t4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32) + ct4.to(tl.float32)
            t5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32) + ct5.to(tl.float32)
            if not REVERSE_BF:
                x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)
                x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
            else:
                x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
                x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)

        gam0 = _carry_gamma_fwd(tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32) + cu0.to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
        gam1 = _carry_gamma_fwd(tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32) + cu1.to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
        gam2 = _carry_gamma_fwd(tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32) + cu2.to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
        gam3 = _carry_gamma_fwd(tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32) + cu3.to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)

        n0 = x0 * gam0 + (tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32) + dw0.to(tl.float32)) * y
        n1 = x1 * gam1 + (tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32) + dw1.to(tl.float32)) * y
        n2 = x2 * gam2 + (tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32) + dw2.to(tl.float32)) * y
        n3 = x3 * gam3 + (tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32) + dw3.to(tl.float32)) * y

        inv_o = tl.rsqrt((tl.sum(n0 * n0) + tl.sum(n1 * n1) + tl.sum(n2 * n2) + tl.sum(n3 * n3)) * INV_NDH + 1e-6)
        s_o = 1.0 / inv_o
        tl.store(SCALE_OUT + pid, s_o)
        tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 2 * DH + d, (n2 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
        tl.store(X_HAT_OUT + xb + 3 * DH + d, (n3 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")

        r00 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 14, C_DIM, HAS_DYN, HAS_GEO))
        r01 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 15, C_DIM, HAS_DYN, HAS_GEO))
        r02 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 16, C_DIM, HAS_DYN, HAS_GEO))
        r03 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 17, C_DIM, HAS_DYN, HAS_GEO))
        tl.store(CTRL_OUT + cb + 14, r00); tl.store(CTRL_OUT + cb + 15, r01); tl.store(CTRL_OUT + cb + 16, r02); tl.store(CTRL_OUT + cb + 17, r03)
        u0 = (
            (tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r00.to(tl.float32)) * n0
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r01.to(tl.float32)) * n1
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r02.to(tl.float32)) * n2
            + (tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r03.to(tl.float32)) * n3
        )
        tl.store(U_OUT + 0 * BT_GDH + db + d, u0.to(U_OUT.dtype.element_ty))

        if R == 3:
            r10 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 18, C_DIM, HAS_DYN, HAS_GEO))
            r11 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 19, C_DIM, HAS_DYN, HAS_GEO))
            r12 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 20, C_DIM, HAS_DYN, HAS_GEO))
            r13 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 21, C_DIM, HAS_DYN, HAS_GEO))
            tl.store(CTRL_OUT + cb + 18, r10); tl.store(CTRL_OUT + cb + 19, r11); tl.store(CTRL_OUT + cb + 20, r12); tl.store(CTRL_OUT + cb + 21, r13)
            u1 = (
                (tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r10.to(tl.float32)) * n0
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r11.to(tl.float32)) * n1
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r12.to(tl.float32)) * n2
                + (tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r13.to(tl.float32)) * n3
            )
            tl.store(U_OUT + 1 * BT_GDH + db + d, u1.to(U_OUT.dtype.element_ty))

            r20 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 22, C_DIM, HAS_DYN, HAS_GEO))
            r21 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 23, C_DIM, HAS_DYN, HAS_GEO))
            r22 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 24, C_DIM, HAS_DYN, HAS_GEO))
            r23 = _to_fp16_safe(_eval_ctrl16_j(CTRL_SEM, W_GEO, cb, wg_b, f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15, 25, C_DIM, HAS_DYN, HAS_GEO))
            tl.store(CTRL_OUT + cb + 22, r20); tl.store(CTRL_OUT + cb + 23, r21); tl.store(CTRL_OUT + cb + 24, r22); tl.store(CTRL_OUT + cb + 25, r23)
            u2 = (
                (tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + r20.to(tl.float32)) * n0
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + r21.to(tl.float32)) * n1
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + r22.to(tl.float32)) * n2
                + (tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + r23.to(tl.float32)) * n3
            )
            tl.store(U_OUT + 2 * BT_GDH + db + d, u2.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _clb_s4_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, Y, CTRL,
        P0, Rc_NEXT, W_GEO,
        GX_OUT, DU_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY,
        DCTRL_G, DCTRL_SEM, FEAT_G,
        GRC_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, C_PAD: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_GX_OUT: tl.constexpr, HAS_DYN: tl.constexpr, HAS_GEO: tl.constexpr,
        USE_Y_FB: tl.constexpr, USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        WRITE_REC: tl.constexpr = True,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        bt64_total = BT.to(tl.int64)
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

        grc00 = tl.zeros([DH], dtype=tl.float32); grc01 = tl.zeros([DH], dtype=tl.float32)
        grc02 = tl.zeros([DH], dtype=tl.float32); grc03 = tl.zeros([DH], dtype=tl.float32)
        if R == 3:
            grc10 = tl.zeros([DH], dtype=tl.float32); grc11 = tl.zeros([DH], dtype=tl.float32)
            grc12 = tl.zeros([DH], dtype=tl.float32); grc13 = tl.zeros([DH], dtype=tl.float32)
            grc20 = tl.zeros([DH], dtype=tl.float32); grc21 = tl.zeros([DH], dtype=tl.float32)
            grc22 = tl.zeros([DH], dtype=tl.float32); grc23 = tl.zeros([DH], dtype=tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bt64 = bt.to(tl.int64)
            bg = bt64 * G + g64
            xb = bg * nd
            db = bg * DH
            cb = bg * C_DIM
            gbt = g64 * bt64_total + bt64
            cg_b = gbt * C_DIM
            fg_b = gbt * 16

            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            zero_b = s_o * 0.0
            n0 = tl.load(X_HAT_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n1 = tl.load(X_HAT_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n2 = tl.load(X_HAT_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            n3 = tl.load(X_HAT_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o

            if HAS_GX_OUT:
                gn0 = tl.load(GX_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(GX_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn2 = tl.load(GX_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn3 = tl.load(GX_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros([DH], dtype=tl.float32); gn1 = tl.zeros([DH], dtype=tl.float32)
                gn2 = tl.zeros([DH], dtype=tl.float32); gn3 = tl.zeros([DH], dtype=tl.float32)

            du = tl.load(DU_OUT + 0 * BT_GDH + db + d).to(tl.float32)
            gn0 += (tl.load(Rc_NEXT + 0 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 14).to(tl.float32)) * du
            gn1 += (tl.load(Rc_NEXT + 0 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 15).to(tl.float32)) * du
            gn2 += (tl.load(Rc_NEXT + 0 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 16).to(tl.float32)) * du
            gn3 += (tl.load(Rc_NEXT + 0 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 17).to(tl.float32)) * du
            du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
            grc00 += du_n0; grc01 += du_n1; grc02 += du_n2; grc03 += du_n3
            tl.store(DCTRL_G + cg_b + 14, tl.sum(du_n0, axis=0))
            tl.store(DCTRL_G + cg_b + 15, tl.sum(du_n1, axis=0))
            tl.store(DCTRL_G + cg_b + 16, tl.sum(du_n2, axis=0))
            tl.store(DCTRL_G + cg_b + 17, tl.sum(du_n3, axis=0))

            if R == 3:
                du = tl.load(DU_OUT + 1 * BT_GDH + db + d).to(tl.float32)
                gn0 += (tl.load(Rc_NEXT + 1 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 18).to(tl.float32)) * du
                gn1 += (tl.load(Rc_NEXT + 1 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 19).to(tl.float32)) * du
                gn2 += (tl.load(Rc_NEXT + 1 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 20).to(tl.float32)) * du
                gn3 += (tl.load(Rc_NEXT + 1 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 21).to(tl.float32)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc10 += du_n0; grc11 += du_n1; grc12 += du_n2; grc13 += du_n3
                tl.store(DCTRL_G + cg_b + 18, tl.sum(du_n0, axis=0))
                tl.store(DCTRL_G + cg_b + 19, tl.sum(du_n1, axis=0))
                tl.store(DCTRL_G + cg_b + 20, tl.sum(du_n2, axis=0))
                tl.store(DCTRL_G + cg_b + 21, tl.sum(du_n3, axis=0))

                du = tl.load(DU_OUT + 2 * BT_GDH + db + d).to(tl.float32)
                gn0 += (tl.load(Rc_NEXT + 2 * gnd + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 22).to(tl.float32)) * du
                gn1 += (tl.load(Rc_NEXT + 2 * gnd + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 23).to(tl.float32)) * du
                gn2 += (tl.load(Rc_NEXT + 2 * gnd + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 24).to(tl.float32)) * du
                gn3 += (tl.load(Rc_NEXT + 2 * gnd + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + tl.load(CTRL + cb + 25).to(tl.float32)) * du
                du_n0 = du * n0; du_n1 = du * n1; du_n2 = du * n2; du_n3 = du * n3
                grc20 += du_n0; grc21 += du_n1; grc22 += du_n2; grc23 += du_n3
                tl.store(DCTRL_G + cg_b + 22, tl.sum(du_n0, axis=0))
                tl.store(DCTRL_G + cg_b + 23, tl.sum(du_n1, axis=0))
                tl.store(DCTRL_G + cg_b + 24, tl.sum(du_n2, axis=0))
                tl.store(DCTRL_G + cg_b + 25, tl.sum(du_n3, axis=0))

            y = tl.load(Y + db + d).to(tl.float32)
            tl.store(DCTRL_G + cg_b + 10, tl.sum(gn0 * y, axis=0))
            tl.store(DCTRL_G + cg_b + 11, tl.sum(gn1 * y, axis=0))
            tl.store(DCTRL_G + cg_b + 12, tl.sum(gn2 * y, axis=0))
            tl.store(DCTRL_G + cg_b + 13, tl.sum(gn3 * y, axis=0))

            w0 = p0_10 + tl.load(CTRL + cb + 10).to(tl.float32)
            w1 = p0_11 + tl.load(CTRL + cb + 11).to(tl.float32)
            w2 = p0_12 + tl.load(CTRL + cb + 12).to(tl.float32)
            w3 = p0_13 + tl.load(CTRL + cb + 13).to(tl.float32)
            gy_lin = gn0 * w0 + gn1 * w1 + gn2 * w2 + gn3 * w3

            gam0, ig0, dg0 = _carry_gamma_inv_and_deriv(p0_6 + tl.load(CTRL + cb + 6).to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, ig1, dg1 = _carry_gamma_inv_and_deriv(p0_7 + tl.load(CTRL + cb + 7).to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, ig2, dg2 = _carry_gamma_inv_and_deriv(p0_8 + tl.load(CTRL + cb + 8).to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, ig3, dg3 = _carry_gamma_inv_and_deriv(p0_9 + tl.load(CTRL + cb + 9).to(tl.float32), EPS_POS, EPS_NEG, USE_DAMP)

            r0 = (n0 - w0 * y) * ig0; r1 = (n1 - w1 * y) * ig1
            r2 = (n2 - w2 * y) * ig2; r3 = (n3 - w3 * y) * ig3

            tl.store(DCTRL_G + cg_b + 6, tl.sum(gn0 * r0, axis=0) * dg0)
            tl.store(DCTRL_G + cg_b + 7, tl.sum(gn1 * r1, axis=0) * dg1)
            tl.store(DCTRL_G + cg_b + 8, tl.sum(gn2 * r2, axis=0) * dg2)
            tl.store(DCTRL_G + cg_b + 9, tl.sum(gn3 * r3, axis=0) * dg3)

            gn0 *= gam0; gn1 *= gam1; gn2 *= gam2; gn3 *= gam3

            if USE_ROT:
                t0 = p0_0 + tl.load(CTRL + cb + 0).to(tl.float32)
                t1 = p0_1 + tl.load(CTRL + cb + 1).to(tl.float32)
                t2 = p0_2 + tl.load(CTRL + cb + 2).to(tl.float32)
                t3 = p0_3 + tl.load(CTRL + cb + 3).to(tl.float32)
                t4 = p0_4 + tl.load(CTRL + cb + 4).to(tl.float32)
                t5 = p0_5 + tl.load(CTRL + cb + 5).to(tl.float32)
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
                tl.store(DCTRL_G + cg_b + 0, gt0); tl.store(DCTRL_G + cg_b + 1, gt1)
                tl.store(DCTRL_G + cg_b + 2, gt2); tl.store(DCTRL_G + cg_b + 3, gt3)
                tl.store(DCTRL_G + cg_b + 4, gt4); tl.store(DCTRL_G + cg_b + 5, gt5)
            else:
                tl.store(DCTRL_G + cg_b + 0, zero_b); tl.store(DCTRL_G + cg_b + 1, zero_b)
                tl.store(DCTRL_G + cg_b + 2, zero_b); tl.store(DCTRL_G + cg_b + 3, zero_b)
                tl.store(DCTRL_G + cg_b + 4, zero_b); tl.store(DCTRL_G + cg_b + 5, zero_b)

            inv_in = tl.rsqrt((tl.sum(r0 * r0) + tl.sum(r1 * r1) + tl.sum(r2 * r2) + tl.sum(r3 * r3)) * INV_NDH + 1e-6)
            s_in = 1.0 / inv_in
            xh0 = r0 * inv_in; xh1 = r1 * inv_in; xh2 = r2 * inv_in; xh3 = r3 * inv_in
            if WRITE_REC:
                tl.store(SCALE_REC + bg, s_in)
                tl.store(X_HAT_REC + xb + 0 * DH + d, xh0.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 1 * DH + d, xh1.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 2 * DH + d, xh2.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 3 * DH + d, xh3.to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")

            dctrl_v = tl.load(DCTRL_G + cg_b + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_DYN:
                tl.store(DCTRL_SEM + cb + c_offs, dctrl_v.to(DCTRL_SEM.dtype.element_ty), mask=c_mask)

            if HAS_GEO:
                f14 = (s_in - 16.0) / (s_in + 16.0)
                if USE_Y_FB:
                    inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                    y_hat = y * inv_y
                    s_prod = s_in * inv_y
                    f15 = (1.0 - s_prod) / (1.0 + s_prod)
                    tl.store(FEAT_G + fg_b + 0, tl.sum(xh0 * y_hat, axis=0) * INV_DH)
                    tl.store(FEAT_G + fg_b + 1, tl.sum(xh1 * y_hat, axis=0) * INV_DH)
                    tl.store(FEAT_G + fg_b + 2, tl.sum(xh2 * y_hat, axis=0) * INV_DH)
                    tl.store(FEAT_G + fg_b + 3, tl.sum(xh3 * y_hat, axis=0) * INV_DH)
                    tl.store(FEAT_G + fg_b + 15, f15)
                else:
                    tl.store(FEAT_G + fg_b + 0, zero_b)
                    tl.store(FEAT_G + fg_b + 1, zero_b)
                    tl.store(FEAT_G + fg_b + 2, zero_b)
                    tl.store(FEAT_G + fg_b + 3, zero_b)
                    tl.store(FEAT_G + fg_b + 15, zero_b)

                e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
                e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
                e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
                e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
                tl.store(FEAT_G + fg_b + 4, (e0 - 1.0) / (e0 + 1.0))
                tl.store(FEAT_G + fg_b + 5, (e1 - 1.0) / (e1 + 1.0))
                tl.store(FEAT_G + fg_b + 6, (e2 - 1.0) / (e2 + 1.0))
                tl.store(FEAT_G + fg_b + 7, (e3 - 1.0) / (e3 + 1.0))
                tl.store(FEAT_G + fg_b + 8, tl.sum(xh0 * xh1, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 9, tl.sum(xh0 * xh2, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 10, tl.sum(xh0 * xh3, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 11, tl.sum(xh1 * xh2, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 12, tl.sum(xh1 * xh3, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 13, tl.sum(xh2 * xh3, axis=0) * INV_DH)
                tl.store(FEAT_G + fg_b + 14, f14)

                gh0 = (_dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 4, C_DIM) * (4.0 * INV_DH / ((e0 + 1.0) * (e0 + 1.0)))) * xh0
                gh1 = (_dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 5, C_DIM) * (4.0 * INV_DH / ((e1 + 1.0) * (e1 + 1.0)))) * xh1
                gh2 = (_dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 6, C_DIM) * (4.0 * INV_DH / ((e2 + 1.0) * (e2 + 1.0)))) * xh2
                gh3 = (_dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 7, C_DIM) * (4.0 * INV_DH / ((e3 + 1.0) * (e3 + 1.0)))) * xh3

                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 8, C_DIM) * INV_DH
                gh0 += sg * xh1; gh1 += sg * xh0
                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 9, C_DIM) * INV_DH
                gh0 += sg * xh2; gh2 += sg * xh0
                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 10, C_DIM) * INV_DH
                gh0 += sg * xh3; gh3 += sg * xh0
                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 11, C_DIM) * INV_DH
                gh1 += sg * xh2; gh2 += sg * xh1
                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 12, C_DIM) * INV_DH
                gh1 += sg * xh3; gh3 += sg * xh1
                sg = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 13, C_DIM) * INV_DH
                gh2 += sg * xh3; gh3 += sg * xh2

                grhox = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 14, C_DIM) * (0.5 * (1.0 - f14 * f14))
                if USE_Y_FB:
                    gm0 = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 0, C_DIM) * INV_DH
                    gm1 = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 1, C_DIM) * INV_DH
                    gm2 = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 2, C_DIM) * INV_DH
                    gm3 = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 3, C_DIM) * INV_DH
                    gh0 += gm0 * y_hat; gh1 += gm1 * y_hat; gh2 += gm2 * y_hat; gh3 += gm3 * y_hat
                    grhog = _dot_dctrl_wgeo_f(W_GEO, wg_b, dctrl_v, c_offs, c_mask, 15, C_DIM) * (0.5 * (1.0 - f15 * f15))
                    g_yhat = gm0 * xh0 + gm1 * xh1 + gm2 * xh2 + gm3 * xh3
                    dot_y = (tl.sum(g_yhat * y_hat, axis=0) - grhog) * INV_DH
                    gy_lin += inv_y * (g_yhat - dot_y * y_hat)
                else:
                    grhog = zero_b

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
        x0g = x0.contiguous().view(B, T, G, Dh)
        x0f = x0g.float()
        X0_full = x0f.unsqueeze(3).expand(B, T, G, 4, Dh)
        ms0 = x0f.square().mean(dim=-1, keepdim=True) + 1e-6
        inv0 = torch.rsqrt(ms0)
        s0 = (1.0 / inv0.squeeze(-1)).float().contiguous()
        box.x_hat = (X0_full * inv0.unsqueeze(-1)).to(torch.float16).contiguous()
        box.scale = s0
        box.gx = None

        rc0f = rc0.float()
        coeff = rc0f.sum(dim=-2)
        u0 = (coeff.unsqueeze(1).unsqueeze(1) * x0f.unsqueeze(0)).to(x0.dtype).contiguous()
        tok = torch.empty((), device=x0.device, dtype=torch.float32, requires_grad=x0.requires_grad)

        ctx.save_for_backward(x0g, rc0)
        ctx.box = box
        ctx.x0_dtype = x0.dtype
        ctx.rc0_dtype = rc0.dtype
        return u0, tok

    @staticmethod
    def backward(ctx, du0, _gtok):
        x0g, rc0 = ctx.saved_tensors
        box = ctx.box
        B, T, G, Dh = x0g.shape
        rc0f = rc0.float()
        x0f = x0g.float()
        du0f = du0.float()

        coeff = rc0f.sum(dim=-2)
        dx0_u = (coeff.unsqueeze(1).unsqueeze(1) * du0f).sum(dim=0)
        dx0_streams = box.gx.float().sum(dim=3) if box.gx is not None else 0.0
        dx0 = (dx0_streams + dx0_u).to(ctx.x0_dtype).reshape(B, T, G * Dh)

        g_sum = (du0f * x0f.unsqueeze(0)).sum(dim=(1, 2))
        drc0 = g_sum.unsqueeze(-2).expand_as(rc0f).to(ctx.rc0_dtype).contiguous()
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

        _clb_s4_step_fwd_kernel[(B * T * G,)](
            x_hat_in, scale_in, yc,
            p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            B * T * G, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim,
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
        dctrl_g = torch.empty((G, BT, c_dim), device=x_hat_out.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=x_hat_out.device, dtype=ctx.cd_dtype) if ctx.has_dyn else dctrl_g
        feat_g = torch.empty((G, BT, 16), device=x_hat_out.device, dtype=torch.float32) if ctx.has_geo else dctrl_g
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=x_hat_out.device, dtype=torch.float32)

        _clb_s4_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out,
            p0c, rcc, wgc if ctx.has_geo else yc,
            gx_out, du_out.contiguous(),
            x_hat_rec, scale_rec, gx_in, gy,
            dctrl_g, dctrl_sem, feat_g,
            grc_part,
            BT, B * T * G * Dh,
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

        d_p0 = dctrl_g[:, :, :14].sum(dim=1).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_w_geo = torch.bmm(feat_g.transpose(1, 2), dctrl_g).to(ctx.wg_dtype) if ctx.has_geo else None
        d_cd = dctrl_sem if ctx.has_dyn else None
        return _gtok_out, gy, d_p0, d_rc, d_w_geo, d_cd, None, None, None, None, None, None, None


class _CLBS4DirectStepFn(torch.autograd.Function):
    """Stateless non-reversible S=4 step (save_x_in=True): zero FP32 X_HAT_REC writes, FSDP2 block-AC safe."""

    @staticmethod
    def forward(
        ctx, x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_y_fb: bool, use_rot: bool,
    ):
        B, T, G, _, Dh = x_hat_in.shape
        R = rc_next.shape[0]
        c_dim = 14 + 4 * R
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

        _clb_s4_step_fwd_kernel[(B * T * G,)](
            x_hat_in.contiguous(), scale_in.contiguous(), yc,
            p0c, rcc, wgc, cdc,
            x_hat_out, scale_out, u_out, ctrl_out,
            B * T * G, B * T * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_DYN=bool(has_dyn), HAS_GEO=bool(has_geo),
            USE_Y_FB=bool(use_y_fb), USE_ROT=bool(use_rot), USE_DAMP=bool(use_damp),
            num_warps=1,
        )
        ctx.save_for_backward(x_hat_out, scale_out, yc, ctrl_out, p0c, rcc, wgc if has_geo else None)
        ctx.mark_non_differentiable(scale_out)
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
        return x_hat_out, scale_out, u_out

    @staticmethod
    def backward(ctx, gx_out, _gscale_out, du_out):
        x_hat_out, scale_out, yc, ctrl_out, p0c, rcc, wgc = ctx.saved_tensors
        B, T, G, _, Dh = x_hat_out.shape
        R = rcc.shape[0]
        c_dim = 14 + 4 * R
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)

        has_gx_out = gx_out is not None
        gx_in = torch.empty((B, T, G, 4, Dh), device=yc.device, dtype=x_hat_out.dtype)
        gy = torch.empty_like(yc)
        dctrl_g = torch.empty((G, BT, c_dim), device=yc.device, dtype=torch.float32)
        dctrl_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctx.cd_dtype) if ctx.has_dyn else dctrl_g
        feat_g = torch.empty((G, BT, 16), device=yc.device, dtype=torch.float32) if ctx.has_geo else dctrl_g
        grc_part = torch.empty((n_chunks, R, G, 4, Dh), device=yc.device, dtype=torch.float32)

        _clb_s4_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out, scale_out, yc, ctrl_out,
            p0c, rcc, wgc if ctx.has_geo else yc,
            gx_out.contiguous() if has_gx_out else x_hat_out, du_out.contiguous(),
            x_hat_out, scale_out, gx_in, gy,
            dctrl_g, dctrl_sem, feat_g,
            grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, C_PAD=32, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (4 * Dh), INV_DH=1.0 / Dh,
            EPS_POS=ctx.eps_pos, EPS_NEG=ctx.eps_neg, REVERSE_BF=ctx.reverse_bf,
            HAS_GX_OUT=has_gx_out, HAS_DYN=ctx.has_dyn, HAS_GEO=ctx.has_geo,
            USE_Y_FB=ctx.use_y_fb, USE_ROT=ctx.use_rot, USE_DAMP=ctx.use_damp,
            WRITE_REC=False,
            num_warps=1,
        )
        d_p0 = dctrl_g[:, :, :14].sum(dim=1).to(ctx.p0_dtype)
        d_rc = grc_part.sum(dim=0).to(ctx.rc_dtype)
        d_w_geo = torch.bmm(feat_g.transpose(1, 2), dctrl_g).to(ctx.wg_dtype) if ctx.has_geo else None
        d_cd = dctrl_sem if ctx.has_dyn else None
        return gx_in, None, gy, d_p0, d_rc, d_w_geo, d_cd, None, None, None, None, None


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
    return _CLBS4DirectStepFn.apply(
        x_hat_in, scale_in, y, p_0, rc_next, w_geo, ctrl_sem,
        eps_pos, eps_neg, reverse_bf, use_y_fb, use_rot,
    )
