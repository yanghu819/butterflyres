"""Clean-CLB v17 Unified Single-Warp Markovian Scale-Free Triton Kernels (S=4, Dh=64, W=1, R in {1,3}).

Round-4 Endgame SOTA Synthesis (`#74`, `#75`):
  - In-register smooth rational soft-cap (`C_OUT = 0.50`) on linear actuators `[10:]`:
      * `cf[0:10]` (`t[0:6]`, `u_gamma[6:10]`): uncapped before `Cayley_SO(4)` and `carry_gamma` (`p_0` capped at `0.50`).
      * `cf[10:14]` (Write Deltas): `dw_s = 0.5 * u * rsqrt(0.25 + u*u) in (-0.5, +0.5)`, `w_s = 1 + p0_w + dw_s in (0, 2)`;
        exact split backward `gp0_w += gw_raw` vs `dctrl_w = gw_raw * (0.125 * inv^3)`.
      * `cf[14:14+4R]` (Readout Deltas): per-role 1-`rsqrt` S_4-isotropic zero-sum 4-ball (`C_OUT = 0.50`),
        `u_i = c_i - cm`, `q = 0.5 * rsqrt(0.25 + 0.25 * sum(u_i^2))`, `dr_i = q * u_i`, exact backward
        `dc_i = q * gv_i - q^3 * dot(gv, u) * u_i`.
  - Controlled Per-Channel Static Readout `CHANNEL_RC in {False, True}` (`R_c_next [R, G, 4]` or `[R, G, 4, 64]`):
      * Zero loop-carried `grc` vector registers AND zero atomics in backward via private-chunk L1 `GPART_RC`
        (`[n_chunks, R, G, 4, 64]`): 100% bit-exact deterministic (`0.0e+00`) at any `BT` (`16,384+`).
  - PTX Register Relief (`#74` §3): zero geometry scalars (`f0..f13, f_gr, yh, e0..e3`) kept live across forward/reverse
    Cayley + readout; recomputed from register-resident `(xh0..3, y, s_in)` right at `gwg` accumulation (`0` spills, `0` SMEM).
"""
from __future__ import annotations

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

Y_ENC_EPS = 1e-6
Y_GEO_EPS = 1e-3
G_REL_EPS = 1e-6
C_OUT = 0.50


def can_use_v17_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
    if not (
        HAS_TRITON
        and USE_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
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
# Exact FP32/FP64 PyTorch Reference (Spec, Calibration & Parity)
# ------------------------------------------------------------------
def phi_rat_ref(u: torch.Tensor, c: float) -> torch.Tensor:
    cf = float(c)
    return (cf * u) * torch.rsqrt(cf * cf + u * u)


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


def carry_gamma_ref(u: torch.Tensor, eps_pos: float, eps_neg: float) -> torch.Tensor:
    ep = max(0.0, float(eps_pos))
    en = max(0.0, float(eps_neg))
    if ep == 0.0 and en == 0.0:
        return torch.ones_like(u)
    if ep == en:
        return 1.0 + ep * u * torch.rsqrt(ep * ep + u * u)
    c = torch.where(u >= 0.0, torch.full_like(u, ep), torch.full_like(u, en))
    pos = c > 0.0
    denom = torch.where(pos, c * c + u * u, torch.ones_like(u))
    cq = torch.where(pos, c * torch.rsqrt(denom), torch.zeros_like(u))
    return 1.0 + u * cq


def ref_v17_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = x0.shape
    Dh = D // g
    acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    xg = x0.reshape(B * T, g, Dh).to(acc_dt)
    inv = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + 1e-6)
    sc = (1.0 / inv).squeeze(-1)
    xh = (xg * inv).unsqueeze(-2).expand(B * T, g, 4, Dh).contiguous()
    return xh, sc


def ref_v17_step(
    xh_in: torch.Tensor,
    sc_in: torch.Tensor,
    y: torch.Tensor,
    p0: torch.Tensor,
    rc: torch.Tensor,
    w_geo: torch.Tensor,
    ctrl_sem: torch.Tensor,
    eps_pos: float,
    eps_neg: float,
    reverse_bf: bool,
    use_gram: bool = True,
):
    """Exact FP32/FP64 reference matching `_v17_step_fwd_kernel` op-for-op (W=1, R in {1,3}, scalar or channel R_c)."""
    dt = y.dtype
    acc_dt = torch.float64 if (xh_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    B, T, G, Dh = y.shape
    BT = B * T
    R = rc.shape[0]

    xh = xh_in.reshape(B, T, G, 4, Dh).to(acc_dt)
    sc = sc_in.reshape(B, T, G).to(acc_dt)
    s2 = sc * sc
    yf = y.to(acc_dt)

    ey = yf.square().mean(dim=-1, keepdim=True)
    inv_y = torch.rsqrt(ey + Y_GEO_EPS)
    y_hat = yf * inv_y
    m = (xh * y_hat.unsqueeze(-2)).mean(dim=-1)
    e_x = xh.square().mean(dim=-1)
    r_cay = (e_x - 1.0) / (e_x + 1.0)
    g_rel = ((ey.squeeze(-1) - s2) / (ey.squeeze(-1) + s2 + G_REL_EPS)).unsqueeze(-1)

    if use_gram:
        xh0, xh1, xh2, xh3 = xh.unbind(dim=-2)
        gram = torch.stack((
            (xh0 * xh1).mean(dim=-1),
            (xh0 * xh2).mean(dim=-1),
            (xh0 * xh3).mean(dim=-1),
            (xh1 * xh2).mean(dim=-1),
            (xh1 * xh3).mean(dim=-1),
            (xh2 * xh3).mean(dim=-1),
        ), dim=-1)
        feat = torch.cat((m, r_cay, gram, g_rel), dim=-1)
    else:
        feat = torch.cat((m, r_cay, g_rel), dim=-1)

    ctrl = ctrl_sem.to(acc_dt) + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    p0_f = p0.to(acc_dt)[None, None, :, :]
    raw_t = p0_f[..., 0:6] + ctrl[..., 0:6]
    u_g = p0_f[..., 6:10] + ctrl[..., 6:10]
    u_w = ctrl[..., 10:14]
    dw = (0.5 * u_w) * torch.rsqrt(0.25 + u_w * u_w)
    w1 = 1.0 + p0_f[..., 10:14] + dw

    x_full = xh * sc.unsqueeze(-1).unsqueeze(-1)
    b = cayley_so4_ref(x_full, raw_t, reverse=reverse_bf)
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    n = gam.unsqueeze(-1) * b + w1.unsqueeze(-1) * yf.unsqueeze(-2)

    inv_o = torch.rsqrt(n.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
    sc_out = (1.0 / inv_o).reshape(BT, G)
    xh_out = (n * inv_o).reshape(BT, G, 4, Dh)

    rc_f = rc.to(acc_dt)
    u_list = []
    for ri in range(R):
        c_r = ctrl[..., 14 + 4 * ri : 18 + 4 * ri]
        u_r = c_r - c_r.mean(dim=-1, keepdim=True)
        q_r = 0.5 * torch.rsqrt(0.25 + 0.25 * u_r.square().sum(dim=-1, keepdim=True))
        dr_r = q_r * u_r
        if rc_f.ndim == 4:
            w_r = rc_f[ri][None, None, :, :, :] + dr_r.unsqueeze(-1)
            u_ri = (w_r * n).sum(dim=-2).reshape(B, T, G * Dh)
        else:
            w_r = rc_f[ri][None, None, :, :] + dr_r
            u_ri = (w_r.unsqueeze(-1) * n).sum(dim=-2).reshape(B, T, G * Dh)
        u_list.append(u_ri.to(dt))
    u_out = torch.stack(u_list, dim=0)
    return xh_out, sc_out, u_out


# ------------------------------------------------------------------
# Fused Auxiliary Triton Kernel: fast_inv_rms_y (eager fallback)
# ------------------------------------------------------------------
if HAS_TRITON:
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


def fast_inv_rms_y(y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        HAS_TRITON
        and USE_TRITON
        and os.environ.get("CLB_TRITON", "1") != "0"
        and y.is_cuda
        and y.dtype in (torch.bfloat16, torch.float32)
        and y.shape[-1] <= 8192
        and not torch.compiler.is_compiling()
        and not isinstance(y, FakeTensor)
        and y.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _FastInvRMSFn.apply(y, eps)
    acc_dt = torch.float64 if y.dtype == torch.float64 else torch.float32
    yf = y.to(acc_dt)
    return torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)


# ------------------------------------------------------------------
# Single-Warp Triton Kernels: Seed + Hoisted-Fwd / Low-Reg-Bwd Step
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _to_bf16(val):
        return val.to(tl.bfloat16)

    @triton.jit
    def _lane_bcast(vec32, LANE: tl.constexpr):
        return tl.inline_asm_elementwise(
            asm="shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            constraints="=r,r,r",
            args=[vec32, tl.full([32], LANE, dtype=tl.int32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _control_value(values, LANE: tl.constexpr, GATHER: tl.constexpr):
        if GATHER:
            return tl.gather(values, tl.full((1,), LANE, tl.int32), axis=0)
        else:
            return _lane_bcast(values, LANE)

    @triton.jit
    def _dot64(a0, a1, b0, b1):
        return tl.sum(a0 * b0 + a1 * b1, axis=0)

    @triton.jit
    def _cayley_wing_fwd_split(raw, a0, a1, b0, b1):
        t = 0.5 * raw
        inv = 1.0 / (1.0 + t * t)
        c = (1.0 - t * t) * inv
        s = (2.0 * t) * inv
        return c * a0 - s * b0, c * a1 - s * b1, s * a0 + c * b0, s * a1 + c * b1

    @triton.jit
    def _rev_inv_cayley_wing_bwd_split(raw, ro_a0, ro_a1, ro_b0, ro_b1, go_a0, go_a1, go_b0, go_b1):
        t = 0.5 * raw
        inv = 1.0 / (1.0 + t * t)
        c = (1.0 - t * t) * inv
        s = (2.0 * t) * inv
        rot_dot = tl.sum((go_b0 * ro_a0 + go_b1 * ro_a1) - (go_a0 * ro_b0 + go_a1 * ro_b1), axis=0)
        graw = inv * rot_dot
        return (
            c * ro_a0 + s * ro_b0,
            c * ro_a1 + s * ro_b1,
            -s * ro_a0 + c * ro_b0,
            -s * ro_a1 + c * ro_b1,
            c * go_a0 + s * go_b0,
            c * go_a1 + s * go_b1,
            -s * go_a0 + c * go_b0,
            -s * go_a1 + c * go_b1,
            graw,
        )

    @triton.jit
    def _carry_gamma_fwd_deriv(u, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, USE_DAMP: tl.constexpr):
        if USE_DAMP:
            c = tl.where(u >= 0.0, EPS_POS, EPS_NEG)
            c_pos = c > 0.0
            denom = tl.where(c_pos, c * c + u * u, 1.0)
            q = tl.rsqrt(denom)
            cq = tl.where(c_pos, c * q, 0.0)
            return 1.0 + u * cq, cq * cq * cq
        return u * 0.0 + 1.0, u * 0.0

    @triton.jit
    def _v17_seed_fwd_kernel(
        X0, XH_OUT, SC_OUT,
        BT: tl.int64, G: tl.constexpr, CHUNK_T: tl.constexpr,
    ):
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = chunk64 * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        for bt in range(t_start, t_end):
            bg = bt * G + g64
            x = tl.load(X0 + bg * 64 + d).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 64.0) + 1e-6)
            tl.store(SC_OUT + bg, 1.0 / inv)
            xh = _to_bf16(x * inv)
            xb = bg * 256
            tl.store(XH_OUT + xb + 0 + d, xh, eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 64 + d, xh, eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 128 + d, xh, eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 192 + d, xh, eviction_policy="evict_first")

    @triton.jit
    def _v17_seed_bwd_kernel(
        X0, DXH, DSC, DX0_OUT,
        BT: tl.int64, G: tl.constexpr, CHUNK_T: tl.constexpr,
    ):
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = chunk64 * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        for bt in range(t_start, t_end):
            bg = bt * G + g64
            x = tl.load(X0 + bg * 64 + d).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 64.0) + 1e-6)
            xh = x * inv
            xb = bg * 256
            gxh = (
                tl.load(DXH + xb + 0 + d, eviction_policy="evict_first").to(tl.float32)
                + tl.load(DXH + xb + 64 + d, eviction_policy="evict_first").to(tl.float32)
                + tl.load(DXH + xb + 128 + d, eviction_policy="evict_first").to(tl.float32)
                + tl.load(DXH + xb + 192 + d, eviction_policy="evict_first").to(tl.float32)
            )
            dsc = tl.load(DSC + bg).to(tl.float32)
            dot = tl.sum(gxh * xh, axis=0) * (1.0 / 64.0)
            dx = inv * gxh + (dsc * (1.0 / 64.0) - inv * dot) * xh
            tl.store(DX0_OUT + bg * 64 + d, dx.to(DX0_OUT.dtype.element_ty))

    @triton.jit
    def _v17_step_fwd_kernel(
        XH_IN, SC_IN, Y,
        P0, RC, W_GEO, CTRL_SEM,
        XH_OUT, SC_OUT, U_OUT,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_GRAM: tl.constexpr, CHANNEL_RC: tl.constexpr, GATHER: tl.constexpr,
    ):
        """Register-hoisted P0/W_GEO + in-register C_OUT=0.50 linear actuator caps + scalar/channel R_c."""
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        c_offs = tl.arange(0, 32)
        c_hi = c_offs + 32
        c_mask = c_offs < C_DIM
        pb = g64 * 14
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4
        GREL_IDX: tl.constexpr = 14 if USE_GRAM else 8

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
        p0_10 = 1.0 + tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32)
        p0_11 = 1.0 + tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32)
        p0_12 = 1.0 + tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32)
        p0_13 = 1.0 + tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32)

        if not CHANNEL_RC:
            rc00 = tl.load(RC + 0 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
            rc01 = tl.load(RC + 0 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
            rc02 = tl.load(RC + 0 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
            rc03 = tl.load(RC + 0 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)
            if R == 3:
                rc10 = tl.load(RC + 1 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
                rc11 = tl.load(RC + 1 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
                rc12 = tl.load(RC + 1 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
                rc13 = tl.load(RC + 1 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)
                rc20 = tl.load(RC + 2 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
                rc21 = tl.load(RC + 2 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
                rc22 = tl.load(RC + 2 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
                rc23 = tl.load(RC + 2 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)

        wg0 = tl.load(W_GEO + wg_b + 0 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg1 = tl.load(W_GEO + wg_b + 1 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg2 = tl.load(W_GEO + wg_b + 2 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg3 = tl.load(W_GEO + wg_b + 3 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg4 = tl.load(W_GEO + wg_b + 4 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg5 = tl.load(W_GEO + wg_b + 5 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg6 = tl.load(W_GEO + wg_b + 6 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg7 = tl.load(W_GEO + wg_b + 7 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if USE_GRAM:
            wg8 = tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg9 = tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg10 = tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg11 = tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg12 = tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            wg13 = tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg_gr = tl.load(W_GEO + wg_b + GREL_IDX * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * 256
            db = bg * 64
            cb = bg * C_DIM

            s_in = tl.load(SC_IN + bg).to(tl.float32)
            xh0_a = tl.load(XH_IN + xb + 0 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh0_b = tl.load(XH_IN + xb + 0 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh1_a = tl.load(XH_IN + xb + 64 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh1_b = tl.load(XH_IN + xb + 64 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh2_a = tl.load(XH_IN + xb + 128 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh2_b = tl.load(XH_IN + xb + 128 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh3_a = tl.load(XH_IN + xb + 192 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh3_b = tl.load(XH_IN + xb + 192 + c_hi, eviction_policy="evict_first").to(tl.float32)

            y_a = tl.load(Y + db + c_offs).to(tl.float32)
            y_b = tl.load(Y + db + c_hi).to(tl.float32)

            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            s2 = s_in * s_in
            ey = _dot64(y_a, y_b, y_a, y_b) * (1.0 / 64.0)
            inv_y = tl.rsqrt(ey + 1e-3)
            yh_a = y_a * inv_y
            yh_b = y_b * inv_y

            cf += (_dot64(xh0_a, xh0_b, yh_a, yh_b) * (1.0 / 64.0)) * wg0
            cf += (_dot64(xh1_a, xh1_b, yh_a, yh_b) * (1.0 / 64.0)) * wg1
            cf += (_dot64(xh2_a, xh2_b, yh_a, yh_b) * (1.0 / 64.0)) * wg2
            cf += (_dot64(xh3_a, xh3_b, yh_a, yh_b) * (1.0 / 64.0)) * wg3
            e0 = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            e1 = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            e2 = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            e3 = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            cf += ((e0 - 1.0) / (e0 + 1.0)) * wg4
            cf += ((e1 - 1.0) / (e1 + 1.0)) * wg5
            cf += ((e2 - 1.0) / (e2 + 1.0)) * wg6
            cf += ((e3 - 1.0) / (e3 + 1.0)) * wg7
            if USE_GRAM:
                cf += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * wg8
                cf += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * wg9
                cf += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg10
                cf += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * wg11
                cf += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg12
                cf += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg13
            cf += ((ey - s2) / (ey + s2 + 1e-6)) * wg_gr

            x0_a = xh0_a * s_in; x0_b = xh0_b * s_in
            x1_a = xh1_a * s_in; x1_b = xh1_b * s_in
            x2_a = xh2_a * s_in; x2_b = xh2_b * s_in
            x3_a = xh3_a * s_in; x3_b = xh3_b * s_in
            t0 = p0_0 + _control_value(cf, 0, GATHER)
            t1 = p0_1 + _control_value(cf, 1, GATHER)
            t2 = p0_2 + _control_value(cf, 2, GATHER)
            t3 = p0_3 + _control_value(cf, 3, GATHER)
            t4 = p0_4 + _control_value(cf, 4, GATHER)
            t5 = p0_5 + _control_value(cf, 5, GATHER)
            if not REVERSE_BF:
                x0_a, x0_b, x1_a, x1_b = _cayley_wing_fwd_split(t0, x0_a, x0_b, x1_a, x1_b)
                x2_a, x2_b, x3_a, x3_b = _cayley_wing_fwd_split(t1, x2_a, x2_b, x3_a, x3_b)
                x0_a, x0_b, x2_a, x2_b = _cayley_wing_fwd_split(t2, x0_a, x0_b, x2_a, x2_b)
                x1_a, x1_b, x3_a, x3_b = _cayley_wing_fwd_split(t3, x1_a, x1_b, x3_a, x3_b)
                x0_a, x0_b, x3_a, x3_b = _cayley_wing_fwd_split(t4, x0_a, x0_b, x3_a, x3_b)
                x1_a, x1_b, x2_a, x2_b = _cayley_wing_fwd_split(t5, x1_a, x1_b, x2_a, x2_b)
            else:
                x0_a, x0_b, x3_a, x3_b = _cayley_wing_fwd_split(t4, x0_a, x0_b, x3_a, x3_b)
                x1_a, x1_b, x2_a, x2_b = _cayley_wing_fwd_split(t5, x1_a, x1_b, x2_a, x2_b)
                x0_a, x0_b, x2_a, x2_b = _cayley_wing_fwd_split(t2, x0_a, x0_b, x2_a, x2_b)
                x1_a, x1_b, x3_a, x3_b = _cayley_wing_fwd_split(t3, x1_a, x1_b, x3_a, x3_b)
                x0_a, x0_b, x1_a, x1_b = _cayley_wing_fwd_split(t0, x0_a, x0_b, x1_a, x1_b)
                x2_a, x2_b, x3_a, x3_b = _cayley_wing_fwd_split(t1, x2_a, x2_b, x3_a, x3_b)

            gam0, _ = _carry_gamma_fwd_deriv(p0_6 + _control_value(cf, 6, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, _ = _carry_gamma_fwd_deriv(p0_7 + _control_value(cf, 7, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, _ = _carry_gamma_fwd_deriv(p0_8 + _control_value(cf, 8, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, _ = _carry_gamma_fwd_deriv(p0_9 + _control_value(cf, 9, GATHER), EPS_POS, EPS_NEG, USE_DAMP)

            uw0 = _control_value(cf, 10, GATHER); uw1 = _control_value(cf, 11, GATHER)
            uw2 = _control_value(cf, 12, GATHER); uw3 = _control_value(cf, 13, GATHER)
            w0 = p0_10 + 0.5 * uw0 * tl.rsqrt(0.25 + uw0 * uw0)
            w1 = p0_11 + 0.5 * uw1 * tl.rsqrt(0.25 + uw1 * uw1)
            w2 = p0_12 + 0.5 * uw2 * tl.rsqrt(0.25 + uw2 * uw2)
            w3 = p0_13 + 0.5 * uw3 * tl.rsqrt(0.25 + uw3 * uw3)
            n0_a = x0_a * gam0 + w0 * y_a; n0_b = x0_b * gam0 + w0 * y_b
            n1_a = x1_a * gam1 + w1 * y_a; n1_b = x1_b * gam1 + w1 * y_b
            n2_a = x2_a * gam2 + w2 * y_a; n2_b = x2_b * gam2 + w2 * y_b
            n3_a = x3_a * gam3 + w3 * y_a; n3_b = x3_b * gam3 + w3 * y_b

            e_sum = (
                _dot64(n0_a, n0_b, n0_a, n0_b)
                + _dot64(n1_a, n1_b, n1_a, n1_b)
                + _dot64(n2_a, n2_b, n2_a, n2_b)
                + _dot64(n3_a, n3_b, n3_a, n3_b)
            )
            inv_o = tl.rsqrt(e_sum * (1.0 / 256.0) + 1e-6)
            tl.store(SC_OUT + bg, 1.0 / inv_o)
            tl.store(XH_OUT + xb + 0 + c_offs, _to_bf16(n0_a * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 0 + c_hi, _to_bf16(n0_b * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 64 + c_offs, _to_bf16(n1_a * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 64 + c_hi, _to_bf16(n1_b * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 128 + c_offs, _to_bf16(n2_a * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 128 + c_hi, _to_bf16(n2_b * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 192 + c_offs, _to_bf16(n3_a * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 192 + c_hi, _to_bf16(n3_b * inv_o), eviction_policy="evict_first")

            c0 = _control_value(cf, 14, GATHER); c1 = _control_value(cf, 15, GATHER); c2 = _control_value(cf, 16, GATHER); c3 = _control_value(cf, 17, GATHER)
            cm = 0.25 * (c0 + c1 + c2 + c3)
            u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
            q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
            dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
            if CHANNEL_RC:
                rb0 = (0 * G + g64) * 256
                out_a = (
                    (tl.load(RC + rb0 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                    + (tl.load(RC + rb0 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                    + (tl.load(RC + rb0 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                    + (tl.load(RC + rb0 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                )
                tl.store(U_OUT + 0 * BT_D + db + c_offs, out_a.to(U_OUT.dtype.element_ty))
                out_b = (
                    (tl.load(RC + rb0 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                    + (tl.load(RC + rb0 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                    + (tl.load(RC + rb0 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                    + (tl.load(RC + rb0 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                )
                tl.store(U_OUT + 0 * BT_D + db + c_hi, out_b.to(U_OUT.dtype.element_ty))
            else:
                wr0 = rc00 + dr0; wr1 = rc01 + dr1; wr2 = rc02 + dr2; wr3 = rc03 + dr3
                tl.store(U_OUT + 0 * BT_D + db + c_offs, (wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a).to(U_OUT.dtype.element_ty))
                tl.store(U_OUT + 0 * BT_D + db + c_hi, (wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b).to(U_OUT.dtype.element_ty))

            if R == 3:
                c0 = _control_value(cf, 18, GATHER); c1 = _control_value(cf, 19, GATHER); c2 = _control_value(cf, 20, GATHER); c3 = _control_value(cf, 21, GATHER)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
                q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
                dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
                if CHANNEL_RC:
                    rb1 = (1 * G + g64) * 256
                    out_a = (
                        (tl.load(RC + rb1 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                        + (tl.load(RC + rb1 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                        + (tl.load(RC + rb1 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                        + (tl.load(RC + rb1 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                    )
                    tl.store(U_OUT + 1 * BT_D + db + c_offs, out_a.to(U_OUT.dtype.element_ty))
                    out_b = (
                        (tl.load(RC + rb1 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                        + (tl.load(RC + rb1 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                        + (tl.load(RC + rb1 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                        + (tl.load(RC + rb1 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                    )
                    tl.store(U_OUT + 1 * BT_D + db + c_hi, out_b.to(U_OUT.dtype.element_ty))
                else:
                    wr0 = rc10 + dr0; wr1 = rc11 + dr1; wr2 = rc12 + dr2; wr3 = rc13 + dr3
                    tl.store(U_OUT + 1 * BT_D + db + c_offs, (wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a).to(U_OUT.dtype.element_ty))
                    tl.store(U_OUT + 1 * BT_D + db + c_hi, (wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b).to(U_OUT.dtype.element_ty))

                c0 = _control_value(cf, 22, GATHER); c1 = _control_value(cf, 23, GATHER); c2 = _control_value(cf, 24, GATHER); c3 = _control_value(cf, 25, GATHER)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
                q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
                dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
                if CHANNEL_RC:
                    rb2 = (2 * G + g64) * 256
                    out_a = (
                        (tl.load(RC + rb2 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                        + (tl.load(RC + rb2 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                        + (tl.load(RC + rb2 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                        + (tl.load(RC + rb2 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                    )
                    tl.store(U_OUT + 2 * BT_D + db + c_offs, out_a.to(U_OUT.dtype.element_ty))
                    out_b = (
                        (tl.load(RC + rb2 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                        + (tl.load(RC + rb2 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                        + (tl.load(RC + rb2 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                        + (tl.load(RC + rb2 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                    )
                    tl.store(U_OUT + 2 * BT_D + db + c_hi, out_b.to(U_OUT.dtype.element_ty))
                else:
                    wr0 = rc20 + dr0; wr1 = rc21 + dr1; wr2 = rc22 + dr2; wr3 = rc23 + dr3
                    tl.store(U_OUT + 2 * BT_D + db + c_offs, (wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a).to(U_OUT.dtype.element_ty))
                    tl.store(U_OUT + 2 * BT_D + db + c_hi, (wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b).to(U_OUT.dtype.element_ty))

    @triton.jit
    def _v17_step_bwd_kernel(
        XH_IN, SC_IN, Y,
        P0, RC, W_GEO, CTRL_SEM,
        DXH_OUT, DSC_OUT, DU_OUT,
        DXH_IN, DSC_IN, DY, DCTRL_SEM, GPART, GPART_RC,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, C_DIM: tl.constexpr,
        GPART_ROWS: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_GRAM: tl.constexpr, CHANNEL_RC: tl.constexpr, GATHER: tl.constexpr,
    ):
        """Low-register zero-atomic fp32 backward: C_OUT=0.50 actuator Jacobians + private-chunk L1 GPART_RC + recomputed geo scalars."""
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        c_offs = tl.arange(0, 32)
        c_hi = c_offs + 32
        c_mask = c_offs < C_DIM
        pb = g64 * 14
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4
        GREL_IDX: tl.constexpr = 14 if USE_GRAM else 8

        gp0_acc = tl.zeros([32], dtype=tl.float32)
        if not CHANNEL_RC:
            grc_acc = tl.zeros([32], dtype=tl.float32)

        gwg0 = tl.zeros([32], dtype=tl.float32); gwg1 = tl.zeros([32], dtype=tl.float32)
        gwg2 = tl.zeros([32], dtype=tl.float32); gwg3 = tl.zeros([32], dtype=tl.float32)
        gwg4 = tl.zeros([32], dtype=tl.float32); gwg5 = tl.zeros([32], dtype=tl.float32)
        gwg6 = tl.zeros([32], dtype=tl.float32); gwg7 = tl.zeros([32], dtype=tl.float32)
        if USE_GRAM:
            gwg8 = tl.zeros([32], dtype=tl.float32); gwg9 = tl.zeros([32], dtype=tl.float32)
            gwg10 = tl.zeros([32], dtype=tl.float32); gwg11 = tl.zeros([32], dtype=tl.float32)
            gwg12 = tl.zeros([32], dtype=tl.float32); gwg13 = tl.zeros([32], dtype=tl.float32)
        gwg_gr = tl.zeros([32], dtype=tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * 256
            db = bg * 64
            cb = bg * C_DIM

            s_in = tl.load(SC_IN + bg).to(tl.float32)
            xh0_a = tl.load(XH_IN + xb + 0 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh0_b = tl.load(XH_IN + xb + 0 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh1_a = tl.load(XH_IN + xb + 64 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh1_b = tl.load(XH_IN + xb + 64 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh2_a = tl.load(XH_IN + xb + 128 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh2_b = tl.load(XH_IN + xb + 128 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh3_a = tl.load(XH_IN + xb + 192 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh3_b = tl.load(XH_IN + xb + 192 + c_hi, eviction_policy="evict_first").to(tl.float32)

            y_a = tl.load(Y + db + c_offs).to(tl.float32)
            y_b = tl.load(Y + db + c_hi).to(tl.float32)

            # Compute cf without pinning f0..f13 / yh / e0..e3 across Cayley + readout (`#74` §3 register relief)
            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            ey_f = _dot64(y_a, y_b, y_a, y_b) * (1.0 / 64.0)
            inv_yf = tl.rsqrt(ey_f + 1e-3)
            cf += ((_dot64(xh0_a, xh0_b, y_a, y_b) * inv_yf) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 0 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((_dot64(xh1_a, xh1_b, y_a, y_b) * inv_yf) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 1 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((_dot64(xh2_a, xh2_b, y_a, y_b) * inv_yf) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 2 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((_dot64(xh3_a, xh3_b, y_a, y_b) * inv_yf) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 3 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            e0_f = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            e1_f = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            e2_f = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            e3_f = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            cf += ((e0_f - 1.0) / (e0_f + 1.0)) * tl.load(W_GEO + wg_b + 4 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((e1_f - 1.0) / (e1_f + 1.0)) * tl.load(W_GEO + wg_b + 5 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((e2_f - 1.0) / (e2_f + 1.0)) * tl.load(W_GEO + wg_b + 6 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            cf += ((e3_f - 1.0) / (e3_f + 1.0)) * tl.load(W_GEO + wg_b + 7 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            if USE_GRAM:
                cf += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                cf += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                cf += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                cf += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                cf += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
                cf += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
            s2_f = s_in * s_in
            cf += ((ey_f - s2_f) / (ey_f + s2_f + 1e-6)) * tl.load(W_GEO + wg_b + GREL_IDX * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

            b0_a = xh0_a * s_in; b0_b = xh0_b * s_in
            b1_a = xh1_a * s_in; b1_b = xh1_b * s_in
            b2_a = xh2_a * s_in; b2_b = xh2_b * s_in
            b3_a = xh3_a * s_in; b3_b = xh3_b * s_in
            t0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 0, GATHER)
            t1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 1, GATHER)
            t2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 2, GATHER)
            t3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 3, GATHER)
            t4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 4, GATHER)
            t5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 5, GATHER)
            if not REVERSE_BF:
                b0_a, b0_b, b1_a, b1_b = _cayley_wing_fwd_split(t0, b0_a, b0_b, b1_a, b1_b)
                b2_a, b2_b, b3_a, b3_b = _cayley_wing_fwd_split(t1, b2_a, b2_b, b3_a, b3_b)
                b0_a, b0_b, b2_a, b2_b = _cayley_wing_fwd_split(t2, b0_a, b0_b, b2_a, b2_b)
                b1_a, b1_b, b3_a, b3_b = _cayley_wing_fwd_split(t3, b1_a, b1_b, b3_a, b3_b)
                b0_a, b0_b, b3_a, b3_b = _cayley_wing_fwd_split(t4, b0_a, b0_b, b3_a, b3_b)
                b1_a, b1_b, b2_a, b2_b = _cayley_wing_fwd_split(t5, b1_a, b1_b, b2_a, b2_b)
            else:
                b0_a, b0_b, b3_a, b3_b = _cayley_wing_fwd_split(t4, b0_a, b0_b, b3_a, b3_b)
                b1_a, b1_b, b2_a, b2_b = _cayley_wing_fwd_split(t5, b1_a, b1_b, b2_a, b2_b)
                b0_a, b0_b, b2_a, b2_b = _cayley_wing_fwd_split(t2, b0_a, b0_b, b2_a, b2_b)
                b1_a, b1_b, b3_a, b3_b = _cayley_wing_fwd_split(t3, b1_a, b1_b, b3_a, b3_b)
                b0_a, b0_b, b1_a, b1_b = _cayley_wing_fwd_split(t0, b0_a, b0_b, b1_a, b1_b)
                b2_a, b2_b, b3_a, b3_b = _cayley_wing_fwd_split(t1, b2_a, b2_b, b3_a, b3_b)

            gam0, dg0 = _carry_gamma_fwd_deriv(tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 6, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, dg1 = _carry_gamma_fwd_deriv(tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 7, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, dg2 = _carry_gamma_fwd_deriv(tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 8, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, dg3 = _carry_gamma_fwd_deriv(tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32) + _control_value(cf, 9, GATHER), EPS_POS, EPS_NEG, USE_DAMP)

            uw0 = _control_value(cf, 10, GATHER); uw1 = _control_value(cf, 11, GATHER)
            uw2 = _control_value(cf, 12, GATHER); uw3 = _control_value(cf, 13, GATHER)
            w0 = 1.0 + tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32) + 0.5 * uw0 * tl.rsqrt(0.25 + uw0 * uw0)
            w1 = 1.0 + tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32) + 0.5 * uw1 * tl.rsqrt(0.25 + uw1 * uw1)
            w2 = 1.0 + tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32) + 0.5 * uw2 * tl.rsqrt(0.25 + uw2 * uw2)
            w3 = 1.0 + tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32) + 0.5 * uw3 * tl.rsqrt(0.25 + uw3 * uw3)
            n0_a = b0_a * gam0 + w0 * y_a; n0_b = b0_b * gam0 + w0 * y_b
            n1_a = b1_a * gam1 + w1 * y_a; n1_b = b1_b * gam1 + w1 * y_b
            n2_a = b2_a * gam2 + w2 * y_a; n2_b = b2_b * gam2 + w2 * y_b
            n3_a = b3_a * gam3 + w3 * y_a; n3_b = b3_b * gam3 + w3 * y_b

            e_sum = (
                _dot64(n0_a, n0_b, n0_a, n0_b)
                + _dot64(n1_a, n1_b, n1_a, n1_b)
                + _dot64(n2_a, n2_b, n2_a, n2_b)
                + _dot64(n3_a, n3_b, n3_a, n3_b)
            )
            inv_o = tl.rsqrt(e_sum * (1.0 / 256.0) + 1e-6)
            dxo0_a = tl.load(DXH_OUT + xb + 0 + c_offs, eviction_policy="evict_first").to(tl.float32)
            dxo0_b = tl.load(DXH_OUT + xb + 0 + c_hi, eviction_policy="evict_first").to(tl.float32)
            dxo1_a = tl.load(DXH_OUT + xb + 64 + c_offs, eviction_policy="evict_first").to(tl.float32)
            dxo1_b = tl.load(DXH_OUT + xb + 64 + c_hi, eviction_policy="evict_first").to(tl.float32)
            dxo2_a = tl.load(DXH_OUT + xb + 128 + c_offs, eviction_policy="evict_first").to(tl.float32)
            dxo2_b = tl.load(DXH_OUT + xb + 128 + c_hi, eviction_policy="evict_first").to(tl.float32)
            dxo3_a = tl.load(DXH_OUT + xb + 192 + c_offs, eviction_policy="evict_first").to(tl.float32)
            dxo3_b = tl.load(DXH_OUT + xb + 192 + c_hi, eviction_policy="evict_first").to(tl.float32)
            dsco = tl.load(DSC_OUT + bg).to(tl.float32)
            dot_o = (
                _dot64(dxo0_a, dxo0_b, n0_a, n0_b)
                + _dot64(dxo1_a, dxo1_b, n1_a, n1_b)
                + _dot64(dxo2_a, dxo2_b, n2_a, n2_b)
                + _dot64(dxo3_a, dxo3_b, n3_a, n3_b)
            ) * (inv_o * (1.0 / 256.0))
            cn = (dsco * (1.0 / 256.0) - inv_o * dot_o) * inv_o
            gn0_a = inv_o * dxo0_a + cn * n0_a; gn0_b = inv_o * dxo0_b + cn * n0_b
            gn1_a = inv_o * dxo1_a + cn * n1_a; gn1_b = inv_o * dxo1_b + cn * n1_b
            gn2_a = inv_o * dxo2_a + cn * n2_a; gn2_b = inv_o * dxo2_b + cn * n2_b
            gn3_a = inv_o * dxo3_a + cn * n3_a; gn3_b = inv_o * dxo3_b + cn * n3_b

            dctrl_v = tl.zeros([32], dtype=tl.float32)

            # Role 0 readout backward (S_4-isotropic 4-ball C_OUT=0.50; zero-atomic private-chunk L1 GPART_RC)
            c0 = _control_value(cf, 14, GATHER); c1 = _control_value(cf, 15, GATHER); c2 = _control_value(cf, 16, GATHER); c3 = _control_value(cf, 17, GATHER)
            cm = 0.25 * (c0 + c1 + c2 + c3)
            u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
            q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
            dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
            du_a = tl.load(DU_OUT + 0 * BT_D + db + c_offs).to(tl.float32)
            du_b = tl.load(DU_OUT + 0 * BT_D + db + c_hi).to(tl.float32)
            gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
            gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
            gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
            gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
            q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
            dctrl_v += (
                tl.where(c_offs == 14, q * gv0 - q3_dot * u0, 0.0)
                + tl.where(c_offs == 15, q * gv1 - q3_dot * u1, 0.0)
                + tl.where(c_offs == 16, q * gv2 - q3_dot * u2, 0.0)
                + tl.where(c_offs == 17, q * gv3 - q3_dot * u3, 0.0)
            )
            if CHANNEL_RC:
                gprc0 = ((chunk64 * R + 0) * G + g64) * 256
                if bt == bt_start:
                    tl.store(GPART_RC + gprc0 + 0 + c_offs, du_a * n0_a)
                    tl.store(GPART_RC + gprc0 + 0 + c_hi, du_b * n0_b)
                    tl.store(GPART_RC + gprc0 + 64 + c_offs, du_a * n1_a)
                    tl.store(GPART_RC + gprc0 + 64 + c_hi, du_b * n1_b)
                    tl.store(GPART_RC + gprc0 + 128 + c_offs, du_a * n2_a)
                    tl.store(GPART_RC + gprc0 + 128 + c_hi, du_b * n2_b)
                    tl.store(GPART_RC + gprc0 + 192 + c_offs, du_a * n3_a)
                    tl.store(GPART_RC + gprc0 + 192 + c_hi, du_b * n3_b)
                else:
                    tl.store(GPART_RC + gprc0 + 0 + c_offs, tl.load(GPART_RC + gprc0 + 0 + c_offs) + du_a * n0_a)
                    tl.store(GPART_RC + gprc0 + 0 + c_hi, tl.load(GPART_RC + gprc0 + 0 + c_hi) + du_b * n0_b)
                    tl.store(GPART_RC + gprc0 + 64 + c_offs, tl.load(GPART_RC + gprc0 + 64 + c_offs) + du_a * n1_a)
                    tl.store(GPART_RC + gprc0 + 64 + c_hi, tl.load(GPART_RC + gprc0 + 64 + c_hi) + du_b * n1_b)
                    tl.store(GPART_RC + gprc0 + 128 + c_offs, tl.load(GPART_RC + gprc0 + 128 + c_offs) + du_a * n2_a)
                    tl.store(GPART_RC + gprc0 + 128 + c_hi, tl.load(GPART_RC + gprc0 + 128 + c_hi) + du_b * n2_b)
                    tl.store(GPART_RC + gprc0 + 192 + c_offs, tl.load(GPART_RC + gprc0 + 192 + c_offs) + du_a * n3_a)
                    tl.store(GPART_RC + gprc0 + 192 + c_hi, tl.load(GPART_RC + gprc0 + 192 + c_hi) + du_b * n3_b)
                rb0 = (0 * G + g64) * 256
                gn0_a += (tl.load(RC + rb0 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * du_a
                gn0_b += (tl.load(RC + rb0 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * du_b
                gn1_a += (tl.load(RC + rb0 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * du_a
                gn1_b += (tl.load(RC + rb0 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * du_b
                gn2_a += (tl.load(RC + rb0 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * du_a
                gn2_b += (tl.load(RC + rb0 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * du_b
                gn3_a += (tl.load(RC + rb0 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * du_a
                gn3_b += (tl.load(RC + rb0 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * du_b
            else:
                grc_acc += (
                    tl.where(c_offs == 0, gd0, 0.0) + tl.where(c_offs == 1, gd1, 0.0)
                    + tl.where(c_offs == 2, gd2, 0.0) + tl.where(c_offs == 3, gd3, 0.0)
                )
                wr0 = tl.load(RC + 0 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32) + dr0
                wr1 = tl.load(RC + 0 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32) + dr1
                wr2 = tl.load(RC + 0 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32) + dr2
                wr3 = tl.load(RC + 0 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32) + dr3
                gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

            if R == 3:
                c0 = _control_value(cf, 18, GATHER); c1 = _control_value(cf, 19, GATHER); c2 = _control_value(cf, 20, GATHER); c3 = _control_value(cf, 21, GATHER)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
                q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
                dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
                du_a = tl.load(DU_OUT + 1 * BT_D + db + c_offs).to(tl.float32)
                du_b = tl.load(DU_OUT + 1 * BT_D + db + c_hi).to(tl.float32)
                gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
                gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
                q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
                dctrl_v += (
                    tl.where(c_offs == 18, q * gv0 - q3_dot * u0, 0.0)
                    + tl.where(c_offs == 19, q * gv1 - q3_dot * u1, 0.0)
                    + tl.where(c_offs == 20, q * gv2 - q3_dot * u2, 0.0)
                    + tl.where(c_offs == 21, q * gv3 - q3_dot * u3, 0.0)
                )
                if CHANNEL_RC:
                    gprc1 = ((chunk64 * R + 1) * G + g64) * 256
                    if bt == bt_start:
                        tl.store(GPART_RC + gprc1 + 0 + c_offs, du_a * n0_a)
                        tl.store(GPART_RC + gprc1 + 0 + c_hi, du_b * n0_b)
                        tl.store(GPART_RC + gprc1 + 64 + c_offs, du_a * n1_a)
                        tl.store(GPART_RC + gprc1 + 64 + c_hi, du_b * n1_b)
                        tl.store(GPART_RC + gprc1 + 128 + c_offs, du_a * n2_a)
                        tl.store(GPART_RC + gprc1 + 128 + c_hi, du_b * n2_b)
                        tl.store(GPART_RC + gprc1 + 192 + c_offs, du_a * n3_a)
                        tl.store(GPART_RC + gprc1 + 192 + c_hi, du_b * n3_b)
                    else:
                        tl.store(GPART_RC + gprc1 + 0 + c_offs, tl.load(GPART_RC + gprc1 + 0 + c_offs) + du_a * n0_a)
                        tl.store(GPART_RC + gprc1 + 0 + c_hi, tl.load(GPART_RC + gprc1 + 0 + c_hi) + du_b * n0_b)
                        tl.store(GPART_RC + gprc1 + 64 + c_offs, tl.load(GPART_RC + gprc1 + 64 + c_offs) + du_a * n1_a)
                        tl.store(GPART_RC + gprc1 + 64 + c_hi, tl.load(GPART_RC + gprc1 + 64 + c_hi) + du_b * n1_b)
                        tl.store(GPART_RC + gprc1 + 128 + c_offs, tl.load(GPART_RC + gprc1 + 128 + c_offs) + du_a * n2_a)
                        tl.store(GPART_RC + gprc1 + 128 + c_hi, tl.load(GPART_RC + gprc1 + 128 + c_hi) + du_b * n2_b)
                        tl.store(GPART_RC + gprc1 + 192 + c_offs, tl.load(GPART_RC + gprc1 + 192 + c_offs) + du_a * n3_a)
                        tl.store(GPART_RC + gprc1 + 192 + c_hi, tl.load(GPART_RC + gprc1 + 192 + c_hi) + du_b * n3_b)
                    rb1 = (1 * G + g64) * 256
                    gn0_a += (tl.load(RC + rb1 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * du_a
                    gn0_b += (tl.load(RC + rb1 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * du_b
                    gn1_a += (tl.load(RC + rb1 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * du_a
                    gn1_b += (tl.load(RC + rb1 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * du_b
                    gn2_a += (tl.load(RC + rb1 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * du_a
                    gn2_b += (tl.load(RC + rb1 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * du_b
                    gn3_a += (tl.load(RC + rb1 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * du_a
                    gn3_b += (tl.load(RC + rb1 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * du_b
                else:
                    grc_acc += (
                        tl.where(c_offs == 4, gd0, 0.0) + tl.where(c_offs == 5, gd1, 0.0)
                        + tl.where(c_offs == 6, gd2, 0.0) + tl.where(c_offs == 7, gd3, 0.0)
                    )
                    wr0 = tl.load(RC + 1 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32) + dr0
                    wr1 = tl.load(RC + 1 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32) + dr1
                    wr2 = tl.load(RC + 1 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32) + dr2
                    wr3 = tl.load(RC + 1 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32) + dr3
                    gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                    gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                    gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                    gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

                c0 = _control_value(cf, 22, GATHER); c1 = _control_value(cf, 23, GATHER); c2 = _control_value(cf, 24, GATHER); c3 = _control_value(cf, 25, GATHER)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
                q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
                dr0 = q * u0; dr1 = q * u1; dr2 = q * u2; dr3 = q * u3
                du_a = tl.load(DU_OUT + 2 * BT_D + db + c_offs).to(tl.float32)
                du_b = tl.load(DU_OUT + 2 * BT_D + db + c_hi).to(tl.float32)
                gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
                gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
                q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
                dctrl_v += (
                    tl.where(c_offs == 22, q * gv0 - q3_dot * u0, 0.0)
                    + tl.where(c_offs == 23, q * gv1 - q3_dot * u1, 0.0)
                    + tl.where(c_offs == 24, q * gv2 - q3_dot * u2, 0.0)
                    + tl.where(c_offs == 25, q * gv3 - q3_dot * u3, 0.0)
                )
                if CHANNEL_RC:
                    gprc2 = ((chunk64 * R + 2) * G + g64) * 256
                    if bt == bt_start:
                        tl.store(GPART_RC + gprc2 + 0 + c_offs, du_a * n0_a)
                        tl.store(GPART_RC + gprc2 + 0 + c_hi, du_b * n0_b)
                        tl.store(GPART_RC + gprc2 + 64 + c_offs, du_a * n1_a)
                        tl.store(GPART_RC + gprc2 + 64 + c_hi, du_b * n1_b)
                        tl.store(GPART_RC + gprc2 + 128 + c_offs, du_a * n2_a)
                        tl.store(GPART_RC + gprc2 + 128 + c_hi, du_b * n2_b)
                        tl.store(GPART_RC + gprc2 + 192 + c_offs, du_a * n3_a)
                        tl.store(GPART_RC + gprc2 + 192 + c_hi, du_b * n3_b)
                    else:
                        tl.store(GPART_RC + gprc2 + 0 + c_offs, tl.load(GPART_RC + gprc2 + 0 + c_offs) + du_a * n0_a)
                        tl.store(GPART_RC + gprc2 + 0 + c_hi, tl.load(GPART_RC + gprc2 + 0 + c_hi) + du_b * n0_b)
                        tl.store(GPART_RC + gprc2 + 64 + c_offs, tl.load(GPART_RC + gprc2 + 64 + c_offs) + du_a * n1_a)
                        tl.store(GPART_RC + gprc2 + 64 + c_hi, tl.load(GPART_RC + gprc2 + 64 + c_hi) + du_b * n1_b)
                        tl.store(GPART_RC + gprc2 + 128 + c_offs, tl.load(GPART_RC + gprc2 + 128 + c_offs) + du_a * n2_a)
                        tl.store(GPART_RC + gprc2 + 128 + c_hi, tl.load(GPART_RC + gprc2 + 128 + c_hi) + du_b * n2_b)
                        tl.store(GPART_RC + gprc2 + 192 + c_offs, tl.load(GPART_RC + gprc2 + 192 + c_offs) + du_a * n3_a)
                        tl.store(GPART_RC + gprc2 + 192 + c_hi, tl.load(GPART_RC + gprc2 + 192 + c_hi) + du_b * n3_b)
                    rb2 = (2 * G + g64) * 256
                    gn0_a += (tl.load(RC + rb2 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * du_a
                    gn0_b += (tl.load(RC + rb2 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * du_b
                    gn1_a += (tl.load(RC + rb2 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * du_a
                    gn1_b += (tl.load(RC + rb2 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * du_b
                    gn2_a += (tl.load(RC + rb2 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * du_a
                    gn2_b += (tl.load(RC + rb2 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * du_b
                    gn3_a += (tl.load(RC + rb2 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * du_a
                    gn3_b += (tl.load(RC + rb2 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * du_b
                else:
                    grc_acc += (
                        tl.where(c_offs == 8, gd0, 0.0) + tl.where(c_offs == 9, gd1, 0.0)
                        + tl.where(c_offs == 10, gd2, 0.0) + tl.where(c_offs == 11, gd3, 0.0)
                    )
                    wr0 = tl.load(RC + 2 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32) + dr0
                    wr1 = tl.load(RC + 2 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32) + dr1
                    wr2 = tl.load(RC + 2 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32) + dr2
                    wr3 = tl.load(RC + 2 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32) + dr3
                    gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                    gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                    gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                    gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

            # Write-delta backward: gp0_acc gets unscaled gw_raw, dctrl_v gets gw_raw * (0.125 * inv^3)
            uw0 = _control_value(cf, 10, GATHER); inv_w0 = tl.rsqrt(0.25 + uw0 * uw0)
            uw1 = _control_value(cf, 11, GATHER); inv_w1 = tl.rsqrt(0.25 + uw1 * uw1)
            uw2 = _control_value(cf, 12, GATHER); inv_w2 = tl.rsqrt(0.25 + uw2 * uw2)
            uw3 = _control_value(cf, 13, GATHER); inv_w3 = tl.rsqrt(0.25 + uw3 * uw3)
            gw_raw0 = _dot64(gn0_a, gn0_b, y_a, y_b)
            gw_raw1 = _dot64(gn1_a, gn1_b, y_a, y_b)
            gw_raw2 = _dot64(gn2_a, gn2_b, y_a, y_b)
            gw_raw3 = _dot64(gn3_a, gn3_b, y_a, y_b)
            gp0_acc += (
                tl.where(c_offs == 10, gw_raw0, 0.0) + tl.where(c_offs == 11, gw_raw1, 0.0)
                + tl.where(c_offs == 12, gw_raw2, 0.0) + tl.where(c_offs == 13, gw_raw3, 0.0)
            )
            dctrl_v += (
                tl.where(c_offs == 10, gw_raw0 * (0.125 * inv_w0 * inv_w0 * inv_w0), 0.0)
                + tl.where(c_offs == 11, gw_raw1 * (0.125 * inv_w1 * inv_w1 * inv_w1), 0.0)
                + tl.where(c_offs == 12, gw_raw2 * (0.125 * inv_w2 * inv_w2 * inv_w2), 0.0)
                + tl.where(c_offs == 13, gw_raw3 * (0.125 * inv_w3 * inv_w3 * inv_w3), 0.0)
            )
            gy_a = gn0_a * w0 + gn1_a * w1 + gn2_a * w2 + gn3_a * w3
            gy_b = gn0_b * w0 + gn1_b * w1 + gn2_b * w2 + gn3_b * w3

            dctrl_v += (
                tl.where(c_offs == 6, _dot64(gn0_a, gn0_b, b0_a, b0_b) * dg0, 0.0)
                + tl.where(c_offs == 7, _dot64(gn1_a, gn1_b, b1_a, b1_b) * dg1, 0.0)
                + tl.where(c_offs == 8, _dot64(gn2_a, gn2_b, b2_a, b2_b) * dg2, 0.0)
                + tl.where(c_offs == 9, _dot64(gn3_a, gn3_b, b3_a, b3_b) * dg3, 0.0)
            )
            gn0_a *= gam0; gn0_b *= gam0
            gn1_a *= gam1; gn1_b *= gam1
            gn2_a *= gam2; gn2_b *= gam2
            gn3_a *= gam3; gn3_b *= gam3

            if not REVERSE_BF:
                b0_a, b0_b, b3_a, b3_b, gn0_a, gn0_b, gn3_a, gn3_b, gt4 = _rev_inv_cayley_wing_bwd_split(
                    t4, b0_a, b0_b, b3_a, b3_b, gn0_a, gn0_b, gn3_a, gn3_b
                )
                b1_a, b1_b, b2_a, b2_b, gn1_a, gn1_b, gn2_a, gn2_b, gt5 = _rev_inv_cayley_wing_bwd_split(
                    t5, b1_a, b1_b, b2_a, b2_b, gn1_a, gn1_b, gn2_a, gn2_b
                )
                b0_a, b0_b, b2_a, b2_b, gn0_a, gn0_b, gn2_a, gn2_b, gt2 = _rev_inv_cayley_wing_bwd_split(
                    t2, b0_a, b0_b, b2_a, b2_b, gn0_a, gn0_b, gn2_a, gn2_b
                )
                b1_a, b1_b, b3_a, b3_b, gn1_a, gn1_b, gn3_a, gn3_b, gt3 = _rev_inv_cayley_wing_bwd_split(
                    t3, b1_a, b1_b, b3_a, b3_b, gn1_a, gn1_b, gn3_a, gn3_b
                )
                b0_a, b0_b, b1_a, b1_b, gn0_a, gn0_b, gn1_a, gn1_b, gt0 = _rev_inv_cayley_wing_bwd_split(
                    t0, b0_a, b0_b, b1_a, b1_b, gn0_a, gn0_b, gn1_a, gn1_b
                )
                b2_a, b2_b, b3_a, b3_b, gn2_a, gn2_b, gn3_a, gn3_b, gt1 = _rev_inv_cayley_wing_bwd_split(
                    t1, b2_a, b2_b, b3_a, b3_b, gn2_a, gn2_b, gn3_a, gn3_b
                )
            else:
                b0_a, b0_b, b1_a, b1_b, gn0_a, gn0_b, gn1_a, gn1_b, gt0 = _rev_inv_cayley_wing_bwd_split(
                    t0, b0_a, b0_b, b1_a, b1_b, gn0_a, gn0_b, gn1_a, gn1_b
                )
                b2_a, b2_b, b3_a, b3_b, gn2_a, gn2_b, gn3_a, gn3_b, gt1 = _rev_inv_cayley_wing_bwd_split(
                    t1, b2_a, b2_b, b3_a, b3_b, gn2_a, gn2_b, gn3_a, gn3_b
                )
                b0_a, b0_b, b2_a, b2_b, gn0_a, gn0_b, gn2_a, gn2_b, gt2 = _rev_inv_cayley_wing_bwd_split(
                    t2, b0_a, b0_b, b2_a, b2_b, gn0_a, gn0_b, gn2_a, gn2_b
                )
                b1_a, b1_b, b3_a, b3_b, gn1_a, gn1_b, gn3_a, gn3_b, gt3 = _rev_inv_cayley_wing_bwd_split(
                    t3, b1_a, b1_b, b3_a, b3_b, gn1_a, gn1_b, gn3_a, gn3_b
                )
                b0_a, b0_b, b3_a, b3_b, gn0_a, gn0_b, gn3_a, gn3_b, gt4 = _rev_inv_cayley_wing_bwd_split(
                    t4, b0_a, b0_b, b3_a, b3_b, gn0_a, gn0_b, gn3_a, gn3_b
                )
                b1_a, b1_b, b2_a, b2_b, gn1_a, gn1_b, gn2_a, gn2_b, gt5 = _rev_inv_cayley_wing_bwd_split(
                    t5, b1_a, b1_b, b2_a, b2_b, gn1_a, gn1_b, gn2_a, gn2_b
                )

            dctrl_v += (
                tl.where(c_offs == 0, gt0, 0.0) + tl.where(c_offs == 1, gt1, 0.0)
                + tl.where(c_offs == 2, gt2, 0.0) + tl.where(c_offs == 3, gt3, 0.0)
                + tl.where(c_offs == 4, gt4, 0.0) + tl.where(c_offs == 5, gt5, 0.0)
            )
            gp0_acc += tl.where(c_offs < 10, dctrl_v, 0.0)
            tl.store(DCTRL_SEM + cb + c_offs, dctrl_v, mask=c_mask)

            # Recompute register dot-products right here after reverse Cayley (`0` extra HBM loads!)
            s2 = s_in * s_in
            ey = _dot64(y_a, y_b, y_a, y_b) * (1.0 / 64.0)
            inv_y = tl.rsqrt(ey + 1e-3)
            yh_a = y_a * inv_y
            yh_b = y_b * inv_y
            e0 = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            e1 = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            e2 = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            e3 = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            denom1 = ey + s2 + 1e-6

            gwg0 += (_dot64(xh0_a, xh0_b, yh_a, yh_b) * (1.0 / 64.0)) * dctrl_v
            gwg1 += (_dot64(xh1_a, xh1_b, yh_a, yh_b) * (1.0 / 64.0)) * dctrl_v
            gwg2 += (_dot64(xh2_a, xh2_b, yh_a, yh_b) * (1.0 / 64.0)) * dctrl_v
            gwg3 += (_dot64(xh3_a, xh3_b, yh_a, yh_b) * (1.0 / 64.0)) * dctrl_v
            gwg4 += ((e0 - 1.0) / (e0 + 1.0)) * dctrl_v
            gwg5 += ((e1 - 1.0) / (e1 + 1.0)) * dctrl_v
            gwg6 += ((e2 - 1.0) / (e2 + 1.0)) * dctrl_v
            gwg7 += ((e3 - 1.0) / (e3 + 1.0)) * dctrl_v
            if USE_GRAM:
                gwg8 += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * dctrl_v
                gwg9 += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * dctrl_v
                gwg10 += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
                gwg11 += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * dctrl_v
                gwg12 += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
                gwg13 += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
            gwg_gr += ((ey - s2) / denom1) * dctrl_v

            gm0 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 0 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
            gm1 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 1 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
            gm2 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 2 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
            gm3 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 3 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)

            rc0 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 4 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * ((4.0 / 64.0) / ((e0 + 1.0) * (e0 + 1.0)))
            rc1 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 5 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * ((4.0 / 64.0) / ((e1 + 1.0) * (e1 + 1.0)))
            rc2 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 6 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * ((4.0 / 64.0) / ((e2 + 1.0) * (e2 + 1.0)))
            rc3 = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 7 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * ((4.0 / 64.0) / ((e3 + 1.0) * (e3 + 1.0)))
            gh0_a = gm0 * yh_a + rc0 * xh0_a; gh0_b = gm0 * yh_b + rc0 * xh0_b
            gh1_a = gm1 * yh_a + rc1 * xh1_a; gh1_b = gm1 * yh_b + rc1 * xh1_b
            gh2_a = gm2 * yh_a + rc2 * xh2_a; gh2_b = gm2 * yh_b + rc2 * xh2_b
            gh3_a = gm3 * yh_a + rc3 * xh3_a; gh3_b = gm3 * yh_b + rc3 * xh3_b

            if USE_GRAM:
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh1_a; gh0_b += sg * xh1_b; gh1_a += sg * xh0_a; gh1_b += sg * xh0_b
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh2_a; gh0_b += sg * xh2_b; gh2_a += sg * xh0_a; gh2_b += sg * xh0_b
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh3_a; gh0_b += sg * xh3_b; gh3_a += sg * xh0_a; gh3_b += sg * xh0_b
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh1_a += sg * xh2_a; gh1_b += sg * xh2_b; gh2_a += sg * xh1_a; gh2_b += sg * xh1_b
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh1_a += sg * xh3_a; gh1_b += sg * xh3_b; gh3_a += sg * xh1_a; gh3_b += sg * xh1_b
                sg = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0) * (1.0 / 64.0)
                gh2_a += sg * xh3_a; gh2_b += sg * xh3_b; gh3_a += sg * xh2_a; gh3_b += sg * xh2_b

            gyh_a = gm0 * xh0_a + gm1 * xh1_a + gm2 * xh2_a + gm3 * xh3_a
            gyh_b = gm0 * xh0_b + gm1 * xh1_b + gm2 * xh2_b + gm3 * xh3_b
            dot_y = _dot64(gyh_a, gyh_b, yh_a, yh_b) * (1.0 / 64.0)
            gy_geo_a = inv_y * (gyh_a - dot_y * yh_a)
            gy_geo_b = inv_y * (gyh_b - dot_y * yh_b)

            gf_gr = tl.sum(dctrl_v * tl.load(W_GEO + wg_b + GREL_IDX * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32), axis=0)
            inv_d1_sq = 1.0 / (denom1 * denom1)
            c_y = gf_gr * ((4.0 * s2 + 2e-6) * (1.0 / 64.0) * inv_d1_sq)
            gy_a += gy_geo_a + c_y * y_a
            gy_b += gy_geo_b + c_y * y_b
            dsc_extra = gf_gr * (-2.0 * s_in * (2.0 * ey + 1e-6) * inv_d1_sq)
            tl.store(DY + db + c_offs, gy_a.to(DY.dtype.element_ty))
            tl.store(DY + db + c_hi, gy_b.to(DY.dtype.element_ty))

            dsc_in = (
                _dot64(gn0_a, gn0_b, xh0_a, xh0_b)
                + _dot64(gn1_a, gn1_b, xh1_a, xh1_b)
                + _dot64(gn2_a, gn2_b, xh2_a, xh2_b)
                + _dot64(gn3_a, gn3_b, xh3_a, xh3_b)
                + dsc_extra
            )
            tl.store(DSC_IN + bg, dsc_in)
            tl.store(DXH_IN + xb + 0 + c_offs, _to_bf16(s_in * gn0_a + gh0_a), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 0 + c_hi, _to_bf16(s_in * gn0_b + gh0_b), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 64 + c_offs, _to_bf16(s_in * gn1_a + gh1_a), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 64 + c_hi, _to_bf16(s_in * gn1_b + gh1_b), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 128 + c_offs, _to_bf16(s_in * gn2_a + gh2_a), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 128 + c_hi, _to_bf16(s_in * gn2_b + gh2_b), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 192 + c_offs, _to_bf16(s_in * gn3_a + gh3_a), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 192 + c_hi, _to_bf16(s_in * gn3_b + gh3_b), eviction_policy="evict_first")

        gb = (chunk64 * G + g64) * (GPART_ROWS * 32)
        tl.store(GPART + gb + 0 * 32 + c_offs, gp0_acc)
        if not CHANNEL_RC:
            tl.store(GPART + gb + 1 * 32 + c_offs, grc_acc)
        tl.store(GPART + gb + 2 * 32 + c_offs, gwg0)
        tl.store(GPART + gb + 3 * 32 + c_offs, gwg1)
        tl.store(GPART + gb + 4 * 32 + c_offs, gwg2)
        tl.store(GPART + gb + 5 * 32 + c_offs, gwg3)
        tl.store(GPART + gb + 6 * 32 + c_offs, gwg4)
        tl.store(GPART + gb + 7 * 32 + c_offs, gwg5)
        tl.store(GPART + gb + 8 * 32 + c_offs, gwg6)
        tl.store(GPART + gb + 9 * 32 + c_offs, gwg7)
        if USE_GRAM:
            tl.store(GPART + gb + 10 * 32 + c_offs, gwg8)
            tl.store(GPART + gb + 11 * 32 + c_offs, gwg9)
            tl.store(GPART + gb + 12 * 32 + c_offs, gwg10)
            tl.store(GPART + gb + 13 * 32 + c_offs, gwg11)
            tl.store(GPART + gb + 14 * 32 + c_offs, gwg12)
            tl.store(GPART + gb + 15 * 32 + c_offs, gwg13)
        tl.store(GPART + gb + (2 + GREL_IDX) * 32 + c_offs, gwg_gr)

    # ------------------------------------------------------------------
    # torch.library.custom_op Registrations (torch.compile fullgraph=True)
    # ------------------------------------------------------------------
    if not hasattr(getattr(torch.ops, "clean_clb_v23_opt", None), "s4_seed"):
        @torch.library.custom_op("clean_clb_v23_opt::s4_seed", mutates_args=())
        def _op_v17_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            xh = torch.empty((BT, g, 4, 64), device=x0c.device, dtype=torch.bfloat16)
            sc = torch.empty((BT, g), device=x0c.device, dtype=torch.float32)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v17_seed_fwd_kernel[(g, n_chunks)](x0c, xh, sc, BT, G=g, CHUNK_T=chunk_t, num_warps=1)
            return xh, sc

        @_op_v17_seed.register_fake
        def _op_v17_seed_fake(x0: torch.Tensor, g: int):
            B, T, _ = x0.shape
            return (
                x0.new_empty((B * T, g, 4, 64), dtype=torch.bfloat16),
                x0.new_empty((B * T, g), dtype=torch.float32),
            )

        @torch.library.custom_op("clean_clb_v23_opt::s4_seed_bwd", mutates_args=())
        def _op_v17_seed_bwd(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int) -> torch.Tensor:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            dx0 = torch.empty_like(x0c)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v17_seed_bwd_kernel[(g, n_chunks)](
                x0c, dxh.contiguous(), dsc.contiguous(), dx0, BT, G=g, CHUNK_T=chunk_t, num_warps=1,
            )
            return dx0

        @_op_v17_seed_bwd.register_fake
        def _op_v17_seed_bwd_fake(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int):
            return torch.empty_like(x0)

        def _v17_seed_setup(ctx, inputs, output):
            x0, g = inputs
            ctx.save_for_backward(x0)
            ctx.g = g

        def _v17_seed_bwd_hook(ctx, dxh, dsc):
            (x0,) = ctx.saved_tensors
            BT = x0.shape[0] * x0.shape[1]
            dxh = torch.zeros((BT, ctx.g, 4, 64), device=x0.device, dtype=torch.bfloat16) if dxh is None else dxh
            dsc = torch.zeros((BT, ctx.g), device=x0.device, dtype=torch.float32) if dsc is None else dsc
            return torch.ops.clean_clb_v23_opt.s4_seed_bwd(x0, dxh, dsc, ctx.g), None

        _op_v17_seed.register_autograd(_v17_seed_bwd_hook, setup_context=_v17_seed_setup)

    if not hasattr(getattr(torch.ops, "clean_clb_v23_opt", None), "s4_step"):
        @torch.library.custom_op("clean_clb_v23_opt::s4_step", mutates_args=())
        def _op_v17_step(
            xh_in: torch.Tensor, sc_in: torch.Tensor, y: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool,
            use_gram: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y.shape
            BT = B * T
            R = rc.shape[0]
            channel_rc = rc.ndim == 4
            f_dim = 15 if use_gram else 9
            c_dim = 14 + 4 * R
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            yc = y.contiguous()
            xh_o = torch.empty((BT, G, 4, Dh), device=yc.device, dtype=torch.bfloat16)
            sc_o = torch.empty((BT, G), device=yc.device, dtype=torch.float32)
            u_o = torch.empty((R, B, T, G * Dh), device=yc.device, dtype=yc.dtype)

            use_gather = os.environ.get("CLB_GATHER", "1") != "0"
            fwd_max_c = int(os.environ.get("CLB_FWD_CHUNK_T", "32"))
            chunk_t, n_chunks = _pick_chunk(BT, G, max_c=fwd_max_c)
            _v17_step_fwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), yc,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                xh_o, sc_o, u_o,
                BT, BT * G * Dh,
                G=G, R=R, F_DIM=f_dim, C_DIM=c_dim, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp),
                USE_GRAM=bool(use_gram), CHANNEL_RC=bool(channel_rc), GATHER=bool(use_gather),
                num_warps=1,
            )
            return xh_o, sc_o, u_o

        @_op_v17_step.register_fake
        def _op_v17_step_fake(
            xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem,
            eps_pos: float, eps_neg: float, reverse_bf: bool,
            use_gram: bool,
        ):
            B, T, G, Dh = y.shape
            R = rc.shape[0]
            return (
                y.new_empty((B * T, G, 4, Dh), dtype=torch.bfloat16),
                y.new_empty((B * T, G), dtype=torch.float32),
                y.new_empty((R, B, T, G * Dh)),
            )

        @torch.library.custom_op("clean_clb_v23_opt::s4_step_bwd", mutates_args=())
        def _op_v17_step_bwd(
            xh_in: torch.Tensor, sc_in: torch.Tensor, y: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            dxh_out: torch.Tensor, dsc_out: torch.Tensor, du_out: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool,
            use_gram: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y.shape
            BT = B * T
            R = rc.shape[0]
            channel_rc = rc.ndim == 4
            f_dim = 15 if use_gram else 9
            c_dim = 14 + 4 * R
            gpart_rows = 2 + f_dim
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            yc = y.contiguous()
            dxh_in = torch.empty((BT, G, 4, Dh), device=yc.device, dtype=torch.bfloat16)
            dsc_in = torch.empty((BT, G), device=yc.device, dtype=torch.float32)
            dy = torch.empty_like(yc)
            dctrl = torch.empty((B, T, G, c_dim), device=yc.device, dtype=torch.float32)
            use_gather = os.environ.get("CLB_GATHER", "1") != "0"
            bwd_max_c = int(os.environ.get("CLB_BWD_CHUNK_T", "16"))
            chunk_t, n_chunks = _pick_chunk(BT, G, max_c=bwd_max_c)
            gpart = torch.empty((n_chunks, G, gpart_rows, 32), device=yc.device, dtype=torch.float32)
            if channel_rc:
                gpart_rc = torch.empty((n_chunks, R, G, 4, Dh), device=yc.device, dtype=torch.float32)
            else:
                gpart_rc = torch.empty((1,), device=yc.device, dtype=torch.float32)

            _v17_step_bwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), yc,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                dxh_out.contiguous(), dsc_out.contiguous(), du_out.contiguous(),
                dxh_in, dsc_in, dy, dctrl, gpart, gpart_rc,
                BT, BT * G * Dh,
                G=G, R=R, F_DIM=f_dim, C_DIM=c_dim,
                GPART_ROWS=gpart_rows, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp),
                USE_GRAM=bool(use_gram), CHANNEL_RC=bool(channel_rc), GATHER=bool(use_gather),
                num_warps=1,
            )
            gsum = gpart.sum(dim=0)
            dp0 = gsum[:, 0, :14].to(p0.dtype).contiguous()
            if channel_rc:
                drc = gpart_rc.sum(dim=0).to(rc.dtype).contiguous()
            else:
                drc = gsum[:, 1, : 4 * R].view(G, R, 4).transpose(0, 1).to(rc.dtype).contiguous()
            dwg = gsum[:, 2 : 2 + f_dim, :c_dim].to(w_geo.dtype).contiguous()
            return dxh_in, dsc_in, dy, dp0, drc, dwg, dctrl

        @_op_v17_step_bwd.register_fake
        def _op_v17_step_bwd_fake(
            xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem,
            dxh_out, dsc_out, du_out,
            eps_pos: float, eps_neg: float, reverse_bf: bool,
            use_gram: bool,
        ):
            return (
                torch.empty_like(xh_in), torch.empty_like(sc_in),
                torch.empty_like(y), torch.empty_like(p0),
                torch.empty_like(rc), torch.empty_like(w_geo),
                torch.empty_like(ctrl_sem),
            )

        def _v17_step_setup(ctx, inputs, output):
            xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem, eps_pos, eps_neg, reverse_bf, use_gram = inputs
            ctx.save_for_backward(xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem)
            ctx.meta = (eps_pos, eps_neg, reverse_bf, use_gram)

        def _v17_step_bwd_hook(ctx, dxh_out, dsc_out, du_out):
            xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem = ctx.saved_tensors
            B, T, G, Dh = y.shape
            R = rc.shape[0]
            eps_pos, eps_neg, reverse_bf, use_gram = ctx.meta
            dxh_out = torch.zeros((B * T, G, 4, Dh), device=y.device, dtype=torch.bfloat16) if dxh_out is None else dxh_out
            dsc_out = torch.zeros((B * T, G), device=y.device, dtype=torch.float32) if dsc_out is None else dsc_out
            du_out = torch.zeros((R, B, T, G * Dh), device=y.device, dtype=y.dtype) if du_out is None else du_out
            dxh_in, dsc_in, dy, dp0, drc, dwg, dctrl = torch.ops.clean_clb_v23_opt.s4_step_bwd(
                xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem,
                dxh_out, dsc_out, du_out,
                eps_pos, eps_neg, reverse_bf, use_gram,
            )
            return dxh_in, dsc_in, dy, dp0, drc, dwg, dctrl, None, None, None, None

        _op_v17_step.register_autograd(_v17_step_bwd_hook, setup_context=_v17_step_setup)


def triton_v23_opt_seed(x0: torch.Tensor, g: int):
    return torch.ops.clean_clb_v23_opt.s4_seed(x0, int(g))


def triton_v23_opt_step(
    xh_in: torch.Tensor, sc_in: torch.Tensor, y: torch.Tensor,
    p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
    eps_pos: float, eps_neg: float, reverse_bf: bool,
    use_gram: bool = True,
):
    return torch.ops.clean_clb_v23_opt.s4_step(
        xh_in, sc_in, y, p0, rc, w_geo, ctrl_sem,
        float(eps_pos), float(eps_neg), bool(reverse_bf),
        bool(use_gram),
    )
