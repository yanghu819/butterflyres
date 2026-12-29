"""Clean-CLB v13 Single-Warp Scale-Free Triton Kernels (S=4, Dh=64, W in {1,2}, R in {1,3}).

100% self-contained, zero cross-plugin imports, fullgraph=True compatible `torch.library.custom_op`:
  1. `s4_v13_seed`: 0-param x0 [B,T,D] (bf16) -> (xh [BT,G,4,64] bf16, sc [BT,G] fp32), exact unit-RMS bwd.
  2. `s4_v13_step`: (xh_in bf16, sc_in fp32, y1, y2, p0 fp32, rc fp32 [R,G,4], w_geo fp32 [G,14+W,C], ctrl_sem fp32)
     -> (xh_out bf16, sc_out fp32, u_out [R,B,T,D] bf16, r_out [B,T,G,4] bf16).
     NOTE: `xh` and `dxh` MUST be `bfloat16` (NOT `float16`!) so 524k-token backward gradients (~1e-6)
     keep full FP32 exponent range without fp16 subnormal truncation to zero!
     - `14 + W` pure scale-free invariants: [m(4), r_cay(4), g_ij(6), g_rel_1[, g_rel_2]] with ZERO S_REF and
       exact zero gradient at XSA-BOS y=0 (`g_rel_k = (e_yk - s_in^2) / (e_yk + s_in^2 + 1e-6)`).
     - Sharper group-slice floor `Y_GEO_EPS = 1e-3` (RMS floor 0.0316, Jacobian <= 31.6) & encoder `Y_ENC_EPS = 1e-4`.
     - `w_lock_mode`:
         * 0 ("v7_linear"): unshackled drift-bounded `w_k = p0_wk + ctrl_wk` (p0_wk pre-mapped in (0.5, 1.5))
           and linear centered `dr_r = center(ctrl_dr)`.
         * 1 ("wide_zero_cross"): C^2 asymmetric zero-crossing `w_k = gamma(p0_wk + ctrl_wk; 1.75, 1.25) in (-0.25, 2.75)`
           and wide centered `dr_r = center(phi_1.25(center(ctrl_dr)))`.
     - Direct fp32 backward saving (xh_in, sc_in): zero reversible BF16 subtraction drift, native scalar `[R,G,4]`
       `R_c_next`, single 128B-aligned `GPART [n_chunks, G, 18, 32]`.
  3. `fast_inv_rms_y`: fused single-pass Triton helper for zero-copy RMSNorm linearity.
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

RC_CAP = 1.0
DR_CAP_WIDE = 1.25
W_WIDE_POS = 1.75
W_WIDE_NEG = 1.25
Y_ENC_EPS = 1e-4
Y_GEO_EPS = 1e-3
G_REL_EPS = 1e-6


def can_use_v13_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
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


def _pick_chunk(bt: int, g: int = 1, max_c: int = 16) -> tuple[int, int]:
    for c in (16, 8, 4, 1):
        if c <= max_c and bt >= c and ((bt + c - 1) // c) * max(1, g) >= 4096:
            return c, (bt + c - 1) // c
    for c in (16, 8, 4, 1):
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


def ref_v13_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = x0.shape
    Dh = D // g
    acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    xg = x0.reshape(B * T, g, Dh).to(acc_dt)
    inv = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + 1e-6)
    sc = (1.0 / inv).squeeze(-1)  # [BT, G]
    xh = (xg * inv).unsqueeze(-2).expand(B * T, g, 4, Dh).contiguous()
    return xh, sc


def ref_v13_step(
    xh_in: torch.Tensor,
    sc_in: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    p0: torch.Tensor,
    rc: torch.Tensor,
    w_geo: torch.Tensor,
    ctrl_sem: torch.Tensor,
    eps_pos: float,
    eps_neg: float,
    reverse_bf: bool,
    write_ports: int,
    w_lock_mode: int,
):
    """Exact FP32/FP64 reference matching `_v13_step_fwd_kernel` op-for-op."""
    dt = y1.dtype
    acc_dt = torch.float64 if (xh_in.dtype == torch.float64 or y1.dtype == torch.float64) else torch.float32
    B, T, G, Dh = y1.shape
    BT = B * T
    R = rc.shape[0]
    W = int(write_ports)
    WLM = int(w_lock_mode)

    xh = xh_in.reshape(B, T, G, 4, Dh).to(acc_dt)
    sc = sc_in.reshape(B, T, G).to(acc_dt)
    y1f = y1.to(acc_dt)
    y2f = y2.to(acc_dt) if W == 2 else None
    y_tot = (y1f + y2f) if W == 2 else y1f

    # 14 + W pure scale-free invariants: [m(4), r_cay(4), g_ij(6), g_rel_1[, g_rel_2]]
    inv_y = torch.rsqrt(y_tot.square().mean(dim=-1, keepdim=True) + Y_GEO_EPS)
    y_hat = y_tot * inv_y
    m = (xh * y_hat.unsqueeze(-2)).mean(dim=-1)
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
    s2 = sc * sc
    ey1 = y1f.square().mean(dim=-1)
    g_rel_1 = ((ey1 - s2) / (ey1 + s2 + G_REL_EPS)).unsqueeze(-1)
    if W == 2:
        ey2 = y2f.square().mean(dim=-1)
        g_rel_2 = ((ey2 - s2) / (ey2 + s2 + G_REL_EPS)).unsqueeze(-1)
        feat = torch.cat((m, r_cay, gram, g_rel_1, g_rel_2), dim=-1)
    else:
        feat = torch.cat((m, r_cay, gram, g_rel_1), dim=-1)

    ctrl = ctrl_sem.to(acc_dt) + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    p0_f = p0.to(acc_dt)[None, None, :, :]
    raw_t = p0_f[..., 0:6] + ctrl[..., 0:6]
    u_g = p0_f[..., 6:10] + ctrl[..., 6:10]
    if WLM == 0:
        w1 = p0_f[..., 10:14] + ctrl[..., 10:14]
    else:
        w1 = carry_gamma_ref(p0_f[..., 10:14] + ctrl[..., 10:14], W_WIDE_POS, W_WIDE_NEG)

    x_full = xh * sc.unsqueeze(-1).unsqueeze(-1)
    b = cayley_so4_ref(x_full, raw_t, reverse=reverse_bf)
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    n = gam.unsqueeze(-1) * b + w1.unsqueeze(-1) * y1f.unsqueeze(-2)
    if W == 2:
        if WLM == 0:
            w2 = p0_f[..., 14:18] + ctrl[..., 14:18]
        else:
            w2 = carry_gamma_ref(p0_f[..., 14:18] + ctrl[..., 14:18], W_WIDE_POS, W_WIDE_NEG)
        n = n + w2.unsqueeze(-1) * y2f.unsqueeze(-2)

    inv_o = torch.rsqrt(n.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
    sc_out = (1.0 / inv_o).reshape(BT, G)
    xh_out = (n * inv_o).reshape(BT, G, 4, Dh)

    with torch.no_grad():
        e_o = n.detach().float().square().sum(dim=-1)
        em = e_o.mean(dim=-1, keepdim=True) + 1e-8
        r_out = ((e_o - em) / (e_o + em)).to(dt)

    rc_f = rc.to(acc_dt)  # [R, G, 4]
    dr_off = 10 + 4 * W
    u_list = []
    for ri in range(R):
        c_r = ctrl[..., dr_off + 4 * ri : dr_off + 4 * ri + 4]
        c_rc = c_r - c_r.mean(dim=-1, keepdim=True)
        if WLM == 0:
            dr_r = c_rc
        else:
            a_r = phi_rat_ref(c_rc, DR_CAP_WIDE)
            dr_r = a_r - a_r.mean(dim=-1, keepdim=True)
        w_r = rc_f[ri][None, None, :, :] + dr_r
        u_ri = (w_r.unsqueeze(-1) * n).sum(dim=-2).reshape(B, T, G * Dh)
        u_list.append(u_ri.to(dt))
    u_out = torch.stack(u_list, dim=0)  # [R, B, T, D]
    return xh_out, sc_out, u_out, r_out


# ------------------------------------------------------------------
# Fused Auxiliary Triton Kernel: fast_inv_rms_y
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
        and y.shape[-1] <= 8192
        and not torch.compiler.is_compiling()
        and not isinstance(y, FakeTensor)
        and y.device.type != "meta"
        and _len_torch_dispatch_stack() == 0
    ):
        return _FastInvRMSFn.apply(y, eps)
    yf = y.float()
    return torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + eps)


# ------------------------------------------------------------------
# Single-Warp Triton Kernels: Seed + Scale-Free Direct Step (S=4)
# ------------------------------------------------------------------
if HAS_TRITON:
    @triton.jit
    def _to_bf16(val):
        return val.to(tl.bfloat16)

    @triton.jit
    def _phi_rat_fwd_deriv(u, C: tl.constexpr):
        q = tl.rsqrt(C * C + u * u)
        cq = C * q
        return u * cq, cq * cq * cq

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
    def _v13_seed_fwd_kernel(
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
    def _v13_seed_bwd_kernel(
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
    def _v13_step_fwd_kernel(
        XH_IN, SC_IN, Y1, Y2,
        P0, RC, W_GEO, CTRL_SEM,
        XH_OUT, SC_OUT, U_OUT, R_OUT,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, P0_DIM: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr, W_LOCK_MODE: tl.constexpr,
    ):
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        c_offs = tl.arange(0, 32)
        c_mask = c_offs < C_DIM
        pb = g64 * P0_DIM
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4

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
        if W == 2:
            p0_14 = tl.load(P0 + pb + 14, eviction_policy="evict_last").to(tl.float32)
            p0_15 = tl.load(P0 + pb + 15, eviction_policy="evict_last").to(tl.float32)
            p0_16 = tl.load(P0 + pb + 16, eviction_policy="evict_last").to(tl.float32)
            p0_17 = tl.load(P0 + pb + 17, eviction_policy="evict_last").to(tl.float32)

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
        wg8 = tl.load(W_GEO + wg_b + 8 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg9 = tl.load(W_GEO + wg_b + 9 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg10 = tl.load(W_GEO + wg_b + 10 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg11 = tl.load(W_GEO + wg_b + 11 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg12 = tl.load(W_GEO + wg_b + 12 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg13 = tl.load(W_GEO + wg_b + 13 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        wg14 = tl.load(W_GEO + wg_b + 14 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        if W == 2:
            wg15 = tl.load(W_GEO + wg_b + 15 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * 256
            db = bg * 64
            cb = bg * C_DIM

            s_in = tl.load(SC_IN + bg).to(tl.float32)
            xh0 = tl.load(XH_IN + xb + 0 + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(XH_IN + xb + 64 + d, eviction_policy="evict_first").to(tl.float32)
            xh2 = tl.load(XH_IN + xb + 128 + d, eviction_policy="evict_first").to(tl.float32)
            xh3 = tl.load(XH_IN + xb + 192 + d, eviction_policy="evict_first").to(tl.float32)
            y1 = tl.load(Y1 + db + d).to(tl.float32)
            if W == 2:
                y2 = tl.load(Y2 + db + d).to(tl.float32)
                yt = y1 + y2
            else:
                yt = y1

            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            inv_y = tl.rsqrt(tl.sum(yt * yt, axis=0) * (1.0 / 64.0) + 1e-3)
            y_hat = yt * inv_y
            cf += (tl.sum(xh0 * y_hat, axis=0) * (1.0 / 64.0)) * wg0
            cf += (tl.sum(xh1 * y_hat, axis=0) * (1.0 / 64.0)) * wg1
            cf += (tl.sum(xh2 * y_hat, axis=0) * (1.0 / 64.0)) * wg2
            cf += (tl.sum(xh3 * y_hat, axis=0) * (1.0 / 64.0)) * wg3
            e0 = tl.sum(xh0 * xh0, axis=0) * (1.0 / 64.0)
            e1 = tl.sum(xh1 * xh1, axis=0) * (1.0 / 64.0)
            e2 = tl.sum(xh2 * xh2, axis=0) * (1.0 / 64.0)
            e3 = tl.sum(xh3 * xh3, axis=0) * (1.0 / 64.0)
            cf += ((e0 - 1.0) / (e0 + 1.0)) * wg4
            cf += ((e1 - 1.0) / (e1 + 1.0)) * wg5
            cf += ((e2 - 1.0) / (e2 + 1.0)) * wg6
            cf += ((e3 - 1.0) / (e3 + 1.0)) * wg7
            cf += (tl.sum(xh0 * xh1, axis=0) * (1.0 / 64.0)) * wg8
            cf += (tl.sum(xh0 * xh2, axis=0) * (1.0 / 64.0)) * wg9
            cf += (tl.sum(xh0 * xh3, axis=0) * (1.0 / 64.0)) * wg10
            cf += (tl.sum(xh1 * xh2, axis=0) * (1.0 / 64.0)) * wg11
            cf += (tl.sum(xh1 * xh3, axis=0) * (1.0 / 64.0)) * wg12
            cf += (tl.sum(xh2 * xh3, axis=0) * (1.0 / 64.0)) * wg13

            s2 = s_in * s_in
            ey1 = tl.sum(y1 * y1, axis=0) * (1.0 / 64.0)
            cf += ((ey1 - s2) / (ey1 + s2 + 1e-6)) * wg14
            if W == 2:
                ey2 = tl.sum(y2 * y2, axis=0) * (1.0 / 64.0)
                cf += ((ey2 - s2) / (ey2 + s2 + 1e-6)) * wg15

            x0 = xh0 * s_in; x1 = xh1 * s_in; x2 = xh2 * s_in; x3 = xh3 * s_in
            t0 = p0_0 + tl.sum(tl.where(c_offs == 0, cf, 0.0), axis=0)
            t1 = p0_1 + tl.sum(tl.where(c_offs == 1, cf, 0.0), axis=0)
            t2 = p0_2 + tl.sum(tl.where(c_offs == 2, cf, 0.0), axis=0)
            t3 = p0_3 + tl.sum(tl.where(c_offs == 3, cf, 0.0), axis=0)
            t4 = p0_4 + tl.sum(tl.where(c_offs == 4, cf, 0.0), axis=0)
            t5 = p0_5 + tl.sum(tl.where(c_offs == 5, cf, 0.0), axis=0)
            if not REVERSE_BF:
                x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)
                x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
            else:
                x0, x3 = _cayley_wing_fwd(t4, x0, x3); x1, x2 = _cayley_wing_fwd(t5, x1, x2)
                x0, x2 = _cayley_wing_fwd(t2, x0, x2); x1, x3 = _cayley_wing_fwd(t3, x1, x3)
                x0, x1 = _cayley_wing_fwd(t0, x0, x1); x2, x3 = _cayley_wing_fwd(t1, x2, x3)

            gam0, _ = _carry_gamma_fwd_deriv(p0_6 + tl.sum(tl.where(c_offs == 6, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, _ = _carry_gamma_fwd_deriv(p0_7 + tl.sum(tl.where(c_offs == 7, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, _ = _carry_gamma_fwd_deriv(p0_8 + tl.sum(tl.where(c_offs == 8, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, _ = _carry_gamma_fwd_deriv(p0_9 + tl.sum(tl.where(c_offs == 9, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)

            uw1_0 = p0_10 + tl.sum(tl.where(c_offs == 10, cf, 0.0), axis=0)
            uw1_1 = p0_11 + tl.sum(tl.where(c_offs == 11, cf, 0.0), axis=0)
            uw1_2 = p0_12 + tl.sum(tl.where(c_offs == 12, cf, 0.0), axis=0)
            uw1_3 = p0_13 + tl.sum(tl.where(c_offs == 13, cf, 0.0), axis=0)
            if W_LOCK_MODE == 0:
                w1_0 = uw1_0; w1_1 = uw1_1; w1_2 = uw1_2; w1_3 = uw1_3
            else:
                w1_0, _ = _carry_gamma_fwd_deriv(uw1_0, 1.75, 1.25, True)
                w1_1, _ = _carry_gamma_fwd_deriv(uw1_1, 1.75, 1.25, True)
                w1_2, _ = _carry_gamma_fwd_deriv(uw1_2, 1.75, 1.25, True)
                w1_3, _ = _carry_gamma_fwd_deriv(uw1_3, 1.75, 1.25, True)
            n0 = x0 * gam0 + w1_0 * y1
            n1 = x1 * gam1 + w1_1 * y1
            n2 = x2 * gam2 + w1_2 * y1
            n3 = x3 * gam3 + w1_3 * y1
            if W == 2:
                uw2_0 = p0_14 + tl.sum(tl.where(c_offs == 14, cf, 0.0), axis=0)
                uw2_1 = p0_15 + tl.sum(tl.where(c_offs == 15, cf, 0.0), axis=0)
                uw2_2 = p0_16 + tl.sum(tl.where(c_offs == 16, cf, 0.0), axis=0)
                uw2_3 = p0_17 + tl.sum(tl.where(c_offs == 17, cf, 0.0), axis=0)
                if W_LOCK_MODE == 0:
                    w2_0 = uw2_0; w2_1 = uw2_1; w2_2 = uw2_2; w2_3 = uw2_3
                else:
                    w2_0, _ = _carry_gamma_fwd_deriv(uw2_0, 1.75, 1.25, True)
                    w2_1, _ = _carry_gamma_fwd_deriv(uw2_1, 1.75, 1.25, True)
                    w2_2, _ = _carry_gamma_fwd_deriv(uw2_2, 1.75, 1.25, True)
                    w2_3, _ = _carry_gamma_fwd_deriv(uw2_3, 1.75, 1.25, True)
                n0 += w2_0 * y2; n1 += w2_1 * y2; n2 += w2_2 * y2; n3 += w2_3 * y2

            s0 = tl.sum(n0 * n0, axis=0)
            s1 = tl.sum(n1 * n1, axis=0)
            s2_o = tl.sum(n2 * n2, axis=0)
            s3 = tl.sum(n3 * n3, axis=0)
            e_sum = s0 + s1 + s2_o + s3
            inv_o = tl.rsqrt(e_sum * (1.0 / 256.0) + 1e-6)
            tl.store(SC_OUT + bg, 1.0 / inv_o)
            tl.store(XH_OUT + xb + 0 + d, _to_bf16(n0 * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 64 + d, _to_bf16(n1 * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 128 + d, _to_bf16(n2 * inv_o), eviction_policy="evict_first")
            tl.store(XH_OUT + xb + 192 + d, _to_bf16(n3 * inv_o), eviction_policy="evict_first")

            em = e_sum * 0.25 + 1e-8
            rb = bg * 4
            tl.store(R_OUT + rb + 0, ((s0 - em) / (s0 + em)).to(R_OUT.dtype.element_ty))
            tl.store(R_OUT + rb + 1, ((s1 - em) / (s1 + em)).to(R_OUT.dtype.element_ty))
            tl.store(R_OUT + rb + 2, ((s2_o - em) / (s2_o + em)).to(R_OUT.dtype.element_ty))
            tl.store(R_OUT + rb + 3, ((s3 - em) / (s3 + em)).to(R_OUT.dtype.element_ty))

            # Role 0 Readout
            c0 = tl.sum(tl.where(c_offs == (P0_DIM + 0), cf, 0.0), axis=0)
            c1 = tl.sum(tl.where(c_offs == (P0_DIM + 1), cf, 0.0), axis=0)
            c2 = tl.sum(tl.where(c_offs == (P0_DIM + 2), cf, 0.0), axis=0)
            c3 = tl.sum(tl.where(c_offs == (P0_DIM + 3), cf, 0.0), axis=0)
            cm = 0.25 * (c0 + c1 + c2 + c3)
            if W_LOCK_MODE == 0:
                dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
            else:
                a0, _ = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, _ = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                a2, _ = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, _ = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                am = 0.25 * (a0 + a1 + a2 + a3)
                dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
            u0 = (rc00 + dr0) * n0 + (rc01 + dr1) * n1 + (rc02 + dr2) * n2 + (rc03 + dr3) * n3
            tl.store(U_OUT + 0 * BT_D + db + d, u0.to(U_OUT.dtype.element_ty))

            if R == 3:
                c0 = tl.sum(tl.where(c_offs == (P0_DIM + 4), cf, 0.0), axis=0)
                c1 = tl.sum(tl.where(c_offs == (P0_DIM + 5), cf, 0.0), axis=0)
                c2 = tl.sum(tl.where(c_offs == (P0_DIM + 6), cf, 0.0), axis=0)
                c3 = tl.sum(tl.where(c_offs == (P0_DIM + 7), cf, 0.0), axis=0)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                if W_LOCK_MODE == 0:
                    dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
                else:
                    a0, _ = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, _ = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                    a2, _ = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, _ = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                    am = 0.25 * (a0 + a1 + a2 + a3)
                    dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
                u1 = (rc10 + dr0) * n0 + (rc11 + dr1) * n1 + (rc12 + dr2) * n2 + (rc13 + dr3) * n3
                tl.store(U_OUT + 1 * BT_D + db + d, u1.to(U_OUT.dtype.element_ty))

                c0 = tl.sum(tl.where(c_offs == (P0_DIM + 8), cf, 0.0), axis=0)
                c1 = tl.sum(tl.where(c_offs == (P0_DIM + 9), cf, 0.0), axis=0)
                c2 = tl.sum(tl.where(c_offs == (P0_DIM + 10), cf, 0.0), axis=0)
                c3 = tl.sum(tl.where(c_offs == (P0_DIM + 11), cf, 0.0), axis=0)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                if W_LOCK_MODE == 0:
                    dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
                else:
                    a0, _ = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, _ = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                    a2, _ = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, _ = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                    am = 0.25 * (a0 + a1 + a2 + a3)
                    dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
                u2 = (rc20 + dr0) * n0 + (rc21 + dr1) * n1 + (rc22 + dr2) * n2 + (rc23 + dr3) * n3
                tl.store(U_OUT + 2 * BT_D + db + d, u2.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _v13_step_bwd_kernel(
        XH_IN, SC_IN, Y1, Y2,
        P0, RC, W_GEO, CTRL_SEM,
        DXH_OUT, DSC_OUT, DU_OUT,
        DXH_IN, DSC_IN, DY1, DY2, DCTRL_SEM, GPART,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, P0_DIM: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr, W_LOCK_MODE: tl.constexpr,
    ):
        """Exact direct fp32 backward: zero reversible BF16 subtraction, 128B-aligned GPART [nc,G,18,32]."""
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        c_offs = tl.arange(0, 32)
        c_mask = c_offs < C_DIM
        pb = g64 * P0_DIM
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4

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
        if W == 2:
            p0_14 = tl.load(P0 + pb + 14, eviction_policy="evict_last").to(tl.float32)
            p0_15 = tl.load(P0 + pb + 15, eviction_policy="evict_last").to(tl.float32)
            p0_16 = tl.load(P0 + pb + 16, eviction_policy="evict_last").to(tl.float32)
            p0_17 = tl.load(P0 + pb + 17, eviction_policy="evict_last").to(tl.float32)

        rc00 = tl.load(RC + 0 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
        rc01 = tl.load(RC + 0 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
        rc02 = tl.load(RC + 0 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
        rc03 = tl.load(RC + 0 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)
        grc00 = tl.zeros((), dtype=tl.float32); grc01 = tl.zeros((), dtype=tl.float32)
        grc02 = tl.zeros((), dtype=tl.float32); grc03 = tl.zeros((), dtype=tl.float32)
        if R == 3:
            rc10 = tl.load(RC + 1 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
            rc11 = tl.load(RC + 1 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
            rc12 = tl.load(RC + 1 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
            rc13 = tl.load(RC + 1 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)
            rc20 = tl.load(RC + 2 * rc_stride + g64 * 4 + 0, eviction_policy="evict_last").to(tl.float32)
            rc21 = tl.load(RC + 2 * rc_stride + g64 * 4 + 1, eviction_policy="evict_last").to(tl.float32)
            rc22 = tl.load(RC + 2 * rc_stride + g64 * 4 + 2, eviction_policy="evict_last").to(tl.float32)
            rc23 = tl.load(RC + 2 * rc_stride + g64 * 4 + 3, eviction_policy="evict_last").to(tl.float32)
            grc10 = tl.zeros((), dtype=tl.float32); grc11 = tl.zeros((), dtype=tl.float32)
            grc12 = tl.zeros((), dtype=tl.float32); grc13 = tl.zeros((), dtype=tl.float32)
            grc20 = tl.zeros((), dtype=tl.float32); grc21 = tl.zeros((), dtype=tl.float32)
            grc22 = tl.zeros((), dtype=tl.float32); grc23 = tl.zeros((), dtype=tl.float32)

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
        if W == 2:
            wg15 = tl.load(W_GEO + wg_b + 15 * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

        gp0_acc = tl.zeros([32], dtype=tl.float32)
        gwg0 = tl.zeros([32], dtype=tl.float32); gwg1 = tl.zeros([32], dtype=tl.float32)
        gwg2 = tl.zeros([32], dtype=tl.float32); gwg3 = tl.zeros([32], dtype=tl.float32)
        gwg4 = tl.zeros([32], dtype=tl.float32); gwg5 = tl.zeros([32], dtype=tl.float32)
        gwg6 = tl.zeros([32], dtype=tl.float32); gwg7 = tl.zeros([32], dtype=tl.float32)
        gwg8 = tl.zeros([32], dtype=tl.float32); gwg9 = tl.zeros([32], dtype=tl.float32)
        gwg10 = tl.zeros([32], dtype=tl.float32); gwg11 = tl.zeros([32], dtype=tl.float32)
        gwg12 = tl.zeros([32], dtype=tl.float32); gwg13 = tl.zeros([32], dtype=tl.float32)
        gwg14 = tl.zeros([32], dtype=tl.float32)
        if W == 2:
            gwg15 = tl.zeros([32], dtype=tl.float32)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * 256
            db = bg * 64
            cb = bg * C_DIM

            s_in = tl.load(SC_IN + bg).to(tl.float32)
            xh0 = tl.load(XH_IN + xb + 0 + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(XH_IN + xb + 64 + d, eviction_policy="evict_first").to(tl.float32)
            xh2 = tl.load(XH_IN + xb + 128 + d, eviction_policy="evict_first").to(tl.float32)
            xh3 = tl.load(XH_IN + xb + 192 + d, eviction_policy="evict_first").to(tl.float32)
            y1 = tl.load(Y1 + db + d).to(tl.float32)
            if W == 2:
                y2 = tl.load(Y2 + db + d).to(tl.float32)
                yt = y1 + y2
            else:
                yt = y1

            # Exact fp32 recompute of 14+W invariants & ctrl
            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            inv_y = tl.rsqrt(tl.sum(yt * yt, axis=0) * (1.0 / 64.0) + 1e-3)
            y_hat = yt * inv_y
            f0 = tl.sum(xh0 * y_hat, axis=0) * (1.0 / 64.0)
            f1 = tl.sum(xh1 * y_hat, axis=0) * (1.0 / 64.0)
            f2 = tl.sum(xh2 * y_hat, axis=0) * (1.0 / 64.0)
            f3 = tl.sum(xh3 * y_hat, axis=0) * (1.0 / 64.0)
            e0 = tl.sum(xh0 * xh0, axis=0) * (1.0 / 64.0)
            e1 = tl.sum(xh1 * xh1, axis=0) * (1.0 / 64.0)
            e2 = tl.sum(xh2 * xh2, axis=0) * (1.0 / 64.0)
            e3 = tl.sum(xh3 * xh3, axis=0) * (1.0 / 64.0)
            f4 = (e0 - 1.0) / (e0 + 1.0); f5 = (e1 - 1.0) / (e1 + 1.0)
            f6 = (e2 - 1.0) / (e2 + 1.0); f7 = (e3 - 1.0) / (e3 + 1.0)
            f8 = tl.sum(xh0 * xh1, axis=0) * (1.0 / 64.0)
            f9 = tl.sum(xh0 * xh2, axis=0) * (1.0 / 64.0)
            f10 = tl.sum(xh0 * xh3, axis=0) * (1.0 / 64.0)
            f11 = tl.sum(xh1 * xh2, axis=0) * (1.0 / 64.0)
            f12 = tl.sum(xh1 * xh3, axis=0) * (1.0 / 64.0)
            f13 = tl.sum(xh2 * xh3, axis=0) * (1.0 / 64.0)
            s2 = s_in * s_in
            ey1 = tl.sum(y1 * y1, axis=0) * (1.0 / 64.0)
            denom1 = ey1 + s2 + 1e-6
            f14 = (ey1 - s2) / denom1
            cf += (
                f0 * wg0 + f1 * wg1 + f2 * wg2 + f3 * wg3
                + f4 * wg4 + f5 * wg5 + f6 * wg6 + f7 * wg7
                + f8 * wg8 + f9 * wg9 + f10 * wg10 + f11 * wg11 + f12 * wg12 + f13 * wg13
                + f14 * wg14
            )
            if W == 2:
                ey2 = tl.sum(y2 * y2, axis=0) * (1.0 / 64.0)
                denom2 = ey2 + s2 + 1e-6
                f15 = (ey2 - s2) / denom2
                cf += f15 * wg15

            # Exact forward Cayley -> b0..b3
            b0 = xh0 * s_in; b1 = xh1 * s_in; b2 = xh2 * s_in; b3 = xh3 * s_in
            t0 = p0_0 + tl.sum(tl.where(c_offs == 0, cf, 0.0), axis=0)
            t1 = p0_1 + tl.sum(tl.where(c_offs == 1, cf, 0.0), axis=0)
            t2 = p0_2 + tl.sum(tl.where(c_offs == 2, cf, 0.0), axis=0)
            t3 = p0_3 + tl.sum(tl.where(c_offs == 3, cf, 0.0), axis=0)
            t4 = p0_4 + tl.sum(tl.where(c_offs == 4, cf, 0.0), axis=0)
            t5 = p0_5 + tl.sum(tl.where(c_offs == 5, cf, 0.0), axis=0)
            if not REVERSE_BF:
                b0, b1 = _cayley_wing_fwd(t0, b0, b1); b2, b3 = _cayley_wing_fwd(t1, b2, b3)
                b0, b2 = _cayley_wing_fwd(t2, b0, b2); b1, b3 = _cayley_wing_fwd(t3, b1, b3)
                b0, b3 = _cayley_wing_fwd(t4, b0, b3); b1, b2 = _cayley_wing_fwd(t5, b1, b2)
            else:
                b0, b3 = _cayley_wing_fwd(t4, b0, b3); b1, b2 = _cayley_wing_fwd(t5, b1, b2)
                b0, b2 = _cayley_wing_fwd(t2, b0, b2); b1, b3 = _cayley_wing_fwd(t3, b1, b3)
                b0, b1 = _cayley_wing_fwd(t0, b0, b1); b2, b3 = _cayley_wing_fwd(t1, b2, b3)

            gam0, dg0 = _carry_gamma_fwd_deriv(p0_6 + tl.sum(tl.where(c_offs == 6, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, dg1 = _carry_gamma_fwd_deriv(p0_7 + tl.sum(tl.where(c_offs == 7, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, dg2 = _carry_gamma_fwd_deriv(p0_8 + tl.sum(tl.where(c_offs == 8, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, dg3 = _carry_gamma_fwd_deriv(p0_9 + tl.sum(tl.where(c_offs == 9, cf, 0.0), axis=0), EPS_POS, EPS_NEG, USE_DAMP)

            uw1_0 = p0_10 + tl.sum(tl.where(c_offs == 10, cf, 0.0), axis=0)
            uw1_1 = p0_11 + tl.sum(tl.where(c_offs == 11, cf, 0.0), axis=0)
            uw1_2 = p0_12 + tl.sum(tl.where(c_offs == 12, cf, 0.0), axis=0)
            uw1_3 = p0_13 + tl.sum(tl.where(c_offs == 13, cf, 0.0), axis=0)
            if W_LOCK_MODE == 0:
                w1_0 = uw1_0; w1_1 = uw1_1; w1_2 = uw1_2; w1_3 = uw1_3
                dw1_0 = 1.0; dw1_1 = 1.0; dw1_2 = 1.0; dw1_3 = 1.0
            else:
                w1_0, dw1_0 = _carry_gamma_fwd_deriv(uw1_0, 1.75, 1.25, True)
                w1_1, dw1_1 = _carry_gamma_fwd_deriv(uw1_1, 1.75, 1.25, True)
                w1_2, dw1_2 = _carry_gamma_fwd_deriv(uw1_2, 1.75, 1.25, True)
                w1_3, dw1_3 = _carry_gamma_fwd_deriv(uw1_3, 1.75, 1.25, True)
            n0 = b0 * gam0 + w1_0 * y1
            n1 = b1 * gam1 + w1_1 * y1
            n2 = b2 * gam2 + w1_2 * y1
            n3 = b3 * gam3 + w1_3 * y1
            if W == 2:
                uw2_0 = p0_14 + tl.sum(tl.where(c_offs == 14, cf, 0.0), axis=0)
                uw2_1 = p0_15 + tl.sum(tl.where(c_offs == 15, cf, 0.0), axis=0)
                uw2_2 = p0_16 + tl.sum(tl.where(c_offs == 16, cf, 0.0), axis=0)
                uw2_3 = p0_17 + tl.sum(tl.where(c_offs == 17, cf, 0.0), axis=0)
                if W_LOCK_MODE == 0:
                    w2_0 = uw2_0; w2_1 = uw2_1; w2_2 = uw2_2; w2_3 = uw2_3
                    dw2_0 = 1.0; dw2_1 = 1.0; dw2_2 = 1.0; dw2_3 = 1.0
                else:
                    w2_0, dw2_0 = _carry_gamma_fwd_deriv(uw2_0, 1.75, 1.25, True)
                    w2_1, dw2_1 = _carry_gamma_fwd_deriv(uw2_1, 1.75, 1.25, True)
                    w2_2, dw2_2 = _carry_gamma_fwd_deriv(uw2_2, 1.75, 1.25, True)
                    w2_3, dw2_3 = _carry_gamma_fwd_deriv(uw2_3, 1.75, 1.25, True)
                n0 += w2_0 * y2; n1 += w2_1 * y2; n2 += w2_2 * y2; n3 += w2_3 * y2

            # Backward through (xh_out, sc_out) unit-RMS Jacobian
            inv_o = tl.rsqrt((tl.sum(n0 * n0, axis=0) + tl.sum(n1 * n1, axis=0) + tl.sum(n2 * n2, axis=0) + tl.sum(n3 * n3, axis=0)) * (1.0 / 256.0) + 1e-6)
            xho0 = n0 * inv_o; xho1 = n1 * inv_o; xho2 = n2 * inv_o; xho3 = n3 * inv_o
            dxo0 = tl.load(DXH_OUT + xb + 0 + d, eviction_policy="evict_first").to(tl.float32)
            dxo1 = tl.load(DXH_OUT + xb + 64 + d, eviction_policy="evict_first").to(tl.float32)
            dxo2 = tl.load(DXH_OUT + xb + 128 + d, eviction_policy="evict_first").to(tl.float32)
            dxo3 = tl.load(DXH_OUT + xb + 192 + d, eviction_policy="evict_first").to(tl.float32)
            dsco = tl.load(DSC_OUT + bg).to(tl.float32)
            dot_o = (tl.sum(dxo0 * xho0, axis=0) + tl.sum(dxo1 * xho1, axis=0) + tl.sum(dxo2 * xho2, axis=0) + tl.sum(dxo3 * xho3, axis=0)) * (1.0 / 256.0)
            c_o = dsco * (1.0 / 256.0) - inv_o * dot_o
            gn0 = inv_o * dxo0 + c_o * xho0
            gn1 = inv_o * dxo1 + c_o * xho1
            gn2 = inv_o * dxo2 + c_o * xho2
            gn3 = inv_o * dxo3 + c_o * xho3

            # Backward through Readout (Role 0)
            c0 = tl.sum(tl.where(c_offs == (P0_DIM + 0), cf, 0.0), axis=0)
            c1 = tl.sum(tl.where(c_offs == (P0_DIM + 1), cf, 0.0), axis=0)
            c2 = tl.sum(tl.where(c_offs == (P0_DIM + 2), cf, 0.0), axis=0)
            c3 = tl.sum(tl.where(c_offs == (P0_DIM + 3), cf, 0.0), axis=0)
            cm = 0.25 * (c0 + c1 + c2 + c3)
            du = tl.load(DU_OUT + 0 * BT_D + db + d).to(tl.float32)
            gd0 = tl.sum(du * n0, axis=0); gd1 = tl.sum(du * n1, axis=0)
            gd2 = tl.sum(du * n2, axis=0); gd3 = tl.sum(du * n3, axis=0)
            grc00 += gd0; grc01 += gd1; grc02 += gd2; grc03 += gd3
            gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
            if W_LOCK_MODE == 0:
                dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
                gc00 = gd0 - gdm; gc01 = gd1 - gdm; gc02 = gd2 - gdm; gc03 = gd3 - gdm
            else:
                a0, da0 = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, da1 = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                a2, da2 = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, da3 = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                am = 0.25 * (a0 + a1 + a2 + a3)
                dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
                gt_0 = (gd0 - gdm) * da0; gt_1 = (gd1 - gdm) * da1
                gt_2 = (gd2 - gdm) * da2; gt_3 = (gd3 - gdm) * da3
                gtm = 0.25 * (gt_0 + gt_1 + gt_2 + gt_3)
                gc00 = gt_0 - gtm; gc01 = gt_1 - gtm; gc02 = gt_2 - gtm; gc03 = gt_3 - gtm
            gn0 += (rc00 + dr0) * du; gn1 += (rc01 + dr1) * du
            gn2 += (rc02 + dr2) * du; gn3 += (rc03 + dr3) * du

            if R == 3:
                c0 = tl.sum(tl.where(c_offs == (P0_DIM + 4), cf, 0.0), axis=0)
                c1 = tl.sum(tl.where(c_offs == (P0_DIM + 5), cf, 0.0), axis=0)
                c2 = tl.sum(tl.where(c_offs == (P0_DIM + 6), cf, 0.0), axis=0)
                c3 = tl.sum(tl.where(c_offs == (P0_DIM + 7), cf, 0.0), axis=0)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                du = tl.load(DU_OUT + 1 * BT_D + db + d).to(tl.float32)
                gd0 = tl.sum(du * n0, axis=0); gd1 = tl.sum(du * n1, axis=0)
                gd2 = tl.sum(du * n2, axis=0); gd3 = tl.sum(du * n3, axis=0)
                grc10 += gd0; grc11 += gd1; grc12 += gd2; grc13 += gd3
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                if W_LOCK_MODE == 0:
                    dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
                    gc10 = gd0 - gdm; gc11 = gd1 - gdm; gc12 = gd2 - gdm; gc13 = gd3 - gdm
                else:
                    a0, da0 = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, da1 = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                    a2, da2 = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, da3 = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                    am = 0.25 * (a0 + a1 + a2 + a3)
                    dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
                    gt_0 = (gd0 - gdm) * da0; gt_1 = (gd1 - gdm) * da1
                    gt_2 = (gd2 - gdm) * da2; gt_3 = (gd3 - gdm) * da3
                    gtm = 0.25 * (gt_0 + gt_1 + gt_2 + gt_3)
                    gc10 = gt_0 - gtm; gc11 = gt_1 - gtm; gc12 = gt_2 - gtm; gc13 = gt_3 - gtm
                gn0 += (rc10 + dr0) * du; gn1 += (rc11 + dr1) * du
                gn2 += (rc12 + dr2) * du; gn3 += (rc13 + dr3) * du

                c0 = tl.sum(tl.where(c_offs == (P0_DIM + 8), cf, 0.0), axis=0)
                c1 = tl.sum(tl.where(c_offs == (P0_DIM + 9), cf, 0.0), axis=0)
                c2 = tl.sum(tl.where(c_offs == (P0_DIM + 10), cf, 0.0), axis=0)
                c3 = tl.sum(tl.where(c_offs == (P0_DIM + 11), cf, 0.0), axis=0)
                cm = 0.25 * (c0 + c1 + c2 + c3)
                du = tl.load(DU_OUT + 2 * BT_D + db + d).to(tl.float32)
                gd0 = tl.sum(du * n0, axis=0); gd1 = tl.sum(du * n1, axis=0)
                gd2 = tl.sum(du * n2, axis=0); gd3 = tl.sum(du * n3, axis=0)
                grc20 += gd0; grc21 += gd1; grc22 += gd2; grc23 += gd3
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                if W_LOCK_MODE == 0:
                    dr0 = c0 - cm; dr1 = c1 - cm; dr2 = c2 - cm; dr3 = c3 - cm
                    gc20 = gd0 - gdm; gc21 = gd1 - gdm; gc22 = gd2 - gdm; gc23 = gd3 - gdm
                else:
                    a0, da0 = _phi_rat_fwd_deriv(c0 - cm, 1.25); a1, da1 = _phi_rat_fwd_deriv(c1 - cm, 1.25)
                    a2, da2 = _phi_rat_fwd_deriv(c2 - cm, 1.25); a3, da3 = _phi_rat_fwd_deriv(c3 - cm, 1.25)
                    am = 0.25 * (a0 + a1 + a2 + a3)
                    dr0 = a0 - am; dr1 = a1 - am; dr2 = a2 - am; dr3 = a3 - am
                    gt_0 = (gd0 - gdm) * da0; gt_1 = (gd1 - gdm) * da1
                    gt_2 = (gd2 - gdm) * da2; gt_3 = (gd3 - gdm) * da3
                    gtm = 0.25 * (gt_0 + gt_1 + gt_2 + gt_3)
                    gc20 = gt_0 - gtm; gc21 = gt_1 - gtm; gc22 = gt_2 - gtm; gc23 = gt_3 - gtm
                gn0 += (rc20 + dr0) * du; gn1 += (rc21 + dr1) * du
                gn2 += (rc22 + dr2) * du; gn3 += (rc23 + dr3) * du

            # Backward through Write (W=1 or W=2)
            gw1_0 = tl.sum(gn0 * y1, axis=0) * dw1_0
            gw1_1 = tl.sum(gn1 * y1, axis=0) * dw1_1
            gw1_2 = tl.sum(gn2 * y1, axis=0) * dw1_2
            gw1_3 = tl.sum(gn3 * y1, axis=0) * dw1_3
            gy1 = gn0 * w1_0 + gn1 * w1_1 + gn2 * w1_2 + gn3 * w1_3
            if W == 2:
                gw2_0 = tl.sum(gn0 * y2, axis=0) * dw2_0
                gw2_1 = tl.sum(gn1 * y2, axis=0) * dw2_1
                gw2_2 = tl.sum(gn2 * y2, axis=0) * dw2_2
                gw2_3 = tl.sum(gn3 * y2, axis=0) * dw2_3
                gy2 = gn0 * w2_0 + gn1 * w2_1 + gn2 * w2_2 + gn3 * w2_3

            # Backward through Asymmetric Carry & Cayley SO(4)
            gu0 = tl.sum(gn0 * b0, axis=0) * dg0
            gu1 = tl.sum(gn1 * b1, axis=0) * dg1
            gu2 = tl.sum(gn2 * b2, axis=0) * dg2
            gu3 = tl.sum(gn3 * b3, axis=0) * dg3
            gn0 *= gam0; gn1 *= gam1; gn2 *= gam2; gn3 *= gam3

            if not REVERSE_BF:
                b0, b3, gn0, gn3, gt4 = _rev_inv_cayley_wing_bwd(t4, b0, b3, gn0, gn3)
                b1, b2, gn1, gn2, gt5 = _rev_inv_cayley_wing_bwd(t5, b1, b2, gn1, gn2)
                b0, b2, gn0, gn2, gt2 = _rev_inv_cayley_wing_bwd(t2, b0, b2, gn0, gn2)
                b1, b3, gn1, gn3, gt3 = _rev_inv_cayley_wing_bwd(t3, b1, b3, gn1, gn3)
                b0, b1, gn0, gn1, gt0 = _rev_inv_cayley_wing_bwd(t0, b0, b1, gn0, gn1)
                b2, b3, gn2, gn3, gt1 = _rev_inv_cayley_wing_bwd(t1, b2, b3, gn2, gn3)
            else:
                b0, b1, gn0, gn1, gt0 = _rev_inv_cayley_wing_bwd(t0, b0, b1, gn0, gn1)
                b2, b3, gn2, gn3, gt1 = _rev_inv_cayley_wing_bwd(t1, b2, b3, gn2, gn3)
                b0, b2, gn0, gn2, gt2 = _rev_inv_cayley_wing_bwd(t2, b0, b2, gn0, gn2)
                b1, b3, gn1, gn3, gt3 = _rev_inv_cayley_wing_bwd(t3, b1, b3, gn1, gn3)
                b0, b3, gn0, gn3, gt4 = _rev_inv_cayley_wing_bwd(t4, b0, b3, gn0, gn3)
                b1, b2, gn1, gn2, gt5 = _rev_inv_cayley_wing_bwd(t5, b1, b2, gn1, gn2)

            dctrl_v = (
                tl.where(c_offs == 0, gt0, 0.0) + tl.where(c_offs == 1, gt1, 0.0)
                + tl.where(c_offs == 2, gt2, 0.0) + tl.where(c_offs == 3, gt3, 0.0)
                + tl.where(c_offs == 4, gt4, 0.0) + tl.where(c_offs == 5, gt5, 0.0)
                + tl.where(c_offs == 6, gu0, 0.0) + tl.where(c_offs == 7, gu1, 0.0)
                + tl.where(c_offs == 8, gu2, 0.0) + tl.where(c_offs == 9, gu3, 0.0)
                + tl.where(c_offs == 10, gw1_0, 0.0) + tl.where(c_offs == 11, gw1_1, 0.0)
                + tl.where(c_offs == 12, gw1_2, 0.0) + tl.where(c_offs == 13, gw1_3, 0.0)
                + tl.where(c_offs == (P0_DIM + 0), gc00, 0.0) + tl.where(c_offs == (P0_DIM + 1), gc01, 0.0)
                + tl.where(c_offs == (P0_DIM + 2), gc02, 0.0) + tl.where(c_offs == (P0_DIM + 3), gc03, 0.0)
            )
            if W == 2:
                dctrl_v += (
                    tl.where(c_offs == 14, gw2_0, 0.0) + tl.where(c_offs == 15, gw2_1, 0.0)
                    + tl.where(c_offs == 16, gw2_2, 0.0) + tl.where(c_offs == 17, gw2_3, 0.0)
                )
            if R == 3:
                dctrl_v += (
                    tl.where(c_offs == (P0_DIM + 4), gc10, 0.0) + tl.where(c_offs == (P0_DIM + 5), gc11, 0.0)
                    + tl.where(c_offs == (P0_DIM + 6), gc12, 0.0) + tl.where(c_offs == (P0_DIM + 7), gc13, 0.0)
                    + tl.where(c_offs == (P0_DIM + 8), gc20, 0.0) + tl.where(c_offs == (P0_DIM + 9), gc21, 0.0)
                    + tl.where(c_offs == (P0_DIM + 10), gc22, 0.0) + tl.where(c_offs == (P0_DIM + 11), gc23, 0.0)
                )

            gp0_acc += dctrl_v
            tl.store(DCTRL_SEM + cb + c_offs, dctrl_v, mask=c_mask)

            # Backward through 14+W pure scale-free invariants into (W_geo, xh_in, sc_in, y1[, y2])
            gwg0 += f0 * dctrl_v; gwg1 += f1 * dctrl_v; gwg2 += f2 * dctrl_v; gwg3 += f3 * dctrl_v
            gwg4 += f4 * dctrl_v; gwg5 += f5 * dctrl_v; gwg6 += f6 * dctrl_v; gwg7 += f7 * dctrl_v
            gwg8 += f8 * dctrl_v; gwg9 += f9 * dctrl_v; gwg10 += f10 * dctrl_v
            gwg11 += f11 * dctrl_v; gwg12 += f12 * dctrl_v; gwg13 += f13 * dctrl_v
            gwg14 += f14 * dctrl_v
            if W == 2:
                gwg15 += f15 * dctrl_v

            gm0 = tl.sum(dctrl_v * wg0, axis=0) * (1.0 / 64.0)
            gm1 = tl.sum(dctrl_v * wg1, axis=0) * (1.0 / 64.0)
            gm2 = tl.sum(dctrl_v * wg2, axis=0) * (1.0 / 64.0)
            gm3 = tl.sum(dctrl_v * wg3, axis=0) * (1.0 / 64.0)

            gh0 = gm0 * y_hat + (tl.sum(dctrl_v * wg4, axis=0) * ((4.0 / 64.0) / ((e0 + 1.0) * (e0 + 1.0)))) * xh0
            gh1 = gm1 * y_hat + (tl.sum(dctrl_v * wg5, axis=0) * ((4.0 / 64.0) / ((e1 + 1.0) * (e1 + 1.0)))) * xh1
            gh2 = gm2 * y_hat + (tl.sum(dctrl_v * wg6, axis=0) * ((4.0 / 64.0) / ((e2 + 1.0) * (e2 + 1.0)))) * xh2
            gh3 = gm3 * y_hat + (tl.sum(dctrl_v * wg7, axis=0) * ((4.0 / 64.0) / ((e3 + 1.0) * (e3 + 1.0)))) * xh3

            sg = tl.sum(dctrl_v * wg8, axis=0) * (1.0 / 64.0); gh0 += sg * xh1; gh1 += sg * xh0
            sg = tl.sum(dctrl_v * wg9, axis=0) * (1.0 / 64.0); gh0 += sg * xh2; gh2 += sg * xh0
            sg = tl.sum(dctrl_v * wg10, axis=0) * (1.0 / 64.0); gh0 += sg * xh3; gh3 += sg * xh0
            sg = tl.sum(dctrl_v * wg11, axis=0) * (1.0 / 64.0); gh1 += sg * xh2; gh2 += sg * xh1
            sg = tl.sum(dctrl_v * wg12, axis=0) * (1.0 / 64.0); gh1 += sg * xh3; gh3 += sg * xh1
            sg = tl.sum(dctrl_v * wg13, axis=0) * (1.0 / 64.0); gh2 += sg * xh3; gh3 += sg * xh2

            g_yhat = gm0 * xh0 + gm1 * xh1 + gm2 * xh2 + gm3 * xh3
            dot_y = tl.sum(g_yhat * y_hat, axis=0) * (1.0 / 64.0)
            gy_geo = inv_y * (g_yhat - dot_y * y_hat)

            # Exact chain rule for g_rel_1 (and g_rel_2 if W==2) into dy1[, dy2] and dsc_in
            gf14 = tl.sum(dctrl_v * wg14, axis=0)
            inv_d1_sq = 1.0 / (denom1 * denom1)
            gy1 += gy_geo + (gf14 * ((4.0 * s2 + 2e-6) * (1.0 / 64.0) * inv_d1_sq)) * y1
            dsc_grel = gf14 * (-2.0 * s_in * (2.0 * ey1 + 1e-6) * inv_d1_sq)
            tl.store(DY1 + db + d, gy1.to(DY1.dtype.element_ty))
            if W == 2:
                gf15 = tl.sum(dctrl_v * wg15, axis=0)
                inv_d2_sq = 1.0 / (denom2 * denom2)
                gy2 += gy_geo + (gf15 * ((4.0 * s2 + 2e-6) * (1.0 / 64.0) * inv_d2_sq)) * y2
                dsc_grel += gf15 * (-2.0 * s_in * (2.0 * ey2 + 1e-6) * inv_d2_sq)
                tl.store(DY2 + db + d, gy2.to(DY2.dtype.element_ty))

            # Direct (xh_in, sc_in) gradients (unit-RMS projection handled cleanly by previous op!)
            dsc_in = (
                tl.sum(gn0 * xh0, axis=0) + tl.sum(gn1 * xh1, axis=0)
                + tl.sum(gn2 * xh2, axis=0) + tl.sum(gn3 * xh3, axis=0)
                + dsc_grel
            )
            tl.store(DSC_IN + bg, dsc_in)
            tl.store(DXH_IN + xb + 0 + d, _to_bf16(s_in * gn0 + gh0), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 64 + d, _to_bf16(s_in * gn1 + gh1), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 128 + d, _to_bf16(s_in * gn2 + gh2), eviction_policy="evict_first")
            tl.store(DXH_IN + xb + 192 + d, _to_bf16(s_in * gn3 + gh3), eviction_policy="evict_first")

        # Write all parameter partials to ONE 128B-aligned buffer GPART [n_chunks, G, 18, 32]
        gb = (chunk64 * G + g64) * 576
        tl.store(GPART + gb + 0 * 32 + c_offs, tl.where(c_offs < P0_DIM, gp0_acc, 0.0))
        grc_vec = (
            tl.where(c_offs == 0, grc00, 0.0) + tl.where(c_offs == 1, grc01, 0.0)
            + tl.where(c_offs == 2, grc02, 0.0) + tl.where(c_offs == 3, grc03, 0.0)
        )
        if R == 3:
            grc_vec += (
                tl.where(c_offs == 4, grc10, 0.0) + tl.where(c_offs == 5, grc11, 0.0)
                + tl.where(c_offs == 6, grc12, 0.0) + tl.where(c_offs == 7, grc13, 0.0)
                + tl.where(c_offs == 8, grc20, 0.0) + tl.where(c_offs == 9, grc21, 0.0)
                + tl.where(c_offs == 10, grc22, 0.0) + tl.where(c_offs == 11, grc23, 0.0)
            )
        tl.store(GPART + gb + 1 * 32 + c_offs, grc_vec)
        tl.store(GPART + gb + 2 * 32 + c_offs, gwg0)
        tl.store(GPART + gb + 3 * 32 + c_offs, gwg1)
        tl.store(GPART + gb + 4 * 32 + c_offs, gwg2)
        tl.store(GPART + gb + 5 * 32 + c_offs, gwg3)
        tl.store(GPART + gb + 6 * 32 + c_offs, gwg4)
        tl.store(GPART + gb + 7 * 32 + c_offs, gwg5)
        tl.store(GPART + gb + 8 * 32 + c_offs, gwg6)
        tl.store(GPART + gb + 9 * 32 + c_offs, gwg7)
        tl.store(GPART + gb + 10 * 32 + c_offs, gwg8)
        tl.store(GPART + gb + 11 * 32 + c_offs, gwg9)
        tl.store(GPART + gb + 12 * 32 + c_offs, gwg10)
        tl.store(GPART + gb + 13 * 32 + c_offs, gwg11)
        tl.store(GPART + gb + 14 * 32 + c_offs, gwg12)
        tl.store(GPART + gb + 15 * 32 + c_offs, gwg13)
        tl.store(GPART + gb + 16 * 32 + c_offs, gwg14)
        if W == 2:
            tl.store(GPART + gb + 17 * 32 + c_offs, gwg15)
        else:
            tl.store(GPART + gb + 17 * 32 + c_offs, tl.zeros([32], dtype=tl.float32))

    # ------------------------------------------------------------------
    # torch.library.custom_op Registrations (torch.compile fullgraph=True)
    # ------------------------------------------------------------------
    if not hasattr(getattr(torch.ops, "clean_clb_v13", None), "s4_seed"):
        @torch.library.custom_op("clean_clb_v13::s4_seed", mutates_args=())
        def _op_v13_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            xh = torch.empty((BT, g, 4, 64), device=x0c.device, dtype=torch.bfloat16)
            sc = torch.empty((BT, g), device=x0c.device, dtype=torch.float32)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v13_seed_fwd_kernel[(g, n_chunks)](x0c, xh, sc, BT, G=g, CHUNK_T=chunk_t, num_warps=1)
            return xh, sc

        @_op_v13_seed.register_fake
        def _op_v13_seed_fake(x0: torch.Tensor, g: int):
            B, T, _ = x0.shape
            return (
                x0.new_empty((B * T, g, 4, 64), dtype=torch.bfloat16),
                x0.new_empty((B * T, g), dtype=torch.float32),
            )

        @torch.library.custom_op("clean_clb_v13::s4_seed_bwd", mutates_args=())
        def _op_v13_seed_bwd(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int) -> torch.Tensor:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            dx0 = torch.empty_like(x0c)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v13_seed_bwd_kernel[(g, n_chunks)](
                x0c, dxh.contiguous(), dsc.contiguous(), dx0, BT, G=g, CHUNK_T=chunk_t, num_warps=1,
            )
            return dx0

        @_op_v13_seed_bwd.register_fake
        def _op_v13_seed_bwd_fake(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int):
            return torch.empty_like(x0)

        def _v13_seed_setup(ctx, inputs, output):
            x0, g = inputs
            ctx.save_for_backward(x0)
            ctx.g = g

        def _v13_seed_bwd_hook(ctx, dxh, dsc):
            (x0,) = ctx.saved_tensors
            BT = x0.shape[0] * x0.shape[1]
            dxh = torch.zeros((BT, ctx.g, 4, 64), device=x0.device, dtype=torch.bfloat16) if dxh is None else dxh
            dsc = torch.zeros((BT, ctx.g), device=x0.device, dtype=torch.float32) if dsc is None else dsc
            return torch.ops.clean_clb_v13.s4_seed_bwd(x0, dxh, dsc, ctx.g), None

        _op_v13_seed.register_autograd(_v13_seed_bwd_hook, setup_context=_v13_seed_setup)

    if not hasattr(getattr(torch.ops, "clean_clb_v13", None), "s4_step"):
        @torch.library.custom_op("clean_clb_v13::s4_step", mutates_args=())
        def _op_v13_step(
            xh_in: torch.Tensor, sc_in: torch.Tensor,
            y1: torch.Tensor, y2: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int, w_lock_mode: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y1.shape
            BT = B * T
            R = rc.shape[0]
            W = int(write_ports)
            f_dim = 14 + W
            p0_dim = 10 + 4 * W
            c_dim = p0_dim + 4 * R
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            y1c = y1.contiguous()
            y2c = y2.contiguous() if W == 2 else y1c
            xh_o = torch.empty((BT, G, 4, Dh), device=y1c.device, dtype=torch.bfloat16)
            sc_o = torch.empty((BT, G), device=y1c.device, dtype=torch.float32)
            u_o = torch.empty((R, B, T, G * Dh), device=y1c.device, dtype=y1c.dtype)
            r_o = torch.empty((B, T, G, 4), device=y1c.device, dtype=y1c.dtype)

            chunk_t, n_chunks = _pick_chunk(BT, G)
            _v13_step_fwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), y1c, y2c,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                xh_o, sc_o, u_o, r_o,
                BT, BT * G * Dh,
                G=G, W=W, R=R, F_DIM=f_dim, P0_DIM=p0_dim, C_DIM=c_dim, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp), W_LOCK_MODE=int(w_lock_mode),
                num_warps=1,
            )
            return xh_o, sc_o, u_o, r_o

        @_op_v13_step.register_fake
        def _op_v13_step_fake(
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int, w_lock_mode: int,
        ):
            B, T, G, Dh = y1.shape
            R = rc.shape[0]
            return (
                y1.new_empty((B * T, G, 4, Dh), dtype=torch.bfloat16),
                y1.new_empty((B * T, G), dtype=torch.float32),
                y1.new_empty((R, B, T, G * Dh)),
                y1.new_empty((B, T, G, 4)),
            )

        @torch.library.custom_op("clean_clb_v13::s4_step_bwd", mutates_args=())
        def _op_v13_step_bwd(
            xh_in: torch.Tensor, sc_in: torch.Tensor,
            y1: torch.Tensor, y2: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            dxh_out: torch.Tensor, dsc_out: torch.Tensor, du_out: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int, w_lock_mode: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y1.shape
            BT = B * T
            R = rc.shape[0]
            W = int(write_ports)
            f_dim = 14 + W
            p0_dim = 10 + 4 * W
            c_dim = p0_dim + 4 * R
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            y1c = y1.contiguous()
            y2c = y2.contiguous() if W == 2 else y1c
            dxh_in = torch.empty((BT, G, 4, Dh), device=y1c.device, dtype=torch.bfloat16)
            dsc_in = torch.empty((BT, G), device=y1c.device, dtype=torch.float32)
            dy1 = torch.empty_like(y1c)
            dy2 = torch.empty_like(y2c) if W == 2 else torch.empty_like(y2)
            dctrl = torch.empty((B, T, G, c_dim), device=y1c.device, dtype=torch.float32)
            chunk_t, n_chunks = _pick_chunk(BT, G)
            gpart = torch.empty((n_chunks, G, 18, 32), device=y1c.device, dtype=torch.float32)

            _v13_step_bwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), y1c, y2c,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                dxh_out.contiguous(), dsc_out.contiguous(), du_out.contiguous(),
                dxh_in, dsc_in, dy1, dy2 if W == 2 else dy1, dctrl, gpart,
                BT, BT * G * Dh,
                G=G, W=W, R=R, F_DIM=f_dim, P0_DIM=p0_dim, C_DIM=c_dim, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp), W_LOCK_MODE=int(w_lock_mode),
                num_warps=1,
            )
            gsum = gpart.sum(dim=0)  # [G, 18, 32]
            dp0 = gsum[:, 0, :p0_dim].to(p0.dtype).contiguous()
            drc = gsum[:, 1, : 4 * R].view(G, R, 4).transpose(0, 1).to(rc.dtype).contiguous()
            dwg = gsum[:, 2 : 2 + f_dim, :c_dim].to(w_geo.dtype).contiguous()
            return dxh_in, dsc_in, dy1, dy2, dp0, drc, dwg, dctrl

        @_op_v13_step_bwd.register_fake
        def _op_v13_step_bwd_fake(
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
            dxh_out, dsc_out, du_out,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int, w_lock_mode: int,
        ):
            return (
                torch.empty_like(xh_in), torch.empty_like(sc_in),
                torch.empty_like(y1), torch.empty_like(y2),
                torch.empty_like(p0), torch.empty_like(rc),
                torch.empty_like(w_geo), torch.empty_like(ctrl_sem),
            )

        def _v13_step_setup(ctx, inputs, output):
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem, eps_pos, eps_neg, reverse_bf, write_ports, w_lock_mode = inputs
            ctx.save_for_backward(xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem)
            ctx.meta = (eps_pos, eps_neg, reverse_bf, write_ports, w_lock_mode)

        def _v13_step_bwd_hook(ctx, dxh_out, dsc_out, du_out, _dr_out):
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem = ctx.saved_tensors
            B, T, G, Dh = y1.shape
            R = rc.shape[0]
            eps_pos, eps_neg, reverse_bf, write_ports, w_lock_mode = ctx.meta
            dxh_out = torch.zeros((B * T, G, 4, Dh), device=y1.device, dtype=torch.bfloat16) if dxh_out is None else dxh_out
            dsc_out = torch.zeros((B * T, G), device=y1.device, dtype=torch.float32) if dsc_out is None else dsc_out
            du_out = torch.zeros((R, B, T, G * Dh), device=y1.device, dtype=y1.dtype) if du_out is None else du_out
            dxh_in, dsc_in, dy1, dy2, dp0, drc, dwg, dctrl = torch.ops.clean_clb_v13.s4_step_bwd(
                xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
                dxh_out, dsc_out, du_out,
                eps_pos, eps_neg, reverse_bf, write_ports, w_lock_mode,
            )
            return (
                dxh_in, dsc_in, dy1,
                dy2 if write_ports == 2 else None,
                dp0, drc, dwg, dctrl,
                None, None, None, None, None,
            )

        _op_v13_step.register_autograd(_v13_step_bwd_hook, setup_context=_v13_step_setup)


def triton_v13_seed(x0: torch.Tensor, g: int):
    return torch.ops.clean_clb_v13.s4_seed(x0, int(g))


def triton_v13_step(
    xh_in: torch.Tensor, sc_in: torch.Tensor,
    y1: torch.Tensor, y2: torch.Tensor,
    p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
    eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int, w_lock_mode: int,
):
    return torch.ops.clean_clb_v13.s4_step(
        xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
        float(eps_pos), float(eps_neg), bool(reverse_bf), int(write_ports), int(w_lock_mode),
    )
