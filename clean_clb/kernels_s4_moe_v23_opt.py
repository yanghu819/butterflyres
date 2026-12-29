"""Clean-CLB v23 Single-Warp Markovian Scale-Free Triton Kernels (S=4, Dh=64, W in {1,2}, R in {1,3}, channel_rc in {0,1}).

100% self-contained, zero cross-plugin imports, fullgraph=True compatible `torch.library.custom_op`:
  1. `clean_clb_moe_v23_opt::s4_seed`: 0-param x0 [B,T,D] (bf16) -> (xh [BT,G,4,64] bf16, sc [BT,G] fp32), exact unit-RMS bwd.
  2. `clean_clb_moe_v23_opt::s4_step`: strict single-state Markovian (xh_in bf16, sc_in fp32) -> (xh_out bf16, sc_out fp32, u_out [R,B,T,D] bf16).
     - In-register smooth rational soft-cap (`C_OUT = 0.50`) on linear actuators `cf[10:]` (#74 §1):
         * `cf[0:10]` (`t[0:6]`, `u_gamma[6:10]`): uncapped before `Cayley_SO(4)` and `carry_gamma`.
         * `cf[10:10+4W]` (write deltas): `dw = 0.5 * u * rsqrt(0.25 + u*u) in (-0.5, +0.5)` -> `w in (0, 2)`.
         * `cf[10+4W:C]` (readout deltas): per-role 1-`rsqrt` S_4-isotropic zero-sum 4-ball (`dr_i = q * u_i`,
           `q = 0.5 * rsqrt(0.25 + 0.25 * sum_j u_j^2)`, exact zero-sum forward & backward).
     - Controlled per-channel static readout (`channel_rc in {False, True}`, `R_c_next` shape `[R,G,4]` or `[R,G,4,64]`):
       L1-cached `evict_last` forward & zero-atomic private-chunk L1 backward (`0` extra loop-carried vector regs,
       100% bit-exact deterministic resume parity).
     - Register-relieved `_v23_step_bwd_kernel` (#74 §3): recomputes geometric dot-products after reverse Cayley
       instead of holding ~30 scalar invariants live across peak register pressure (`0` spills, `0` SMEM).
     - `xh` and `dxh` are strictly `bfloat16` (zero 524k-token subnormal underflow).
  3. `fast_inv_rms_y`: fused single-pass Triton helper (`[B,T,1] = 65 KB`, zero `[B,T,D]` activation HBM spill).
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

C_CTRL = 0.375         # uniform physical ball cap: RMS ball on W_2, L2 ball on W_geo
P0_CAP = 0.50          # uniform elementwise physical ball cap on static p_0
C_OUT = 0.50           # in-register smooth rational soft-cap on dynamic write & readout deltas
RC_CAP = 1.0           # unit-radius centered rational cap on R_c_next
RC_INIT_SPAN = 0.05    # Walsh-Hadamard S_4 symmetry breaker (NEVER 0)
Y_ENC_EPS = 1e-4
Y_GEO_EPS = 1e-3
G_REL_EPS = 1e-6


def v23_f_dim(write_ports: int, use_gram: bool, port_mimo: bool) -> int:
    w = int(write_ports)
    m_dim = 9 if (port_mimo and w == 2) else 4
    gram_dim = 6 if use_gram else 0
    return m_dim + 4 + gram_dim + w


def can_use_v23_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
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


def readout_ball_ref(c_r: torch.Tensor) -> torch.Tensor:
    """1-rsqrt S_4-isotropic zero-sum 4-ball with C_OUT = 0.50 (4 * C_OUT^2 == 1.0)."""
    u_r = c_r - c_r.mean(dim=-1, keepdim=True)
    q_r = 0.5 * torch.rsqrt(0.25 + 0.25 * u_r.square().sum(dim=-1, keepdim=True))
    return q_r * u_r


def _cayley_wing_ref(raw: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    t = 0.5 * raw
    inv = 1.0 / (1.0 + t * t)
    c = (1.0 - t * t) * inv
    s = (2.0 * t) * inv
    return c * a - s * b, s * a + c * b


def cayley_so4_ref(x: torch.Tensor, raw_t: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    x0, x1, x2, x3 = x.unbind(dim=-2)
    t = [raw_t[..., i : i + 1] for i in range(6)]
    if not reverse:
        x0, x1 = _cayley_wing_ref(t[0], x0, x1)
        x2, x3 = _cayley_wing_ref(t[1], x2, x3)
        x0, x2 = _cayley_wing_ref(t[2], x0, x2)
        x1, x3 = _cayley_wing_ref(t[3], x1, x3)
        x0, x3 = _cayley_wing_ref(t[4], x0, x3)
        x1, x2 = _cayley_wing_ref(t[5], x1, x2)
    else:
        x0, x3 = _cayley_wing_ref(t[4], x0, x3)
        x1, x2 = _cayley_wing_ref(t[5], x1, x2)
        x0, x2 = _cayley_wing_ref(t[2], x0, x2)
        x1, x3 = _cayley_wing_ref(t[3], x1, x3)
        x0, x1 = _cayley_wing_ref(t[0], x0, x1)
        x2, x3 = _cayley_wing_ref(t[1], x2, x3)
    return torch.stack((x0, x1, x2, x3), dim=-2)


def carry_gamma_ref(u: torch.Tensor, eps_pos: float, eps_neg: float) -> torch.Tensor:
    if eps_pos <= 0.0 and eps_neg <= 0.0:
        return torch.ones_like(u)
    c = torch.where(u >= 0.0, torch.full_like(u, float(eps_pos)), torch.full_like(u, float(eps_neg)))
    c_pos = c > 0.0
    denom = torch.where(c_pos, c * c + u * u, torch.ones_like(u))
    return 1.0 + torch.where(c_pos, (c * u) * torch.rsqrt(denom), torch.zeros_like(u))


def ref_v23_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, D = x0.shape
    dh = D // g
    acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
    store_dt = torch.float64 if x0.dtype == torch.float64 else torch.bfloat16
    xf = x0.view(B * T, g, dh).to(acc_dt)
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6)
    sc = (1.0 / inv).squeeze(-1)
    xh1 = (xf * inv).to(store_dt)
    xh = xh1.unsqueeze(-2).expand(B * T, g, 4, dh).contiguous()
    return xh, sc


def ref_v23_step(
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
    use_gram: bool = True,
    port_mimo: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, G, Dh = y1.shape
    BT = B * T
    R = rc.shape[0]
    W = int(write_ports)
    dt = y1.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    store_dt = torch.float64 if dt == torch.float64 else torch.bfloat16

    xh = xh_in.view(B, T, G, 4, Dh).to(acc_dt)
    sc = sc_in.view(B, T, G).to(acc_dt)
    y1f = y1.to(acc_dt)
    y2f = y2.to(acc_dt) if W == 2 else y1f

    s2 = sc * sc
    ey1 = y1f.square().mean(dim=-1)
    parts = []

    if port_mimo:
        inv_y1 = torch.rsqrt(ey1.unsqueeze(-1) + Y_GEO_EPS)
        yh1 = y1f * inv_y1
        m1 = (xh * yh1.unsqueeze(-2)).mean(dim=-1)
        parts.append(m1)
        if W == 2:
            ey2 = y2f.square().mean(dim=-1)
            inv_y2 = torch.rsqrt(ey2.unsqueeze(-1) + Y_GEO_EPS)
            yh2 = y2f * inv_y2
            m2 = (xh * yh2.unsqueeze(-2)).mean(dim=-1)
            m12 = (yh1 * yh2).mean(dim=-1, keepdim=True)
            parts.extend([m2, m12])
    else:
        y_tot = (y1f + y2f) if W == 2 else y1f
        inv_y = torch.rsqrt(y_tot.square().mean(dim=-1, keepdim=True) + Y_GEO_EPS)
        y_hat = y_tot * inv_y
        m = (xh * y_hat.unsqueeze(-2)).mean(dim=-1)
        parts.append(m)

    e_x = xh.square().mean(dim=-1)
    r_cay = (e_x - 1.0) / (e_x + 1.0)
    parts.append(r_cay)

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
        parts.append(gram)

    g_rel_1 = ((ey1 - s2) / (ey1 + s2 + G_REL_EPS)).unsqueeze(-1)
    parts.append(g_rel_1)
    if W == 2:
        ey2_v = y2f.square().mean(dim=-1)
        g_rel_2 = ((ey2_v - s2) / (ey2_v + s2 + G_REL_EPS)).unsqueeze(-1)
        parts.append(g_rel_2)
    feat = torch.cat(parts, dim=-1)

    ctrl = ctrl_sem.to(acc_dt) + torch.einsum("btgf,gfc->btgc", feat, w_geo.to(acc_dt))

    p0_f = p0.to(acc_dt)[None, None, :, :]
    raw_t = p0_f[..., 0:6] + ctrl[..., 0:6]
    u_g = p0_f[..., 6:10] + ctrl[..., 6:10]
    w1 = 1.0 + p0_f[..., 10:14] + phi_rat_ref(ctrl[..., 10:14], C_OUT)

    x_full = xh * sc.unsqueeze(-1).unsqueeze(-1)
    b = cayley_so4_ref(x_full, raw_t, reverse=reverse_bf)
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    n = gam.unsqueeze(-1) * b + w1.unsqueeze(-1) * y1f.unsqueeze(-2)
    if W == 2:
        w2 = 1.0 + p0_f[..., 14:18] + phi_rat_ref(ctrl[..., 14:18], C_OUT)
        n = n + w2.unsqueeze(-1) * y2f.unsqueeze(-2)

    inv_o = torch.rsqrt(n.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
    sc_out = (1.0 / inv_o).reshape(BT, G)
    xh_out = (n * inv_o).reshape(BT, G, 4, Dh).to(store_dt)

    rc_f = rc.to(acc_dt)
    dr_off = 10 + 4 * W
    u_list = []
    for ri in range(R):
        c_r = ctrl[..., dr_off + 4 * ri : dr_off + 4 * ri + 4]
        dr_r = readout_ball_ref(c_r)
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
# Hybrid Fast Single-Warp Triton Kernels: Seed + Step (S=4)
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
    def _ld_wg(W_GEO, wg_b, row, C_DIM: tl.constexpr, c_offs, c_mask):
        return tl.load(W_GEO + wg_b + row * C_DIM + c_offs, mask=c_mask, other=0.0, eviction_policy="evict_last").to(tl.float32)

    @triton.jit
    def _ld_p0(P0, pb, IDX: tl.constexpr):
        return tl.load(P0 + pb + IDX, eviction_policy="evict_last").to(tl.float32)

    @triton.jit
    def _ld_rc(RC, rc_stride, ROLE: tl.constexpr, g64, S_IDX: tl.constexpr):
        return tl.load(RC + ROLE * rc_stride + g64 * 4 + S_IDX, eviction_policy="evict_last").to(tl.float32)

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
    def _write_delta_fwd_deriv(u):
        inv = tl.rsqrt(0.25 + u * u)
        return 0.5 * u * inv, 0.125 * inv * inv * inv

    @triton.jit
    def _readout_delta_fwd(c0, c1, c2, c3):
        cm = 0.25 * (c0 + c1 + c2 + c3)
        u0 = c0 - cm; u1 = c1 - cm; u2 = c2 - cm; u3 = c3 - cm
        q = 0.5 * tl.rsqrt(0.25 + 0.25 * (u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3))
        return u0, u1, u2, u3, q, q * u0, q * u1, q * u2, q * u3

    @triton.jit
    def _v23_seed_fwd_kernel(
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
    def _v23_seed_bwd_kernel(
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
    def _v23_step_fwd_kernel(
        XH_IN, SC_IN, Y1, Y2,
        P0, RC, W_GEO, CTRL_SEM,
        XH_OUT, SC_OUT, U_OUT,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, P0_DIM: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_GRAM: tl.constexpr, PORT_MIMO: tl.constexpr, CHANNEL_RC: tl.constexpr, GATHER: tl.constexpr,
    ):
        """Register-hoisted W_GEO/P0 forward kernel with C_OUT=0.50 soft-cap & L1-cached CHANNEL_RC."""
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        c_offs = tl.arange(0, 32)
        c_hi = c_offs + 32
        c_mask = c_offs < C_DIM
        pb = g64 * P0_DIM
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4
        M_DIM: tl.constexpr = 9 if (PORT_MIMO and W == 2) else 4
        RCAY_OFF: tl.constexpr = M_DIM
        GRAM_OFF: tl.constexpr = M_DIM + 4
        GREL_OFF: tl.constexpr = M_DIM + 4 + (6 if USE_GRAM else 0)

        p0_0 = _ld_p0(P0, pb, 0); p0_1 = _ld_p0(P0, pb, 1); p0_2 = _ld_p0(P0, pb, 2)
        p0_3 = _ld_p0(P0, pb, 3); p0_4 = _ld_p0(P0, pb, 4); p0_5 = _ld_p0(P0, pb, 5)
        p0_6 = _ld_p0(P0, pb, 6); p0_7 = _ld_p0(P0, pb, 7); p0_8 = _ld_p0(P0, pb, 8); p0_9 = _ld_p0(P0, pb, 9)
        p0_10 = 1.0 + _ld_p0(P0, pb, 10); p0_11 = 1.0 + _ld_p0(P0, pb, 11)
        p0_12 = 1.0 + _ld_p0(P0, pb, 12); p0_13 = 1.0 + _ld_p0(P0, pb, 13)
        if W == 2:
            p0_14 = 1.0 + _ld_p0(P0, pb, 14); p0_15 = 1.0 + _ld_p0(P0, pb, 15)
            p0_16 = 1.0 + _ld_p0(P0, pb, 16); p0_17 = 1.0 + _ld_p0(P0, pb, 17)

        if not CHANNEL_RC:
            rc00 = _ld_rc(RC, rc_stride, 0, g64, 0); rc01 = _ld_rc(RC, rc_stride, 0, g64, 1)
            rc02 = _ld_rc(RC, rc_stride, 0, g64, 2); rc03 = _ld_rc(RC, rc_stride, 0, g64, 3)
            if R == 3:
                rc10 = _ld_rc(RC, rc_stride, 1, g64, 0); rc11 = _ld_rc(RC, rc_stride, 1, g64, 1)
                rc12 = _ld_rc(RC, rc_stride, 1, g64, 2); rc13 = _ld_rc(RC, rc_stride, 1, g64, 3)
                rc20 = _ld_rc(RC, rc_stride, 2, g64, 0); rc21 = _ld_rc(RC, rc_stride, 2, g64, 1)
                rc22 = _ld_rc(RC, rc_stride, 2, g64, 2); rc23 = _ld_rc(RC, rc_stride, 2, g64, 3)

        wg_m1_0 = _ld_wg(W_GEO, wg_b, 0, C_DIM, c_offs, c_mask)
        wg_m1_1 = _ld_wg(W_GEO, wg_b, 1, C_DIM, c_offs, c_mask)
        wg_m1_2 = _ld_wg(W_GEO, wg_b, 2, C_DIM, c_offs, c_mask)
        wg_m1_3 = _ld_wg(W_GEO, wg_b, 3, C_DIM, c_offs, c_mask)
        if PORT_MIMO and W == 2:
            wg_m2_0 = _ld_wg(W_GEO, wg_b, 4, C_DIM, c_offs, c_mask)
            wg_m2_1 = _ld_wg(W_GEO, wg_b, 5, C_DIM, c_offs, c_mask)
            wg_m2_2 = _ld_wg(W_GEO, wg_b, 6, C_DIM, c_offs, c_mask)
            wg_m2_3 = _ld_wg(W_GEO, wg_b, 7, C_DIM, c_offs, c_mask)
            wg_m12 = _ld_wg(W_GEO, wg_b, 8, C_DIM, c_offs, c_mask)
        wg_rc0 = _ld_wg(W_GEO, wg_b, RCAY_OFF + 0, C_DIM, c_offs, c_mask)
        wg_rc1 = _ld_wg(W_GEO, wg_b, RCAY_OFF + 1, C_DIM, c_offs, c_mask)
        wg_rc2 = _ld_wg(W_GEO, wg_b, RCAY_OFF + 2, C_DIM, c_offs, c_mask)
        wg_rc3 = _ld_wg(W_GEO, wg_b, RCAY_OFF + 3, C_DIM, c_offs, c_mask)
        if USE_GRAM:
            wg_g0 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 0, C_DIM, c_offs, c_mask)
            wg_g1 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 1, C_DIM, c_offs, c_mask)
            wg_g2 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 2, C_DIM, c_offs, c_mask)
            wg_g3 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 3, C_DIM, c_offs, c_mask)
            wg_g4 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 4, C_DIM, c_offs, c_mask)
            wg_g5 = _ld_wg(W_GEO, wg_b, GRAM_OFF + 5, C_DIM, c_offs, c_mask)
        wg_gr1 = _ld_wg(W_GEO, wg_b, GREL_OFF + 0, C_DIM, c_offs, c_mask)
        if W == 2:
            wg_gr2 = _ld_wg(W_GEO, wg_b, GREL_OFF + 1, C_DIM, c_offs, c_mask)

        bt_start = chunk64 * CHUNK_T
        bt_end = tl.minimum(bt_start + CHUNK_T, BT)
        for bt in range(bt_start, bt_end):
            bg = bt.to(tl.int64) * G + g64
            xb = bg * 256
            db = bg * 64
            cb = bg * C_DIM

            s_in = tl.load(SC_IN + bg).to(tl.float32)
            s2 = s_in * s_in
            xh0_a = tl.load(XH_IN + xb + 0 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh0_b = tl.load(XH_IN + xb + 0 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh1_a = tl.load(XH_IN + xb + 64 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh1_b = tl.load(XH_IN + xb + 64 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh2_a = tl.load(XH_IN + xb + 128 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh2_b = tl.load(XH_IN + xb + 128 + c_hi, eviction_policy="evict_first").to(tl.float32)
            xh3_a = tl.load(XH_IN + xb + 192 + c_offs, eviction_policy="evict_first").to(tl.float32)
            xh3_b = tl.load(XH_IN + xb + 192 + c_hi, eviction_policy="evict_first").to(tl.float32)

            y1_a = tl.load(Y1 + db + c_offs).to(tl.float32)
            y1_b = tl.load(Y1 + db + c_hi).to(tl.float32)
            ey1 = _dot64(y1_a, y1_b, y1_a, y1_b) * (1.0 / 64.0)
            if W == 2:
                y2_a = tl.load(Y2 + db + c_offs).to(tl.float32)
                y2_b = tl.load(Y2 + db + c_hi).to(tl.float32)
                ey2 = _dot64(y2_a, y2_b, y2_a, y2_b) * (1.0 / 64.0)

            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if PORT_MIMO:
                inv_y1 = tl.rsqrt(ey1 + 1e-3)
                cf += ((_dot64(xh0_a, xh0_b, y1_a, y1_b) * inv_y1) * (1.0 / 64.0)) * wg_m1_0
                cf += ((_dot64(xh1_a, xh1_b, y1_a, y1_b) * inv_y1) * (1.0 / 64.0)) * wg_m1_1
                cf += ((_dot64(xh2_a, xh2_b, y1_a, y1_b) * inv_y1) * (1.0 / 64.0)) * wg_m1_2
                cf += ((_dot64(xh3_a, xh3_b, y1_a, y1_b) * inv_y1) * (1.0 / 64.0)) * wg_m1_3
                if W == 2:
                    inv_y2 = tl.rsqrt(ey2 + 1e-3)
                    cf += ((_dot64(xh0_a, xh0_b, y2_a, y2_b) * inv_y2) * (1.0 / 64.0)) * wg_m2_0
                    cf += ((_dot64(xh1_a, xh1_b, y2_a, y2_b) * inv_y2) * (1.0 / 64.0)) * wg_m2_1
                    cf += ((_dot64(xh2_a, xh2_b, y2_a, y2_b) * inv_y2) * (1.0 / 64.0)) * wg_m2_2
                    cf += ((_dot64(xh3_a, xh3_b, y2_a, y2_b) * inv_y2) * (1.0 / 64.0)) * wg_m2_3
                    cf += ((_dot64(y1_a, y1_b, y2_a, y2_b) * (inv_y1 * inv_y2)) * (1.0 / 64.0)) * wg_m12
            else:
                if W == 2:
                    yt_a = y1_a + y2_a; yt_b = y1_b + y2_b
                else:
                    yt_a = y1_a; yt_b = y1_b
                inv_y = tl.rsqrt(_dot64(yt_a, yt_b, yt_a, yt_b) * (1.0 / 64.0) + 1e-3)
                cf += ((_dot64(xh0_a, xh0_b, yt_a, yt_b) * inv_y) * (1.0 / 64.0)) * wg_m1_0
                cf += ((_dot64(xh1_a, xh1_b, yt_a, yt_b) * inv_y) * (1.0 / 64.0)) * wg_m1_1
                cf += ((_dot64(xh2_a, xh2_b, yt_a, yt_b) * inv_y) * (1.0 / 64.0)) * wg_m1_2
                cf += ((_dot64(xh3_a, xh3_b, yt_a, yt_b) * inv_y) * (1.0 / 64.0)) * wg_m1_3

            e0 = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            e1 = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            e2 = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            e3 = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            cf += ((e0 - 1.0) / (e0 + 1.0)) * wg_rc0
            cf += ((e1 - 1.0) / (e1 + 1.0)) * wg_rc1
            cf += ((e2 - 1.0) / (e2 + 1.0)) * wg_rc2
            cf += ((e3 - 1.0) / (e3 + 1.0)) * wg_rc3
            if USE_GRAM:
                cf += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * wg_g0
                cf += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * wg_g1
                cf += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg_g2
                cf += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * wg_g3
                cf += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg_g4
                cf += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * wg_g5

            cf += ((ey1 - s2) / (ey1 + s2 + 1e-6)) * wg_gr1
            if W == 2:
                cf += ((ey2 - s2) / (ey2 + s2 + 1e-6)) * wg_gr2

            x0_a = xh0_a * s_in; x0_b = xh0_b * s_in
            x1_a = xh1_a * s_in; x1_b = xh1_b * s_in
            x2_a = xh2_a * s_in; x2_b = xh2_b * s_in
            x3_a = xh3_a * s_in; x3_b = xh3_b * s_in
            t0 = p0_0 + _control_value(cf, 0, GATHER); t1 = p0_1 + _control_value(cf, 1, GATHER)
            t2 = p0_2 + _control_value(cf, 2, GATHER); t3 = p0_3 + _control_value(cf, 3, GATHER)
            t4 = p0_4 + _control_value(cf, 4, GATHER); t5 = p0_5 + _control_value(cf, 5, GATHER)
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

            dw1_0, _ = _write_delta_fwd_deriv(_control_value(cf, 10, GATHER))
            dw1_1, _ = _write_delta_fwd_deriv(_control_value(cf, 11, GATHER))
            dw1_2, _ = _write_delta_fwd_deriv(_control_value(cf, 12, GATHER))
            dw1_3, _ = _write_delta_fwd_deriv(_control_value(cf, 13, GATHER))
            w1_0 = p0_10 + dw1_0; w1_1 = p0_11 + dw1_1; w1_2 = p0_12 + dw1_2; w1_3 = p0_13 + dw1_3
            n0_a = x0_a * gam0 + w1_0 * y1_a; n0_b = x0_b * gam0 + w1_0 * y1_b
            n1_a = x1_a * gam1 + w1_1 * y1_a; n1_b = x1_b * gam1 + w1_1 * y1_b
            n2_a = x2_a * gam2 + w1_2 * y1_a; n2_b = x2_b * gam2 + w1_2 * y1_b
            n3_a = x3_a * gam3 + w1_3 * y1_a; n3_b = x3_b * gam3 + w1_3 * y1_b
            if W == 2:
                dw2_0, _ = _write_delta_fwd_deriv(_control_value(cf, 14, GATHER))
                dw2_1, _ = _write_delta_fwd_deriv(_control_value(cf, 15, GATHER))
                dw2_2, _ = _write_delta_fwd_deriv(_control_value(cf, 16, GATHER))
                dw2_3, _ = _write_delta_fwd_deriv(_control_value(cf, 17, GATHER))
                w2_0 = p0_14 + dw2_0; w2_1 = p0_15 + dw2_1; w2_2 = p0_16 + dw2_2; w2_3 = p0_17 + dw2_3
                n0_a += w2_0 * y2_a; n0_b += w2_0 * y2_b
                n1_a += w2_1 * y2_a; n1_b += w2_1 * y2_b
                n2_a += w2_2 * y2_a; n2_b += w2_2 * y2_b
                n3_a += w2_3 * y2_a; n3_b += w2_3 * y2_b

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

            _, _, _, _, _, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                _control_value(cf, P0_DIM + 0, GATHER), _control_value(cf, P0_DIM + 1, GATHER),
                _control_value(cf, P0_DIM + 2, GATHER), _control_value(cf, P0_DIM + 3, GATHER),
            )
            if CHANNEL_RC:
                rb0 = (0 * G + g64) * 256
                u0_a = (
                    (tl.load(RC + rb0 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                    + (tl.load(RC + rb0 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                    + (tl.load(RC + rb0 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                    + (tl.load(RC + rb0 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                )
                u0_b = (
                    (tl.load(RC + rb0 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                    + (tl.load(RC + rb0 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                    + (tl.load(RC + rb0 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                    + (tl.load(RC + rb0 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                )
            else:
                wr0 = rc00 + dr0; wr1 = rc01 + dr1; wr2 = rc02 + dr2; wr3 = rc03 + dr3
                u0_a = wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a
                u0_b = wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b
            tl.store(U_OUT + 0 * BT_D + db + c_offs, u0_a.to(U_OUT.dtype.element_ty))
            tl.store(U_OUT + 0 * BT_D + db + c_hi, u0_b.to(U_OUT.dtype.element_ty))

            if R == 3:
                _, _, _, _, _, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                    _control_value(cf, P0_DIM + 4, GATHER), _control_value(cf, P0_DIM + 5, GATHER),
                    _control_value(cf, P0_DIM + 6, GATHER), _control_value(cf, P0_DIM + 7, GATHER),
                )
                if CHANNEL_RC:
                    rb1 = (1 * G + g64) * 256
                    u1_a = (
                        (tl.load(RC + rb1 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                        + (tl.load(RC + rb1 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                        + (tl.load(RC + rb1 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                        + (tl.load(RC + rb1 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                    )
                    u1_b = (
                        (tl.load(RC + rb1 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                        + (tl.load(RC + rb1 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                        + (tl.load(RC + rb1 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                        + (tl.load(RC + rb1 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                    )
                else:
                    wr0 = rc10 + dr0; wr1 = rc11 + dr1; wr2 = rc12 + dr2; wr3 = rc13 + dr3
                    u1_a = wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a
                    u1_b = wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b
                tl.store(U_OUT + 1 * BT_D + db + c_offs, u1_a.to(U_OUT.dtype.element_ty))
                tl.store(U_OUT + 1 * BT_D + db + c_hi, u1_b.to(U_OUT.dtype.element_ty))

                _, _, _, _, _, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                    _control_value(cf, P0_DIM + 8, GATHER), _control_value(cf, P0_DIM + 9, GATHER),
                    _control_value(cf, P0_DIM + 10, GATHER), _control_value(cf, P0_DIM + 11, GATHER),
                )
                if CHANNEL_RC:
                    rb2 = (2 * G + g64) * 256
                    u2_a = (
                        (tl.load(RC + rb2 + 0 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_a
                        + (tl.load(RC + rb2 + 64 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_a
                        + (tl.load(RC + rb2 + 128 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_a
                        + (tl.load(RC + rb2 + 192 + c_offs, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_a
                    )
                    u2_b = (
                        (tl.load(RC + rb2 + 0 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr0) * n0_b
                        + (tl.load(RC + rb2 + 64 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr1) * n1_b
                        + (tl.load(RC + rb2 + 128 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr2) * n2_b
                        + (tl.load(RC + rb2 + 192 + c_hi, eviction_policy="evict_last").to(tl.float32) + dr3) * n3_b
                    )
                else:
                    wr0 = rc20 + dr0; wr1 = rc21 + dr1; wr2 = rc22 + dr2; wr3 = rc23 + dr3
                    u2_a = wr0 * n0_a + wr1 * n1_a + wr2 * n2_a + wr3 * n3_a
                    u2_b = wr0 * n0_b + wr1 * n1_b + wr2 * n2_b + wr3 * n3_b
                tl.store(U_OUT + 2 * BT_D + db + c_offs, u2_a.to(U_OUT.dtype.element_ty))
                tl.store(U_OUT + 2 * BT_D + db + c_hi, u2_b.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _v23_step_bwd_kernel(
        XH_IN, SC_IN, Y1, Y2,
        P0, RC, W_GEO, CTRL_SEM,
        DXH_OUT, DSC_OUT, DU_OUT,
        DXH_IN, DSC_IN, DY1, DY2, DCTRL_SEM, GPART, GPART_RC,
        BT: tl.int64, BT_D: tl.int64,
        G: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
        F_DIM: tl.constexpr, P0_DIM: tl.constexpr, C_DIM: tl.constexpr,
        GPART_ROWS: tl.constexpr, CHUNK_T: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr,
        REVERSE_BF: tl.constexpr, USE_DAMP: tl.constexpr,
        USE_GRAM: tl.constexpr, PORT_MIMO: tl.constexpr, CHANNEL_RC: tl.constexpr, GATHER: tl.constexpr,
    ):
        """Register-relieved L1-streamed fp32 backward (#74 §3: recomputes invariants after reverse Cayley, 0 spills, 0 SMEM)."""
        g64 = tl.program_id(0).to(tl.int64)
        chunk64 = tl.program_id(1).to(tl.int64)
        c_offs = tl.arange(0, 32)
        c_hi = c_offs + 32
        c_mask = c_offs < C_DIM
        pb = g64 * P0_DIM
        wg_b = g64 * (F_DIM * C_DIM)
        rc_stride = G * 4
        M_DIM: tl.constexpr = 9 if (PORT_MIMO and W == 2) else 4
        RCAY_OFF: tl.constexpr = M_DIM
        GRAM_OFF: tl.constexpr = M_DIM + 4
        GREL_OFF: tl.constexpr = M_DIM + 4 + (6 if USE_GRAM else 0)

        gp0_acc = tl.zeros([32], dtype=tl.float32)
        if not CHANNEL_RC:
            grc_acc = tl.zeros([32], dtype=tl.float32)
        gwg_m1_0 = tl.zeros([32], dtype=tl.float32); gwg_m1_1 = tl.zeros([32], dtype=tl.float32)
        gwg_m1_2 = tl.zeros([32], dtype=tl.float32); gwg_m1_3 = tl.zeros([32], dtype=tl.float32)
        if PORT_MIMO and W == 2:
            gwg_m2_0 = tl.zeros([32], dtype=tl.float32); gwg_m2_1 = tl.zeros([32], dtype=tl.float32)
            gwg_m2_2 = tl.zeros([32], dtype=tl.float32); gwg_m2_3 = tl.zeros([32], dtype=tl.float32)
            gwg_m12 = tl.zeros([32], dtype=tl.float32)
        gwg_rc0 = tl.zeros([32], dtype=tl.float32); gwg_rc1 = tl.zeros([32], dtype=tl.float32)
        gwg_rc2 = tl.zeros([32], dtype=tl.float32); gwg_rc3 = tl.zeros([32], dtype=tl.float32)
        if USE_GRAM:
            gwg_g0 = tl.zeros([32], dtype=tl.float32); gwg_g1 = tl.zeros([32], dtype=tl.float32)
            gwg_g2 = tl.zeros([32], dtype=tl.float32); gwg_g3 = tl.zeros([32], dtype=tl.float32)
            gwg_g4 = tl.zeros([32], dtype=tl.float32); gwg_g5 = tl.zeros([32], dtype=tl.float32)
        gwg_gr1 = tl.zeros([32], dtype=tl.float32)
        if W == 2:
            gwg_gr2 = tl.zeros([32], dtype=tl.float32)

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

            y1_a = tl.load(Y1 + db + c_offs).to(tl.float32)
            y1_b = tl.load(Y1 + db + c_hi).to(tl.float32)
            if W == 2:
                y2_a = tl.load(Y2 + db + c_offs).to(tl.float32)
                y2_b = tl.load(Y2 + db + c_hi).to(tl.float32)

            # Stage 1: Build cf ONLY, all *_f temporaries die immediately before Forward Cayley!
            cf = tl.load(CTRL_SEM + cb + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            ey1_f = _dot64(y1_a, y1_b, y1_a, y1_b) * (1.0 / 64.0)
            s2_f = s_in * s_in
            if PORT_MIMO:
                inv_y1_f = tl.rsqrt(ey1_f + 1e-3)
                cf += ((_dot64(xh0_a, xh0_b, y1_a, y1_b) * inv_y1_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 0, C_DIM, c_offs, c_mask)
                cf += ((_dot64(xh1_a, xh1_b, y1_a, y1_b) * inv_y1_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 1, C_DIM, c_offs, c_mask)
                cf += ((_dot64(xh2_a, xh2_b, y1_a, y1_b) * inv_y1_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 2, C_DIM, c_offs, c_mask)
                cf += ((_dot64(xh3_a, xh3_b, y1_a, y1_b) * inv_y1_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 3, C_DIM, c_offs, c_mask)
                if W == 2:
                    ey2_f = _dot64(y2_a, y2_b, y2_a, y2_b) * (1.0 / 64.0)
                    inv_y2_f = tl.rsqrt(ey2_f + 1e-3)
                    cf += ((_dot64(xh0_a, xh0_b, y2_a, y2_b) * inv_y2_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 4, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh1_a, xh1_b, y2_a, y2_b) * inv_y2_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 5, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh2_a, xh2_b, y2_a, y2_b) * inv_y2_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 6, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh3_a, xh3_b, y2_a, y2_b) * inv_y2_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 7, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(y1_a, y1_b, y2_a, y2_b) * (inv_y1_f * inv_y2_f)) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 8, C_DIM, c_offs, c_mask)
            else:
                if W == 2:
                    inv_y_f = tl.rsqrt(_dot64(y1_a + y2_a, y1_b + y2_b, y1_a + y2_a, y1_b + y2_b) * (1.0 / 64.0) + 1e-3)
                    cf += ((_dot64(xh0_a, xh0_b, y1_a + y2_a, y1_b + y2_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 0, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh1_a, xh1_b, y1_a + y2_a, y1_b + y2_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 1, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh2_a, xh2_b, y1_a + y2_a, y1_b + y2_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 2, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh3_a, xh3_b, y1_a + y2_a, y1_b + y2_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 3, C_DIM, c_offs, c_mask)
                else:
                    inv_y_f = tl.rsqrt(ey1_f + 1e-3)
                    cf += ((_dot64(xh0_a, xh0_b, y1_a, y1_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 0, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh1_a, xh1_b, y1_a, y1_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 1, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh2_a, xh2_b, y1_a, y1_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 2, C_DIM, c_offs, c_mask)
                    cf += ((_dot64(xh3_a, xh3_b, y1_a, y1_b) * inv_y_f) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, 3, C_DIM, c_offs, c_mask)

            e0_f = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            cf += ((e0_f - 1.0) / (e0_f + 1.0)) * _ld_wg(W_GEO, wg_b, RCAY_OFF + 0, C_DIM, c_offs, c_mask)
            e1_f = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            cf += ((e1_f - 1.0) / (e1_f + 1.0)) * _ld_wg(W_GEO, wg_b, RCAY_OFF + 1, C_DIM, c_offs, c_mask)
            e2_f = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            cf += ((e2_f - 1.0) / (e2_f + 1.0)) * _ld_wg(W_GEO, wg_b, RCAY_OFF + 2, C_DIM, c_offs, c_mask)
            e3_f = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            cf += ((e3_f - 1.0) / (e3_f + 1.0)) * _ld_wg(W_GEO, wg_b, RCAY_OFF + 3, C_DIM, c_offs, c_mask)

            if USE_GRAM:
                cf += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 0, C_DIM, c_offs, c_mask)
                cf += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 1, C_DIM, c_offs, c_mask)
                cf += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 2, C_DIM, c_offs, c_mask)
                cf += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 3, C_DIM, c_offs, c_mask)
                cf += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 4, C_DIM, c_offs, c_mask)
                cf += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * _ld_wg(W_GEO, wg_b, GRAM_OFF + 5, C_DIM, c_offs, c_mask)

            cf += ((ey1_f - s2_f) / (ey1_f + s2_f + 1e-6)) * _ld_wg(W_GEO, wg_b, GREL_OFF + 0, C_DIM, c_offs, c_mask)
            if W == 2:
                ey2_gf = _dot64(y2_a, y2_b, y2_a, y2_b) * (1.0 / 64.0)
                cf += ((ey2_gf - s2_f) / (ey2_gf + s2_f + 1e-6)) * _ld_wg(W_GEO, wg_b, GREL_OFF + 1, C_DIM, c_offs, c_mask)

            # Stage 2: Forward Cayley + Write + Readout + Reverse Cayley
            b0_a = xh0_a * s_in; b0_b = xh0_b * s_in
            b1_a = xh1_a * s_in; b1_b = xh1_b * s_in
            b2_a = xh2_a * s_in; b2_b = xh2_b * s_in
            b3_a = xh3_a * s_in; b3_b = xh3_b * s_in
            t0 = _ld_p0(P0, pb, 0) + _control_value(cf, 0, GATHER)
            t1 = _ld_p0(P0, pb, 1) + _control_value(cf, 1, GATHER)
            t2 = _ld_p0(P0, pb, 2) + _control_value(cf, 2, GATHER)
            t3 = _ld_p0(P0, pb, 3) + _control_value(cf, 3, GATHER)
            t4 = _ld_p0(P0, pb, 4) + _control_value(cf, 4, GATHER)
            t5 = _ld_p0(P0, pb, 5) + _control_value(cf, 5, GATHER)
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

            gam0, dg0 = _carry_gamma_fwd_deriv(_ld_p0(P0, pb, 6) + _control_value(cf, 6, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, dg1 = _carry_gamma_fwd_deriv(_ld_p0(P0, pb, 7) + _control_value(cf, 7, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, dg2 = _carry_gamma_fwd_deriv(_ld_p0(P0, pb, 8) + _control_value(cf, 8, GATHER), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, dg3 = _carry_gamma_fwd_deriv(_ld_p0(P0, pb, 9) + _control_value(cf, 9, GATHER), EPS_POS, EPS_NEG, USE_DAMP)

            dw1_0, ddw1_0 = _write_delta_fwd_deriv(_control_value(cf, 10, GATHER))
            dw1_1, ddw1_1 = _write_delta_fwd_deriv(_control_value(cf, 11, GATHER))
            dw1_2, ddw1_2 = _write_delta_fwd_deriv(_control_value(cf, 12, GATHER))
            dw1_3, ddw1_3 = _write_delta_fwd_deriv(_control_value(cf, 13, GATHER))
            w1_0 = (1.0 + _ld_p0(P0, pb, 10)) + dw1_0
            w1_1 = (1.0 + _ld_p0(P0, pb, 11)) + dw1_1
            w1_2 = (1.0 + _ld_p0(P0, pb, 12)) + dw1_2
            w1_3 = (1.0 + _ld_p0(P0, pb, 13)) + dw1_3
            n0_a = b0_a * gam0 + w1_0 * y1_a; n0_b = b0_b * gam0 + w1_0 * y1_b
            n1_a = b1_a * gam1 + w1_1 * y1_a; n1_b = b1_b * gam1 + w1_1 * y1_b
            n2_a = b2_a * gam2 + w1_2 * y1_a; n2_b = b2_b * gam2 + w1_2 * y1_b
            n3_a = b3_a * gam3 + w1_3 * y1_a; n3_b = b3_b * gam3 + w1_3 * y1_b
            if W == 2:
                dw2_0, ddw2_0 = _write_delta_fwd_deriv(_control_value(cf, 14, GATHER))
                dw2_1, ddw2_1 = _write_delta_fwd_deriv(_control_value(cf, 15, GATHER))
                dw2_2, ddw2_2 = _write_delta_fwd_deriv(_control_value(cf, 16, GATHER))
                dw2_3, ddw2_3 = _write_delta_fwd_deriv(_control_value(cf, 17, GATHER))
                w2_0 = (1.0 + _ld_p0(P0, pb, 14)) + dw2_0
                w2_1 = (1.0 + _ld_p0(P0, pb, 15)) + dw2_1
                w2_2 = (1.0 + _ld_p0(P0, pb, 16)) + dw2_2
                w2_3 = (1.0 + _ld_p0(P0, pb, 17)) + dw2_3
                n0_a += w2_0 * y2_a; n0_b += w2_0 * y2_b
                n1_a += w2_1 * y2_a; n1_b += w2_1 * y2_b
                n2_a += w2_2 * y2_a; n2_b += w2_2 * y2_b
                n3_a += w2_3 * y2_a; n3_b += w2_3 * y2_b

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
            c_no = (dsco * (1.0 / 256.0) - inv_o * dot_o) * inv_o
            gn0_a = inv_o * dxo0_a + c_no * n0_a; gn0_b = inv_o * dxo0_b + c_no * n0_b
            gn1_a = inv_o * dxo1_a + c_no * n1_a; gn1_b = inv_o * dxo1_b + c_no * n1_b
            gn2_a = inv_o * dxo2_a + c_no * n2_a; gn2_b = inv_o * dxo2_b + c_no * n2_b
            gn3_a = inv_o * dxo3_a + c_no * n3_a; gn3_b = inv_o * dxo3_b + c_no * n3_b

            dctrl_v = tl.zeros([32], dtype=tl.float32)

            # Role 0 readout backward (exact 1-rsqrt S_4-isotropic zero-sum 4-ball)
            u0, u1, u2, u3, q, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                _control_value(cf, P0_DIM + 0, GATHER), _control_value(cf, P0_DIM + 1, GATHER),
                _control_value(cf, P0_DIM + 2, GATHER), _control_value(cf, P0_DIM + 3, GATHER),
            )
            du_a = tl.load(DU_OUT + 0 * BT_D + db + c_offs).to(tl.float32)
            du_b = tl.load(DU_OUT + 0 * BT_D + db + c_hi).to(tl.float32)
            gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
            gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
            gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
            gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
            q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
            dctrl_v += (
                tl.where(c_offs == (P0_DIM + 0), q * gv0 - q3_dot * u0, 0.0)
                + tl.where(c_offs == (P0_DIM + 1), q * gv1 - q3_dot * u1, 0.0)
                + tl.where(c_offs == (P0_DIM + 2), q * gv2 - q3_dot * u2, 0.0)
                + tl.where(c_offs == (P0_DIM + 3), q * gv3 - q3_dot * u3, 0.0)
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
                wr0 = _ld_rc(RC, rc_stride, 0, g64, 0) + dr0
                wr1 = _ld_rc(RC, rc_stride, 0, g64, 1) + dr1
                wr2 = _ld_rc(RC, rc_stride, 0, g64, 2) + dr2
                wr3 = _ld_rc(RC, rc_stride, 0, g64, 3) + dr3
                gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

            if R == 3:
                u0, u1, u2, u3, q, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                    _control_value(cf, P0_DIM + 4, GATHER), _control_value(cf, P0_DIM + 5, GATHER),
                    _control_value(cf, P0_DIM + 6, GATHER), _control_value(cf, P0_DIM + 7, GATHER),
                )
                du_a = tl.load(DU_OUT + 1 * BT_D + db + c_offs).to(tl.float32)
                du_b = tl.load(DU_OUT + 1 * BT_D + db + c_hi).to(tl.float32)
                gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
                gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
                q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
                dctrl_v += (
                    tl.where(c_offs == (P0_DIM + 4), q * gv0 - q3_dot * u0, 0.0)
                    + tl.where(c_offs == (P0_DIM + 5), q * gv1 - q3_dot * u1, 0.0)
                    + tl.where(c_offs == (P0_DIM + 6), q * gv2 - q3_dot * u2, 0.0)
                    + tl.where(c_offs == (P0_DIM + 7), q * gv3 - q3_dot * u3, 0.0)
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
                    wr0 = _ld_rc(RC, rc_stride, 1, g64, 0) + dr0
                    wr1 = _ld_rc(RC, rc_stride, 1, g64, 1) + dr1
                    wr2 = _ld_rc(RC, rc_stride, 1, g64, 2) + dr2
                    wr3 = _ld_rc(RC, rc_stride, 1, g64, 3) + dr3
                    gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                    gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                    gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                    gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

                u0, u1, u2, u3, q, dr0, dr1, dr2, dr3 = _readout_delta_fwd(
                    _control_value(cf, P0_DIM + 8, GATHER), _control_value(cf, P0_DIM + 9, GATHER),
                    _control_value(cf, P0_DIM + 10, GATHER), _control_value(cf, P0_DIM + 11, GATHER),
                )
                du_a = tl.load(DU_OUT + 2 * BT_D + db + c_offs).to(tl.float32)
                du_b = tl.load(DU_OUT + 2 * BT_D + db + c_hi).to(tl.float32)
                gd0 = _dot64(du_a, du_b, n0_a, n0_b); gd1 = _dot64(du_a, du_b, n1_a, n1_b)
                gd2 = _dot64(du_a, du_b, n2_a, n2_b); gd3 = _dot64(du_a, du_b, n3_a, n3_b)
                gdm = 0.25 * (gd0 + gd1 + gd2 + gd3)
                gv0 = gd0 - gdm; gv1 = gd1 - gdm; gv2 = gd2 - gdm; gv3 = gd3 - gdm
                q3_dot = (q * q * q) * (gv0 * u0 + gv1 * u1 + gv2 * u2 + gv3 * u3)
                dctrl_v += (
                    tl.where(c_offs == (P0_DIM + 8), q * gv0 - q3_dot * u0, 0.0)
                    + tl.where(c_offs == (P0_DIM + 9), q * gv1 - q3_dot * u1, 0.0)
                    + tl.where(c_offs == (P0_DIM + 10), q * gv2 - q3_dot * u2, 0.0)
                    + tl.where(c_offs == (P0_DIM + 11), q * gv3 - q3_dot * u3, 0.0)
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
                    wr0 = _ld_rc(RC, rc_stride, 2, g64, 0) + dr0
                    wr1 = _ld_rc(RC, rc_stride, 2, g64, 1) + dr1
                    wr2 = _ld_rc(RC, rc_stride, 2, g64, 2) + dr2
                    wr3 = _ld_rc(RC, rc_stride, 2, g64, 3) + dr3
                    gn0_a += wr0 * du_a; gn0_b += wr0 * du_b
                    gn1_a += wr1 * du_a; gn1_b += wr1 * du_b
                    gn2_a += wr2 * du_a; gn2_b += wr2 * du_b
                    gn3_a += wr3 * du_a; gn3_b += wr3 * du_b

            # Write gradients: dp0 gets unscaled gw, dctrl_v gets gw * (0.125 * inv^3)
            gw1_0 = _dot64(gn0_a, gn0_b, y1_a, y1_b)
            gw1_1 = _dot64(gn1_a, gn1_b, y1_a, y1_b)
            gw1_2 = _dot64(gn2_a, gn2_b, y1_a, y1_b)
            gw1_3 = _dot64(gn3_a, gn3_b, y1_a, y1_b)
            gp0_acc += (
                tl.where(c_offs == 10, gw1_0, 0.0)
                + tl.where(c_offs == 11, gw1_1, 0.0)
                + tl.where(c_offs == 12, gw1_2, 0.0)
                + tl.where(c_offs == 13, gw1_3, 0.0)
            )
            dctrl_v += (
                tl.where(c_offs == 10, gw1_0 * ddw1_0, 0.0)
                + tl.where(c_offs == 11, gw1_1 * ddw1_1, 0.0)
                + tl.where(c_offs == 12, gw1_2 * ddw1_2, 0.0)
                + tl.where(c_offs == 13, gw1_3 * ddw1_3, 0.0)
            )
            gy1_a = gn0_a * w1_0 + gn1_a * w1_1 + gn2_a * w1_2 + gn3_a * w1_3
            gy1_b = gn0_b * w1_0 + gn1_b * w1_1 + gn2_b * w1_2 + gn3_b * w1_3
            if W == 2:
                gw2_0 = _dot64(gn0_a, gn0_b, y2_a, y2_b)
                gw2_1 = _dot64(gn1_a, gn1_b, y2_a, y2_b)
                gw2_2 = _dot64(gn2_a, gn2_b, y2_a, y2_b)
                gw2_3 = _dot64(gn3_a, gn3_b, y2_a, y2_b)
                gp0_acc += (
                    tl.where(c_offs == 14, gw2_0, 0.0)
                    + tl.where(c_offs == 15, gw2_1, 0.0)
                    + tl.where(c_offs == 16, gw2_2, 0.0)
                    + tl.where(c_offs == 17, gw2_3, 0.0)
                )
                dctrl_v += (
                    tl.where(c_offs == 14, gw2_0 * ddw2_0, 0.0)
                    + tl.where(c_offs == 15, gw2_1 * ddw2_1, 0.0)
                    + tl.where(c_offs == 16, gw2_2 * ddw2_2, 0.0)
                    + tl.where(c_offs == 17, gw2_3 * ddw2_3, 0.0)
                )
                gy2_a = gn0_a * w2_0 + gn1_a * w2_1 + gn2_a * w2_2 + gn3_a * w2_3
                gy2_b = gn0_b * w2_0 + gn1_b * w2_1 + gn2_b * w2_2 + gn3_b * w2_3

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

            # Stage 3: b0..b3, n0..n3, t0..5, gam0..3 are now DEAD, recompute geometric invariants in registers!
            s2_b = s_in * s_in
            ey1_b = _dot64(y1_a, y1_b, y1_a, y1_b) * (1.0 / 64.0)
            e0_b = _dot64(xh0_a, xh0_b, xh0_a, xh0_b) * (1.0 / 64.0)
            e1_b = _dot64(xh1_a, xh1_b, xh1_a, xh1_b) * (1.0 / 64.0)
            e2_b = _dot64(xh2_a, xh2_b, xh2_a, xh2_b) * (1.0 / 64.0)
            e3_b = _dot64(xh3_a, xh3_b, xh3_a, xh3_b) * (1.0 / 64.0)
            gwg_rc0 += ((e0_b - 1.0) / (e0_b + 1.0)) * dctrl_v
            gwg_rc1 += ((e1_b - 1.0) / (e1_b + 1.0)) * dctrl_v
            gwg_rc2 += ((e2_b - 1.0) / (e2_b + 1.0)) * dctrl_v
            gwg_rc3 += ((e3_b - 1.0) / (e3_b + 1.0)) * dctrl_v
            if USE_GRAM:
                gwg_g0 += (_dot64(xh0_a, xh0_b, xh1_a, xh1_b) * (1.0 / 64.0)) * dctrl_v
                gwg_g1 += (_dot64(xh0_a, xh0_b, xh2_a, xh2_b) * (1.0 / 64.0)) * dctrl_v
                gwg_g2 += (_dot64(xh0_a, xh0_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
                gwg_g3 += (_dot64(xh1_a, xh1_b, xh2_a, xh2_b) * (1.0 / 64.0)) * dctrl_v
                gwg_g4 += (_dot64(xh1_a, xh1_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
                gwg_g5 += (_dot64(xh2_a, xh2_b, xh3_a, xh3_b) * (1.0 / 64.0)) * dctrl_v
            denom1_b = ey1_b + s2_b + 1e-6
            gwg_gr1 += ((ey1_b - s2_b) / denom1_b) * dctrl_v

            rc0 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, RCAY_OFF + 0, C_DIM, c_offs, c_mask), axis=0) * ((4.0 / 64.0) / ((e0_b + 1.0) * (e0_b + 1.0)))
            rc1 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, RCAY_OFF + 1, C_DIM, c_offs, c_mask), axis=0) * ((4.0 / 64.0) / ((e1_b + 1.0) * (e1_b + 1.0)))
            rc2 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, RCAY_OFF + 2, C_DIM, c_offs, c_mask), axis=0) * ((4.0 / 64.0) / ((e2_b + 1.0) * (e2_b + 1.0)))
            rc3 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, RCAY_OFF + 3, C_DIM, c_offs, c_mask), axis=0) * ((4.0 / 64.0) / ((e3_b + 1.0) * (e3_b + 1.0)))

            gm1_0 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 0, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
            gm1_1 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 1, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
            gm1_2 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 2, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
            gm1_3 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 3, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)

            gf_gr1 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GREL_OFF + 0, C_DIM, c_offs, c_mask), axis=0)
            inv_d1_sq = 1.0 / (denom1_b * denom1_b)
            c_y1 = gf_gr1 * ((4.0 * s2_b + 2e-6) * (1.0 / 64.0) * inv_d1_sq)
            dsc_extra = gf_gr1 * (-2.0 * s_in * (2.0 * ey1_b + 1e-6) * inv_d1_sq)

            if PORT_MIMO:
                inv_y1_b = tl.rsqrt(ey1_b + 1e-3)
                gwg_m1_0 += ((_dot64(xh0_a, xh0_b, y1_a, y1_b) * inv_y1_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_1 += ((_dot64(xh1_a, xh1_b, y1_a, y1_b) * inv_y1_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_2 += ((_dot64(xh2_a, xh2_b, y1_a, y1_b) * inv_y1_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_3 += ((_dot64(xh3_a, xh3_b, y1_a, y1_b) * inv_y1_b) * (1.0 / 64.0)) * dctrl_v

                yh1_a = y1_a * inv_y1_b; yh1_b = y1_b * inv_y1_b
                gh0_a = gm1_0 * yh1_a + rc0 * xh0_a; gh0_b = gm1_0 * yh1_b + rc0 * xh0_b
                gh1_a = gm1_1 * yh1_a + rc1 * xh1_a; gh1_b = gm1_1 * yh1_b + rc1 * xh1_b
                gh2_a = gm1_2 * yh1_a + rc2 * xh2_a; gh2_b = gm1_2 * yh1_b + rc2 * xh2_b
                gh3_a = gm1_3 * yh1_a + rc3 * xh3_a; gh3_b = gm1_3 * yh1_b + rc3 * xh3_b
                gyh1_a = gm1_0 * xh0_a + gm1_1 * xh1_a + gm1_2 * xh2_a + gm1_3 * xh3_a
                gyh1_b = gm1_0 * xh0_b + gm1_1 * xh1_b + gm1_2 * xh2_b + gm1_3 * xh3_b

                if W == 2:
                    ey2_b = _dot64(y2_a, y2_b, y2_a, y2_b) * (1.0 / 64.0)
                    inv_y2_b = tl.rsqrt(ey2_b + 1e-3)
                    denom2_b = ey2_b + s2_b + 1e-6
                    gwg_gr2 += ((ey2_b - s2_b) / denom2_b) * dctrl_v
                    gwg_m2_0 += ((_dot64(xh0_a, xh0_b, y2_a, y2_b) * inv_y2_b) * (1.0 / 64.0)) * dctrl_v
                    gwg_m2_1 += ((_dot64(xh1_a, xh1_b, y2_a, y2_b) * inv_y2_b) * (1.0 / 64.0)) * dctrl_v
                    gwg_m2_2 += ((_dot64(xh2_a, xh2_b, y2_a, y2_b) * inv_y2_b) * (1.0 / 64.0)) * dctrl_v
                    gwg_m2_3 += ((_dot64(xh3_a, xh3_b, y2_a, y2_b) * inv_y2_b) * (1.0 / 64.0)) * dctrl_v
                    gwg_m12 += ((_dot64(y1_a, y1_b, y2_a, y2_b) * (inv_y1_b * inv_y2_b)) * (1.0 / 64.0)) * dctrl_v

                    yh2_a = y2_a * inv_y2_b; yh2_b = y2_b * inv_y2_b
                    gm2_0 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 4, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                    gm2_1 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 5, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                    gm2_2 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 6, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                    gm2_3 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 7, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                    gm12 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, 8, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                    gh0_a += gm2_0 * yh2_a; gh0_b += gm2_0 * yh2_b
                    gh1_a += gm2_1 * yh2_a; gh1_b += gm2_1 * yh2_b
                    gh2_a += gm2_2 * yh2_a; gh2_b += gm2_2 * yh2_b
                    gh3_a += gm2_3 * yh2_a; gh3_b += gm2_3 * yh2_b
                    gyh2_a = gm2_0 * xh0_a + gm2_1 * xh1_a + gm2_2 * xh2_a + gm2_3 * xh3_a + gm12 * yh1_a
                    gyh2_b = gm2_0 * xh0_b + gm2_1 * xh1_b + gm2_2 * xh2_b + gm2_3 * xh3_b + gm12 * yh1_b
                    gyh1_a += gm12 * yh2_a
                    gyh1_b += gm12 * yh2_b

                    dot_y2 = _dot64(gyh2_a, gyh2_b, yh2_a, yh2_b) * (1.0 / 64.0)
                    gf_gr2 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GREL_OFF + 1, C_DIM, c_offs, c_mask), axis=0)
                    inv_d2_sq = 1.0 / (denom2_b * denom2_b)
                    c_y2 = gf_gr2 * ((4.0 * s2_b + 2e-6) * (1.0 / 64.0) * inv_d2_sq)
                    gy2_a += inv_y2_b * (gyh2_a - dot_y2 * yh2_a) + c_y2 * y2_a
                    gy2_b += inv_y2_b * (gyh2_b - dot_y2 * yh2_b) + c_y2 * y2_b
                    dsc_extra += gf_gr2 * (-2.0 * s_in * (2.0 * ey2_b + 1e-6) * inv_d2_sq)
                    tl.store(DY2 + db + c_offs, gy2_a.to(DY2.dtype.element_ty))
                    tl.store(DY2 + db + c_hi, gy2_b.to(DY2.dtype.element_ty))

                dot_y1 = _dot64(gyh1_a, gyh1_b, yh1_a, yh1_b) * (1.0 / 64.0)
                gy1_a += inv_y1_b * (gyh1_a - dot_y1 * yh1_a) + c_y1 * y1_a
                gy1_b += inv_y1_b * (gyh1_b - dot_y1 * yh1_b) + c_y1 * y1_b
                tl.store(DY1 + db + c_offs, gy1_a.to(DY1.dtype.element_ty))
                tl.store(DY1 + db + c_hi, gy1_b.to(DY1.dtype.element_ty))
            else:
                if W == 2:
                    yt_a = y1_a + y2_a; yt_b = y1_b + y2_b
                    inv_y_b = tl.rsqrt(_dot64(yt_a, yt_b, yt_a, yt_b) * (1.0 / 64.0) + 1e-3)
                else:
                    yt_a = y1_a; yt_b = y1_b
                    inv_y_b = tl.rsqrt(ey1_b + 1e-3)
                gwg_m1_0 += ((_dot64(xh0_a, xh0_b, yt_a, yt_b) * inv_y_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_1 += ((_dot64(xh1_a, xh1_b, yt_a, yt_b) * inv_y_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_2 += ((_dot64(xh2_a, xh2_b, yt_a, yt_b) * inv_y_b) * (1.0 / 64.0)) * dctrl_v
                gwg_m1_3 += ((_dot64(xh3_a, xh3_b, yt_a, yt_b) * inv_y_b) * (1.0 / 64.0)) * dctrl_v

                yh_a = yt_a * inv_y_b; yh_b = yt_b * inv_y_b
                gh0_a = gm1_0 * yh_a + rc0 * xh0_a; gh0_b = gm1_0 * yh_b + rc0 * xh0_b
                gh1_a = gm1_1 * yh_a + rc1 * xh1_a; gh1_b = gm1_1 * yh_b + rc1 * xh1_b
                gh2_a = gm1_2 * yh_a + rc2 * xh2_a; gh2_b = gm1_2 * yh_b + rc2 * xh2_b
                gh3_a = gm1_3 * yh_a + rc3 * xh3_a; gh3_b = gm1_3 * yh_b + rc3 * xh3_b
                gyh_a = gm1_0 * xh0_a + gm1_1 * xh1_a + gm1_2 * xh2_a + gm1_3 * xh3_a
                gyh_b = gm1_0 * xh0_b + gm1_1 * xh1_b + gm1_2 * xh2_b + gm1_3 * xh3_b
                dot_y = _dot64(gyh_a, gyh_b, yh_a, yh_b) * (1.0 / 64.0)
                gy_geo_a = inv_y_b * (gyh_a - dot_y * yh_a)
                gy_geo_b = inv_y_b * (gyh_b - dot_y * yh_b)
                gy1_a += gy_geo_a + c_y1 * y1_a
                gy1_b += gy_geo_b + c_y1 * y1_b
                tl.store(DY1 + db + c_offs, gy1_a.to(DY1.dtype.element_ty))
                tl.store(DY1 + db + c_hi, gy1_b.to(DY1.dtype.element_ty))
                if W == 2:
                    ey2_b = _dot64(y2_a, y2_b, y2_a, y2_b) * (1.0 / 64.0)
                    denom2_b = ey2_b + s2_b + 1e-6
                    gwg_gr2 += ((ey2_b - s2_b) / denom2_b) * dctrl_v
                    gf_gr2 = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GREL_OFF + 1, C_DIM, c_offs, c_mask), axis=0)
                    inv_d2_sq = 1.0 / (denom2_b * denom2_b)
                    c_y2 = gf_gr2 * ((4.0 * s2_b + 2e-6) * (1.0 / 64.0) * inv_d2_sq)
                    gy2_a += gy_geo_a + c_y2 * y2_a
                    gy2_b += gy_geo_b + c_y2 * y2_b
                    dsc_extra += gf_gr2 * (-2.0 * s_in * (2.0 * ey2_b + 1e-6) * inv_d2_sq)
                    tl.store(DY2 + db + c_offs, gy2_a.to(DY2.dtype.element_ty))
                    tl.store(DY2 + db + c_hi, gy2_b.to(DY2.dtype.element_ty))

            if USE_GRAM:
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 0, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh1_a; gh0_b += sg * xh1_b; gh1_a += sg * xh0_a; gh1_b += sg * xh0_b
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 1, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh2_a; gh0_b += sg * xh2_b; gh2_a += sg * xh0_a; gh2_b += sg * xh0_b
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 2, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh0_a += sg * xh3_a; gh0_b += sg * xh3_b; gh3_a += sg * xh0_a; gh3_b += sg * xh0_b
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 3, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh1_a += sg * xh2_a; gh1_b += sg * xh2_b; gh2_a += sg * xh1_a; gh2_b += sg * xh1_b
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 4, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh1_a += sg * xh3_a; gh1_b += sg * xh3_b; gh3_a += sg * xh1_a; gh3_b += sg * xh1_b
                sg = tl.sum(dctrl_v * _ld_wg(W_GEO, wg_b, GRAM_OFF + 5, C_DIM, c_offs, c_mask), axis=0) * (1.0 / 64.0)
                gh2_a += sg * xh3_a; gh2_b += sg * xh3_b; gh3_a += sg * xh2_a; gh3_b += sg * xh2_b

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
        tl.store(GPART + gb + 0 * 32 + c_offs, tl.where(c_offs < P0_DIM, gp0_acc, 0.0))
        if not CHANNEL_RC:
            tl.store(GPART + gb + 1 * 32 + c_offs, grc_acc)
        tl.store(GPART + gb + 2 * 32 + c_offs, gwg_m1_0)
        tl.store(GPART + gb + 3 * 32 + c_offs, gwg_m1_1)
        tl.store(GPART + gb + 4 * 32 + c_offs, gwg_m1_2)
        tl.store(GPART + gb + 5 * 32 + c_offs, gwg_m1_3)
        if PORT_MIMO and W == 2:
            tl.store(GPART + gb + 6 * 32 + c_offs, gwg_m2_0)
            tl.store(GPART + gb + 7 * 32 + c_offs, gwg_m2_1)
            tl.store(GPART + gb + 8 * 32 + c_offs, gwg_m2_2)
            tl.store(GPART + gb + 9 * 32 + c_offs, gwg_m2_3)
            tl.store(GPART + gb + 10 * 32 + c_offs, gwg_m12)
        tl.store(GPART + gb + (2 + RCAY_OFF + 0) * 32 + c_offs, gwg_rc0)
        tl.store(GPART + gb + (2 + RCAY_OFF + 1) * 32 + c_offs, gwg_rc1)
        tl.store(GPART + gb + (2 + RCAY_OFF + 2) * 32 + c_offs, gwg_rc2)
        tl.store(GPART + gb + (2 + RCAY_OFF + 3) * 32 + c_offs, gwg_rc3)
        if USE_GRAM:
            tl.store(GPART + gb + (2 + GRAM_OFF + 0) * 32 + c_offs, gwg_g0)
            tl.store(GPART + gb + (2 + GRAM_OFF + 1) * 32 + c_offs, gwg_g1)
            tl.store(GPART + gb + (2 + GRAM_OFF + 2) * 32 + c_offs, gwg_g2)
            tl.store(GPART + gb + (2 + GRAM_OFF + 3) * 32 + c_offs, gwg_g3)
            tl.store(GPART + gb + (2 + GRAM_OFF + 4) * 32 + c_offs, gwg_g4)
            tl.store(GPART + gb + (2 + GRAM_OFF + 5) * 32 + c_offs, gwg_g5)
        tl.store(GPART + gb + (2 + GREL_OFF + 0) * 32 + c_offs, gwg_gr1)
        if W == 2:
            tl.store(GPART + gb + (2 + GREL_OFF + 1) * 32 + c_offs, gwg_gr2)

    # ------------------------------------------------------------------
    # torch.library.custom_op Registrations (torch.compile fullgraph=True)
    # ------------------------------------------------------------------
    if not hasattr(getattr(torch.ops, "clean_clb_moe_v23_opt", None), "s4_seed"):
        @torch.library.custom_op("clean_clb_moe_v23_opt::s4_seed", mutates_args=())
        def _op_v23_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            xh = torch.empty((BT, g, 4, 64), device=x0c.device, dtype=torch.bfloat16)
            sc = torch.empty((BT, g), device=x0c.device, dtype=torch.float32)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v23_seed_fwd_kernel[(g, n_chunks)](x0c, xh, sc, BT, G=g, CHUNK_T=chunk_t, num_warps=1)
            return xh, sc

        @_op_v23_seed.register_fake
        def _op_v23_seed_fake(x0: torch.Tensor, g: int):
            B, T, _ = x0.shape
            return (
                x0.new_empty((B * T, g, 4, 64), dtype=torch.bfloat16),
                x0.new_empty((B * T, g), dtype=torch.float32),
            )

        @torch.library.custom_op("clean_clb_moe_v23_opt::s4_seed_bwd", mutates_args=())
        def _op_v23_seed_bwd(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int) -> torch.Tensor:
            B, T, _ = x0.shape
            BT = B * T
            x0c = x0.contiguous()
            dx0 = torch.empty_like(x0c)
            chunk_t, n_chunks = _pick_chunk(BT, g)
            _v23_seed_bwd_kernel[(g, n_chunks)](
                x0c, dxh.contiguous(), dsc.contiguous(), dx0, BT, G=g, CHUNK_T=chunk_t, num_warps=1,
            )
            return dx0

        @_op_v23_seed_bwd.register_fake
        def _op_v23_seed_bwd_fake(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int):
            return torch.empty_like(x0)

        def _v23_seed_setup(ctx, inputs, output):
            x0, g = inputs
            ctx.save_for_backward(x0)
            ctx.g = g

        def _v23_seed_bwd_hook(ctx, dxh, dsc):
            (x0,) = ctx.saved_tensors
            BT = x0.shape[0] * x0.shape[1]
            dxh = torch.zeros((BT, ctx.g, 4, 64), device=x0.device, dtype=torch.bfloat16) if dxh is None else dxh
            dsc = torch.zeros((BT, ctx.g), device=x0.device, dtype=torch.float32) if dsc is None else dsc
            return torch.ops.clean_clb_moe_v23_opt.s4_seed_bwd(x0, dxh, dsc, ctx.g), None

        _op_v23_seed.register_autograd(_v23_seed_bwd_hook, setup_context=_v23_seed_setup)

    if not hasattr(getattr(torch.ops, "clean_clb_moe_v23_opt", None), "s4_step"):
        @torch.library.custom_op("clean_clb_moe_v23_opt::s4_step", mutates_args=())
        def _op_v23_step(
            xh_in: torch.Tensor, sc_in: torch.Tensor,
            y1: torch.Tensor, y2: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int,
            use_gram: bool, port_mimo: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y1.shape
            BT = B * T
            R = rc.shape[0]
            W = int(write_ports)
            channel_rc = (rc.ndim == 4)
            f_dim = v23_f_dim(W, use_gram, port_mimo)
            p0_dim = 10 + 4 * W
            c_dim = p0_dim + 4 * R
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            y1c = y1.contiguous()
            y2c = y2.contiguous() if W == 2 else y1c
            xh_o = torch.empty((BT, G, 4, Dh), device=y1c.device, dtype=torch.bfloat16)
            sc_o = torch.empty((BT, G), device=y1c.device, dtype=torch.float32)
            u_o = torch.empty((R, B, T, G * Dh), device=y1c.device, dtype=y1c.dtype)

            use_gather = os.environ.get("CLB_GATHER", "1") != "0"
            fwd_max_c = int(os.environ.get("CLB_FWD_CHUNK_T", "32"))
            chunk_t, n_chunks = _pick_chunk(BT, G, max_c=fwd_max_c)
            _v23_step_fwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), y1c, y2c,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                xh_o, sc_o, u_o,
                BT, BT * G * Dh,
                G=G, W=W, R=R, F_DIM=f_dim, P0_DIM=p0_dim, C_DIM=c_dim, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp),
                USE_GRAM=bool(use_gram), PORT_MIMO=bool(port_mimo), CHANNEL_RC=bool(channel_rc), GATHER=bool(use_gather),
                num_warps=1,
            )
            return xh_o, sc_o, u_o

        @_op_v23_step.register_fake
        def _op_v23_step_fake(
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int,
            use_gram: bool, port_mimo: bool,
        ):
            B, T, G, Dh = y1.shape
            R = rc.shape[0]
            return (
                y1.new_empty((B * T, G, 4, Dh), dtype=torch.bfloat16),
                y1.new_empty((B * T, G), dtype=torch.float32),
                y1.new_empty((R, B, T, G * Dh)),
            )

        @torch.library.custom_op("clean_clb_moe_v23_opt::s4_step_bwd", mutates_args=())
        def _op_v23_step_bwd(
            xh_in: torch.Tensor, sc_in: torch.Tensor,
            y1: torch.Tensor, y2: torch.Tensor,
            p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
            dxh_out: torch.Tensor, dsc_out: torch.Tensor, du_out: torch.Tensor,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int,
            use_gram: bool, port_mimo: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, G, Dh = y1.shape
            BT = B * T
            R = rc.shape[0]
            W = int(write_ports)
            channel_rc = (rc.ndim == 4)
            f_dim = v23_f_dim(W, use_gram, port_mimo)
            p0_dim = 10 + 4 * W
            c_dim = p0_dim + 4 * R
            gpart_rows = 2 + f_dim
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            y1c = y1.contiguous()
            y2c = y2.contiguous() if W == 2 else y1c
            dxh_in = torch.empty((BT, G, 4, Dh), device=y1c.device, dtype=torch.bfloat16)
            dsc_in = torch.empty((BT, G), device=y1c.device, dtype=torch.float32)
            dy1 = torch.empty_like(y1c)
            dy2 = torch.empty_like(y2c) if W == 2 else torch.empty_like(y2)
            dctrl = torch.empty((B, T, G, c_dim), device=y1c.device, dtype=torch.float32)
            use_gather = os.environ.get("CLB_GATHER", "1") != "0"
            bwd_max_c = int(os.environ.get("CLB_BWD_CHUNK_T", "16"))
            chunk_t, n_chunks = _pick_chunk(BT, G, max_c=bwd_max_c)
            gpart = torch.empty((n_chunks, G, gpart_rows, 32), device=y1c.device, dtype=torch.float32)
            gpart_rc = (
                torch.empty((n_chunks, R, G, 4, Dh), device=y1c.device, dtype=torch.float32)
                if channel_rc
                else gpart
            )

            _v23_step_bwd_kernel[(G, n_chunks)](
                xh_in.contiguous(), sc_in.contiguous(), y1c, y2c,
                p0.contiguous(), rc.contiguous(), w_geo.contiguous(), ctrl_sem.contiguous(),
                dxh_out.contiguous(), dsc_out.contiguous(), du_out.contiguous(),
                dxh_in, dsc_in, dy1, dy2 if W == 2 else dy1, dctrl, gpart, gpart_rc,
                BT, BT * G * Dh,
                G=G, W=W, R=R, F_DIM=f_dim, P0_DIM=p0_dim, C_DIM=c_dim,
                GPART_ROWS=gpart_rows, CHUNK_T=chunk_t,
                EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg),
                REVERSE_BF=bool(reverse_bf), USE_DAMP=bool(use_damp),
                USE_GRAM=bool(use_gram), PORT_MIMO=bool(port_mimo), CHANNEL_RC=bool(channel_rc), GATHER=bool(use_gather),
                num_warps=1,
            )
            gsum = gpart.sum(dim=0)
            dp0 = gsum[:, 0, :p0_dim].to(p0.dtype).contiguous()
            if channel_rc:
                drc = gpart_rc.sum(dim=0).to(rc.dtype).contiguous()
            else:
                drc = gsum[:, 1, : 4 * R].view(G, R, 4).transpose(0, 1).to(rc.dtype).contiguous()
            dwg = gsum[:, 2 : 2 + f_dim, :c_dim].to(w_geo.dtype).contiguous()
            return dxh_in, dsc_in, dy1, dy2, dp0, drc, dwg, dctrl

        @_op_v23_step_bwd.register_fake
        def _op_v23_step_bwd_fake(
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
            dxh_out, dsc_out, du_out,
            eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int,
            use_gram: bool, port_mimo: bool,
        ):
            return (
                torch.empty_like(xh_in), torch.empty_like(sc_in),
                torch.empty_like(y1), torch.empty_like(y2),
                torch.empty_like(p0), torch.empty_like(rc),
                torch.empty_like(w_geo), torch.empty_like(ctrl_sem),
            )

        def _v23_step_setup(ctx, inputs, output):
            (
                xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
                eps_pos, eps_neg, reverse_bf, write_ports, use_gram, port_mimo,
            ) = inputs
            ctx.save_for_backward(xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem)
            ctx.meta = (eps_pos, eps_neg, reverse_bf, write_ports, use_gram, port_mimo)

        def _v23_step_bwd_hook(ctx, dxh_out, dsc_out, du_out):
            xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem = ctx.saved_tensors
            B, T, G, Dh = y1.shape
            R = rc.shape[0]
            eps_pos, eps_neg, reverse_bf, write_ports, use_gram, port_mimo = ctx.meta
            dxh_out = torch.zeros((B * T, G, 4, Dh), device=y1.device, dtype=torch.bfloat16) if dxh_out is None else dxh_out
            dsc_out = torch.zeros((B * T, G), device=y1.device, dtype=torch.float32) if dsc_out is None else dsc_out
            du_out = torch.zeros((R, B, T, G * Dh), device=y1.device, dtype=y1.dtype) if du_out is None else du_out
            dxh_in, dsc_in, dy1, dy2, dp0, drc, dwg, dctrl = torch.ops.clean_clb_moe_v23_opt.s4_step_bwd(
                xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
                dxh_out, dsc_out, du_out,
                eps_pos, eps_neg, reverse_bf, write_ports, use_gram, port_mimo,
            )
            return (
                dxh_in, dsc_in, dy1,
                dy2 if write_ports == 2 else None,
                dp0, drc, dwg, dctrl,
                None, None, None, None, None, None,
            )

        _op_v23_step.register_autograd(_v23_step_bwd_hook, setup_context=_v23_step_setup)


def triton_moe_v23_opt_seed(x0: torch.Tensor, g: int):
    return torch.ops.clean_clb_moe_v23_opt.s4_seed(x0, int(g))


def triton_moe_v23_opt_step(
    xh_in: torch.Tensor, sc_in: torch.Tensor,
    y1: torch.Tensor, y2: torch.Tensor,
    p0: torch.Tensor, rc: torch.Tensor, w_geo: torch.Tensor, ctrl_sem: torch.Tensor,
    eps_pos: float, eps_neg: float, reverse_bf: bool, write_ports: int,
    use_gram: bool = True, port_mimo: bool = False,
):
    return torch.ops.clean_clb_moe_v23_opt.s4_step(
        xh_in, sc_in, y1, y2, p0, rc, w_geo, ctrl_sem,
        float(eps_pos), float(eps_neg), bool(reverse_bf), int(write_ports),
        bool(use_gram), bool(port_mimo),
    )
