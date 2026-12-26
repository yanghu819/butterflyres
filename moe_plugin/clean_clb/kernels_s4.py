"""Self-contained Pure-Rational S=4 Direct Triton Kernels & Exact PyTorch Reference for MoE Clean-CLB v11.

Zero transcendentals in state transition (exact lossless Cayley SO(4) isometry, det = +1):
    X_{l+1} = B_Cayley(phi_{c_t}(0.5 * c_rot)) X_l + w_l * Y_l
    u_{l+1} = sum_s softmax_s(rc_eff + 2.0 * dr_l) * X_{l+1,s}

Single-warp (num_warps=1) CHUNK_T-tiled Triton kernels for S=4, Dh=64, 1-Role stateless direct mode:
  - s4_seed: x0 -> (X_hat_fp16, scale_fp32)   (u0 === x0 identically under convex softmax readout!)
  - s4_step: (X_hat, scale, y, rc_eff[G,4,64], ctrl[G, 6+8K]) -> (X_hat_out, scale_out, u_next)
             Stream-major CTRL layout [t(6), uw_s0(K)..uw_s3(K), dr_s0(K)..dr_s3(K)] for coalesced v4 I/O,
             zero P0/DP0 L2 atomics, and direct fp16 DXH stores in backward.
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
ALPHA_ROT = 0.5
READ_SCALE = 2.0


def can_use_moe_clb_triton(x: torch.Tensor, dh: int, streams: int) -> bool:
    if not (
        HAS_TRITON
        and USE_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and streams == 4
        and dh == 64
        and x.device.type != "meta"
    ):
        return False
    if torch.compiler.is_compiling():
        return True
    return (not isinstance(x, FakeTensor)) and (_len_torch_dispatch_stack() == 0)


def _pick_chunk(bt: int, g: int = 1, max_c: int = 16) -> tuple[int, int]:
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


def phi_rat_ref(u: torch.Tensor, c: float) -> torch.Tensor:
    cf = float(c)
    if cf <= 0.0:
        return u
    return (cf * u) * torch.rsqrt(cf * cf + u * u)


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


def ref_clb_step(
    x_in: torch.Tensor,
    y: torch.Tensor,
    rc_eff: torch.Tensor,
    ctrl: torch.Tensor,
    c_t: float,
    reverse_bf: bool,
    direct_w: bool = False,
    sub_groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream-major ctrl layout: [t(nw), uw(S, K), dr(S, K)]."""
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, S, Dh = xf.shape
    nw = 6 if S == 4 else 1
    K = int(sub_groups)

    t_eff = phi_rat_ref(ctrl[..., :nw].to(acc_dt) * ALPHA_ROT, c_t)
    b = cayley_so_ref(xf, t_eff, reverse=reverse_bf)

    u_w = ctrl[..., nw:nw + S * K].to(acc_dt).view(B, T, G, S, K)
    w_k = u_w if direct_w else 2.0 * sig_rat_ref(u_w)
    w_full = w_k.unsqueeze(-1).expand(B, T, G, S, K, Dh // K).reshape(B, T, G, S, Dh)
    x_out = b + w_full * yf.unsqueeze(-2)

    dr_k = ctrl[..., nw + S * K:].to(acc_dt).view(B, T, G, S, K)
    dr_full = dr_k.unsqueeze(-1).expand(B, T, G, S, K, Dh // K).reshape(B, T, G, S, Dh)
    v = rc_eff.to(acc_dt)[None, None, :, :, :] + READ_SCALE * dr_full
    r_eff = torch.softmax(v, dim=-2)
    u_next = (r_eff * x_out).sum(dim=-2).to(dt)
    return x_out, u_next


# ------------------------------------------------------------------
# Single-Warp CHUNK_T-Tiled Triton Kernels (S=4, Dh=64, 1-Role)
# ------------------------------------------------------------------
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
    def _s4_seed_fwd_k(X0, XH, SC, BT, G: tl.constexpr, CHUNK_T: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                x = tl.load(X0 + tg * 64 + d).to(tl.float32)
                inv = tl.rsqrt(tl.sum(x * x, axis=0) / 64.0 + 1e-6)
                tl.store(SC + tg, 1.0 / inv)
                xh = (x * inv).to(tl.float16)
                xb = XH + tg * 256
                tl.store(xb + 0 * 64 + d, xh)
                tl.store(xb + 1 * 64 + d, xh)
                tl.store(xb + 2 * 64 + d, xh)
                tl.store(xb + 3 * 64 + d, xh)

    @triton.jit
    def _s4_seed_bwd_k(X0, DXH, DSC, DX0, BT, G: tl.constexpr, CHUNK_T: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)
        t_start = c_idx * CHUNK_T
        for k in range(CHUNK_T):
            t = t_start + k
            if t < BT:
                tg = t * G + g
                x = tl.load(X0 + tg * 64 + d).to(tl.float32)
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
                dx = (gxh - dot * xh) * inv + (gsc / 64.0) * xh
                tl.store(DX0 + tg * 64 + d, dx.to(DX0.dtype.element_ty))

    @triton.jit
    def _s4_step_fwd_k(
        XH, SC, Y, RC, CTRL, XHO, SCO, UO,
        BT, G: tl.constexpr, CHUNK_T: tl.constexpr,
        CT: tl.constexpr, REV: tl.constexpr,
        DIRECT_W: tl.constexpr, SUB_G: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)

        rcb = RC + g * 256
        rc0 = tl.load(rcb + 0 * 64 + d).to(tl.float32)
        rc1 = tl.load(rcb + 1 * 64 + d).to(tl.float32)
        rc2 = tl.load(rcb + 2 * 64 + d).to(tl.float32)
        rc3 = tl.load(rcb + 3 * 64 + d).to(tl.float32)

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
                t0, _ = _phi_rat_fwd(0.5 * tl.load(cb + 0).to(tl.float32), CT)
                t1, _ = _phi_rat_fwd(0.5 * tl.load(cb + 1).to(tl.float32), CT)
                t2, _ = _phi_rat_fwd(0.5 * tl.load(cb + 2).to(tl.float32), CT)
                t3, _ = _phi_rat_fwd(0.5 * tl.load(cb + 3).to(tl.float32), CT)
                t4, _ = _phi_rat_fwd(0.5 * tl.load(cb + 4).to(tl.float32), CT)
                t5, _ = _phi_rat_fwd(0.5 * tl.load(cb + 5).to(tl.float32), CT)
                if SUB_G == 1:
                    uw0 = tl.load(cb + 6).to(tl.float32); uw1 = tl.load(cb + 7).to(tl.float32)
                    uw2 = tl.load(cb + 8).to(tl.float32); uw3 = tl.load(cb + 9).to(tl.float32)
                    dr0 = tl.load(cb + 10).to(tl.float32); dr1 = tl.load(cb + 11).to(tl.float32)
                    dr2 = tl.load(cb + 12).to(tl.float32); dr3 = tl.load(cb + 13).to(tl.float32)
                else:
                    sub = d // (64 // SUB_G)
                    uw0 = tl.load(cb + 6 + 0 * SUB_G + sub).to(tl.float32)
                    uw1 = tl.load(cb + 6 + 1 * SUB_G + sub).to(tl.float32)
                    uw2 = tl.load(cb + 6 + 2 * SUB_G + sub).to(tl.float32)
                    uw3 = tl.load(cb + 6 + 3 * SUB_G + sub).to(tl.float32)
                    dr_off = 6 + 4 * SUB_G
                    dr0 = tl.load(cb + dr_off + 0 * SUB_G + sub).to(tl.float32)
                    dr1 = tl.load(cb + dr_off + 1 * SUB_G + sub).to(tl.float32)
                    dr2 = tl.load(cb + dr_off + 2 * SUB_G + sub).to(tl.float32)
                    dr3 = tl.load(cb + dr_off + 3 * SUB_G + sub).to(tl.float32)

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
                tl.store(SCO + tg, 1.0 / inv_o)
                oxb = XHO + tg * 256
                tl.store(oxb + 0 * 64 + d, (o0 * inv_o).to(tl.float16))
                tl.store(oxb + 1 * 64 + d, (o1 * inv_o).to(tl.float16))
                tl.store(oxb + 2 * 64 + d, (o2 * inv_o).to(tl.float16))
                tl.store(oxb + 3 * 64 + d, (o3 * inv_o).to(tl.float16))

                vr0 = rc0 + 2.0 * dr0; vr1 = rc1 + 2.0 * dr1
                vr2 = rc2 + 2.0 * dr2; vr3 = rc3 + 2.0 * dr3
                vm = tl.maximum(tl.maximum(vr0, vr1), tl.maximum(vr2, vr3))
                e0 = tl.exp(vr0 - vm); e1 = tl.exp(vr1 - vm)
                e2 = tl.exp(vr2 - vm); e3 = tl.exp(vr3 - vm)
                inve = 1.0 / (e0 + e1 + e2 + e3)
                u = (e0 * o0 + e1 * o1 + e2 * o2 + e3 * o3) * inve
                tl.store(UO + tg * 64 + d, u.to(UO.dtype.element_ty))

    @triton.jit
    def _s4_step_bwd_k(
        XH, SC, Y, RC, CTRL, DXHO, DSCO, DUO,
        DXH, DSC, DY, DRC, DCTRL,
        BT, G: tl.constexpr, CHUNK_T: tl.constexpr,
        CT: tl.constexpr, REV: tl.constexpr,
        DIRECT_W: tl.constexpr, SUB_G: tl.constexpr,
    ):
        g = tl.program_id(0).to(tl.int64)
        c_idx = tl.program_id(1).to(tl.int64)
        d = tl.arange(0, 64)

        rcb = RC + g * 256
        rc0 = tl.load(rcb + 0 * 64 + d).to(tl.float32)
        rc1 = tl.load(rcb + 1 * 64 + d).to(tl.float32)
        rc2 = tl.load(rcb + 2 * 64 + d).to(tl.float32)
        rc3 = tl.load(rcb + 3 * 64 + d).to(tl.float32)

        drc0 = tl.zeros([64], dtype=tl.float32); drc1 = tl.zeros([64], dtype=tl.float32)
        drc2 = tl.zeros([64], dtype=tl.float32); drc3 = tl.zeros([64], dtype=tl.float32)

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
                t0, irt0 = _phi_rat_fwd(0.5 * tl.load(cb + 0).to(tl.float32), CT)
                t1, irt1 = _phi_rat_fwd(0.5 * tl.load(cb + 1).to(tl.float32), CT)
                t2, irt2 = _phi_rat_fwd(0.5 * tl.load(cb + 2).to(tl.float32), CT)
                t3, irt3 = _phi_rat_fwd(0.5 * tl.load(cb + 3).to(tl.float32), CT)
                t4, irt4 = _phi_rat_fwd(0.5 * tl.load(cb + 4).to(tl.float32), CT)
                t5, irt5 = _phi_rat_fwd(0.5 * tl.load(cb + 5).to(tl.float32), CT)
                if SUB_G == 1:
                    uw0 = tl.load(cb + 6).to(tl.float32); uw1 = tl.load(cb + 7).to(tl.float32)
                    uw2 = tl.load(cb + 8).to(tl.float32); uw3 = tl.load(cb + 9).to(tl.float32)
                    dr0 = tl.load(cb + 10).to(tl.float32); dr1 = tl.load(cb + 11).to(tl.float32)
                    dr2 = tl.load(cb + 12).to(tl.float32); dr3 = tl.load(cb + 13).to(tl.float32)
                else:
                    sub = d // (64 // SUB_G)
                    uw0 = tl.load(cb + 6 + 0 * SUB_G + sub).to(tl.float32)
                    uw1 = tl.load(cb + 6 + 1 * SUB_G + sub).to(tl.float32)
                    uw2 = tl.load(cb + 6 + 2 * SUB_G + sub).to(tl.float32)
                    uw3 = tl.load(cb + 6 + 3 * SUB_G + sub).to(tl.float32)
                    dr_off = 6 + 4 * SUB_G
                    dr0 = tl.load(cb + dr_off + 0 * SUB_G + sub).to(tl.float32)
                    dr1 = tl.load(cb + dr_off + 1 * SUB_G + sub).to(tl.float32)
                    dr2 = tl.load(cb + dr_off + 2 * SUB_G + sub).to(tl.float32)
                    dr3 = tl.load(cb + dr_off + 3 * SUB_G + sub).to(tl.float32)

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

                vr0 = rc0 + 2.0 * dr0; vr1 = rc1 + 2.0 * dr1
                vr2 = rc2 + 2.0 * dr2; vr3 = rc3 + 2.0 * dr3
                vm = tl.maximum(tl.maximum(vr0, vr1), tl.maximum(vr2, vr3))
                e0 = tl.exp(vr0 - vm); e1 = tl.exp(vr1 - vm)
                e2 = tl.exp(vr2 - vm); e3 = tl.exp(vr3 - vm)
                inve = 1.0 / (e0 + e1 + e2 + e3)
                r0 = e0 * inve; r1 = e1 * inve; r2 = e2 * inve; r3 = e3 * inve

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

                u_val = r0 * o0 + r1 * o1 + r2 * o2 + r3 * o3
                gv0 = du * r0 * (o0 - u_val)
                gv1 = du * r1 * (o1 - u_val)
                gv2 = du * r2 * (o2 - u_val)
                gv3 = du * r3 * (o3 - u_val)
                drc0 += gv0; drc1 += gv1; drc2 += gv2; drc3 += gv3

                if SUB_G == 1:
                    ddr0 = 2.0 * tl.sum(gv0, axis=0); ddr1 = 2.0 * tl.sum(gv1, axis=0)
                    ddr2 = 2.0 * tl.sum(gv2, axis=0); ddr3 = 2.0 * tl.sum(gv3, axis=0)
                    if DIRECT_W:
                        duw0 = tl.sum(do0 * y, axis=0); duw1 = tl.sum(do1 * y, axis=0)
                        duw2 = tl.sum(do2 * y, axis=0); duw3 = tl.sum(do3 * y, axis=0)
                    else:
                        duw0 = tl.sum(do0 * y, axis=0) * (irw0 * irw0 * irw0)
                        duw1 = tl.sum(do1 * y, axis=0) * (irw1 * irw1 * irw1)
                        duw2 = tl.sum(do2 * y, axis=0) * (irw2 * irw2 * irw2)
                        duw3 = tl.sum(do3 * y, axis=0) * (irw3 * irw3 * irw3)
                else:
                    ddr0 = 2.0 * tl.sum(tl.reshape(gv0, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr1 = 2.0 * tl.sum(tl.reshape(gv1, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr2 = 2.0 * tl.sum(tl.reshape(gv2, (SUB_G, 64 // SUB_G)), axis=1)
                    ddr3 = 2.0 * tl.sum(tl.reshape(gv3, (SUB_G, 64 // SUB_G)), axis=1)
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
                    ct3a = 0.5 * CT * CT * CT
                    dt0 *= ct3a * (irt0 * irt0 * irt0)
                    dt1 *= ct3a * (irt1 * irt1 * irt1)
                    dt2 *= ct3a * (irt2 * irt2 * irt2)
                    dt3 *= ct3a * (irt3 * irt3 * irt3)
                    dt4 *= ct3a * (irt4 * irt4 * irt4)
                    dt5 *= ct3a * (irt5 * irt5 * irt5)
                else:
                    dt0 *= 0.5; dt1 *= 0.5; dt2 *= 0.5; dt3 *= 0.5; dt4 *= 0.5; dt5 *= 0.5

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
                else:
                    sub_i = tl.arange(0, SUB_G)
                    tl.store(dcb + 6 + 0 * SUB_G + sub_i, duw0.to(cdt))
                    tl.store(dcb + 6 + 1 * SUB_G + sub_i, duw1.to(cdt))
                    tl.store(dcb + 6 + 2 * SUB_G + sub_i, duw2.to(cdt))
                    tl.store(dcb + 6 + 3 * SUB_G + sub_i, duw3.to(cdt))
                    dr_off = 6 + 4 * SUB_G
                    tl.store(dcb + dr_off + 0 * SUB_G + sub_i, ddr0.to(cdt))
                    tl.store(dcb + dr_off + 1 * SUB_G + sub_i, ddr1.to(cdt))
                    tl.store(dcb + dr_off + 2 * SUB_G + sub_i, ddr2.to(cdt))
                    tl.store(dcb + dr_off + 3 * SUB_G + sub_i, ddr3.to(cdt))

        drcb = DRC + g * 256
        tl.atomic_add(drcb + 0 * 64 + d, drc0)
        tl.atomic_add(drcb + 1 * 64 + d, drc1)
        tl.atomic_add(drcb + 2 * 64 + d, drc2)
        tl.atomic_add(drcb + 3 * 64 + d, drc3)

    @torch.library.custom_op("moe_clean_clb_v11::s4_seed", mutates_args=())
    def _op_s4_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x0.shape
        BT = B * T
        xh = torch.empty((BT, g, 4, 64), device=x0.device, dtype=torch.float16)
        sc = torch.empty((BT, g), device=x0.device, dtype=torch.float32)
        ct, nc = _pick_chunk(BT, g, max_c=16)
        _s4_seed_fwd_k[(g, nc)](x0.contiguous().view(BT, g, 64), xh, sc, BT, G=g, CHUNK_T=ct, num_warps=1)
        return xh, sc

    @_op_s4_seed.register_fake
    def _op_s4_seed_fake(x0: torch.Tensor, g: int):
        B, T, _ = x0.shape
        return (
            torch.empty((B * T, g, 4, 64), device=x0.device, dtype=torch.float16),
            torch.empty((B * T, g), device=x0.device, dtype=torch.float32),
        )

    @torch.library.custom_op("moe_clean_clb_v11::s4_seed_bwd", mutates_args=())
    def _op_s4_seed_bwd(x0: torch.Tensor, dxh: torch.Tensor, dsc: torch.Tensor, g: int) -> torch.Tensor:
        B, T, D = x0.shape
        BT = B * T
        dx0 = torch.empty((BT, g, 64), device=x0.device, dtype=x0.dtype)
        ct, nc = _pick_chunk(BT, g, max_c=16)
        _s4_seed_bwd_k[(g, nc)](
            x0.contiguous().view(BT, g, 64), dxh.contiguous(), dsc.contiguous(), dx0,
            BT, G=g, CHUNK_T=ct, num_warps=1,
        )
        return dx0.view(B, T, D)

    @_op_s4_seed_bwd.register_fake
    def _op_s4_seed_bwd_fake(x0, dxh, dsc, g: int):
        return torch.empty_like(x0, memory_format=torch.contiguous_format)

    def _s4_seed_setup(ctx, inputs, output):
        x0, g = inputs
        ctx.save_for_backward(x0)
        ctx.g = g

    def _s4_seed_bwd_hook(ctx, dxh, dsc):
        (x0,) = ctx.saved_tensors
        BT = x0.shape[0] * x0.shape[1]
        dxh = torch.zeros((BT, ctx.g, 4, 64), device=x0.device, dtype=torch.float16) if dxh is None else dxh
        dsc = torch.zeros((BT, ctx.g), device=x0.device, dtype=torch.float32) if dsc is None else dsc
        return _op_s4_seed_bwd(x0, dxh, dsc, ctx.g), None

    _op_s4_seed.register_autograd(_s4_seed_bwd_hook, setup_context=_s4_seed_setup)

    @torch.library.custom_op("moe_clean_clb_v11::s4_step", mutates_args=())
    def _op_s4_step(
        xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
        rc_eff: torch.Tensor, ctrl: torch.Tensor,
        c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _ = yg.shape
        BT = B * T
        cdim = 6 + 8 * int(sub_groups)
        xho = torch.empty((BT, G, 4, 64), device=yg.device, dtype=torch.float16)
        sco = torch.empty((BT, G), device=yg.device, dtype=torch.float32)
        uo = torch.empty((BT, G, 64), device=yg.device, dtype=yg.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=16)
        _s4_step_fwd_k[(G, nc)](
            xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64),
            rc_eff.contiguous().float(), ctrl.contiguous().view(BT, G, cdim),
            xho, sco, uo, BT, G=G, CHUNK_T=ct,
            CT=float(c_t), REV=bool(reverse_bf),
            DIRECT_W=bool(direct_w), SUB_G=int(sub_groups),
            num_warps=1,
        )
        return xho, sco, uo.view(B, T, G * 64)

    @_op_s4_step.register_fake
    def _op_s4_step_fake(xh, sc, yg, rc_eff, ctrl, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int):
        B, T, G, _ = yg.shape
        return (
            torch.empty((B * T, G, 4, 64), device=yg.device, dtype=torch.float16),
            torch.empty((B * T, G), device=yg.device, dtype=torch.float32),
            torch.empty((B, T, G * 64), device=yg.device, dtype=yg.dtype),
        )

    @torch.library.custom_op("moe_clean_clb_v11::s4_step_bwd", mutates_args=())
    def _op_s4_step_bwd(
        xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
        rc_eff: torch.Tensor, ctrl: torch.Tensor,
        dxho: torch.Tensor, dsco: torch.Tensor, duo: torch.Tensor,
        c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, _ = yg.shape
        BT = B * T
        cdim = 6 + 8 * int(sub_groups)
        dxh = torch.empty((BT, G, 4, 64), device=yg.device, dtype=xh.dtype)
        dsc = torch.empty((BT, G), device=yg.device, dtype=torch.float32)
        dy = torch.empty((BT, G, 64), device=yg.device, dtype=yg.dtype)
        drc = torch.zeros((G, 4, 64), device=yg.device, dtype=torch.float32)
        dctrl = torch.empty((BT, G, cdim), device=yg.device, dtype=ctrl.dtype)
        ct, nc = _pick_chunk(BT, G, max_c=16)
        _s4_step_bwd_k[(G, nc)](
            xh.contiguous(), sc.contiguous(), yg.contiguous().view(BT, G, 64),
            rc_eff.contiguous().float(), ctrl.contiguous().view(BT, G, cdim),
            dxho.contiguous(), dsco.contiguous(), duo.contiguous().view(BT, G, 64),
            dxh, dsc, dy, drc, dctrl, BT, G=G, CHUNK_T=ct,
            CT=float(c_t), REV=bool(reverse_bf),
            DIRECT_W=bool(direct_w), SUB_G=int(sub_groups),
            num_warps=1,
        )
        return dxh.view_as(xh), dsc, dy.view_as(yg), drc.to(rc_eff.dtype), dctrl.view_as(ctrl)

    @_op_s4_step_bwd.register_fake
    def _op_s4_step_bwd_fake(xh, sc, yg, rc_eff, ctrl, dxho, dsco, duo, c_t: float, reverse_bf: bool, direct_w: bool, sub_groups: int):
        return (
            torch.empty_like(xh, memory_format=torch.contiguous_format),
            torch.empty_like(sc, memory_format=torch.contiguous_format),
            torch.empty_like(yg, memory_format=torch.contiguous_format),
            torch.empty_like(rc_eff, memory_format=torch.contiguous_format),
            torch.empty_like(ctrl, memory_format=torch.contiguous_format),
        )

    def _s4_step_setup(ctx, inputs, output):
        xh, sc, yg, rc_eff, ctrl, c_t, reverse_bf, direct_w, sub_groups = inputs
        ctx.save_for_backward(xh, sc, yg, rc_eff, ctrl)
        ctx.meta = (c_t, reverse_bf, direct_w, sub_groups)

    def _s4_step_bwd_hook(ctx, dxho, dsco, duo):
        xh, sc, yg, rc_eff, ctrl = ctx.saved_tensors
        B, T, G, _ = yg.shape
        dxho = torch.zeros((B * T, G, 4, 64), device=yg.device, dtype=xh.dtype) if dxho is None else dxho
        dsco = torch.zeros((B * T, G), device=yg.device, dtype=torch.float32) if dsco is None else dsco
        duo = torch.zeros((B, T, G * 64), device=yg.device, dtype=yg.dtype) if duo is None else duo
        c_t, reverse_bf, direct_w, sub_groups = ctx.meta
        dxh, dsc, dy, drc, dctrl = _op_s4_step_bwd(
            xh, sc, yg, rc_eff, ctrl, dxho, dsco, duo,
            c_t, reverse_bf, direct_w, sub_groups,
        )
        return dxh, dsc, dy, drc, dctrl, None, None, None, None

    _op_s4_step.register_autograd(_s4_step_bwd_hook, setup_context=_s4_step_setup)


def triton_s4_seed(x0: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _op_s4_seed(x0, int(g))


def triton_s4_step(
    xh: torch.Tensor, sc: torch.Tensor, yg: torch.Tensor,
    rc_eff: torch.Tensor, ctrl: torch.Tensor,
    c_t: float, reverse_bf: bool, direct_w: bool = False, sub_groups: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _op_s4_step(
        xh, sc, yg, rc_eff, ctrl,
        float(c_t), bool(reverse_bf), bool(direct_w), int(sub_groups),
    )
