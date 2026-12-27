"""Pure-Rational State Dynamics & Geometric Invariants — 8-Stream Reversible Triton Kernels (S=8).

Zero x0/alpha_x0, zero W_c bloat, zero sin/cos/exp/log/tanh in state transitions & geometric features.
Scalar write prior w_0 folded directly into p_0 = [t_0(12), u_0(8), w_0(8)].
Two zero-spill 1-warp (num_warps=1) Triton kernels linked by zero-launch `tok` chaining:
  tok_s -> _CLBS8Feat26Fn (dual-output: f26_g [G, BT, 26] + phi_flat [BT, G*26] directly from registers, 0 transpose copies)
        -> Cross-Group Dual-Order Controller:
             ctrl_sem [B, T, G, C] = C_sem(u_bar, RMSNorm(Y), phi_flat)
             ctrl_geo_g [G, BT, C] = bmm(f26_g, W_geo)
        -> _CLBS8RevStepFn(tok_mid, y, p_0, R_c_next, ctrl_sem, ctrl_geo_g) -> (u_next, tok_{s+1})

Unified Inverse-Cayley Invariants F_26 (0 extra HBM loads):
  - m_i     = <xh_i, y_hat> / Dh                       (8 scalars; 0 when USE_Y_FB=False)
  - r_cay_i = (E_i - 1) / (E_i + 1) in [-1, +7/9]      (8 scalars; 41x monopoly Jacobian brake)
  - c_x_i   = (<xh_i, sum_j xh_j>/Dh - E_i) / 7        (8 scalars; exact off-diag 8x8 Gram row-mean)
  - f14     = (s_in - 16) / (s_in + 16)                (1 scalar; geometric midpoint sqrt(1 * 256))
  - f15     = (1 - s_in*inv_y) / (1 + s_in*inv_y)      (1 scalar; 0 when USE_Y_FB=False)
"""
from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

from .kernels_s4 import (
    S_REF,
    _cayley_wing_ref,
    _pick_bwd_chunk,
    carry_gamma_ref,
    triton_clb_direct_seed_generic,
)
if HAS_TRITON:
    from .kernels_s4 import _clb_seed_bwd_kernel, _clb_seed_fwd_kernel


class ReversibleCLBS8Box:
    __slots__ = ("x_hat", "scale", "gx", "_x_hat_buf", "_scale_buf", "_gx_buf", "_slot")

    def __init__(self) -> None:
        self.x_hat: Optional[torch.Tensor] = None
        self.scale: Optional[torch.Tensor] = None
        self.gx: Optional[torch.Tensor] = None
        self._x_hat_buf: Optional[list[torch.Tensor]] = None
        self._scale_buf: Optional[list[torch.Tensor]] = None
        self._gx_buf: Optional[list[torch.Tensor]] = None
        self._slot: int = 0

    def next_bwd_buffers(self, like_x_hat: torch.Tensor, like_scale: torch.Tensor, grad_dtype: torch.dtype):
        if self._x_hat_buf is None:
            # FP32 2-slot global ping-pong eliminates intermediate-hop FP16 re-quantization across non-anchor steps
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

    def clear(self) -> None:
        self.x_hat = None
        self.scale = None
        self.gx = None
        self._x_hat_buf = None
        self._scale_buf = None
        self._gx_buf = None


def cayley_so8_ref(x: torch.Tensor, raw_t: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    x0, x1, x2, x3, x4, x5, x6, x7 = x.unbind(dim=-2)
    t = raw_t.unsqueeze(-1).unbind(dim=-2)
    if not reverse:
        x0, x1 = _cayley_wing_ref(t[0], x0, x1); x2, x3 = _cayley_wing_ref(t[1], x2, x3)
        x4, x5 = _cayley_wing_ref(t[2], x4, x5); x6, x7 = _cayley_wing_ref(t[3], x6, x7)
        x0, x2 = _cayley_wing_ref(t[4], x0, x2); x1, x3 = _cayley_wing_ref(t[5], x1, x3)
        x4, x6 = _cayley_wing_ref(t[6], x4, x6); x5, x7 = _cayley_wing_ref(t[7], x5, x7)
        x0, x4 = _cayley_wing_ref(t[8], x0, x4); x1, x5 = _cayley_wing_ref(t[9], x1, x5)
        x2, x6 = _cayley_wing_ref(t[10], x2, x6); x3, x7 = _cayley_wing_ref(t[11], x3, x7)
    else:
        x0, x4 = _cayley_wing_ref(t[8], x0, x4); x1, x5 = _cayley_wing_ref(t[9], x1, x5)
        x2, x6 = _cayley_wing_ref(t[10], x2, x6); x3, x7 = _cayley_wing_ref(t[11], x3, x7)
        x0, x2 = _cayley_wing_ref(t[4], x0, x2); x1, x3 = _cayley_wing_ref(t[5], x1, x3)
        x4, x6 = _cayley_wing_ref(t[6], x4, x6); x5, x7 = _cayley_wing_ref(t[7], x5, x7)
        x0, x1 = _cayley_wing_ref(t[0], x0, x1); x2, x3 = _cayley_wing_ref(t[1], x2, x3)
        x4, x5 = _cayley_wing_ref(t[2], x4, x5); x6, x7 = _cayley_wing_ref(t[3], x6, x7)
    return torch.stack((x0, x1, x2, x3, x4, x5, x6, x7), dim=-2)


def ref_clb_s8_feat26(x_in: torch.Tensor, y: torch.Tensor, use_y_fb: bool) -> torch.Tensor:
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    inv_x = torch.rsqrt(xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
    s_in = 1.0 / inv_x.squeeze(-1).squeeze(-1)
    xh = xf * inv_x
    e_x = xh.square().mean(dim=-1)
    r_cay = (e_x - 1.0) / (e_x + 1.0)
    s_h = xh.sum(dim=-2, keepdim=True)
    c_x = ((xh * s_h).mean(dim=-1) - e_x) * (1.0 / 7.0)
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
    return torch.cat((m, r_cay, c_x, f14, f15), dim=-1)


def ref_clb_s8_step(
    x_in: torch.Tensor,
    y: torch.Tensor,
    p_0: torch.Tensor,
    rc_next: torch.Tensor,
    ctrl: Optional[torch.Tensor],
    eps_pos: float,
    eps_neg: float,
    reverse_bf: bool,
    use_rot: bool,
):
    dt = y.dtype
    acc_dt = torch.float64 if (x_in.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
    xf = x_in.to(acc_dt)
    yf = y.to(acc_dt)
    B, T, G, _, _ = xf.shape
    R = rc_next.shape[0]
    c_dim = 28 + 8 * R
    cf = ctrl.to(acc_dt) if ctrl is not None else xf.new_zeros((B, T, G, c_dim))

    tuw = p_0.to(acc_dt)[None, None, :, :] + cf[..., :28]
    raw_t, u_g, w_g = tuw.split((12, 8, 8), dim=-1)
    b = cayley_so8_ref(xf, raw_t, reverse=reverse_bf) if use_rot else xf
    gam = carry_gamma_ref(u_g, eps_pos, eps_neg)
    x_out = gam.unsqueeze(-1) * b + w_g.unsqueeze(-1) * yf.unsqueeze(-2)

    rcf = rc_next.to(acc_dt)
    u_list = []
    for ri in range(R):
        dr_ri = cf[..., 28 + 8 * ri : 36 + 8 * ri]
        u_ri = ((rcf[ri] + dr_ri.unsqueeze(-1)) * x_out).sum(dim=-2)
        u_list.append(u_ri.to(dt))
    return x_out, torch.stack(u_list, dim=0)


if HAS_TRITON:
    from .kernels_s4 import (
        _carry_gamma_fwd,
        _carry_gamma_inv_and_deriv,
        _cayley_wing_fwd,
        _rev_inv_cayley_wing_bwd,
    )

    @triton.jit
    def _store_f26_dual(
        F_G, F_F, fb_g, fb_f, j, val,
        NEED_GEO: tl.constexpr, NEED_FLAT: tl.constexpr,
    ):
        if NEED_GEO:
            tl.store(F_G + fb_g + j, val.to(F_G.dtype.element_ty))
        if NEED_FLAT:
            tl.store(F_F + fb_f + j, val.to(F_F.dtype.element_ty))

    @triton.jit
    def _load_df26_dual(
        DF_G, DF_F, fb_g, fb_f, j, zero_s,
        NEED_GEO: tl.constexpr, NEED_FLAT: tl.constexpr,
    ):
        v = tl.load(DF_G + fb_g + j).to(tl.float32) if NEED_GEO else zero_s
        if NEED_FLAT:
            v = v + tl.load(DF_F + fb_f + j).to(tl.float32)
        return v

    @triton.jit
    def _load_ctrl_j(
        CTRL_SEM, CTRL_GEO_G, cb, cgb, j,
        HAS_SEM: tl.constexpr, HAS_GEO_C: tl.constexpr, zero_s,
    ):
        v = tl.load(CTRL_SEM + cb + j).to(tl.float32) if HAS_SEM else zero_s
        if HAS_GEO_C:
            v = v + tl.load(CTRL_GEO_G + cgb + j).to(tl.float32)
        return v

    @triton.jit
    def _store_dctrl_j(
        DCTRL_SEM, DCTRL_GEO_G, cb, cgb, j, val,
        HAS_SEM: tl.constexpr, HAS_GEO_C: tl.constexpr,
    ):
        if HAS_SEM:
            tl.store(DCTRL_SEM + cb + j, val.to(DCTRL_SEM.dtype.element_ty))
        if HAS_GEO_C:
            tl.store(DCTRL_GEO_G + cgb + j, val.to(DCTRL_GEO_G.dtype.element_ty))

    @triton.jit
    def _clb_s8_feat26_fwd_kernel(
        X_HAT, SCALE, Y, F26_G_OUT, PHI_FLAT_OUT,
        BT: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr, INV_DH: tl.constexpr,
        USE_Y_FB: tl.constexpr, NEED_GEO: tl.constexpr, NEED_FLAT: tl.constexpr,
    ):
        """v2.1 CHUNK_T-Tiled S=8 Feat26 Forward Kernel (eliminates BT*G 1-token CTA launch overhead)."""
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        chunk_id = pid // G
        t_start = chunk_id.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        d = tl.arange(0, DH)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g64
            xb = bg * (8 * DH)
            db = bg * DH
            fb_g = (g64 * BT + t_idx) * 26
            fb_f = bg * 26

            s_in = tl.load(SCALE + bg).to(tl.float32)
            zero_s = s_in * 0.0
            xh0 = tl.load(X_HAT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(X_HAT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh2 = tl.load(X_HAT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh3 = tl.load(X_HAT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh4 = tl.load(X_HAT + xb + 4 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh5 = tl.load(X_HAT + xb + 5 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh6 = tl.load(X_HAT + xb + 6 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh7 = tl.load(X_HAT + xb + 7 * DH + d, eviction_policy="evict_first").to(tl.float32)

            if USE_Y_FB:
                y = tl.load(Y + db + d).to(tl.float32)
                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                y_hat = y * inv_y
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 0, tl.sum(xh0 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 1, tl.sum(xh1 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 2, tl.sum(xh2 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 3, tl.sum(xh3 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 4, tl.sum(xh4 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 5, tl.sum(xh5 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 6, tl.sum(xh6 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 7, tl.sum(xh7 * y_hat, axis=0) * INV_DH, NEED_GEO, NEED_FLAT)
                s_prod = s_in * inv_y
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 25, (1.0 - s_prod) / (1.0 + s_prod), NEED_GEO, NEED_FLAT)
            else:
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 0, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 1, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 2, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 3, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 4, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 5, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 6, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 7, zero_s, NEED_GEO, NEED_FLAT)
                _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 25, zero_s, NEED_GEO, NEED_FLAT)

            e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
            e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
            e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
            e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
            e4 = tl.sum(xh4 * xh4, axis=0) * INV_DH
            e5 = tl.sum(xh5 * xh5, axis=0) * INV_DH
            e6 = tl.sum(xh6 * xh6, axis=0) * INV_DH
            e7 = tl.sum(xh7 * xh7, axis=0) * INV_DH

            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 8,  (e0 - 1.0) / (e0 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 9,  (e1 - 1.0) / (e1 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 10, (e2 - 1.0) / (e2 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 11, (e3 - 1.0) / (e3 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 12, (e4 - 1.0) / (e4 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 13, (e5 - 1.0) / (e5 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 14, (e6 - 1.0) / (e6 + 1.0), NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 15, (e7 - 1.0) / (e7 + 1.0), NEED_GEO, NEED_FLAT)

            sh = xh0 + xh1 + xh2 + xh3 + xh4 + xh5 + xh6 + xh7
            inv7 = 1.0 / 7.0
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 16, (tl.sum(xh0 * sh, axis=0) * INV_DH - e0) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 17, (tl.sum(xh1 * sh, axis=0) * INV_DH - e1) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 18, (tl.sum(xh2 * sh, axis=0) * INV_DH - e2) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 19, (tl.sum(xh3 * sh, axis=0) * INV_DH - e3) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 20, (tl.sum(xh4 * sh, axis=0) * INV_DH - e4) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 21, (tl.sum(xh5 * sh, axis=0) * INV_DH - e5) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 22, (tl.sum(xh6 * sh, axis=0) * INV_DH - e6) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 23, (tl.sum(xh7 * sh, axis=0) * INV_DH - e7) * inv7, NEED_GEO, NEED_FLAT)
            _store_f26_dual(F26_G_OUT, PHI_FLAT_OUT, fb_g, fb_f, 24, (s_in - 16.0) / (s_in + 16.0), NEED_GEO, NEED_FLAT)

    @triton.jit
    def _clb_s8_feat26_bwd_inplace_kernel(
        X_HAT, SCALE, Y, DF26_G, DPHI_FLAT,
        GX_INOUT, GY_OUT,
        BT: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr, INV_DH: tl.constexpr, INV_8DH: tl.constexpr,
        USE_Y_FB: tl.constexpr, NEED_GEO: tl.constexpr, NEED_FLAT: tl.constexpr,
        ADD_GX: tl.constexpr = True,
    ):
        """v2.1 CHUNK_T-Tiled S=8 Feat26 Backward Kernel."""
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        chunk_id = pid // G
        t_start = chunk_id.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        d = tl.arange(0, DH)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g64
            xb = bg * (8 * DH)
            db = bg * DH
            fb_g = (g64 * BT + t_idx) * 26
            fb_f = bg * 26

            s_in = tl.load(SCALE + bg).to(tl.float32)
            inv_in = 1.0 / s_in
            zero_s = s_in * 0.0

            f14 = (s_in - 16.0) / (s_in + 16.0)
            grhox = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 24, zero_s, NEED_GEO, NEED_FLAT) * (0.5 * (1.0 - f14 * f14))

            xh0 = tl.load(X_HAT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh1 = tl.load(X_HAT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh2 = tl.load(X_HAT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh3 = tl.load(X_HAT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh4 = tl.load(X_HAT + xb + 4 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh5 = tl.load(X_HAT + xb + 5 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh6 = tl.load(X_HAT + xb + 6 * DH + d, eviction_policy="evict_first").to(tl.float32)
            xh7 = tl.load(X_HAT + xb + 7 * DH + d, eviction_policy="evict_first").to(tl.float32)

            if USE_Y_FB:
                y = tl.load(Y + db + d).to(tl.float32)
                inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
                y_hat = y * inv_y
                s_prod = s_in * inv_y
                f15 = (1.0 - s_prod) / (1.0 + s_prod)
                grhog = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 25, zero_s, NEED_GEO, NEED_FLAT) * (0.5 * (1.0 - f15 * f15))
                dm0 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 0, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm1 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 1, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm2 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 2, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm3 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 3, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm4 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 4, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm5 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 5, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm6 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 6, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                dm7 = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 7, zero_s, NEED_GEO, NEED_FLAT) * INV_DH
                g_yhat = dm0 * xh0 + dm1 * xh1 + dm2 * xh2 + dm3 * xh3 + dm4 * xh4 + dm5 * xh5 + dm6 * xh6 + dm7 * xh7
                sum_gy_yh = tl.sum(g_yhat * y_hat, axis=0)
                dot_y = (sum_gy_yh - grhog) * INV_DH
                tl.store(GY_OUT + db + d, (inv_y * (g_yhat - dot_y * y_hat)).to(GY_OUT.dtype.element_ty))
            else:
                grhog = zero_s
                sum_gy_yh = zero_s
                y_hat = tl.zeros((DH,), dtype=tl.float32)
                dm0 = zero_s; dm1 = zero_s; dm2 = zero_s; dm3 = zero_s
                dm4 = zero_s; dm5 = zero_s; dm6 = zero_s; dm7 = zero_s
                tl.store(GY_OUT + db + d, y_hat.to(GY_OUT.dtype.element_ty))

            e0 = tl.sum(xh0 * xh0, axis=0) * INV_DH
            e1 = tl.sum(xh1 * xh1, axis=0) * INV_DH
            e2 = tl.sum(xh2 * xh2, axis=0) * INV_DH
            e3 = tl.sum(xh3 * xh3, axis=0) * INV_DH
            e4 = tl.sum(xh4 * xh4, axis=0) * INV_DH
            e5 = tl.sum(xh5 * xh5, axis=0) * INV_DH
            e6 = tl.sum(xh6 * xh6, axis=0) * INV_DH
            e7 = tl.sum(xh7 * xh7, axis=0) * INV_DH

            dr0_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 8,  zero_s, NEED_GEO, NEED_FLAT); q0 = 4.0 / ((e0 + 1.0) * (e0 + 1.0)); dr0 = dr0_r * q0 * INV_DH
            dr1_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 9,  zero_s, NEED_GEO, NEED_FLAT); q1 = 4.0 / ((e1 + 1.0) * (e1 + 1.0)); dr1 = dr1_r * q1 * INV_DH
            dr2_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 10, zero_s, NEED_GEO, NEED_FLAT); q2 = 4.0 / ((e2 + 1.0) * (e2 + 1.0)); dr2 = dr2_r * q2 * INV_DH
            dr3_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 11, zero_s, NEED_GEO, NEED_FLAT); q3 = 4.0 / ((e3 + 1.0) * (e3 + 1.0)); dr3 = dr3_r * q3 * INV_DH
            dr4_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 12, zero_s, NEED_GEO, NEED_FLAT); q4 = 4.0 / ((e4 + 1.0) * (e4 + 1.0)); dr4 = dr4_r * q4 * INV_DH
            dr5_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 13, zero_s, NEED_GEO, NEED_FLAT); q5 = 4.0 / ((e5 + 1.0) * (e5 + 1.0)); dr5 = dr5_r * q5 * INV_DH
            dr6_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 14, zero_s, NEED_GEO, NEED_FLAT); q6 = 4.0 / ((e6 + 1.0) * (e6 + 1.0)); dr6 = dr6_r * q6 * INV_DH
            dr7_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 15, zero_s, NEED_GEO, NEED_FLAT); q7 = 4.0 / ((e7 + 1.0) * (e7 + 1.0)); dr7 = dr7_r * q7 * INV_DH

            inv7_dh = INV_DH * (1.0 / 7.0)
            dc0_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 16, zero_s, NEED_GEO, NEED_FLAT); dc0 = dc0_r * inv7_dh
            dc1_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 17, zero_s, NEED_GEO, NEED_FLAT); dc1 = dc1_r * inv7_dh
            dc2_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 18, zero_s, NEED_GEO, NEED_FLAT); dc2 = dc2_r * inv7_dh
            dc3_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 19, zero_s, NEED_GEO, NEED_FLAT); dc3 = dc3_r * inv7_dh
            dc4_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 20, zero_s, NEED_GEO, NEED_FLAT); dc4 = dc4_r * inv7_dh
            dc5_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 21, zero_s, NEED_GEO, NEED_FLAT); dc5 = dc5_r * inv7_dh
            dc6_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 22, zero_s, NEED_GEO, NEED_FLAT); dc6 = dc6_r * inv7_dh
            dc7_r = _load_df26_dual(DF26_G, DPHI_FLAT, fb_g, fb_f, 23, zero_s, NEED_GEO, NEED_FLAT); dc7 = dc7_r * inv7_dh

            sh = xh0 + xh1 + xh2 + xh3 + xh4 + xh5 + xh6 + xh7
            wh = dc0 * xh0 + dc1 * xh1 + dc2 * xh2 + dc3 * xh3 + dc4 * xh4 + dc5 * xh5 + dc6 * xh6 + dc7 * xh7

            sum_r_dot = (
                dr0_r * q0 * e0 + dr1_r * q1 * e1 + dr2_r * q2 * e2 + dr3_r * q3 * e3
                + dr4_r * q4 * e4 + dr5_r * q5 * e5 + dr6_r * q6 * e6 + dr7_r * q7 * e7
            )
            sum_c_dot = 2.0 * (
                tl.sum(wh * sh, axis=0)
                - (dc0_r * e0 + dc1_r * e1 + dc2_r * e2 + dc3_r * e3 + dc4_r * e4 + dc5_r * e5 + dc6_r * e6 + dc7_r * e7) * (1.0 / 7.0)
            )
            dot_x = (sum_gy_yh + sum_r_dot + sum_c_dot - grhox + grhog) * INV_8DH

            d0 = inv_in * (dm0 * y_hat + (dr0 - 2.0 * dc0 - dot_x) * xh0 + dc0 * sh + wh)
            d1 = inv_in * (dm1 * y_hat + (dr1 - 2.0 * dc1 - dot_x) * xh1 + dc1 * sh + wh)
            d2 = inv_in * (dm2 * y_hat + (dr2 - 2.0 * dc2 - dot_x) * xh2 + dc2 * sh + wh)
            d3 = inv_in * (dm3 * y_hat + (dr3 - 2.0 * dc3 - dot_x) * xh3 + dc3 * sh + wh)
            d4 = inv_in * (dm4 * y_hat + (dr4 - 2.0 * dc4 - dot_x) * xh4 + dc4 * sh + wh)
            d5 = inv_in * (dm5 * y_hat + (dr5 - 2.0 * dc5 - dot_x) * xh5 + dc5 * sh + wh)
            d6 = inv_in * (dm6 * y_hat + (dr6 - 2.0 * dc6 - dot_x) * xh6 + dc6 * sh + wh)
            d7 = inv_in * (dm7 * y_hat + (dr7 - 2.0 * dc7 - dot_x) * xh7 + dc7 * sh + wh)
            if ADD_GX:
                d0 += tl.load(GX_INOUT + xb + 0 * DH + d).to(tl.float32)
                d1 += tl.load(GX_INOUT + xb + 1 * DH + d).to(tl.float32)
                d2 += tl.load(GX_INOUT + xb + 2 * DH + d).to(tl.float32)
                d3 += tl.load(GX_INOUT + xb + 3 * DH + d).to(tl.float32)
                d4 += tl.load(GX_INOUT + xb + 4 * DH + d).to(tl.float32)
                d5 += tl.load(GX_INOUT + xb + 5 * DH + d).to(tl.float32)
                d6 += tl.load(GX_INOUT + xb + 6 * DH + d).to(tl.float32)
                d7 += tl.load(GX_INOUT + xb + 7 * DH + d).to(tl.float32)
            tl.store(GX_INOUT + xb + 0 * DH + d, d0.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 1 * DH + d, d1.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 2 * DH + d, d2.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 3 * DH + d, d3.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 4 * DH + d, d4.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 5 * DH + d, d5.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 6 * DH + d, d6.to(GX_INOUT.dtype.element_ty))
            tl.store(GX_INOUT + xb + 7 * DH + d, d7.to(GX_INOUT.dtype.element_ty))

    @triton.jit
    def _clb_s8_rev_step_fwd_kernel(
        X_HAT_IN, SCALE_IN, Y,
        P0, Rc_NEXT, CTRL_SEM, CTRL_GEO_G,
        X_HAT_OUT, SCALE_OUT, U_OUT,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_8DH: tl.constexpr, EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_SEM: tl.constexpr, HAS_GEO_C: tl.constexpr,
        USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
    ):
        """v2.1 Register-Hoisted CHUNK_T-Tiled S=8 Forward Kernel.
        Hoists all 28 P0 scalars and primary Rc_NEXT vectors once per chunk (zero per-token weight reloads).
        """
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        chunk_id = pid // G
        t_start = chunk_id.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)
        d = tl.arange(0, DH)
        wb = g64 * (8 * DH)
        gnd = G * (8 * DH)
        pb = g64 * 28

        p_t0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32)
        p_t1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32)
        p_t2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32)
        p_t3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32)
        p_t4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32)
        p_t5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32)
        p_t6 = tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32)
        p_t7 = tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32)
        p_t8 = tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32)
        p_t9 = tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32)
        p_t10 = tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32)
        p_t11 = tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32)
        p_u0 = tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32)
        p_u1 = tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32)
        p_u2 = tl.load(P0 + pb + 14, eviction_policy="evict_last").to(tl.float32)
        p_u3 = tl.load(P0 + pb + 15, eviction_policy="evict_last").to(tl.float32)
        p_u4 = tl.load(P0 + pb + 16, eviction_policy="evict_last").to(tl.float32)
        p_u5 = tl.load(P0 + pb + 17, eviction_policy="evict_last").to(tl.float32)
        p_u6 = tl.load(P0 + pb + 18, eviction_policy="evict_last").to(tl.float32)
        p_u7 = tl.load(P0 + pb + 19, eviction_policy="evict_last").to(tl.float32)
        p_w0 = tl.load(P0 + pb + 20, eviction_policy="evict_last").to(tl.float32)
        p_w1 = tl.load(P0 + pb + 21, eviction_policy="evict_last").to(tl.float32)
        p_w2 = tl.load(P0 + pb + 22, eviction_policy="evict_last").to(tl.float32)
        p_w3 = tl.load(P0 + pb + 23, eviction_policy="evict_last").to(tl.float32)
        p_w4 = tl.load(P0 + pb + 24, eviction_policy="evict_last").to(tl.float32)
        p_w5 = tl.load(P0 + pb + 25, eviction_policy="evict_last").to(tl.float32)
        p_w6 = tl.load(P0 + pb + 26, eviction_policy="evict_last").to(tl.float32)
        p_w7 = tl.load(P0 + pb + 27, eviction_policy="evict_last").to(tl.float32)

        rc0_0 = tl.load(Rc_NEXT + wb + 0 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_1 = tl.load(Rc_NEXT + wb + 1 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_2 = tl.load(Rc_NEXT + wb + 2 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_3 = tl.load(Rc_NEXT + wb + 3 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_4 = tl.load(Rc_NEXT + wb + 4 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_5 = tl.load(Rc_NEXT + wb + 5 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_6 = tl.load(Rc_NEXT + wb + 6 * DH + d, eviction_policy="evict_last").to(tl.float32)
        rc0_7 = tl.load(Rc_NEXT + wb + 7 * DH + d, eviction_policy="evict_last").to(tl.float32)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g64
            xb = bg * (8 * DH)
            db = bg * DH
            cb = bg * C_DIM
            cgb = (g64 * BT + t_idx) * C_DIM

            s_in = tl.load(SCALE_IN + bg).to(tl.float32)
            zero_s = s_in * 0.0
            x0 = tl.load(X_HAT_IN + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x1 = tl.load(X_HAT_IN + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x2 = tl.load(X_HAT_IN + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x3 = tl.load(X_HAT_IN + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x4 = tl.load(X_HAT_IN + xb + 4 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x5 = tl.load(X_HAT_IN + xb + 5 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x6 = tl.load(X_HAT_IN + xb + 6 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in
            x7 = tl.load(X_HAT_IN + xb + 7 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_in

            if USE_ROT:
                if not REVERSE_BF:
                    x0, x1 = _cayley_wing_fwd(p_t0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 0, HAS_SEM, HAS_GEO_C, zero_s), x0, x1)
                    x2, x3 = _cayley_wing_fwd(p_t1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 1, HAS_SEM, HAS_GEO_C, zero_s), x2, x3)
                    x4, x5 = _cayley_wing_fwd(p_t2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 2, HAS_SEM, HAS_GEO_C, zero_s), x4, x5)
                    x6, x7 = _cayley_wing_fwd(p_t3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 3, HAS_SEM, HAS_GEO_C, zero_s), x6, x7)

                    x0, x2 = _cayley_wing_fwd(p_t4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 4, HAS_SEM, HAS_GEO_C, zero_s), x0, x2)
                    x1, x3 = _cayley_wing_fwd(p_t5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 5, HAS_SEM, HAS_GEO_C, zero_s), x1, x3)
                    x4, x6 = _cayley_wing_fwd(p_t6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 6, HAS_SEM, HAS_GEO_C, zero_s), x4, x6)
                    x5, x7 = _cayley_wing_fwd(p_t7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 7, HAS_SEM, HAS_GEO_C, zero_s), x5, x7)

                    x0, x4 = _cayley_wing_fwd(p_t8 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 8, HAS_SEM, HAS_GEO_C, zero_s), x0, x4)
                    x1, x5 = _cayley_wing_fwd(p_t9 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 9, HAS_SEM, HAS_GEO_C, zero_s), x1, x5)
                    x2, x6 = _cayley_wing_fwd(p_t10 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 10, HAS_SEM, HAS_GEO_C, zero_s), x2, x6)
                    x3, x7 = _cayley_wing_fwd(p_t11 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 11, HAS_SEM, HAS_GEO_C, zero_s), x3, x7)
                else:
                    x0, x4 = _cayley_wing_fwd(p_t8 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 8, HAS_SEM, HAS_GEO_C, zero_s), x0, x4)
                    x1, x5 = _cayley_wing_fwd(p_t9 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 9, HAS_SEM, HAS_GEO_C, zero_s), x1, x5)
                    x2, x6 = _cayley_wing_fwd(p_t10 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 10, HAS_SEM, HAS_GEO_C, zero_s), x2, x6)
                    x3, x7 = _cayley_wing_fwd(p_t11 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 11, HAS_SEM, HAS_GEO_C, zero_s), x3, x7)

                    x0, x2 = _cayley_wing_fwd(p_t4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 4, HAS_SEM, HAS_GEO_C, zero_s), x0, x2)
                    x1, x3 = _cayley_wing_fwd(p_t5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 5, HAS_SEM, HAS_GEO_C, zero_s), x1, x3)
                    x4, x6 = _cayley_wing_fwd(p_t6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 6, HAS_SEM, HAS_GEO_C, zero_s), x4, x6)
                    x5, x7 = _cayley_wing_fwd(p_t7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 7, HAS_SEM, HAS_GEO_C, zero_s), x5, x7)

                    x0, x1 = _cayley_wing_fwd(p_t0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 0, HAS_SEM, HAS_GEO_C, zero_s), x0, x1)
                    x2, x3 = _cayley_wing_fwd(p_t1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 1, HAS_SEM, HAS_GEO_C, zero_s), x2, x3)
                    x4, x5 = _cayley_wing_fwd(p_t2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 2, HAS_SEM, HAS_GEO_C, zero_s), x4, x5)
                    x6, x7 = _cayley_wing_fwd(p_t3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 3, HAS_SEM, HAS_GEO_C, zero_s), x6, x7)

            y = tl.load(Y + db + d).to(tl.float32)

            n0 = x0 * _carry_gamma_fwd(p_u0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 12, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 20, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n1 = x1 * _carry_gamma_fwd(p_u1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 13, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 21, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n2 = x2 * _carry_gamma_fwd(p_u2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 14, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 22, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n3 = x3 * _carry_gamma_fwd(p_u3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 15, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 23, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n4 = x4 * _carry_gamma_fwd(p_u4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 16, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 24, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n5 = x5 * _carry_gamma_fwd(p_u5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 17, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 25, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n6 = x6 * _carry_gamma_fwd(p_u6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 18, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 26, HAS_SEM, HAS_GEO_C, zero_s)) * y
            n7 = x7 * _carry_gamma_fwd(p_u7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 19, HAS_SEM, HAS_GEO_C, zero_s), EPS_POS, EPS_NEG, USE_DAMP) + (p_w7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 27, HAS_SEM, HAS_GEO_C, zero_s)) * y

            ms_o = (
                tl.sum(n0 * n0) + tl.sum(n1 * n1) + tl.sum(n2 * n2) + tl.sum(n3 * n3)
                + tl.sum(n4 * n4) + tl.sum(n5 * n5) + tl.sum(n6 * n6) + tl.sum(n7 * n7)
            ) * INV_8DH + 1e-6
            inv_o = tl.rsqrt(ms_o)
            tl.store(SCALE_OUT + bg, 1.0 / inv_o)
            tl.store(X_HAT_OUT + xb + 0 * DH + d, (n0 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 1 * DH + d, (n1 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 2 * DH + d, (n2 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 3 * DH + d, (n3 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 4 * DH + d, (n4 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 5 * DH + d, (n5 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 6 * DH + d, (n6 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")
            tl.store(X_HAT_OUT + xb + 7 * DH + d, (n7 * inv_o).to(X_HAT_OUT.dtype.element_ty), eviction_policy="evict_first")

            u0 = (
                (rc0_0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 0, HAS_SEM, HAS_GEO_C, zero_s)) * n0
                + (rc0_1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 1, HAS_SEM, HAS_GEO_C, zero_s)) * n1
                + (rc0_2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 2, HAS_SEM, HAS_GEO_C, zero_s)) * n2
                + (rc0_3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 3, HAS_SEM, HAS_GEO_C, zero_s)) * n3
                + (rc0_4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 4, HAS_SEM, HAS_GEO_C, zero_s)) * n4
                + (rc0_5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 5, HAS_SEM, HAS_GEO_C, zero_s)) * n5
                + (rc0_6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 6, HAS_SEM, HAS_GEO_C, zero_s)) * n6
                + (rc0_7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 7, HAS_SEM, HAS_GEO_C, zero_s)) * n7
            )
            tl.store(U_OUT + 0 * BT_GDH + db + d, u0.to(U_OUT.dtype.element_ty))

            if R == 3:
                for ri in tl.static_range(1, 3):
                    rb = 28 + 8 * ri
                    rc_b = ri * gnd + wb
                    u_r = (
                        (tl.load(Rc_NEXT + rc_b + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 0, HAS_SEM, HAS_GEO_C, zero_s)) * n0
                        + (tl.load(Rc_NEXT + rc_b + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 1, HAS_SEM, HAS_GEO_C, zero_s)) * n1
                        + (tl.load(Rc_NEXT + rc_b + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 2, HAS_SEM, HAS_GEO_C, zero_s)) * n2
                        + (tl.load(Rc_NEXT + rc_b + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 3, HAS_SEM, HAS_GEO_C, zero_s)) * n3
                        + (tl.load(Rc_NEXT + rc_b + 4 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 4, HAS_SEM, HAS_GEO_C, zero_s)) * n4
                        + (tl.load(Rc_NEXT + rc_b + 5 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 5, HAS_SEM, HAS_GEO_C, zero_s)) * n5
                        + (tl.load(Rc_NEXT + rc_b + 6 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 6, HAS_SEM, HAS_GEO_C, zero_s)) * n6
                        + (tl.load(Rc_NEXT + rc_b + 7 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, rb + 7, HAS_SEM, HAS_GEO_C, zero_s)) * n7
                    )
                    tl.store(U_OUT + ri * BT_GDH + db + d, u_r.to(U_OUT.dtype.element_ty))

    @triton.jit
    def _clb_s8_rev_step_bwd_kernel(
        X_HAT_OUT, SCALE_OUT, Y,
        P0, Rc_NEXT, CTRL_SEM, CTRL_GEO_G,
        DU, GX_OUT,
        X_HAT_REC, SCALE_REC, GX_IN, GY_OUT, DCTRL_SEM, DCTRL_GEO_G,
        GP0_PART, GRC_PART,
        BT: tl.int64, BT_GDH: tl.int64,
        G: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C_DIM: tl.constexpr,
        CHUNK_T: tl.constexpr, INV_8DH: tl.constexpr,
        EPS_POS: tl.constexpr, EPS_NEG: tl.constexpr, REVERSE_BF: tl.constexpr,
        HAS_GX_OUT: tl.constexpr, HAS_SEM: tl.constexpr, HAS_GEO_C: tl.constexpr,
        USE_ROT: tl.constexpr, USE_DAMP: tl.constexpr,
        WRITE_REC: tl.constexpr = True,
    ):
        pid = tl.program_id(0)
        g = pid % G
        g64 = g.to(tl.int64)
        chunk_id = pid // G
        t_start = chunk_id.to(tl.int64) * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, BT)

        d = tl.arange(0, DH)
        wb = g64 * (8 * DH)
        gnd = G * (8 * DH)
        pb = g64 * 28

        # Hoist all 28 P0 scalars outside the CHUNK_T loop
        p_t0 = tl.load(P0 + pb + 0, eviction_policy="evict_last").to(tl.float32)
        p_t1 = tl.load(P0 + pb + 1, eviction_policy="evict_last").to(tl.float32)
        p_t2 = tl.load(P0 + pb + 2, eviction_policy="evict_last").to(tl.float32)
        p_t3 = tl.load(P0 + pb + 3, eviction_policy="evict_last").to(tl.float32)
        p_t4 = tl.load(P0 + pb + 4, eviction_policy="evict_last").to(tl.float32)
        p_t5 = tl.load(P0 + pb + 5, eviction_policy="evict_last").to(tl.float32)
        p_t6 = tl.load(P0 + pb + 6, eviction_policy="evict_last").to(tl.float32)
        p_t7 = tl.load(P0 + pb + 7, eviction_policy="evict_last").to(tl.float32)
        p_t8 = tl.load(P0 + pb + 8, eviction_policy="evict_last").to(tl.float32)
        p_t9 = tl.load(P0 + pb + 9, eviction_policy="evict_last").to(tl.float32)
        p_t10 = tl.load(P0 + pb + 10, eviction_policy="evict_last").to(tl.float32)
        p_t11 = tl.load(P0 + pb + 11, eviction_policy="evict_last").to(tl.float32)
        p_u0 = tl.load(P0 + pb + 12, eviction_policy="evict_last").to(tl.float32)
        p_u1 = tl.load(P0 + pb + 13, eviction_policy="evict_last").to(tl.float32)
        p_u2 = tl.load(P0 + pb + 14, eviction_policy="evict_last").to(tl.float32)
        p_u3 = tl.load(P0 + pb + 15, eviction_policy="evict_last").to(tl.float32)
        p_u4 = tl.load(P0 + pb + 16, eviction_policy="evict_last").to(tl.float32)
        p_u5 = tl.load(P0 + pb + 17, eviction_policy="evict_last").to(tl.float32)
        p_u6 = tl.load(P0 + pb + 18, eviction_policy="evict_last").to(tl.float32)
        p_u7 = tl.load(P0 + pb + 19, eviction_policy="evict_last").to(tl.float32)
        p_w0 = tl.load(P0 + pb + 20, eviction_policy="evict_last").to(tl.float32)
        p_w1 = tl.load(P0 + pb + 21, eviction_policy="evict_last").to(tl.float32)
        p_w2 = tl.load(P0 + pb + 22, eviction_policy="evict_last").to(tl.float32)
        p_w3 = tl.load(P0 + pb + 23, eviction_policy="evict_last").to(tl.float32)
        p_w4 = tl.load(P0 + pb + 24, eviction_policy="evict_last").to(tl.float32)
        p_w5 = tl.load(P0 + pb + 25, eviction_policy="evict_last").to(tl.float32)
        p_w6 = tl.load(P0 + pb + 26, eviction_policy="evict_last").to(tl.float32)
        p_w7 = tl.load(P0 + pb + 27, eviction_policy="evict_last").to(tl.float32)

        grc0_0 = tl.zeros((DH,), dtype=tl.float32); grc0_1 = tl.zeros((DH,), dtype=tl.float32)
        grc0_2 = tl.zeros((DH,), dtype=tl.float32); grc0_3 = tl.zeros((DH,), dtype=tl.float32)
        grc0_4 = tl.zeros((DH,), dtype=tl.float32); grc0_5 = tl.zeros((DH,), dtype=tl.float32)
        grc0_6 = tl.zeros((DH,), dtype=tl.float32); grc0_7 = tl.zeros((DH,), dtype=tl.float32)

        if R == 3:
            grc1_0 = tl.zeros((DH,), dtype=tl.float32); grc1_1 = tl.zeros((DH,), dtype=tl.float32)
            grc1_2 = tl.zeros((DH,), dtype=tl.float32); grc1_3 = tl.zeros((DH,), dtype=tl.float32)
            grc1_4 = tl.zeros((DH,), dtype=tl.float32); grc1_5 = tl.zeros((DH,), dtype=tl.float32)
            grc1_6 = tl.zeros((DH,), dtype=tl.float32); grc1_7 = tl.zeros((DH,), dtype=tl.float32)
            grc2_0 = tl.zeros((DH,), dtype=tl.float32); grc2_1 = tl.zeros((DH,), dtype=tl.float32)
            grc2_2 = tl.zeros((DH,), dtype=tl.float32); grc2_3 = tl.zeros((DH,), dtype=tl.float32)
            grc2_4 = tl.zeros((DH,), dtype=tl.float32); grc2_5 = tl.zeros((DH,), dtype=tl.float32)
            grc2_6 = tl.zeros((DH,), dtype=tl.float32); grc2_7 = tl.zeros((DH,), dtype=tl.float32)

        gp_t0 = tl.full((), 0.0, tl.float32); gp_t1 = tl.full((), 0.0, tl.float32); gp_t2 = tl.full((), 0.0, tl.float32); gp_t3 = tl.full((), 0.0, tl.float32)
        gp_t4 = tl.full((), 0.0, tl.float32); gp_t5 = tl.full((), 0.0, tl.float32); gp_t6 = tl.full((), 0.0, tl.float32); gp_t7 = tl.full((), 0.0, tl.float32)
        gp_t8 = tl.full((), 0.0, tl.float32); gp_t9 = tl.full((), 0.0, tl.float32); gp_t10 = tl.full((), 0.0, tl.float32); gp_t11 = tl.full((), 0.0, tl.float32)
        gp_u0 = tl.full((), 0.0, tl.float32); gp_u1 = tl.full((), 0.0, tl.float32); gp_u2 = tl.full((), 0.0, tl.float32); gp_u3 = tl.full((), 0.0, tl.float32)
        gp_u4 = tl.full((), 0.0, tl.float32); gp_u5 = tl.full((), 0.0, tl.float32); gp_u6 = tl.full((), 0.0, tl.float32); gp_u7 = tl.full((), 0.0, tl.float32)
        gp_w0 = tl.full((), 0.0, tl.float32); gp_w1 = tl.full((), 0.0, tl.float32); gp_w2 = tl.full((), 0.0, tl.float32); gp_w3 = tl.full((), 0.0, tl.float32)
        gp_w4 = tl.full((), 0.0, tl.float32); gp_w5 = tl.full((), 0.0, tl.float32); gp_w6 = tl.full((), 0.0, tl.float32); gp_w7 = tl.full((), 0.0, tl.float32)

        for t_idx in range(t_start, t_end):
            bg = t_idx * G + g64
            xb = bg * (8 * DH)
            db = bg * DH
            cb = bg * C_DIM
            cgb = (g64 * BT + t_idx) * C_DIM

            s_o = tl.load(SCALE_OUT + bg).to(tl.float32)
            zero_b = s_o * 0.0
            r0 = tl.load(X_HAT_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r1 = tl.load(X_HAT_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r2 = tl.load(X_HAT_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r3 = tl.load(X_HAT_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r4 = tl.load(X_HAT_OUT + xb + 4 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r5 = tl.load(X_HAT_OUT + xb + 5 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r6 = tl.load(X_HAT_OUT + xb + 6 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o
            r7 = tl.load(X_HAT_OUT + xb + 7 * DH + d, eviction_policy="evict_first").to(tl.float32) * s_o

            if HAS_GX_OUT:
                gn0 = tl.load(GX_OUT + xb + 0 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn1 = tl.load(GX_OUT + xb + 1 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn2 = tl.load(GX_OUT + xb + 2 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn3 = tl.load(GX_OUT + xb + 3 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn4 = tl.load(GX_OUT + xb + 4 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn5 = tl.load(GX_OUT + xb + 5 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn6 = tl.load(GX_OUT + xb + 6 * DH + d, eviction_policy="evict_first").to(tl.float32)
                gn7 = tl.load(GX_OUT + xb + 7 * DH + d, eviction_policy="evict_first").to(tl.float32)
            else:
                gn0 = tl.zeros((DH,), dtype=tl.float32); gn1 = tl.zeros((DH,), dtype=tl.float32)
                gn2 = tl.zeros((DH,), dtype=tl.float32); gn3 = tl.zeros((DH,), dtype=tl.float32)
                gn4 = tl.zeros((DH,), dtype=tl.float32); gn5 = tl.zeros((DH,), dtype=tl.float32)
                gn6 = tl.zeros((DH,), dtype=tl.float32); gn7 = tl.zeros((DH,), dtype=tl.float32)

            du0 = tl.load(DU + 0 * BT_GDH + db + d).to(tl.float32)
            rc_b0 = 0 * gnd + wb
            gn0 += (tl.load(Rc_NEXT + rc_b0 + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 0, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn1 += (tl.load(Rc_NEXT + rc_b0 + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 1, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn2 += (tl.load(Rc_NEXT + rc_b0 + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 2, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn3 += (tl.load(Rc_NEXT + rc_b0 + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 3, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn4 += (tl.load(Rc_NEXT + rc_b0 + 4 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 4, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn5 += (tl.load(Rc_NEXT + rc_b0 + 5 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 5, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn6 += (tl.load(Rc_NEXT + rc_b0 + 6 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 6, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            gn7 += (tl.load(Rc_NEXT + rc_b0 + 7 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 28 + 7, HAS_SEM, HAS_GEO_C, zero_b)) * du0
            grc0_0 += du0 * r0; grc0_1 += du0 * r1; grc0_2 += du0 * r2; grc0_3 += du0 * r3
            grc0_4 += du0 * r4; grc0_5 += du0 * r5; grc0_6 += du0 * r6; grc0_7 += du0 * r7
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 0, tl.sum(du0 * r0, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 1, tl.sum(du0 * r1, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 2, tl.sum(du0 * r2, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 3, tl.sum(du0 * r3, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 4, tl.sum(du0 * r4, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 5, tl.sum(du0 * r5, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 6, tl.sum(du0 * r6, axis=0), HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 28 + 7, tl.sum(du0 * r7, axis=0), HAS_SEM, HAS_GEO_C)

            if R == 3:
                du1 = tl.load(DU + 1 * BT_GDH + db + d).to(tl.float32)
                rc_b1 = 1 * gnd + wb
                gn0 += (tl.load(Rc_NEXT + rc_b1 + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 0, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn1 += (tl.load(Rc_NEXT + rc_b1 + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 1, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn2 += (tl.load(Rc_NEXT + rc_b1 + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 2, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn3 += (tl.load(Rc_NEXT + rc_b1 + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 3, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn4 += (tl.load(Rc_NEXT + rc_b1 + 4 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 4, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn5 += (tl.load(Rc_NEXT + rc_b1 + 5 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 5, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn6 += (tl.load(Rc_NEXT + rc_b1 + 6 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 6, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                gn7 += (tl.load(Rc_NEXT + rc_b1 + 7 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 36 + 7, HAS_SEM, HAS_GEO_C, zero_b)) * du1
                grc1_0 += du1 * r0; grc1_1 += du1 * r1; grc1_2 += du1 * r2; grc1_3 += du1 * r3
                grc1_4 += du1 * r4; grc1_5 += du1 * r5; grc1_6 += du1 * r6; grc1_7 += du1 * r7
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 0, tl.sum(du1 * r0, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 1, tl.sum(du1 * r1, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 2, tl.sum(du1 * r2, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 3, tl.sum(du1 * r3, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 4, tl.sum(du1 * r4, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 5, tl.sum(du1 * r5, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 6, tl.sum(du1 * r6, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 36 + 7, tl.sum(du1 * r7, axis=0), HAS_SEM, HAS_GEO_C)

                du2 = tl.load(DU + 2 * BT_GDH + db + d).to(tl.float32)
                rc_b2 = 2 * gnd + wb
                gn0 += (tl.load(Rc_NEXT + rc_b2 + 0 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 0, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn1 += (tl.load(Rc_NEXT + rc_b2 + 1 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 1, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn2 += (tl.load(Rc_NEXT + rc_b2 + 2 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 2, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn3 += (tl.load(Rc_NEXT + rc_b2 + 3 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 3, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn4 += (tl.load(Rc_NEXT + rc_b2 + 4 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 4, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn5 += (tl.load(Rc_NEXT + rc_b2 + 5 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 5, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn6 += (tl.load(Rc_NEXT + rc_b2 + 6 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 6, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                gn7 += (tl.load(Rc_NEXT + rc_b2 + 7 * DH + d, eviction_policy="evict_last").to(tl.float32) + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 44 + 7, HAS_SEM, HAS_GEO_C, zero_b)) * du2
                grc2_0 += du2 * r0; grc2_1 += du2 * r1; grc2_2 += du2 * r2; grc2_3 += du2 * r3
                grc2_4 += du2 * r4; grc2_5 += du2 * r5; grc2_6 += du2 * r6; grc2_7 += du2 * r7
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 0, tl.sum(du2 * r0, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 1, tl.sum(du2 * r1, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 2, tl.sum(du2 * r2, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 3, tl.sum(du2 * r3, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 4, tl.sum(du2 * r4, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 5, tl.sum(du2 * r5, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 6, tl.sum(du2 * r6, axis=0), HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 44 + 7, tl.sum(du2 * r7, axis=0), HAS_SEM, HAS_GEO_C)

            y = tl.load(Y + db + d).to(tl.float32)
            w0 = p_w0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 20, HAS_SEM, HAS_GEO_C, zero_b)
            w1 = p_w1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 21, HAS_SEM, HAS_GEO_C, zero_b)
            w2 = p_w2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 22, HAS_SEM, HAS_GEO_C, zero_b)
            w3 = p_w3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 23, HAS_SEM, HAS_GEO_C, zero_b)
            w4 = p_w4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 24, HAS_SEM, HAS_GEO_C, zero_b)
            w5 = p_w5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 25, HAS_SEM, HAS_GEO_C, zero_b)
            w6 = p_w6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 26, HAS_SEM, HAS_GEO_C, zero_b)
            w7 = p_w7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 27, HAS_SEM, HAS_GEO_C, zero_b)

            gy_step = w0 * gn0 + w1 * gn1 + w2 * gn2 + w3 * gn3 + w4 * gn4 + w5 * gn5 + w6 * gn6 + w7 * gn7
            tl.store(GY_OUT + db + d, gy_step.to(GY_OUT.dtype.element_ty))

            gw0 = tl.sum(gn0 * y, axis=0); gw1 = tl.sum(gn1 * y, axis=0)
            gw2 = tl.sum(gn2 * y, axis=0); gw3 = tl.sum(gn3 * y, axis=0)
            gw4 = tl.sum(gn4 * y, axis=0); gw5 = tl.sum(gn5 * y, axis=0)
            gw6 = tl.sum(gn6 * y, axis=0); gw7 = tl.sum(gn7 * y, axis=0)
            gp_w0 += gw0; gp_w1 += gw1; gp_w2 += gw2; gp_w3 += gw3
            gp_w4 += gw4; gp_w5 += gw5; gp_w6 += gw6; gp_w7 += gw7
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 20, gw0, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 21, gw1, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 22, gw2, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 23, gw3, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 24, gw4, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 25, gw5, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 26, gw6, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 27, gw7, HAS_SEM, HAS_GEO_C)

            r0 -= w0 * y; r1 -= w1 * y; r2 -= w2 * y; r3 -= w3 * y
            r4 -= w4 * y; r5 -= w5 * y; r6 -= w6 * y; r7 -= w7 * y

            gam0, ig0, dg0 = _carry_gamma_inv_and_deriv(p_u0 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 12, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam1, ig1, dg1 = _carry_gamma_inv_and_deriv(p_u1 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 13, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam2, ig2, dg2 = _carry_gamma_inv_and_deriv(p_u2 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 14, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam3, ig3, dg3 = _carry_gamma_inv_and_deriv(p_u3 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 15, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam4, ig4, dg4 = _carry_gamma_inv_and_deriv(p_u4 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 16, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam5, ig5, dg5 = _carry_gamma_inv_and_deriv(p_u5 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 17, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam6, ig6, dg6 = _carry_gamma_inv_and_deriv(p_u6 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 18, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)
            gam7, ig7, dg7 = _carry_gamma_inv_and_deriv(p_u7 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 19, HAS_SEM, HAS_GEO_C, zero_b), EPS_POS, EPS_NEG, USE_DAMP)

            r0 *= ig0; r1 *= ig1; r2 *= ig2; r3 *= ig3
            r4 *= ig4; r5 *= ig5; r6 *= ig6; r7 *= ig7

            gu0 = tl.sum(gn0 * r0, axis=0) * dg0; gu1 = tl.sum(gn1 * r1, axis=0) * dg1
            gu2 = tl.sum(gn2 * r2, axis=0) * dg2; gu3 = tl.sum(gn3 * r3, axis=0) * dg3
            gu4 = tl.sum(gn4 * r4, axis=0) * dg4; gu5 = tl.sum(gn5 * r5, axis=0) * dg5
            gu6 = tl.sum(gn6 * r6, axis=0) * dg6; gu7 = tl.sum(gn7 * r7, axis=0) * dg7
            gp_u0 += gu0; gp_u1 += gu1; gp_u2 += gu2; gp_u3 += gu3
            gp_u4 += gu4; gp_u5 += gu5; gp_u6 += gu6; gp_u7 += gu7
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 12, gu0, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 13, gu1, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 14, gu2, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 15, gu3, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 16, gu4, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 17, gu5, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 18, gu6, HAS_SEM, HAS_GEO_C)
            _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 19, gu7, HAS_SEM, HAS_GEO_C)

            gn0 *= gam0; gn1 *= gam1; gn2 *= gam2; gn3 *= gam3
            gn4 *= gam4; gn5 *= gam5; gn6 *= gam6; gn7 *= gam7

            if USE_ROT:
                if not REVERSE_BF:
                    r0, r4, gn0, gn4, gt8  = _rev_inv_cayley_wing_bwd(p_t8  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 8,  HAS_SEM, HAS_GEO_C, zero_b), r0, r4, gn0, gn4)
                    r1, r5, gn1, gn5, gt9  = _rev_inv_cayley_wing_bwd(p_t9  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 9,  HAS_SEM, HAS_GEO_C, zero_b), r1, r5, gn1, gn5)
                    r2, r6, gn2, gn6, gt10 = _rev_inv_cayley_wing_bwd(p_t10 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 10, HAS_SEM, HAS_GEO_C, zero_b), r2, r6, gn2, gn6)
                    r3, r7, gn3, gn7, gt11 = _rev_inv_cayley_wing_bwd(p_t11 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 11, HAS_SEM, HAS_GEO_C, zero_b), r3, r7, gn3, gn7)

                    r0, r2, gn0, gn2, gt4  = _rev_inv_cayley_wing_bwd(p_t4  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 4,  HAS_SEM, HAS_GEO_C, zero_b), r0, r2, gn0, gn2)
                    r1, r3, gn1, gn3, gt5  = _rev_inv_cayley_wing_bwd(p_t5  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 5,  HAS_SEM, HAS_GEO_C, zero_b), r1, r3, gn1, gn3)
                    r4, r6, gn4, gn6, gt6  = _rev_inv_cayley_wing_bwd(p_t6  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 6,  HAS_SEM, HAS_GEO_C, zero_b), r4, r6, gn4, gn6)
                    r5, r7, gn5, gn7, gt7  = _rev_inv_cayley_wing_bwd(p_t7  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 7,  HAS_SEM, HAS_GEO_C, zero_b), r5, r7, gn5, gn7)

                    r0, r1, gn0, gn1, gt0  = _rev_inv_cayley_wing_bwd(p_t0  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 0,  HAS_SEM, HAS_GEO_C, zero_b), r0, r1, gn0, gn1)
                    r2, r3, gn2, gn3, gt1  = _rev_inv_cayley_wing_bwd(p_t1  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 1,  HAS_SEM, HAS_GEO_C, zero_b), r2, r3, gn2, gn3)
                    r4, r5, gn4, gn5, gt2  = _rev_inv_cayley_wing_bwd(p_t2  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 2,  HAS_SEM, HAS_GEO_C, zero_b), r4, r5, gn4, gn5)
                    r6, r7, gn6, gn7, gt3  = _rev_inv_cayley_wing_bwd(p_t3  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 3,  HAS_SEM, HAS_GEO_C, zero_b), r6, r7, gn6, gn7)
                else:
                    r0, r1, gn0, gn1, gt0  = _rev_inv_cayley_wing_bwd(p_t0  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 0,  HAS_SEM, HAS_GEO_C, zero_b), r0, r1, gn0, gn1)
                    r2, r3, gn2, gn3, gt1  = _rev_inv_cayley_wing_bwd(p_t1  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 1,  HAS_SEM, HAS_GEO_C, zero_b), r2, r3, gn2, gn3)
                    r4, r5, gn4, gn5, gt2  = _rev_inv_cayley_wing_bwd(p_t2  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 2,  HAS_SEM, HAS_GEO_C, zero_b), r4, r5, gn4, gn5)
                    r6, r7, gn6, gn7, gt3  = _rev_inv_cayley_wing_bwd(p_t3  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 3,  HAS_SEM, HAS_GEO_C, zero_b), r6, r7, gn6, gn7)

                    r0, r2, gn0, gn2, gt4  = _rev_inv_cayley_wing_bwd(p_t4  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 4,  HAS_SEM, HAS_GEO_C, zero_b), r0, r2, gn0, gn2)
                    r1, r3, gn1, gn3, gt5  = _rev_inv_cayley_wing_bwd(p_t5  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 5,  HAS_SEM, HAS_GEO_C, zero_b), r1, r3, gn1, gn3)
                    r4, r6, gn4, gn6, gt6  = _rev_inv_cayley_wing_bwd(p_t6  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 6,  HAS_SEM, HAS_GEO_C, zero_b), r4, r6, gn4, gn6)
                    r5, r7, gn5, gn7, gt7  = _rev_inv_cayley_wing_bwd(p_t7  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 7,  HAS_SEM, HAS_GEO_C, zero_b), r5, r7, gn5, gn7)

                    r0, r4, gn0, gn4, gt8  = _rev_inv_cayley_wing_bwd(p_t8  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 8,  HAS_SEM, HAS_GEO_C, zero_b), r0, r4, gn0, gn4)
                    r1, r5, gn1, gn5, gt9  = _rev_inv_cayley_wing_bwd(p_t9  + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 9,  HAS_SEM, HAS_GEO_C, zero_b), r1, r5, gn1, gn5)
                    r2, r6, gn2, gn6, gt10 = _rev_inv_cayley_wing_bwd(p_t10 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 10, HAS_SEM, HAS_GEO_C, zero_b), r2, r6, gn2, gn6)
                    r3, r7, gn3, gn7, gt11 = _rev_inv_cayley_wing_bwd(p_t11 + _load_ctrl_j(CTRL_SEM, CTRL_GEO_G, cb, cgb, 11, HAS_SEM, HAS_GEO_C, zero_b), r3, r7, gn3, gn7)

                gp_t0 += gt0; gp_t1 += gt1; gp_t2 += gt2; gp_t3 += gt3
                gp_t4 += gt4; gp_t5 += gt5; gp_t6 += gt6; gp_t7 += gt7
                gp_t8 += gt8; gp_t9 += gt9; gp_t10 += gt10; gp_t11 += gt11
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 0,  gt0,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 1,  gt1,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 2,  gt2,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 3,  gt3,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 4,  gt4,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 5,  gt5,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 6,  gt6,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 7,  gt7,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 8,  gt8,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 9,  gt9,  HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 10, gt10, HAS_SEM, HAS_GEO_C)
                _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, 11, gt11, HAS_SEM, HAS_GEO_C)
            else:
                for ti in tl.static_range(12):
                    _store_dctrl_j(DCTRL_SEM, DCTRL_GEO_G, cb, cgb, ti, zero_b, HAS_SEM, HAS_GEO_C)

            if WRITE_REC:
                ms_in = (
                    tl.sum(r0 * r0) + tl.sum(r1 * r1) + tl.sum(r2 * r2) + tl.sum(r3 * r3)
                    + tl.sum(r4 * r4) + tl.sum(r5 * r5) + tl.sum(r6 * r6) + tl.sum(r7 * r7)
                ) * INV_8DH + 1e-6
                inv_in = tl.rsqrt(ms_in)
                tl.store(SCALE_REC + bg, 1.0 / inv_in)
                tl.store(X_HAT_REC + xb + 0 * DH + d, (r0 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 1 * DH + d, (r1 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 2 * DH + d, (r2 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 3 * DH + d, (r3 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 4 * DH + d, (r4 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 5 * DH + d, (r5 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 6 * DH + d, (r6 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")
                tl.store(X_HAT_REC + xb + 7 * DH + d, (r7 * inv_in).to(X_HAT_REC.dtype.element_ty), eviction_policy="evict_first")

            tl.store(GX_IN + xb + 0 * DH + d, gn0.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 1 * DH + d, gn1.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 2 * DH + d, gn2.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 3 * DH + d, gn3.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 4 * DH + d, gn4.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 5 * DH + d, gn5.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 6 * DH + d, gn6.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")
            tl.store(GX_IN + xb + 7 * DH + d, gn7.to(GX_IN.dtype.element_ty), eviction_policy="evict_first")

        p_off = chunk_id.to(tl.int64) * (G * 28) + pb
        tl.store(GP0_PART + p_off + 0, gp_t0); tl.store(GP0_PART + p_off + 1, gp_t1); tl.store(GP0_PART + p_off + 2, gp_t2); tl.store(GP0_PART + p_off + 3, gp_t3)
        tl.store(GP0_PART + p_off + 4, gp_t4); tl.store(GP0_PART + p_off + 5, gp_t5); tl.store(GP0_PART + p_off + 6, gp_t6); tl.store(GP0_PART + p_off + 7, gp_t7)
        tl.store(GP0_PART + p_off + 8, gp_t8); tl.store(GP0_PART + p_off + 9, gp_t9); tl.store(GP0_PART + p_off + 10, gp_t10); tl.store(GP0_PART + p_off + 11, gp_t11)
        tl.store(GP0_PART + p_off + 12, gp_u0); tl.store(GP0_PART + p_off + 13, gp_u1); tl.store(GP0_PART + p_off + 14, gp_u2); tl.store(GP0_PART + p_off + 15, gp_u3)
        tl.store(GP0_PART + p_off + 16, gp_u4); tl.store(GP0_PART + p_off + 17, gp_u5); tl.store(GP0_PART + p_off + 18, gp_u6); tl.store(GP0_PART + p_off + 19, gp_u7)
        tl.store(GP0_PART + p_off + 20, gp_w0); tl.store(GP0_PART + p_off + 21, gp_w1); tl.store(GP0_PART + p_off + 22, gp_w2); tl.store(GP0_PART + p_off + 23, gp_w3)
        tl.store(GP0_PART + p_off + 24, gp_w4); tl.store(GP0_PART + p_off + 25, gp_w5); tl.store(GP0_PART + p_off + 26, gp_w6); tl.store(GP0_PART + p_off + 27, gp_w7)

        r_base = chunk_id.to(tl.int64) * (R * gnd) + wb
        tl.store(GRC_PART + r_base + 0 * gnd + 0 * DH + d, grc0_0); tl.store(GRC_PART + r_base + 0 * gnd + 1 * DH + d, grc0_1)
        tl.store(GRC_PART + r_base + 0 * gnd + 2 * DH + d, grc0_2); tl.store(GRC_PART + r_base + 0 * gnd + 3 * DH + d, grc0_3)
        tl.store(GRC_PART + r_base + 0 * gnd + 4 * DH + d, grc0_4); tl.store(GRC_PART + r_base + 0 * gnd + 5 * DH + d, grc0_5)
        tl.store(GRC_PART + r_base + 0 * gnd + 6 * DH + d, grc0_6); tl.store(GRC_PART + r_base + 0 * gnd + 7 * DH + d, grc0_7)
        if R == 3:
            tl.store(GRC_PART + r_base + 1 * gnd + 0 * DH + d, grc1_0); tl.store(GRC_PART + r_base + 1 * gnd + 1 * DH + d, grc1_1)
            tl.store(GRC_PART + r_base + 1 * gnd + 2 * DH + d, grc1_2); tl.store(GRC_PART + r_base + 1 * gnd + 3 * DH + d, grc1_3)
            tl.store(GRC_PART + r_base + 1 * gnd + 4 * DH + d, grc1_4); tl.store(GRC_PART + r_base + 1 * gnd + 5 * DH + d, grc1_5)
            tl.store(GRC_PART + r_base + 1 * gnd + 6 * DH + d, grc1_6); tl.store(GRC_PART + r_base + 1 * gnd + 7 * DH + d, grc1_7)
            tl.store(GRC_PART + r_base + 2 * gnd + 0 * DH + d, grc2_0); tl.store(GRC_PART + r_base + 2 * gnd + 1 * DH + d, grc2_1)
            tl.store(GRC_PART + r_base + 2 * gnd + 2 * DH + d, grc2_2); tl.store(GRC_PART + r_base + 2 * gnd + 3 * DH + d, grc2_3)
            tl.store(GRC_PART + r_base + 2 * gnd + 4 * DH + d, grc2_4); tl.store(GRC_PART + r_base + 2 * gnd + 5 * DH + d, grc2_5)
            tl.store(GRC_PART + r_base + 2 * gnd + 6 * DH + d, grc2_6); tl.store(GRC_PART + r_base + 2 * gnd + 7 * DH + d, grc2_7)

    class _CLBS8SeedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x0: torch.Tensor, rc0: torch.Tensor, G: int, box: ReversibleCLBS8Box):
            B, T, D = x0.shape
            Dh = D // G
            R = rc0.shape[0]
            BT = B * T
            x0c = x0.contiguous()
            rc0c = rc0.contiguous()
            x_hat = torch.empty((B, T, G, 8, Dh), device=x0c.device, dtype=torch.float16)
            scale = torch.empty((B, T, G), device=x0c.device, dtype=torch.float32)
            u0 = torch.empty((R, B, T, G, Dh), device=x0c.device, dtype=x0c.dtype)
            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            _clb_seed_fwd_kernel[(n_chunks * G,)](
                x0c, rc0c, x_hat, scale, u0, BT, BT * G * Dh,
                G=G, S=8, DH=Dh, R=R, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, num_warps=1,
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
        def backward(ctx, du0: torch.Tensor, _gtok: torch.Tensor):
            x0c, rc0c = ctx.saved_tensors
            box: ReversibleCLBS8Box = ctx.box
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
                G=G, S=8, DH=Dh, R=R, CHUNK_T=chunk_t, HAS_GX=has_gx, num_warps=1,
            )
            d_rc0 = grc_part.sum(dim=0).unsqueeze(-2).expand(R, G, 8, Dh).to(ctx.rc0_dtype).contiguous()
            box.clear()
            return dx0, d_rc0, None, None

    class _CLBS8Feat26Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, tok_in: torch.Tensor, y: torch.Tensor, box: ReversibleCLBS8Box,
            use_y_fb: bool, need_geo: bool, need_flat: bool,
        ):
            B, T, G, Dh = y.shape
            BT = B * T
            yc = y.contiguous()
            f26_g = torch.empty((G, BT, 26), device=yc.device, dtype=yc.dtype) if need_geo else None
            phi_flat = torch.empty((BT, G * 26), device=yc.device, dtype=yc.dtype) if need_flat else None
            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            _clb_s8_feat26_fwd_kernel[(n_chunks * G,)](
                box.x_hat, box.scale, yc,
                f26_g if need_geo else yc,
                phi_flat if need_flat else yc,
                BT, G=G, DH=Dh, CHUNK_T=chunk_t, INV_DH=1.0 / Dh,
                USE_Y_FB=bool(use_y_fb), NEED_GEO=bool(need_geo), NEED_FLAT=bool(need_flat),
                num_warps=1,
            )
            tok_mid = torch.empty((), device=yc.device, dtype=torch.float32, requires_grad=tok_in.requires_grad)
            ctx.save_for_backward(yc)
            ctx.box = box
            ctx.use_y_fb = bool(use_y_fb)
            ctx.need_geo = bool(need_geo)
            ctx.need_flat = bool(need_flat)
            return f26_g, phi_flat, tok_mid

        @staticmethod
        def backward(ctx, df26_g: Optional[torch.Tensor], dphi_flat: Optional[torch.Tensor], _gtok_mid: torch.Tensor):
            (yc,) = ctx.saved_tensors
            box: ReversibleCLBS8Box = ctx.box
            B, T, G, Dh = yc.shape
            BT = B * T
            has_g = ctx.need_geo and (df26_g is not None)
            has_f = ctx.need_flat and (dphi_flat is not None)
            gy_feat = torch.empty_like(yc)
            if has_g or has_f:
                chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
                _clb_s8_feat26_bwd_inplace_kernel[(n_chunks * G,)](
                    box.x_hat, box.scale, yc,
                    df26_g.contiguous() if has_g else yc,
                    dphi_flat.contiguous() if has_f else yc,
                    box.gx, gy_feat,
                    BT, G=G, DH=Dh, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, INV_8DH=1.0 / (8 * Dh),
                    USE_Y_FB=ctx.use_y_fb, NEED_GEO=has_g, NEED_FLAT=has_f,
                    num_warps=1,
                )
            else:
                gy_feat.zero_()
            return _gtok_mid, gy_feat, None, None, None, None

    class _CLBS8RevStepFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, tok_mid, y, p_0, rc_next, ctrl_sem, ctrl_geo_g,
            box: ReversibleCLBS8Box, is_anchor: bool,
            eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
        ):
            B, T, G, Dh = y.shape
            BT = B * T
            R = rc_next.shape[0]
            c_dim = 28 + 8 * R
            has_sem = ctrl_sem is not None
            has_geo_c = ctrl_geo_g is not None
            use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

            yc = y.contiguous()
            p0c = p_0.contiguous()
            rcc = rc_next.contiguous()
            semc = ctrl_sem.contiguous() if has_sem else yc
            geoc = ctrl_geo_g.contiguous() if has_geo_c else yc

            x_hat_out = torch.empty_like(box.x_hat)
            scale_out = torch.empty_like(box.scale)
            u_out = torch.empty((R, B, T, G, Dh), device=yc.device, dtype=yc.dtype)

            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            _clb_s8_rev_step_fwd_kernel[(n_chunks * G,)](
                box.x_hat, box.scale, yc,
                p0c, rcc, semc, geoc,
                x_hat_out, scale_out, u_out,
                BT, BT * G * Dh,
                G=G, DH=Dh, R=R, C_DIM=c_dim, CHUNK_T=chunk_t,
                INV_8DH=1.0 / (8 * Dh), EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
                HAS_SEM=bool(has_sem), HAS_GEO_C=bool(has_geo_c),
                USE_ROT=bool(use_rot), USE_DAMP=bool(use_damp),
                num_warps=1,
            )
            box.x_hat = x_hat_out
            box.scale = scale_out

            anchor_x = x_hat_out if is_anchor else None
            anchor_s = scale_out if is_anchor else None
            ctx.save_for_backward(
                yc, p0c, rcc,
                semc if has_sem else None,
                geoc if has_geo_c else None,
                anchor_x, anchor_s,
            )
            ctx.box = box
            ctx.eps_pos = float(eps_pos)
            ctx.eps_neg = float(eps_neg)
            ctx.reverse_bf = bool(reverse_bf)
            ctx.has_sem = has_sem
            ctx.has_geo_c = has_geo_c
            ctx.use_rot = bool(use_rot)
            ctx.use_damp = bool(use_damp)
            ctx.sem_dtype = ctrl_sem.dtype if has_sem else yc.dtype
            ctx.geo_dtype = ctrl_geo_g.dtype if has_geo_c else yc.dtype
            tok_out = torch.empty((), device=yc.device, dtype=torch.float32, requires_grad=tok_mid.requires_grad)
            return u_out, tok_out

        @staticmethod
        def backward(ctx, du: torch.Tensor, _gtok_out: torch.Tensor):
            yc, p0c, rcc, semc, geoc, anchor_x, anchor_s = ctx.saved_tensors
            box: ReversibleCLBS8Box = ctx.box
            B, T, G, Dh = yc.shape
            BT = B * T
            R = rcc.shape[0]
            c_dim = 28 + 8 * R

            x_hat_out = anchor_x if anchor_x is not None else box.x_hat
            scale_out = anchor_s if anchor_s is not None else box.scale
            has_gx_out = box.gx is not None
            gx_out = box.gx if has_gx_out else x_hat_out

            x_hat_rec, scale_rec, gx_in = box.next_bwd_buffers(x_hat_out, scale_out, yc.dtype)
            gy_step = torch.empty_like(yc)
            d_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctx.sem_dtype) if ctx.has_sem else yc
            d_geo = torch.empty((G, BT, c_dim), device=yc.device, dtype=ctx.geo_dtype) if ctx.has_geo_c else yc

            CHUNK_T, n_chunks = _pick_bwd_chunk(BT, G)
            gp0_part = torch.empty((n_chunks, G, 28), device=yc.device, dtype=torch.float32)
            grc_part = torch.empty((n_chunks, R, G, 8, Dh), device=yc.device, dtype=torch.float32)

            _clb_s8_rev_step_bwd_kernel[(n_chunks * G,)](
                x_hat_out, scale_out, yc,
                p0c, rcc,
                semc if ctx.has_sem else yc, geoc if ctx.has_geo_c else yc,
                du.contiguous(), gx_out,
                x_hat_rec, scale_rec, gx_in, gy_step, d_sem, d_geo,
                gp0_part, grc_part,
                BT, BT * G * Dh,
                G=G, DH=Dh, R=R, C_DIM=c_dim,
                CHUNK_T=CHUNK_T, INV_8DH=1.0 / (8 * Dh),
                EPS_POS=ctx.eps_pos, EPS_NEG=ctx.eps_neg, REVERSE_BF=ctx.reverse_bf,
                HAS_GX_OUT=has_gx_out, HAS_SEM=ctx.has_sem, HAS_GEO_C=ctx.has_geo_c,
                USE_ROT=ctx.use_rot, USE_DAMP=ctx.use_damp,
                WRITE_REC=True,
                num_warps=1,
            )

            box.x_hat = x_hat_rec
            box.scale = scale_rec
            box.gx = gx_in

            d_p0 = gp0_part.sum(dim=0).to(p0c.dtype)
            d_rc = grc_part.sum(dim=0).to(rcc.dtype)
            return (
                _gtok_out, gy_step, d_p0, d_rc,
                (d_sem if ctx.has_sem else None),
                (d_geo if ctx.has_geo_c else None),
                None, None, None, None, None, None,
            )

if HAS_TRITON and not hasattr(getattr(torch.ops, "clean_clb", None), "s8_direct_feat26"):
    @torch.library.custom_op("clean_clb::s8_direct_feat26", mutates_args=())
    def _clb_s8_direct_feat26_op(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        use_y_fb: bool, need_geo: bool, need_flat: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, G, Dh = y.shape
        BT = B * T
        yc = y.contiguous()
        xhc = x_hat_in.contiguous()
        scc = scale_in.contiguous()
        f26_g = torch.empty((G, BT, 26), device=yc.device, dtype=yc.dtype) if need_geo else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        phi_flat = torch.empty((BT, G * 26), device=yc.device, dtype=yc.dtype) if need_flat else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        if need_geo or need_flat:
            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            _clb_s8_feat26_fwd_kernel[(n_chunks * G,)](
                xhc, scc, yc,
                f26_g if need_geo else yc,
                phi_flat if need_flat else yc,
                BT, G=G, DH=Dh, CHUNK_T=chunk_t, INV_DH=1.0 / Dh,
                USE_Y_FB=bool(use_y_fb), NEED_GEO=bool(need_geo), NEED_FLAT=bool(need_flat),
                num_warps=1,
            )
        return f26_g, phi_flat

    @_clb_s8_direct_feat26_op.register_fake
    def _clb_s8_direct_feat26_fake(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        use_y_fb: bool, need_geo: bool, need_flat: bool,
    ):
        B, T, G, Dh = y.shape
        BT = B * T
        f26_g = y.new_empty((G, BT, 26)) if need_geo else y.new_empty((0,))
        phi_flat = y.new_empty((BT, G * 26)) if need_flat else y.new_empty((0,))
        return f26_g, phi_flat

    @torch.library.custom_op("clean_clb::s8_direct_feat26_bwd", mutates_args=())
    def _clb_s8_direct_feat26_bwd_op(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        df26_g: Optional[torch.Tensor], dphi_flat: Optional[torch.Tensor],
        use_y_fb: bool, need_geo: bool, need_flat: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, G, Dh = y.shape
        BT = B * T
        xhc = x_hat_in.contiguous()
        scc = scale_in.contiguous()
        yc = y.contiguous()
        has_g = need_geo and (df26_g is not None)
        has_f = need_flat and (dphi_flat is not None)
        gx_feat = torch.empty_like(xhc)
        gy_feat = torch.empty_like(yc)
        if has_g or has_f:
            chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
            _clb_s8_feat26_bwd_inplace_kernel[(n_chunks * G,)](
                xhc, scc, yc,
                df26_g.contiguous() if has_g else yc,
                dphi_flat.contiguous() if has_f else yc,
                gx_feat, gy_feat,
                BT, G=G, DH=Dh, CHUNK_T=chunk_t, INV_DH=1.0 / Dh, INV_8DH=1.0 / (8 * Dh),
                USE_Y_FB=bool(use_y_fb), NEED_GEO=has_g, NEED_FLAT=has_f,
                ADD_GX=False, num_warps=1,
            )
        else:
            gx_feat.zero_()
            gy_feat.zero_()
        return gx_feat, gy_feat

    @_clb_s8_direct_feat26_bwd_op.register_fake
    def _clb_s8_direct_feat26_bwd_fake(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        df26_g: Optional[torch.Tensor], dphi_flat: Optional[torch.Tensor],
        use_y_fb: bool, need_geo: bool, need_flat: bool,
    ):
        return torch.empty_like(x_hat_in), torch.empty_like(y)

    def _clb_s8_feat26_setup(ctx, inputs, output):
        x_hat_in, scale_in, y, use_y_fb, need_geo, need_flat = inputs
        ctx.save_for_backward(x_hat_in, scale_in, y)
        ctx.use_y_fb = bool(use_y_fb)
        ctx.need_geo = bool(need_geo)
        ctx.need_flat = bool(need_flat)

    def _clb_s8_feat26_bwd(ctx, df26_g, dphi_flat):
        xhc, scc, yc = ctx.saved_tensors
        gx_feat, gy_feat = torch.ops.clean_clb.s8_direct_feat26_bwd(
            xhc, scc, yc,
            df26_g if ctx.need_geo else None,
            dphi_flat if ctx.need_flat else None,
            ctx.use_y_fb, ctx.need_geo, ctx.need_flat,
        )
        return gx_feat, None, gy_feat, None, None, None

    _clb_s8_direct_feat26_op.register_autograd(_clb_s8_feat26_bwd, setup_context=_clb_s8_feat26_setup)

    @torch.library.custom_op("clean_clb::s8_direct_step", mutates_args=())
    def _clb_s8_direct_step_op(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        ctrl_sem: Optional[torch.Tensor], ctrl_geo_g: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, Dh = y.shape
        BT = B * T
        R = rc_next.shape[0]
        c_dim = 28 + 8 * R
        has_sem = ctrl_sem is not None
        has_geo_c = ctrl_geo_g is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        semc = ctrl_sem.contiguous() if has_sem else yc
        geoc = ctrl_geo_g.contiguous() if has_geo_c else yc

        x_hat_out = torch.empty_like(x_hat_in)
        scale_out = torch.empty_like(scale_in)
        u_out = torch.empty((R, B, T, G, Dh), device=yc.device, dtype=yc.dtype)

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        _clb_s8_rev_step_fwd_kernel[(n_chunks * G,)](
            x_hat_in.contiguous(), scale_in.contiguous(), yc,
            p0c, rcc, semc, geoc,
            x_hat_out, scale_out, u_out,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim, CHUNK_T=chunk_t,
            INV_8DH=1.0 / (8 * Dh), EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_SEM=bool(has_sem), HAS_GEO_C=bool(has_geo_c),
            USE_ROT=bool(use_rot), USE_DAMP=bool(use_damp),
            num_warps=1,
        )
        return x_hat_out, scale_out, u_out

    @_clb_s8_direct_step_op.register_fake
    def _clb_s8_direct_step_fake(
        x_hat_in: torch.Tensor, scale_in: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        ctrl_sem: Optional[torch.Tensor], ctrl_geo_g: Optional[torch.Tensor],
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
    ):
        B, T, G, Dh = y.shape
        R = rc_next.shape[0]
        return torch.empty_like(x_hat_in), torch.empty_like(scale_in), y.new_empty((R, B, T, G, Dh))

    @torch.library.custom_op("clean_clb::s8_direct_step_bwd", mutates_args=())
    def _clb_s8_direct_step_bwd_op(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        ctrl_sem: Optional[torch.Tensor], ctrl_geo_g: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, G, Dh = y.shape
        BT = B * T
        R = rc_next.shape[0]
        c_dim = 28 + 8 * R
        has_sem = ctrl_sem is not None
        has_geo_c = ctrl_geo_g is not None
        has_gx_out = gx_out is not None
        use_damp = (eps_pos > 0.0) or (eps_neg > 0.0)

        yc = y.contiguous()
        p0c = p_0.contiguous()
        rcc = rc_next.contiguous()
        gx_in = torch.empty((B, T, G, 8, Dh), device=yc.device, dtype=x_hat_out.dtype)
        gy_step = torch.empty_like(yc)
        d_sem = torch.empty((B, T, G, c_dim), device=yc.device, dtype=ctrl_sem.dtype) if has_sem else torch.empty((0,), device=yc.device, dtype=yc.dtype)
        d_geo = torch.empty((G, BT, c_dim), device=yc.device, dtype=ctrl_geo_g.dtype) if has_geo_c else torch.empty((0,), device=yc.device, dtype=yc.dtype)

        chunk_t, n_chunks = _pick_bwd_chunk(BT, G)
        gp0_part = torch.empty((n_chunks, G, 28), device=yc.device, dtype=torch.float32)
        grc_part = torch.empty((n_chunks, R, G, 8, Dh), device=yc.device, dtype=torch.float32)

        _clb_s8_rev_step_bwd_kernel[(n_chunks * G,)](
            x_hat_out.contiguous(), scale_out.contiguous(), yc,
            p0c, rcc,
            ctrl_sem.contiguous() if has_sem else yc,
            ctrl_geo_g.contiguous() if has_geo_c else yc,
            du_out.contiguous(), gx_out.contiguous() if has_gx_out else x_hat_out,
            x_hat_out, scale_out, gx_in, gy_step,
            d_sem if has_sem else yc, d_geo if has_geo_c else yc,
            gp0_part, grc_part,
            BT, BT * G * Dh,
            G=G, DH=Dh, R=R, C_DIM=c_dim,
            CHUNK_T=chunk_t, INV_8DH=1.0 / (8 * Dh),
            EPS_POS=float(eps_pos), EPS_NEG=float(eps_neg), REVERSE_BF=bool(reverse_bf),
            HAS_GX_OUT=has_gx_out, HAS_SEM=has_sem, HAS_GEO_C=has_geo_c,
            USE_ROT=bool(use_rot), USE_DAMP=use_damp,
            WRITE_REC=False,
            num_warps=1,
        )
        d_p0 = gp0_part.sum(dim=0).to(p_0.dtype)
        d_rc = grc_part.sum(dim=0).to(rc_next.dtype)
        return gx_in.view_as(x_hat_out), gy_step, d_p0, d_rc, d_sem, d_geo

    @_clb_s8_direct_step_bwd_op.register_fake
    def _clb_s8_direct_step_bwd_fake(
        x_hat_out: torch.Tensor, scale_out: torch.Tensor, y: torch.Tensor,
        p_0: torch.Tensor, rc_next: torch.Tensor,
        ctrl_sem: Optional[torch.Tensor], ctrl_geo_g: Optional[torch.Tensor],
        gx_out: Optional[torch.Tensor], du_out: torch.Tensor,
        eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
    ):
        d_sem = torch.empty_like(ctrl_sem, memory_format=torch.contiguous_format) if ctrl_sem is not None else y.new_empty((0,))
        d_geo = torch.empty_like(ctrl_geo_g, memory_format=torch.contiguous_format) if ctrl_geo_g is not None else y.new_empty((0,))
        return (
            torch.empty_like(x_hat_out, memory_format=torch.contiguous_format),
            torch.empty_like(y, memory_format=torch.contiguous_format),
            torch.empty_like(p_0, memory_format=torch.contiguous_format),
            torch.empty_like(rc_next, memory_format=torch.contiguous_format),
            d_sem,
            d_geo,
        )

    def _clb_s8_direct_step_setup(ctx, inputs, output):
        x_hat_in, scale_in, y, p_0, rc_next, ctrl_sem, ctrl_geo_g, eps_pos, eps_neg, reverse_bf, use_rot = inputs
        x_hat_out, scale_out, _u_out = output
        ctx.save_for_backward(x_hat_out, scale_out, y, p_0, rc_next, ctrl_sem, ctrl_geo_g)
        ctx.has_sem = ctrl_sem is not None
        ctx.has_geo_c = ctrl_geo_g is not None
        ctx.eps_pos = float(eps_pos)
        ctx.eps_neg = float(eps_neg)
        ctx.reverse_bf = bool(reverse_bf)
        ctx.use_rot = bool(use_rot)

    def _clb_s8_direct_step_bwd(ctx, gx_out, _gscale_out, du_out):
        x_hat_out, scale_out, y, p_0, rc_next, ctrl_sem, ctrl_geo_g = ctx.saved_tensors
        if du_out is None:
            B, T, G, Dh = y.shape
            du_out = torch.zeros((rc_next.shape[0], B, T, G, Dh), device=y.device, dtype=y.dtype)
        gx_in, gy_step, d_p0, d_rc, d_sem, d_geo = torch.ops.clean_clb.s8_direct_step_bwd(
            x_hat_out, scale_out, y, p_0, rc_next, ctrl_sem, ctrl_geo_g, gx_out, du_out,
            ctx.eps_pos, ctx.eps_neg, ctx.reverse_bf, ctx.use_rot,
        )
        return (
            gx_in, None, gy_step, d_p0, d_rc,
            d_sem if ctx.has_sem else None,
            d_geo if ctx.has_geo_c else None,
            None, None, None, None,
        )

    _clb_s8_direct_step_op.register_autograd(_clb_s8_direct_step_bwd, setup_context=_clb_s8_direct_step_setup)


@torch.compiler.disable
def triton_clb_s8_seed(x0, rc0, G: int, box: ReversibleCLBS8Box):
    return _CLBS8SeedFn.apply(x0, rc0, G, box)


@torch.compiler.disable
def triton_clb_s8_feat26(
    tok_in, y, box: ReversibleCLBS8Box, use_y_fb: bool, need_geo: bool, need_flat: bool,
):
    return _CLBS8Feat26Fn.apply(tok_in, y, box, use_y_fb, need_geo, need_flat)


@torch.compiler.disable
def triton_clb_s8_rev_step(
    tok_mid, y, p_0, rc_next, ctrl_sem, ctrl_geo_g,
    box: ReversibleCLBS8Box, is_anchor: bool,
    eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
):
    return _CLBS8RevStepFn.apply(
        tok_mid, y, p_0, rc_next, ctrl_sem, ctrl_geo_g,
        box, is_anchor, eps_pos, eps_neg, reverse_bf, use_rot,
    )


def triton_clb_s8_direct_seed(x0, rc0, G: int):
    return triton_clb_direct_seed_generic(x0, rc0, G, 8)


def triton_clb_s8_direct_feat26(x_hat_in, scale_in, y, use_y_fb: bool, need_geo: bool, need_flat: bool):
    f26_g, phi_flat = torch.ops.clean_clb.s8_direct_feat26(
        x_hat_in, scale_in, y, bool(use_y_fb), bool(need_geo), bool(need_flat),
    )
    return (f26_g if need_geo else None), (phi_flat if need_flat else None)


def triton_clb_s8_direct_step(
    x_hat_in, scale_in, y, p_0, rc_next, ctrl_sem, ctrl_geo_g,
    eps_pos: float, eps_neg: float, reverse_bf: bool, use_rot: bool,
):
    return torch.ops.clean_clb.s8_direct_step(
        x_hat_in, scale_in, y, p_0, rc_next, ctrl_sem, ctrl_geo_g,
        float(eps_pos), float(eps_neg), bool(reverse_bf), bool(use_rot),
    )
