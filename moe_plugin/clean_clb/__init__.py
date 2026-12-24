"""Clean Closed-Loop Butterfly Residual (Clean-CLB v6) plugin for the official NextTransformer MoE track.

Zero edits to moe/optim.py, moe/model.py, or any shared core file:
  - Unified pure-rational bounded geometry phi_c(x) = c*x / sqrt(c^2 + ||x||^2) across every gate, rotation,
    gain, and readout weight — analytically drift-proof over 65k+ steps under Marin Adam (wd=0):
      * Write gate:     w = 1 + phi_1(u_w) in (0, 2)
      * Readout gate:   R = 0.5 * (1 + phi_1(v_0(S) + r_c + dr)) in (0, 1)
      * Adiabatic SO(S) Cayley wings: t = 0.5 * phi_{c_t}(alpha_rot * u_t) -> cos(theta) > 0.60 forever
      * Bounded multi-scale controller: phi_{g_max}(g_sem) * (phi_M(W_2_glob) + phi_M(W_2_grp - mean_g))
        combining G=1 global 4-stream synchronization with Fisher-orthogonal per-group & per-channel routing
  - Closed-loop dual-branch encoder:
      * Closed-loop branch h_sem = silu_rmsnorm(W_u u_bar + W_y y_bar + W_phi phi_bar)
      * Direct 4-stream branch h_x = silu_rmsnorm(W_x vec(X_hat))  (zero extra 4D RMSNorm HBM pass!)
  - Isolated backbone RNG initialization (CleanCLBMoELM) + deterministic zero-sum global span on r_c_glob
    (r_c_grp = r_c_chan = 0) -> bit-exact Step-0 baseline identity while breaking S_4 stream symmetry.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from moe.model import MoELM

from .kernels_s4 import (
    can_use_moe_clb_triton,
    phi_rat_ref,
    ref_clb_feat,
    ref_clb_step,
    sig_rat_ref,
    silu_rmsnorm,
    triton_s4_feat16,
    triton_s4_seed,
    triton_s4_step,
    v0_for_streams,
)


def _global_span_init_(param: torch.Tensor, span: float) -> None:
    """Deterministic zero-sum stream symmetry breaker: shape [1, S, 1]."""
    with torch.no_grad():
        s = param.size(1)
        if span <= 0.0 or s <= 1:
            param.zero_()
            return
        vals = torch.linspace(-float(span), float(span), s, device=param.device, dtype=torch.float32)
        param.copy_(vals.view(1, s, 1).to(param.dtype))


def _assemble_rc(
    rc_glob: torch.Tensor,
    rc_grp: torch.Tensor,
    rc_chan: torch.Tensor,
    alpha_rw: float,
) -> torch.Tensor:
    """Fisher-orthogonal Global [1,S,1] + Group-centered [G,S,1] + Channel-centered [G,S,Dh] -> [G,S,Dh] fp32."""
    g_part = rc_grp.float() - rc_grp.float().mean(dim=0, keepdim=True)
    c_part = rc_chan.float() - rc_chan.float().mean(dim=-1, keepdim=True)
    return ((rc_glob.float() + g_part + c_part) * float(alpha_rw)).contiguous()


def _row_sphere(w: torch.Tensor, target_rms: float, dtype: torch.dtype) -> torch.Tensor:
    wf = w.float()
    return (wf * (torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-8) * float(target_rms))).to(dtype)


def _rat_ball(w: torch.Tensor, radius: float, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Pure-rational Euclidean ball projection phi_M(w) = M * w / sqrt(M^2 + ||w||_2^2): Jacobian = I at w=0."""
    wf = w.float()
    m = float(radius)
    if m <= 0.0:
        return wf.to(dtype)
    return (wf * (m * torch.rsqrt(m * m + wf.square().sum(dim=dim, keepdim=True)))).to(dtype)


class CleanCLBSeed(nn.Module):
    """Layer-0 multi-stream replicator + multi-scale pure-rational sigmoid initial readout."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh
        self.alpha_rw = float(config.option("alpha_rw"))
        self.rc_init_span = float(config.option("rc_init_span"))
        self.router = nn.Module()
        self.router.r_c0_glob = nn.Parameter(torch.empty(1, self.streams, 1))
        self.router.r_c0_grp = nn.Parameter(torch.empty(self.groups, self.streams, 1))
        self.router.r_c0_chan = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        raw_span = self.rc_init_span / max(self.alpha_rw, 1e-6)
        _global_span_init_(self.router.r_c0_glob, raw_span)
        self.router.r_c0_grp.zero_()
        self.router.r_c0_chan.zero_()

    def forward(self, x0: torch.Tensor):
        B, T, D = x0.shape
        G, S, Dh = self.groups, self.streams, self.dh
        rc0_eff = _assemble_rc(self.router.r_c0_glob, self.router.r_c0_grp, self.router.r_c0_chan, self.alpha_rw)
        if can_use_moe_clb_triton(x0, Dh, S):
            return triton_s4_seed(x0, rc0_eff, G)
        acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
        x0g = x0.view(B, T, G, Dh).to(acc_dt)
        X = x0g.unsqueeze(3).expand(B, T, G, S, Dh)
        r0 = sig_rat_ref(v0_for_streams(S) + rc0_eff.to(acc_dt))
        u0 = (r0.sum(dim=-2)[None, None, :, :] * x0g).to(x0.dtype).reshape(B, T, D)
        return X, None, u0


class CleanCLBSublayer(nn.Module):
    """Closed-loop lossless Cayley SO(S) + pure-rational (0,2) write + bounded multi-scale (0,1) readout."""

    def __init__(self, config, sublayer_idx: int):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh
        self.rank_h = int(config.option("rank_h"))
        self.rank_x = int(config.option("rank_x"))
        self.rank_tot = self.rank_h + self.rank_x
        self.use_wphi = bool(config.option("use_wphi"))
        self.alpha_rw = float(config.option("alpha_rw"))
        self.alpha_rot = float(config.option("alpha_rot"))
        self.c_t = float(config.option("c_t"))
        self.g_sem_init = float(config.option("g_sem_init"))
        self.g_max = float(config.option("g_max"))
        self.ball_m = float(config.option("ball_m"))
        self.enc_init_std = float(config.option("enc_init_std"))
        self.rc_init_span = float(config.option("rc_init_span"))
        self.norm_eps = float(config.norm_eps)
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = bool((sublayer_idx % 2) == 1)

        self.n_wings = 6 if self.streams == 4 else 1
        self.feat_dim = 16 if self.streams == 4 else 7
        self.p0_dim = self.n_wings + self.streams          # 10 (S=4) or 3 (S=2)
        self.ctrl_dim = self.p0_dim + self.streams         # 14 (S=4) or 5 (S=2)

        n_in = 3.0 if self.use_wphi else 2.0
        self.enc_rms_u = (n_in * float(self.width)) ** -0.5
        self.enc_rms_y = (n_in * float(self.width)) ** -0.5
        self.enc_rms_phi = (n_in * float(self.groups * self.feat_dim)) ** -0.5
        self.enc_rms_x = float(self.streams * self.width) ** -0.5

        # ALL Clean-CLB params sit inside `.router.` -> Marin pure Adam (wd=0, eps=1.23e-15).
        self.router = nn.Module()
        self.router.W_u = nn.Parameter(torch.empty(self.rank_h, self.width))
        self.router.W_y = nn.Parameter(torch.empty(self.rank_h, self.width))
        if self.use_wphi:
            self.router.W_phi = nn.Parameter(torch.empty(self.rank_h, self.groups * self.feat_dim))
        else:
            self.router.register_parameter("W_phi", None)
        if self.rank_x > 0:
            self.router.W_x = nn.Parameter(torch.empty(self.rank_x, self.streams * self.width))
        else:
            self.router.register_parameter("W_x", None)

        # Bounded multi-scale weight-space decomposition for W_2, p_0, r_c (0 extra kernel / GEMM launches)
        self.router.g_sem = nn.Parameter(torch.empty(self.ctrl_dim))
        self.router.W_2_glob = nn.Parameter(torch.empty(1, self.ctrl_dim, self.rank_tot))
        self.router.W_2_grp = nn.Parameter(torch.empty(self.groups, self.ctrl_dim, self.rank_tot))
        self.router.W_geo = nn.Parameter(torch.empty(self.groups, self.feat_dim, self.ctrl_dim))
        self.router.p_0_glob = nn.Parameter(torch.empty(1, self.p0_dim))
        self.router.p_0_grp = nn.Parameter(torch.empty(self.groups, self.p0_dim))
        self.router.r_c_glob = nn.Parameter(torch.empty(1, self.streams, 1))
        self.router.r_c_grp = nn.Parameter(torch.empty(self.groups, self.streams, 1))
        self.router.r_c_chan = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        g = generator if generator is not None else torch.Generator(device=self.router.W_u.device).manual_seed(4300 + self.sublayer_idx)
        self.router.W_u.normal_(0.0, self.enc_init_std, generator=g)
        self.router.W_y.normal_(0.0, self.enc_init_std, generator=g)
        if self.router.W_phi is not None:
            self.router.W_phi.normal_(0.0, self.enc_init_std, generator=g)
        if self.router.W_x is not None:
            self.router.W_x.normal_(0.0, self.enc_init_std, generator=g)
        self.router.g_sem.fill_(self.g_sem_init)
        self.router.W_2_glob.zero_()
        self.router.W_2_grp.zero_()
        self.router.W_geo.zero_()
        self.router.p_0_glob.zero_()
        self.router.p_0_grp.zero_()
        raw_span = self.rc_init_span / max(self.alpha_rw, 1e-6)
        _global_span_init_(self.router.r_c_glob, raw_span)
        self.router.r_c_grp.zero_()
        self.router.r_c_chan.zero_()

    def _build_ctrl_sem(
        self,
        u_bar: torch.Tensor,
        y: torch.Tensor,
        phi_flat: torch.Tensor | None,
        x_flat: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = y.shape
        y_bar = F.rms_norm(y, (D,), eps=self.norm_eps)
        dt = y.dtype
        wu = _row_sphere(self.router.W_u, self.enc_rms_u, dt)
        wy = _row_sphere(self.router.W_y, self.enc_rms_y, dt)
        z = F.linear(u_bar.to(dt), wu) + F.linear(y_bar.to(dt), wy)
        if self.router.W_phi is not None and phi_flat is not None:
            p_bar = F.rms_norm(phi_flat, (phi_flat.size(-1),), eps=self.norm_eps)
            wp = _row_sphere(self.router.W_phi, self.enc_rms_phi, dt)
            z = z + F.linear(p_bar.to(dt), wp)
        h = silu_rmsnorm(z, scale=1.0, eps=1e-6)
        if self.router.W_x is not None and x_flat is not None:
            wx = _row_sphere(self.router.W_x, self.enc_rms_x, dt)
            hx = silu_rmsnorm(F.linear(x_flat.to(dt), wx), scale=1.0, eps=1e-6)
            h = torch.cat((h, hx), dim=-1)
        g_eff = phi_rat_ref(self.router.g_sem.float(), self.g_max)
        w2_gl = _rat_ball(self.router.W_2_glob, self.ball_m, dim=-1, dtype=torch.float32)
        w2_gr_c = self.router.W_2_grp.float() - self.router.W_2_grp.float().mean(dim=0, keepdim=True)
        w2_gr = _rat_ball(w2_gr_c, self.ball_m, dim=-1, dtype=torch.float32)
        w2_eff = (g_eff[None, :, None] * (w2_gl + w2_gr)).reshape(self.groups * self.ctrl_dim, self.rank_tot)
        out = F.linear(h, w2_eff.to(h.dtype))
        return (out * self.alpha_rw).view(B, T, self.groups, self.ctrl_dim)

    def forward(self, xh: torch.Tensor, sc: torch.Tensor | None, y: torch.Tensor, u_bar: torch.Tensor):
        B, T, D = y.shape
        G, S, Dh = self.groups, self.streams, self.dh
        yg = y.view(B, T, G, Dh)
        p0_grp_c = self.router.p_0_grp.float() - self.router.p_0_grp.float().mean(dim=0, keepdim=True)
        p0_eff = ((self.router.p_0_glob.float() + p0_grp_c) * self.alpha_rw).contiguous()
        rc_eff = _assemble_rc(self.router.r_c_glob, self.router.r_c_grp, self.router.r_c_chan, self.alpha_rw)

        if sc is not None and can_use_moe_clb_triton(y, Dh, S):
            f16_g, phi_flat = triton_s4_feat16(xh, sc, yg, self.use_wphi)
            x_flat = xh.view(B, T, S * D) if self.rank_x > 0 else None
            ctrl_sem = self._build_ctrl_sem(
                u_bar, y, phi_flat.view(B, T, G * 16) if self.use_wphi else None, x_flat
            )
            wg_eff = _rat_ball(self.router.W_geo, self.ball_m, dim=1, dtype=f16_g.dtype)
            ctrl_geo = torch.bmm(f16_g, wg_eff).transpose(0, 1).reshape(B, T, G, self.ctrl_dim)
            ctrl = ctrl_sem + ctrl_geo * self.alpha_rw
            return triton_s4_step(
                xh, sc, yg, p0_eff, rc_eff, ctrl,
                self.alpha_rot, self.c_t, self.reverse_bf,
            )

        feat, xh_ref = ref_clb_feat(xh, yg)
        x_flat = xh_ref.reshape(B, T, S * D) if self.rank_x > 0 else None
        phi_flat = feat.to(y.dtype).reshape(B, T, G * self.feat_dim) if self.use_wphi else None
        ctrl_sem = self._build_ctrl_sem(u_bar, y, phi_flat, x_flat)
        f_g = feat.to(y.dtype).reshape(B * T, G, self.feat_dim).transpose(0, 1)
        wg_eff = _rat_ball(self.router.W_geo, self.ball_m, dim=1, dtype=y.dtype)
        ctrl_geo = torch.bmm(f_g, wg_eff).transpose(0, 1).reshape(B, T, G, self.ctrl_dim)
        ctrl = ctrl_sem + ctrl_geo * self.alpha_rw
        x_out, u_next = ref_clb_step(
            xh, yg, p0_eff, rc_eff, ctrl,
            self.alpha_rot, self.c_t, self.reverse_bf,
        )
        return x_out, None, u_next.reshape(B, T, D)


class CleanCLBMoEBlock(nn.Module):
    """Wraps one MoE Block's attention and FFN inside the block's single FSDP2 unit."""

    def __init__(self, inner_block, config, layer: int):
        super().__init__()
        self.block = inner_block
        self.first = (layer == 0)
        self.last = (layer == config.layers - 1)
        self.seed = CleanCLBSeed(config) if self.first else None
        self.attn_clb = CleanCLBSublayer(config, sublayer_idx=2 * layer)
        self.ffn_clb = CleanCLBSublayer(config, sublayer_idx=2 * layer + 1)

    def forward(self, state, cos_sin, masks):
        if self.first:
            xh, sc, u = self.seed(state)
        else:
            xh, sc, u = state
        blk = self.block
        u_bar_a = F.rms_norm(u, (u.size(-1),), eps=blk.attn_norm.eps)
        y_a = blk.attn(blk.attn_gated(blk.attn_norm(u)), cos_sin, masks)
        xh, sc, u = self.attn_clb(xh, sc, y_a, u_bar_a)

        u_bar_f = F.rms_norm(u, (u.size(-1),), eps=blk.mlp_norm.eps)
        y_f = blk.ffn(blk.mlp_gated(blk.mlp_norm(u)))
        xh, sc, u = self.ffn_clb(xh, sc, y_f, u_bar_f)

        if self.last:
            return u
        return (xh, sc, u)


def init(lm: nn.Module) -> None:
    for m in lm.modules():
        if isinstance(m, (CleanCLBSeed, CleanCLBSublayer)):
            m.reset_parameters()


block = CleanCLBMoEBlock
model = MoELM


def check(config) -> None:
    streams = config.option("streams")
    dh = config.option("dh")
    rank_h = config.option("rank_h")
    rank_x = config.option("rank_x")
    if type(streams) is not int or streams not in (2, 4):
        raise ValueError("streams must be 2 or 4")
    if type(dh) is not int or dh <= 0 or (config.width % dh) != 0:
        raise ValueError(f"dh ({dh}) must divide width ({config.width})")
    if type(rank_h) is not int or rank_h <= 0:
        raise ValueError("rank_h must be a positive integer")
    if type(rank_x) is not int or rank_x < 0:
        raise ValueError("rank_x must be a non-negative integer")
    v = config.option("use_wphi")
    if type(v) is not int or v not in (0, 1):
        raise ValueError("use_wphi must be 0 or 1")
    for name in ("alpha_rw", "g_sem_init", "enc_init_std"):
        val = config.option(name)
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("alpha_rot", "c_t", "g_max", "ball_m", "rc_init_span"):
        val = config.option(name)
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and non-negative")
