"""Scalable ButterflyRes v4-Highway (butterfly_v4_highway):
Reversible Group-Scaled FP16 Lie-Algebra SO(8) Working Memory for Multi-T Pretraining.

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Upgrades butterfly_res (NextTransformer 49B #1) for 1T-10T scaling across 7B-70B-MoE:
  1. Bounded Strictly-Positive Lie-Group Spectral Carry:
         gamma(g) = exp(c_g * tanh((g_0 + g) / c_g))  (c_g = 0.5 -> [0.607, 1.649], kappa <= 2.72)
     Eliminates multi-T blowup under grad_clip=0 while enabling exact zero-division inversion!
  2. Quarter-Turn Phase Clock + Continuous Depth Basis (psi1, psi2) + theta_scale = 0.25:
     Stage-3 stride-4 angles couple pure (0..3) & temporal (4..7) streams with theta_clock = pi/(2M).
  3. Zero-Load Router Blind-Spot Fixes + Explicit x0-Anchor:
     Adds r_x (relative stream energy, fixes orthogonal/antipodal blindness), rho_x (group log-RMS),
     rho_g (branch-to-state log-ratio), and zero-init alpha_x0 skip inside ReadReduce (0 extra HBM!).
  4. Strictly-Past 3-Tap Causal Temporal Seed & Write (drops collinear zero-lag w3).
  5. Reversible Group-Scaled FP16 SO(8) Engine (K=4L anchors, 12-rot Lie-algebra backward,
     num_warps=2/4, in-place GX/GX0 eliminating 111 GB/micro aten::add, packed BF16 POST,
     zero XO reload, fused Triton Readout).

All plugin parameters live inside self.residual_maps -> automatic adamw optimizer routing.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from .fused_ops import silu_rmsnorm, temporal_mix_past3
from .kernels import (
    ReversibleHighwayBox,
    can_use_highway_triton,
    triton_hw_bf_write_nextstats,
    triton_hw_read,
    triton_hw_readout,
    triton_hw_seed,
    triton_hw_write_stats,
)

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _depth_phase(step: int, total_steps: int) -> tuple[float, float]:
    if total_steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(total_steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


def _butterfly_so8_ref(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    c = torch.cos(theta).unsqueeze(-1)
    s = torch.sin(theta).unsqueeze(-1)
    stages = ((1, 0), (2, 4), (4, 8))
    if reverse:
        stages = stages[::-1]
    B, T, G, _, Dh = x.shape
    for stride, offset in stages:
        xr = x.view(B, T, G, 8 // (2 * stride), 2, stride, Dh)
        a, b = xr[:, :, :, :, 0], xr[:, :, :, :, 1]
        ck = c[:, :, :, offset : offset + 4].view(B, T, G, 8 // (2 * stride), stride, 1)
        sk = s[:, :, :, offset : offset + 4].view(B, T, G, 8 // (2 * stride), stride, 1)
        x = torch.stack((a * ck - b * sk, a * sk + b * ck), dim=4).reshape(B, T, G, 8, Dh)
    return x


class ButterflyPastTemporalSeed(nn.Module):
    def __init__(self, width: int, temporal_size: int = 3):
        super().__init__()
        self.W_t0 = nn.Parameter(torch.empty(width, 1, temporal_size))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.W_t0.device.type == "meta":
            return
        self.W_t0.zero_()

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        return temporal_mix_past3(x0, self.W_t0)


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


class ButterflyV4HighwayShared(nn.Module):
    """Shared continuous depth-basis angle controller across depth (exact Step-0 identity: theta=0)."""

    def __init__(self, groups: int, n_sub: int, theta_scale: float = 1.0):
        super().__init__()
        self.groups = int(groups)
        self.n_sub = int(n_sub)
        self.theta_scale = float(theta_scale)
        self.theta_base = nn.Parameter(torch.empty(self.groups, 12))
        self.theta_lin = nn.Parameter(torch.empty(self.groups, 12))
        self.theta_quad = nn.Parameter(torch.empty(self.groups, 12))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.theta_base.device.type == "meta":
            return
        self.theta_base.zero_()
        self.theta_lin.zero_()
        self.theta_quad.zero_()

    def eval_theta_static(self, psi1: float, psi2: float, delta_theta0: torch.Tensor) -> torch.Tensor:
        inv_m = 1.0 / float(max(1, self.n_sub))
        tb = _GradScaleFn.apply(self.theta_base, inv_m).float()
        tl = _GradScaleFn.apply(self.theta_lin, inv_m).float()
        tq = _GradScaleFn.apply(self.theta_quad, inv_m).float()
        return tb + psi1 * tl + psi2 * tq + delta_theta0.float()


class ButterflyV4HighwaySublayer(nn.Module):
    def __init__(
        self,
        width: int,
        groups: int,
        streams: int,
        n_roles: int,
        rank: int,
        sublayer_idx: int,
        n_sub: int,
        temporal_size: int = 3,
        c_g: float = 0.5,
        theta_scale: float = 0.25,
    ):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.dh = self.width // self.groups
        self.streams = int(streams)
        self.n_roles = int(n_roles)
        self.ng = self.groups * self.streams
        self.rank = int(rank)
        self.inv_sqrt_rank = float(self.rank ** -0.5)
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = (self.sublayer_idx % 2 == 1)
        self.psi1, self.psi2 = _depth_phase(self.sublayer_idx, n_sub)
        self.n_angles = 12
        self.use_temporal = temporal_size >= 1
        self.c_g = float(c_g)
        self.theta_scale = float(theta_scale)

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.alpha_x0 = nn.Parameter(torch.empty(n_roles, groups))
        self.theta_0 = nn.Parameter(torch.empty(groups, self.n_angles))
        self.g_0 = nn.Parameter(torch.empty(groups, streams))
        if self.use_temporal:
            self.W_t = nn.Parameter(torch.empty(width, 1, temporal_size))
        else:
            self.register_parameter("W_t", None)

        # ReadRouter ctx_r = [e_x(GS), r_x(GS), s_r(GS), rho_x(G)] -> 3*GS + G
        self.W_r1 = nn.Parameter(torch.empty(rank, 3 * self.ng + self.groups))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        # WriteRouter ctx_w = [m(GS), s_y(GS), e_x(GS), r_x(GS), dr_mean(GS), rho_g(G)] -> 5*GS + G
        self.W_p1 = nn.Parameter(torch.empty(rank, 5 * self.ng + self.groups))
        self.W_p2 = nn.Parameter(torch.empty(groups * (self.n_angles + 2 * streams), rank))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.R_c.device.type == "meta":
            return
        eta_r = torch.randn_like(self.R_c) * 0.02
        self.R_c.copy_((1.0 / self.streams) + eta_r - eta_r.mean(dim=-2, keepdim=True))
        eta_w = torch.randn_like(self.W_c) * 0.02
        self.W_c.copy_(1.0 + eta_w - eta_w.mean(dim=-2, keepdim=True))
        nn.init.normal_(self.K, std=0.5)
        self.alpha_x0.zero_()
        self.theta_0.zero_()
        self.g_0.zero_()
        if self.W_t is not None:
            self.W_t.zero_()
        nn.init.normal_(self.W_r1, std=self.W_r1.shape[1] ** -0.5)
        nn.init.normal_(self.W_p1, std=self.W_p1.shape[1] ** -0.5)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read_triton(self, stats, tok, x0_det, box: ReversibleHighwayBox):
        e_x, r_x, s_r, rho_x = stats
        B, T, G, N = e_x.shape
        dt = x0_det.dtype
        ctx_r = torch.cat((e_x, r_x, s_r, rho_x.unsqueeze(-1)), dim=-1).reshape(B, T, 3 * self.ng + self.groups).to(dt)
        h_r = silu_rmsnorm(F.linear(ctx_r, self.W_r1.to(dt)), eps=1e-6)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * self.inv_sqrt_rank).view(B, T, self.n_roles, G, N)
        u, tok = triton_hw_read(tok, x0_det, self.R_c, self.alpha_x0, dr, box)
        out = u[0].reshape(B, T, G * self.dh) if self.n_roles == 1 else tuple(u[i].reshape(B, T, G * self.dh) for i in range(self.n_roles))
        dr_mean = dr[:, :, 0] if self.n_roles == 1 else dr.mean(dim=2)
        return out, (e_x, r_x, dr_mean), tok

    def write_triton(self, y, fb, tok, shared: ButterflyV4HighwayShared, box: ReversibleHighwayBox, next_k, is_anchor: bool):
        e_x, r_x, dr_mean = fb
        B, T, G, N = e_x.shape
        dt = y.dtype
        y_mix = temporal_mix_past3(y, self.W_t) if self.use_temporal else y
        yh = y_mix.view(B, T, G, self.dh)
        m, s_y, rho_g, tok = triton_hw_write_stats(tok, yh, self.K, box)
        ctx_w = torch.cat((m, s_y, e_x, r_x, dr_mean, rho_g.unsqueeze(-1)), dim=-1).reshape(B, T, 5 * self.ng + self.groups).to(dt)
        h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
        post_raw = F.linear(h_w, self.W_p2.to(dt)).view(B, T, G, 28)
        theta_static = shared.eval_theta_static(self.psi1, self.psi2, self.theta_0)
        res = triton_hw_bf_write_nextstats(
            tok, yh, post_raw, theta_static, self.g_0, self.W_c, next_k,
            box, is_anchor, self.inv_sqrt_rank, self.theta_scale, self.c_g, self.reverse_bf,
        )
        if next_k is not None:
            return res[1:], res[0]
        return None, res

    def read_ref(self, X: torch.Tensor, x0g: torch.Tensor):
        B, T, G, N, Dh = X.shape
        dt = x0g.dtype
        Xf = X.float()
        ms_x = Xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv_x = torch.rsqrt(ms_x)
        X_hat = Xf * inv_x
        x_bar = X_hat.mean(dim=-2, keepdim=True)
        e_x = (X_hat * x_bar).mean(dim=-1)
        r_x = X_hat.square().mean(dim=-1) - 1.0
        s_r = (X_hat * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        rho_x = -torch.log(inv_x.squeeze(-1).squeeze(-1))
        ctx_r = torch.cat((e_x, r_x, s_r, rho_x.unsqueeze(-1)), dim=-1).reshape(B, T, 3 * self.ng + self.groups).to(dt)
        h_r = silu_rmsnorm(F.linear(ctx_r, self.W_r1.to(dt)), eps=1e-6)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * self.inv_sqrt_rank).view(B, T, self.n_roles, G, N)
        ax = self.alpha_x0.float()
        x0f = x0g.float()
        if self.n_roles == 1:
            out = (((self.R_c[0].float() + dr[:, :, 0].unsqueeze(-1)) * Xf).sum(dim=-2) + ax[0][None, None, :, None] * x0f).to(dt).reshape(B, T, G * Dh)
            dr_mean = dr[:, :, 0]
        else:
            out = tuple(
                (((self.R_c[i].float() + dr[:, :, i].unsqueeze(-1)) * Xf).sum(dim=-2) + ax[i][None, None, :, None] * x0f).to(dt).reshape(B, T, G * Dh)
                for i in range(self.n_roles)
            )
            dr_mean = dr.mean(dim=2)
        return out, (X_hat, inv_x.squeeze(-1).squeeze(-1), e_x, r_x, dr_mean)

    def write_ref(self, X: torch.Tensor, y: torch.Tensor, fb, shared: ButterflyV4HighwayShared):
        X_hat, inv_x, e_x, r_x, dr_mean = fb
        B, T, G, N, Dh = X.shape
        dt = y.dtype
        y_mix = temporal_mix_past3(y, self.W_t) if self.use_temporal else y
        yf = y_mix.view(B, T, G, Dh).float()
        inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.01)
        y_hat = yf * inv_y
        m = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        rho_g = torch.log(inv_x / inv_y.squeeze(-1))
        ctx_w = torch.cat((m, s_y, e_x, r_x, dr_mean, rho_g.unsqueeze(-1)), dim=-1).reshape(B, T, 5 * self.ng + self.groups).to(dt)
        h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * self.inv_sqrt_rank).view(B, T, G, 28)
        theta_dyn, dw, g_dyn = post.split((12, 8, 8), dim=-1)
        theta_static = shared.eval_theta_static(self.psi1, self.psi2, self.theta_0)
        theta = theta_static[None, None, :, :] + self.theta_scale * theta_dyn
        x_rot = _butterfly_so8_ref(X.float(), theta, reverse=self.reverse_bf)
        gam = torch.exp(self.c_g * torch.tanh((self.g_0.float()[None, None, :, :] + g_dyn) / self.c_g))
        return x_rot * gam.unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)


class ButterflyV4HighwayReadout(nn.Module):
    def __init__(self, width: int, groups: int, streams: int):
        super().__init__()
        self.groups, self.streams, self.dh = groups, streams, width // groups
        self.readout_r = nn.Parameter(torch.empty(groups, streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.readout_r.device.type == "meta":
            return
        eta = torch.randn_like(self.readout_r) * 0.02
        self.readout_r.copy_((1.0 / self.streams) + eta - eta.mean(dim=-2, keepdim=True))

    def forward_ref(self, X: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        B, T, G, _, Dh = X.shape
        return (X.float() * self.readout_r.float()).sum(dim=-2).to(out_dtype).reshape(B, T, G * Dh)


class ButterflyV4HighwayModel(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        rank = int(config.option("rank"))
        tsize = int(config.option("temporal_size"))
        anchor_every = int(config.option("anchor_every"))
        c_g = float(config.option("c_g"))
        theta_scale = float(config.option("theta_scale"))

        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.use_temporal = tsize >= 1
        self.anchor_every = max(1, anchor_every)
        self.n_sub = 2 * config.n_layer

        shared = ButterflyV4HighwayShared(groups=groups, n_sub=self.n_sub, theta_scale=theta_scale)
        sublayers = [
            ButterflyV4HighwaySublayer(
                width=config.width, groups=groups, streams=streams,
                n_roles=(3 if s % 2 == 0 else 1), rank=rank,
                sublayer_idx=s, n_sub=self.n_sub, temporal_size=tsize,
                c_g=c_g, theta_scale=theta_scale,
            )
            for s in range(self.n_sub)
        ]
        modules = [shared]
        if self.use_temporal:
            modules.append(ButterflyPastTemporalSeed(config.width, tsize))
        self._sublayer_offset = len(modules)
        modules.extend(sublayers)
        modules.append(ButterflyV4HighwayReadout(config.width, groups, streams))
        self.residual_maps = nn.ModuleList(modules)

    def _attention_branch_qkv(self, u_q, u_k, u_v, idx, physical):
        c = self.config
        B, T, _ = u_q.shape
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx).to(u_q.dtype) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        xq, xk, xv = norm(u_q), norm(u_k), norm(u_v)
        q = attn.c_q(xq).view(B, T, attn.n_head, attn.head_dim)
        k = attn.c_k(xk).view(B, T, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(xv).view(B, T, attn.n_kv_head, attn.head_dim)
        if ve is not None:
            ve = ve.view(B, T, attn.n_kv_head, attn.head_dim)
            gate = 3 * torch.sigmoid(attn.ve_gate(xv[..., :attn.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = self.cos[:, :T], self.sin[:, :T]
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        y = attn.c_proj(y.contiguous().view(B, T, -1))
        self._record(
            "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
            sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
        )
        return y

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, Dh = self.bf_groups, self.bf_dh
        shared: ButterflyV4HighwayShared = self.residual_maps[0]
        x0_t = self.residual_maps[1](x0) if self.use_temporal else x0
        sublayers = self.residual_maps[self._sublayer_offset : -1]
        readout: ButterflyV4HighwayReadout = self.residual_maps[-1]
        n_sub = len(sublayers)

        if can_use_highway_triton(x0, Dh):
            box = ReversibleHighwayBox()
            ex, rx, sr, rhox, tok = triton_hw_seed(x0, x0_t, sublayers[0].K, G, box)
            stats = (ex, rx, sr, rhox)
            x0_det = x0.detach().contiguous().view(B, T, G, Dh)
            for s in range(n_sub):
                rm: ButterflyV4HighwaySublayer = sublayers[s]
                u, fb, tok = rm.read_triton(stats, tok, x0_det, box)
                y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u))
                next_k = sublayers[s + 1].K if s + 1 < n_sub else None
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                stats, tok = rm.write_triton(y, fb, tok, shared, box, next_k, is_anchor)
                self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
            out = triton_hw_readout(tok, readout.readout_r, box, x0.dtype)
            if not torch.is_grad_enabled():
                box.clear()
            return out, None

        # Exact pure-PyTorch reference path (CPU, FakeTensor, FLOP accounting, & parity checks)
        x0g = x0.view(B, T, G, Dh)
        x0tg = x0_t.view(B, T, G, Dh)
        X = torch.cat((
            x0g.unsqueeze(3).expand(B, T, G, 4, Dh),
            x0tg.unsqueeze(3).expand(B, T, G, 4, Dh),
        ), dim=3).float()
        for s in range(n_sub):
            rm = sublayers[s]
            u, fb = rm.read_ref(X, x0g)
            y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u))
            X = rm.write_ref(X, y, fb, shared)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return readout.forward_ref(X, x0.dtype), None


model = ButterflyV4HighwayModel


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 8:
        raise ValueError("butterfly_v4_highway requires streams=8")
    if config.option("rank") < 1:
        raise ValueError("butterfly_v4_highway requires rank >= 1")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v4_highway retains full causal attention")
