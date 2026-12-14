"""Temporal ButterflyRes (butterfly_v2): Pure, Fast, Unified SO(8) Residual Working Memory.

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Extends ButterflyRes with ONE unified working-memory mechanism:
  1. Stream-split temporal seed at input: streams {0..3} carry pure x0 while streams {4..7} carry
     x0 + CausalConv4(x0; W_t0) (zero-initialized -> exact Step-0 identity), enabling instant Layer-0
     induction heads via role-specific Q/K/V read routers and stage-3 stride-4 SO(8) Givens rotations.
  2. Causal temporal write inside each sublayer (all inside residual_maps -> adamw wd=0.0):
         y_tilde = y + CausalConv4(y; W_t)
         X <- (1 + g) * ButterflySO8(X, theta) + (W_c + dw) * y_tilde
  3. Fused Triton kernels for butterfly ops, 4-tap causal temporal mix, and SiLU+RMSNorm routers
     with exact pure-PyTorch fallbacks for CPU / FakeTensor audits.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from .fused_ops import silu_rmsnorm, temporal_mix
from .kernels import (
    can_use_butterfly_triton,
    triton_butterfly_bf_write_nextstats,
    triton_butterfly_read_reduce,
    triton_butterfly_read_stats,
    triton_butterfly_write_stats,
)

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


def _butterfly_so8(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Exact 3-stage hypercube Butterfly-Givens SO(8) rotation on x [B, T, G, 8, Dh]."""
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


class ButterflyTemporalSeed(nn.Module):
    """Zero-initialized causal 4-tap temporal seed placed inside residual_maps."""

    def __init__(self, width: int, temporal_size: int = 4):
        super().__init__()
        self.W_t0 = nn.Parameter(torch.empty(width, 1, temporal_size))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.W_t0.device.type == "meta":
            return
        self.W_t0.zero_()

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        return temporal_mix(x0, self.W_t0)


class ButterflyV2Sublayer(nn.Module):
    def __init__(self, width: int, groups: int, streams: int, n_roles: int, rank: int, sublayer_idx: int, temporal_size: int = 4):
        super().__init__()
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = streams
        self.n_roles = n_roles
        self.ng = groups * streams
        self.rank = rank
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = (self.sublayer_idx % 2 == 1)
        self.n_angles = 12

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.W_t = nn.Parameter(torch.empty(width, 1, temporal_size))
        self.W_r1 = nn.Parameter(torch.empty(rank, 2 * self.ng))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        self.W_p1 = nn.Parameter(torch.empty(rank, 4 * self.ng))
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
        self.W_t.zero_()
        nn.init.normal_(self.W_r1, std=self.W_r1.shape[1] ** -0.5)
        nn.init.normal_(self.W_p1, std=self.W_p1.shape[1] ** -0.5)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read(self, X: torch.Tensor, pre_stats=None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        if can_use_butterfly_triton(X):
            e_x, s_r, inv_x = pre_stats if pre_stats is not None else triton_butterfly_read_stats(X, self.K)
            ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
            h_r = silu_rmsnorm(F.linear(ctx_r, self.W_r1.to(dt)), eps=1e-6)
            dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
            u = triton_butterfly_read_reduce(X, self.R_c, dr)
            out = u[0].reshape(B, T, G * Dh) if self.n_roles == 1 else tuple(u[i].reshape(B, T, G * Dh) for i in range(self.n_roles))
            dr_mean = dr[:, :, 0] if self.n_roles == 1 else dr.mean(dim=2)
            return out, (inv_x, e_x, dr_mean)

        Xf = X.float()
        X_hat = _rms_norm(Xf, dim=(-2, -1), eps=1e-6)
        e_x = (X_hat * X_hat.mean(dim=-2, keepdim=True)).mean(dim=-1)
        s_r = (X_hat * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
        h_r = silu_rmsnorm(F.linear(ctx_r, self.W_r1.to(dt)), eps=1e-6)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
        if self.n_roles == 1:
            out = ((self.R_c[0].float() + dr[:, :, 0].unsqueeze(-1)) * Xf).sum(dim=-2).to(dt).reshape(B, T, G * Dh)
            dr_mean = dr[:, :, 0]
        else:
            out = tuple(((self.R_c[i].float() + dr[:, :, i].unsqueeze(-1)) * Xf).sum(dim=-2).to(dt).reshape(B, T, G * Dh) for i in range(self.n_roles))
            dr_mean = dr.mean(dim=2)
        return out, (X_hat, e_x, dr_mean)

    def write(self, X: torch.Tensor, y: torch.Tensor, fb, next_K=None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        # Unified causal temporal mix on sublayer output before writing into 8-stream SO(8) memory
        y_mix = temporal_mix(y, self.W_t)
        yh = y_mix.view(B, T, G, Dh)

        if can_use_butterfly_triton(X):
            inv_x, e_x, dr_mean = fb
            m, s_y = triton_butterfly_write_stats(X, yh, self.K, inv_x)
            ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
            h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
            post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
            theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
            res = triton_butterfly_bf_write_nextstats(X, yh, theta, self.W_c, dw, g, next_K, self.reverse_bf)
            return (res[0], res[1:]) if next_K is not None else (res, None)

        X_hat, e_x, dr_mean = fb
        Xf, yf = X.float(), yh.float()
        y_hat = _rms_norm(yf, dim=-1, eps=1e-2)
        m = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
        h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
        theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
        x_rot = _butterfly_so8(Xf, theta, reverse=self.reverse_bf)
        return (x_rot * (1.0 + g).unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)).to(dt), None


class ButterflyReadout(nn.Module):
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

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        B, T, G, _, Dh = X.shape
        return (X.float() * self.readout_r.float()).sum(dim=-2).to(X.dtype).reshape(B, T, G * Dh)


class ButterflyV2Model(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        rank = int(config.option("rank"))
        tsize = int(config.option("temporal_size"))
        self.bf_streams = streams
        self.bf_groups = groups
        sublayers = [
            ButterflyV2Sublayer(
                width=config.width, groups=groups, streams=streams,
                n_roles=(3 if s % 2 == 0 else 1), rank=rank, sublayer_idx=s, temporal_size=tsize,
            )
            for s in range(2 * config.n_layer)
        ]
        # Store seed, all sublayers, and readout inside residual_maps -> 100% automatic adamw wd=0.0 routing!
        self.residual_maps = nn.ModuleList([
            ButterflyTemporalSeed(config.width, tsize),
            *sublayers,
            ButterflyReadout(config.width, groups, streams),
        ])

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
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method)
        return y

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, Dh = self.bf_groups, D // self.bf_groups
        seed = self.residual_maps[0]
        x0_t = seed(x0)
        half = self.bf_streams // 2
        X = torch.cat((
            x0.view(B, T, G, 1, Dh).expand(B, T, G, half, Dh),
            x0_t.view(B, T, G, 1, Dh).expand(B, T, G, self.bf_streams - half, Dh),
        ), dim=3).contiguous()
        sublayers = self.residual_maps[1:-1]
        n_sub = len(sublayers)
        chain = can_use_butterfly_triton(X)
        pre_stats = None
        for s in range(n_sub):
            rm = sublayers[s]
            u, fb = rm.read(X, pre_stats=pre_stats)
            y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u))
            next_k = sublayers[s + 1].K if (chain and s + 1 < n_sub) else None
            X, pre_stats = rm.write(X, y, fb, next_K=next_k)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return self.residual_maps[-1](X), None


model = ButterflyV2Model


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 8:
        raise ValueError("butterfly_v2 requires streams=8")
    if config.option("rank") < 1:
        raise ValueError("butterfly_v2 requires rank >= 1")
    if config.option("temporal_size") < 2:
        raise ValueError("butterfly_v2 requires temporal_size >= 2")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v2 retains full causal attention")
