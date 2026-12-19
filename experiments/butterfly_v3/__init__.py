"""Unified Triple-Orthogonal Temporal ButterflyRes (butterfly_v3).

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Synthesizes our core SO(8) residual working memory with every geometric breakthrough discovered
across NextTransformer, SWE-PreTrain, Modded-NanoGPT, and NanoGPT Slowrun:
  1. Static + Dynamic SO(8) Butterfly-Givens Carry:
       theta(X, y) = theta_0 + Delta_theta(X, y)
     Learns a full-rank persistent SO(8) stream permutation in theta_0 (zero-init) so the
     rank-56 WriteRouter dedicates 100% of its bottleneck to content-dependent routing deltas.
  2. Stream-Split Causal Temporal Seed + Causal Temporal Write (4-tap depthwise, zero-init,
     fused Triton kernels) inside residual_maps -> exact Step-0 identity & instant induction heads.
  3. All-Layer Single-Pass Matrix-Fused 3-Stage Global-Chord SO(H) Butterfly-O folded into
     attn.c_proj.weight (cyclic stride-1 brick-wall + antipodal chord H/2, det=+1, ~0.00% FLOPs).
  4. Top-K Layer Uncaged Low-Rank Content-Adaptive SO(2) Butterfly-RoPE on Q/K rotary planes.

All plugin parameters live inside self.residual_maps -> automatic adamw (wd=0.0) optimizer routing.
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


class ButterflyAttnO(nn.Module):
    """All-layer single-pass matrix-fused 3-stage Global-Chord SO(H) Butterfly-O folded into c_proj."""

    def __init__(self, n_layer: int, n_head: int, stages: int = 3):
        super().__init__()
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.stages = int(stages)
        self.half_h = self.n_head // 2
        self.theta = nn.Parameter(torch.empty(self.n_layer, self.half_h * self.stages))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.theta.device.type == "meta":
            return
        self.theta.zero_()

    def build_matrix(self, layer_idx: int, dtype: torch.dtype) -> torch.Tensor:
        H_o = self.n_head
        half_h = self.half_h
        th = 1.5 * torch.tanh(self.theta[layer_idx].float())
        c, s = torch.cos(th), torch.sin(th)
        R = torch.eye(H_o, device=th.device, dtype=torch.float32)
        # Stage 1: even pairs (0,1), (2,3), ...
        c1, s1 = c[:half_h], s[:half_h]
        a1, b1 = R[0::2], R[1::2]
        R = torch.stack((c1[:, None] * a1 + s1[:, None] * b1,
                         -s1[:, None] * a1 + c1[:, None] * b1), dim=1).reshape(H_o, H_o)
        # Stage 2: cyclic odd pairs (1,2), (3,4), ..., (H-1, 0) without torch.roll
        if self.stages >= 2:
            c2, s2 = c[half_h : 2 * half_h], s[half_h : 2 * half_h]
            R_sh = torch.cat((R[1:], R[:1]), dim=0)
            a2, b2 = R_sh[0::2], R_sh[1::2]
            R_sh = torch.stack((c2[:, None] * a2 + s2[:, None] * b2,
                                -s2[:, None] * a2 + c2[:, None] * b2), dim=1).reshape(H_o, H_o)
            R = torch.cat((R_sh[-1:], R_sh[:-1]), dim=0)
        # Stage 3: antipodal chord (h, h + H/2)
        if self.stages >= 3:
            c3, s3 = c[2 * half_h : 3 * half_h], s[2 * half_h : 3 * half_h]
            a3, b3 = R[:half_h], R[half_h:]
            R = torch.cat((c3[:, None] * a3 + s3[:, None] * b3,
                           -s3[:, None] * a3 + c3[:, None] * b3), dim=0)
        return R.to(dtype)

    def fuse_weight(self, layer_idx: int, wo: torch.Tensor) -> torch.Tensor:
        # wo: [C_out, C_in] where C_in = H * Dh -> fold R [H, H] along head axis via pure matmul
        H = self.n_head
        C_out, C_in = wo.shape
        Dh = C_in // H
        R = self.build_matrix(layer_idx, wo.dtype)
        # wo_h: [H, C_out * Dh] -> R @ wo_h -> [C_out, H * Dh]
        wo_h = wo.view(C_out, H, Dh).transpose(0, 1).reshape(H, C_out * Dh)
        return (R @ wo_h).view(H, C_out, Dh).transpose(0, 1).reshape(C_out, C_in)


class ButterflyRoPEBank(nn.Module):
    """GQA-safe, RoPE-commuting low-rank content-adaptive SO(2) Butterfly-RoPE for top-K deep layers.

    Rotates exact RoPE 2D planes (j, j + Dh//2) for the lower-frequency half j in [Dh//4, Dh//2),
    preserving exact commutativity with apply_rotary_emb: R(phi) R(-m*omega) = R(phi - m*omega).
    """

    def __init__(self, width: int, n_head: int, n_kv_head: int, head_dim: int, n_active: int, rank: int = 16):
        super().__init__()
        self.width = int(width)
        self.n_head = int(n_head)
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.n_active = int(n_active)
        self.rank = int(rank)
        self.pairs = self.head_dim // 4  # lower-frequency half of the Dh//2 RoPE 2D planes
        self.W1 = nn.Parameter(torch.empty(self.n_active, self.rank, self.width))
        self.W2_q = nn.Parameter(torch.empty(self.n_active, self.n_head * self.pairs, self.rank))
        self.W2_k = nn.Parameter(torch.empty(self.n_active, self.n_kv_head * self.pairs, self.rank))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.W1.device.type == "meta":
            return
        nn.init.normal_(self.W1, std=self.width ** -0.5)
        self.W2_q.zero_()
        self.W2_k.zero_()

    def apply(self, slot: int, xq: torch.Tensor, xk: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
        B, T, H, Dh = q.shape
        H_kv = k.shape[2]
        w1 = self.W1[slot].to(xq.dtype)
        hq = silu_rmsnorm(F.linear(xq, w1), eps=1e-6)
        hk = silu_rmsnorm(F.linear(xk, w1), eps=1e-6)
        scale = self.rank ** -0.5
        ang_q = (3.14159265 * torch.tanh(F.linear(hq, self.W2_q[slot].to(xq.dtype)).float() * (scale / 3.14159265))).view(
            B, T, H, self.pairs
        )
        ang_k = (3.14159265 * torch.tanh(F.linear(hk, self.W2_k[slot].to(xk.dtype)).float() * (scale / 3.14159265))).view(
            B, T, H_kv, self.pairs
        )
        cq, sq = torch.cos(ang_q).to(q.dtype), torch.sin(ang_q).to(q.dtype)
        ck, sk = torch.cos(ang_k).to(k.dtype), torch.sin(ang_k).to(k.dtype)
        half_d = Dh // 2
        p = self.pairs
        q1, q2 = q[..., half_d - p : half_d], q[..., Dh - p :]
        q = torch.cat((q[..., : half_d - p], cq * q1 - sq * q2, q[..., half_d : Dh - p], sq * q1 + cq * q2), dim=-1)
        k1, k2 = k[..., half_d - p : half_d], k[..., Dh - p :]
        k = torch.cat((k[..., : half_d - p], ck * k1 - sk * k2, k[..., half_d : Dh - p], sk * k1 + ck * k2), dim=-1)
        return q, k


class ButterflyV3Sublayer(nn.Module):
    def __init__(
        self,
        width: int,
        groups: int,
        streams: int,
        n_roles: int,
        rank: int,
        sublayer_idx: int,
        temporal_size: int = 4,
    ):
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
        self.use_temporal = temporal_size >= 2

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        # Static full-rank per-group SO(8) base angles (zero-init -> exact Step-0 identity)
        self.theta_0 = nn.Parameter(torch.empty(groups, self.n_angles))
        if self.use_temporal:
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
        self.theta_0.zero_()
        if self.use_temporal:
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
        y_mix = temporal_mix(y, self.W_t) if self.use_temporal else y
        yh = y_mix.view(B, T, G, Dh)

        if can_use_butterfly_triton(X):
            inv_x, e_x, dr_mean = fb
            m, s_y = triton_butterfly_write_stats(X, yh, self.K, inv_x)
            ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
            h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
            post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
            theta_dyn, dw, g = post.split((self.n_angles, N, N), dim=-1)
            theta = (theta_dyn + self.theta_0.float()).contiguous()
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
        theta_dyn, dw, g = post.split((self.n_angles, N, N), dim=-1)
        theta = theta_dyn + self.theta_0.float()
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


class ButterflyV3Model(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        rank = int(config.option("rank"))
        tsize = int(config.option("temporal_size"))
        bfo_stages = int(config.option("bfo_stages"))
        rope_layers = min(int(config.option("rope_layers")), config.n_layer)
        rope_rank = int(config.option("rope_rank"))

        self.bf_streams = streams
        self.bf_groups = groups
        self.use_temporal = tsize >= 2
        self.rope_start_layer = config.n_layer - rope_layers
        head_dim = config.width // config.n_head

        sublayers = [
            ButterflyV3Sublayer(
                width=config.width, groups=groups, streams=streams,
                n_roles=(3 if s % 2 == 0 else 1), rank=rank, sublayer_idx=s, temporal_size=tsize,
            )
            for s in range(2 * config.n_layer)
        ]
        # Layout inside residual_maps (all auto-routed to adamw wd=0.0):
        # [0] attn_o, [1] rope_bank, ([2] temporal_seed if use_temporal), *sublayers, [-1] readout
        modules = [
            ButterflyAttnO(config.n_layer, config.n_head, stages=bfo_stages),
            ButterflyRoPEBank(
                config.width,
                config.n_head,
                getattr(config, "n_kv_head", config.n_head),
                head_dim,
                n_active=max(1, rope_layers),
                rank=rope_rank,
            ),
        ]
        self._has_rope = rope_layers > 0
        if self.use_temporal:
            modules.append(ButterflyTemporalSeed(config.width, tsize))
        self._sublayer_offset = len(modules)
        modules.extend(sublayers)
        modules.append(ButterflyReadout(config.width, groups, streams))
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
        if self._has_rope and physical >= self.rope_start_layer:
            q, k = self.residual_maps[1].apply(physical - self.rope_start_layer, xq, xk, q, k)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        wo_fused = self.residual_maps[0].fuse_weight(physical, attn.c_proj.weight)
        y = F.linear(y.contiguous().view(B, T, -1), wo_fused)
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method)
        return y

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, Dh = self.bf_groups, D // self.bf_groups
        if self.use_temporal:
            x0_t = self.residual_maps[2](x0)
            half = self.bf_streams // 2
            X = torch.cat((
                x0.view(B, T, G, 1, Dh).expand(B, T, G, half, Dh),
                x0_t.view(B, T, G, 1, Dh).expand(B, T, G, self.bf_streams - half, Dh),
            ), dim=3).contiguous()
        else:
            X = x0.view(B, T, G, 1, Dh).expand(B, T, G, self.bf_streams, Dh).contiguous()
        sublayers = self.residual_maps[self._sublayer_offset : -1]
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


model = ButterflyV3Model


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 8:
        raise ValueError("butterfly_v3 requires streams=8")
    if config.option("rank") < 1:
        raise ValueError("butterfly_v3 requires rank >= 1")
    if config.n_head % 2 != 0:
        raise ValueError("butterfly_v3 requires even n_head for SO(H) Butterfly-O")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v3 retains full causal attention")
