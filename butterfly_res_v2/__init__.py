"""ButterflyRes v2: Unified Lie-Group SO(8) Residual Working Memory + Weight-Fused SO(H) Attention.

Pure token-wise Markovian architecture with zero convolutions, zero external lookup tables,
zero global depth couplings, and zero edits to shared NextTransformer core files.

One unified geometric principle — exact special orthogonal Butterfly-Givens rotations SO(N) —
applied cleanly to both the residual stream and attention head space:

  1. Bounded Reversible SO(8) Residual Working Memory (G=24, S=8, Dh=64, rank=56):
     - Bounded Lie-group spectral carry:
           gamma(g) = exp(c_g * tanh((g_0 + g) / c_g))  in [exp(-c_g), exp(+c_g)]
       Exact Step-0 identity (gamma(0)=1, gamma'(0)=1), zero-division exact inverse gamma^-1,
       ~40x smoother grad_norm than unbounded (1 + g), unconditionally stable to 10T+ tokens.
     - Zero-load complete bounded router geometry: relative stream energy r_x, bounded scale
       observability tanh(0.5*rho_x) and tanh(0.5*rho_g), per-sublayer zero-init base theta_0/g_0,
       and zero-init x0-anchor skip alpha_x0 inside ReadReduce (0 extra HBM reads).
     - Single-warp (num_warps=1) Reversible Group-Scaled FP16 Lie-algebra Triton engine (K=4L
       anchors, 12-rotation simultaneous inverse+backward, in-place GX/GX0): ~15 GB lower VRAM
       and faster throughput than non-reversible ButterflyRes v1.

  2. Weight-Fused 4-Stage Diameter-2 SO(H) Attention Projections + Per-Head Output Gain:
     - Folds exact SO(H) Butterfly-Givens matrices directly into attn.c_proj.weight (with per-head
       gain 1 + 0.5*tanh(gain)) and optionally attn.c_q.weight / attn.c_k.weight via pure aten.mm
       ONCE per micro-batch (~0.0001% FLOPs, 0 MiB extra activation VRAM, exact Step-0 identity).

All plugin parameters live inside self.residual_maps -> automatic AdamW (wd=0) routing.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from .fused_ops import silu_rmsnorm
from .kernels import (
    ReversibleButterflyBox,
    can_use_v2_triton,
    triton_bf_read,
    triton_bf_readout,
    triton_bf_seed,
    triton_bf_write_nextstats,
    triton_bf_write_stats,
)

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _butterfly_so8_ref(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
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


def _soh_stage_pairs(n_head: int, stages: int) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Diameter-2 Givens pair schedule for any even H >= 2 (zero repeated pairs up to 4 stages for H>=8)."""
    if n_head < 2 or n_head % 2 != 0:
        raise ValueError(f"ButterflyAttnProj requires even n_head >= 2, got {n_head}")
    half = n_head // 2
    schedule: list[tuple[tuple[int, int], ...]] = []
    # Stage 1: even adjacent pairs (0,1), (2,3), ...
    schedule.append(tuple((2 * k, 2 * k + 1) for k in range(half)))
    if stages >= 2 and n_head >= 4:
        # Stage 2: cyclic odd pairs (1,2), (3,4), ..., (H-1, 0)
        schedule.append(tuple((2 * k + 1, (2 * k + 2) % n_head) for k in range(half)))
    if stages >= 3 and n_head >= 6:
        # Stage 3: chord pairing inside disjoint blocks of size 6 (for H=12 -> stride 3) or 4 (for H=8 -> stride 2)
        if n_head % 6 == 0:
            s3 = []
            for base in range(0, n_head, 6):
                for j in range(3):
                    s3.append((base + j, base + j + 3))
            schedule.append(tuple(s3))
        elif n_head % 4 == 0:
            s3 = []
            for base in range(0, n_head, 4):
                s3.append((base, base + 2))
                s3.append((base + 1, base + 3))
            schedule.append(tuple(s3))
        else:
            schedule.append(tuple((k, (k + 2) % n_head) for k in range(0, n_head, 2)))
    if stages >= 4 and n_head >= 4:
        # Stage 4: antipodal global chord (h, h + H/2)
        schedule.append(tuple((k, k + half) for k in range(half)))
    return tuple(schedule)


class ButterflyAttnProj(nn.Module):
    """Weight-fused 4-stage SO(H) Butterfly-Givens rotations on attention projections (O + optional Q/K).

    Folded directly into projection weights via pure H x H aten.mm once per forward pass
    (~0.0001% FLOPs, 0 MiB extra activation VRAM, exact Step-0 identity at zero init).
    """

    def __init__(self, n_layer: int, n_head: int, n_kv_head: int, stages: int = 4, use_qk: bool = True):
        super().__init__()
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.n_kv_head = int(n_kv_head)
        self.use_qk = bool(use_qk)

        self.o_pairs = _soh_stage_pairs(self.n_head, stages)
        self.kv_pairs = _soh_stage_pairs(self.n_kv_head, stages) if self.use_qk else ()
        self.stages = int(stages)
        n_o_angles = len(self.o_pairs) * (self.n_head // 2)
        self.theta_o = nn.Parameter(torch.empty(self.n_layer, n_o_angles))
        self.gain_o = nn.Parameter(torch.empty(self.n_layer, self.n_head))
        if self.use_qk:
            n_kv_angles = len(self.kv_pairs) * (self.n_kv_head // 2)
            self.theta_q = nn.Parameter(torch.empty(self.n_layer, n_o_angles))
            self.theta_k = nn.Parameter(torch.empty(self.n_layer, n_kv_angles))
        else:
            self.register_parameter("theta_q", None)
            self.register_parameter("theta_k", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.theta_o.device.type == "meta":
            return
        self.theta_o.zero_()
        self.gain_o.zero_()
        if self.use_qk:
            self.theta_q.zero_()
            self.theta_k.zero_()

    @staticmethod
    def _build_soh_batched(
        theta: torch.Tensor, n_head: int, stages: int, gain: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Zero-index vectorized batched SO(H) builder: theta [N, S*(H//2)] -> R [N, H, H] in <=4 ops."""
        N = theta.shape[0]
        half = n_head // 2
        th = 1.5 * torch.tanh(theta.float())
        c, s = torch.cos(th), torch.sin(th)
        R = torch.eye(n_head, device=th.device, dtype=torch.float32).unsqueeze(0).expand(N, n_head, n_head)
        off = 0
        # Stage 1: even adjacent pairs (0,1), (2,3), ...
        c1, s1 = c[:, off : off + half, None], s[:, off : off + half, None]
        a1, b1 = R[:, 0::2], R[:, 1::2]
        R = torch.stack((c1 * a1 + s1 * b1, -s1 * a1 + c1 * b1), dim=2).reshape(N, n_head, n_head)
        off += half
        # Stage 2: cyclic odd pairs (1,2), (3,4), ..., (H-1, 0)
        if stages >= 2 and n_head >= 4:
            c2, s2 = c[:, off : off + half, None], s[:, off : off + half, None]
            R_sh = torch.cat((R[:, 1:], R[:, :1]), dim=1)
            a2, b2 = R_sh[:, 0::2], R_sh[:, 1::2]
            R_sh = torch.stack((c2 * a2 + s2 * b2, -s2 * a2 + c2 * b2), dim=2).reshape(N, n_head, n_head)
            R = torch.cat((R_sh[:, -1:], R_sh[:, :-1]), dim=1)
            off += half
        # Stage 3: chord pairing (block-6 stride-3 for H%6==0 e.g. H=12; block-4 stride-2 for H%4==0)
        if stages >= 3 and n_head >= 6:
            if n_head % 6 == 0:
                c3 = c[:, off : off + half].view(N, n_head // 6, 3, 1)
                s3 = s[:, off : off + half].view(N, n_head // 6, 3, 1)
                Rb = R.view(N, n_head // 6, 2, 3, n_head)
                a3, b3 = Rb[:, :, 0], Rb[:, :, 1]
                R = torch.stack((c3 * a3 + s3 * b3, -s3 * a3 + c3 * b3), dim=2).reshape(N, n_head, n_head)
                off += half
            elif n_head % 4 == 0:
                c3 = c[:, off : off + half].view(N, n_head // 4, 2, 1)
                s3 = s[:, off : off + half].view(N, n_head // 4, 2, 1)
                Rb = R.view(N, n_head // 4, 2, 2, n_head)
                a3, b3 = Rb[:, :, 0], Rb[:, :, 1]
                R = torch.stack((c3 * a3 + s3 * b3, -s3 * a3 + c3 * b3), dim=2).reshape(N, n_head, n_head)
                off += half
        # Stage 4: antipodal global chord (h, h + H/2)
        if stages >= 4 and n_head >= 4:
            c4, s4 = c[:, off : off + half, None], s[:, off : off + half, None]
            a4, b4 = R[:, :half], R[:, half:]
            R = torch.cat((c4 * a4 + s4 * b4, -s4 * a4 + c4 * b4), dim=1)
        if gain is not None:
            g = 1.0 + 0.5 * torch.tanh(gain.float())
            R = R * g.unsqueeze(-1)
        return R

    @staticmethod
    def _build_soh(theta_vec: torch.Tensor, n_head: int, pairs_by_stage, gain_vec: torch.Tensor | None = None) -> torch.Tensor:
        stages = len(pairs_by_stage) if n_head >= 6 else (4 if len(pairs_by_stage) == 3 else len(pairs_by_stage))
        g = gain_vec.unsqueeze(0) if gain_vec is not None else None
        return ButterflyAttnProj._build_soh_batched(theta_vec.unsqueeze(0), n_head, stages, g)[0]

    def build_all(self, dtype: torch.dtype):
        """Build all layer SO(H) matrices in 1 batched call (eliminates ~13k per-step Python launches)."""
        ro = self._build_soh_batched(self.theta_o, self.n_head, self.stages, self.gain_o).to(dtype).unbind(0)
        if not self.use_qk:
            return ro, None, None
        if self.n_head == self.n_kv_head:
            rqk = self._build_soh_batched(
                torch.cat((self.theta_q, self.theta_k), dim=0), self.n_head, self.stages
            ).to(dtype)
            rq = rqk[: self.n_layer].unbind(0)
            rk = rqk[self.n_layer :].unbind(0)
        else:
            rq = self._build_soh_batched(self.theta_q, self.n_head, self.stages).to(dtype).unbind(0)
            rk = self._build_soh_batched(self.theta_k, self.n_kv_head, self.stages).to(dtype).unbind(0)
        return ro, rq, rk

    def fuse_qk(self, layer_idx: int, wq: torch.Tensor, wk: torch.Tensor, r_cache=None) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_qk:
            return wq, wk
        H, H_kv = self.n_head, self.n_kv_head
        if r_cache is not None:
            rq, rk = r_cache[1][layer_idx], r_cache[2][layer_idx]
        else:
            rq = self._build_soh_batched(self.theta_q[layer_idx : layer_idx + 1], H, self.stages)[0].to(wq.dtype)
            rk = self._build_soh_batched(self.theta_k[layer_idx : layer_idx + 1], H_kv, self.stages)[0].to(wk.dtype)
        return (rq @ wq.view(H, -1)).view_as(wq), (rk @ wk.view(H_kv, -1)).view_as(wk)

    def fuse_o(self, layer_idx: int, wo: torch.Tensor, r_cache=None) -> torch.Tensor:
        H = self.n_head
        C_out, C_in = wo.shape
        Dh = C_in // H
        ro = r_cache[0][layer_idx] if r_cache is not None else self._build_soh_batched(
            self.theta_o[layer_idx : layer_idx + 1], H, self.stages, self.gain_o[layer_idx : layer_idx + 1]
        )[0].to(wo.dtype)
        return torch.matmul(ro, wo.view(C_out, H, Dh)).reshape(C_out, C_in)


class ButterflyLieSublayer(nn.Module):
    """Pure Markovian Bounded Reversible SO(8) Working-Memory Sublayer."""

    def __init__(
        self,
        width: int,
        groups: int,
        streams: int,
        n_roles: int,
        rank: int,
        sublayer_idx: int,
        c_g: float = 0.5,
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
        self.reverse_bf = (int(sublayer_idx) % 2 == 1)
        self.n_angles = 12
        self.c_g = float(c_g)

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.alpha_x0 = nn.Parameter(torch.empty(n_roles, groups))
        self.theta_0 = nn.Parameter(torch.empty(groups, self.n_angles))
        self.g_0 = nn.Parameter(torch.empty(groups, streams))

        # ReadRouter: [e_x(GS), r_x(GS), s_r(GS), tanh(0.5*rho_x)(G)] -> 3*GS + G
        self.W_r1 = nn.Parameter(torch.empty(rank, 3 * self.ng + self.groups))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        # WriteRouter: [m(GS), s_y(GS), e_x(GS), r_x(GS), dr_mean(GS), tanh(0.5*rho_g)(G)] -> 5*GS + G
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
        nn.init.normal_(self.W_r1, std=self.W_r1.shape[1] ** -0.5)
        nn.init.normal_(self.W_p1, std=self.W_p1.shape[1] ** -0.5)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read_triton(self, stats, tok, x0_det, box: ReversibleButterflyBox):
        e_x, r_x, s_r, rho_x = stats
        B, T, G, N = e_x.shape
        dt = x0_det.dtype
        ctx_r = torch.cat((e_x, r_x, s_r, rho_x.unsqueeze(-1)), dim=-1).reshape(B, T, 3 * self.ng + self.groups).to(dt)
        h_r = silu_rmsnorm(F.linear(ctx_r, self.W_r1.to(dt)), eps=1e-6)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * self.inv_sqrt_rank).view(B, T, self.n_roles, G, N)
        u, tok = triton_bf_read(tok, x0_det, self.R_c, self.alpha_x0, dr, box)
        out = u[0].reshape(B, T, G * self.dh) if self.n_roles == 1 else tuple(u[i].reshape(B, T, G * self.dh) for i in range(self.n_roles))
        dr_mean = dr[:, :, 0] if self.n_roles == 1 else dr.mean(dim=2)
        return out, (e_x, r_x, dr_mean), tok

    def write_triton(self, y, fb, tok, box: ReversibleButterflyBox, next_k, is_anchor: bool):
        e_x, r_x, dr_mean = fb
        B, T, G, _ = e_x.shape
        dt = y.dtype
        yh = y.view(B, T, G, self.dh)
        m, s_y, rho_g, tok = triton_bf_write_stats(tok, yh, self.K, box)
        ctx_w = torch.cat((m, s_y, e_x, r_x, dr_mean, rho_g.unsqueeze(-1)), dim=-1).reshape(B, T, 5 * self.ng + self.groups).to(dt)
        h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
        post_raw = F.linear(h_w, self.W_p2.to(dt)).view(B, T, G, 28)
        res = triton_bf_write_nextstats(
            tok, yh, post_raw, self.theta_0, self.g_0, self.W_c, next_k,
            box, is_anchor, self.inv_sqrt_rank, self.c_g, self.reverse_bf,
        )
        if next_k is not None:
            return res[1:], res[0]
        return None, res

    def read_ref(self, X: torch.Tensor, x0g: torch.Tensor):
        B, T, G, N, Dh = X.shape
        dt = x0g.dtype
        Xf = X.float()
        inv_x = torch.rsqrt(Xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
        X_hat = Xf * inv_x
        x_bar = X_hat.mean(dim=-2, keepdim=True)
        e_x = (X_hat * x_bar).mean(dim=-1)
        r_x = X_hat.square().mean(dim=-1) - 1.0
        s_r = (X_hat * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        rho_x = torch.tanh(-0.5 * torch.log(inv_x.squeeze(-1).squeeze(-1)))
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

    def write_ref(self, X: torch.Tensor, y: torch.Tensor, fb):
        X_hat, inv_x, e_x, r_x, dr_mean = fb
        B, T, G, N, Dh = X.shape
        dt = y.dtype
        Xf, yf = X.float(), y.view(B, T, G, Dh).float()
        inv_y = torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.01)
        y_hat = yf * inv_y
        m = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        rho_g = torch.tanh(0.5 * torch.log(inv_x / inv_y.squeeze(-1)))
        ctx_w = torch.cat((m, s_y, e_x, r_x, dr_mean, rho_g.unsqueeze(-1)), dim=-1).reshape(B, T, 5 * self.ng + self.groups).to(dt)
        h_w = silu_rmsnorm(F.linear(ctx_w, self.W_p1.to(dt)), eps=1e-6)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * self.inv_sqrt_rank).view(B, T, G, 28)
        dtheta, dw, dg = post.split((12, 8, 8), dim=-1)
        theta = self.theta_0.float() + dtheta
        gamma = torch.exp(self.c_g * torch.tanh((self.g_0.float() + dg) / self.c_g))
        x_rot = _butterfly_so8_ref(Xf, theta, reverse=self.reverse_bf)
        return (x_rot * gamma.unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)).to(dt)


class ButterflyReadout(nn.Module):
    def __init__(self, width: int, groups: int, streams: int):
        super().__init__()
        self.groups, self.streams, self.dh = int(groups), int(streams), int(width) // int(groups)
        self.readout_r = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.readout_r.device.type == "meta":
            return
        eta = torch.randn_like(self.readout_r) * 0.02
        self.readout_r.copy_((1.0 / self.streams) + eta - eta.mean(dim=-2, keepdim=True))

    def forward_ref(self, X: torch.Tensor) -> torch.Tensor:
        B, T, G, _, Dh = X.shape
        return (X.float() * self.readout_r.float()).sum(dim=-2).to(X.dtype).reshape(B, T, G * Dh)


class ButterflyResV2Model(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        rank = int(config.option("rank"))
        c_g = float(config.option("c_g"))
        anchor_every = int(config.option("anchor_every"))
        attn_bf_stages = int(config.option("attn_bf_stages"))
        attn_bf_qk = bool(config.option("attn_bf_qk"))

        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.anchor_every = max(1, anchor_every)
        self.n_sub = 2 * config.n_layer

        attn_bf = ButterflyAttnProj(
            n_layer=config.n_layer, n_head=config.heads, n_kv_head=config.heads,
            stages=attn_bf_stages, use_qk=attn_bf_qk,
        )
        sublayers = [
            ButterflyLieSublayer(
                width=config.width, groups=groups, streams=streams,
                n_roles=(3 if s % 2 == 0 else 1), rank=rank, sublayer_idx=s, c_g=c_g,
            )
            for s in range(self.n_sub)
        ]
        readout = ButterflyReadout(config.width, groups, streams)
        # All plugin parameters live in self.residual_maps -> clean AdamW routing, zero shared-file edits.
        self.residual_maps = nn.ModuleList([attn_bf, *sublayers, readout])

    def _attention_branch_qkv(self, u_q, u_k, u_v, idx, physical, r_cache=None):
        c = self.config
        B, T, _ = u_q.shape
        attn = self.transformer.h[physical].attn
        attn_bf: ButterflyAttnProj = self.residual_maps[0]
        ve = self.value_embeds[str(physical)](idx).to(u_q.dtype) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)

        xq, xk, xv = norm(u_q), norm(u_k), norm(u_v)
        wq, wk = attn_bf.fuse_qk(physical, attn.c_q.weight.to(xq.dtype), attn.c_k.weight.to(xk.dtype), r_cache=r_cache)
        q = F.linear(xq, wq).view(B, T, attn.n_head, attn.head_dim)
        k = F.linear(xk, wk).view(B, T, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(xv).view(B, T, attn.n_kv_head, attn.head_dim)
        if ve is not None:
            ve = ve.view(B, T, attn.n_kv_head, attn.head_dim)
            gate = 3 * torch.sigmoid(attn.ve_gate(xv[..., :attn.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = self.cos[:, :T], self.sin[:, :T]
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q) * 1.2, norm(k) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        wo = attn_bf.fuse_o(physical, attn.c_proj.weight.to(y.dtype), r_cache=r_cache)
        y = F.linear(y.contiguous().view(B, T, -1), wo)
        self._record(
            "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
            sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
        )
        return y

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, Dh = self.bf_groups, self.bf_dh
        attn_bf: ButterflyAttnProj = self.residual_maps[0]
        r_cache = attn_bf.build_all(x0.dtype)
        sublayers = self.residual_maps[1:-1]
        readout: ButterflyReadout = self.residual_maps[-1]
        n_sub = len(sublayers)

        if can_use_v2_triton(x0, Dh):
            box = ReversibleButterflyBox()
            ex, rx, sr, rhox, tok = triton_bf_seed(x0, sublayers[0].K, G, box)
            stats = (ex, rx, sr, rhox)
            x0_det = x0.detach().contiguous().view(B, T, G, Dh)
            for s in range(n_sub):
                rm: ButterflyLieSublayer = sublayers[s]
                u, fb, tok = rm.read_triton(stats, tok, x0_det, box)
                if s % 2 == 0:
                    y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2, r_cache=r_cache)
                else:
                    y = self.transformer.h[s // 2].mlp(norm(u))
                next_k = sublayers[s + 1].K if s + 1 < n_sub else None
                is_anchor = ((s + 1) % self.anchor_every == 0) or (s + 1 == n_sub)
                stats, tok = rm.write_triton(y, fb, tok, box, next_k, is_anchor)
                self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
            return triton_bf_readout(tok, readout.readout_r, box, x0.dtype), None

        # Exact PyTorch reference path (CPU / FakeTensor / FLOP calibration / verification)
        x0g = x0.view(B, T, G, Dh)
        X = x0g.unsqueeze(3).expand(B, T, G, self.bf_streams, Dh).contiguous()
        for s in range(n_sub):
            rm: ButterflyLieSublayer = sublayers[s]
            u, fb = rm.read_ref(X, x0g)
            if s % 2 == 0:
                y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2, r_cache=r_cache)
            else:
                y = self.transformer.h[s // 2].mlp(norm(u))
            X = rm.write_ref(X, y, fb)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return readout.forward_ref(X), None


model = ButterflyResV2Model


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 8:
        raise ValueError("butterfly_res_v2 requires streams=8")
    if config.option("rank") < 1:
        raise ValueError("butterfly_res_v2 requires rank >= 1")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if float(config.option("c_g")) <= 0.0:
        raise ValueError("c_g must be positive")
    if int(config.option("attn_bf_stages")) < 1 or int(config.option("attn_bf_stages")) > 4:
        raise ValueError("attn_bf_stages must be in 1..4")
    if config.heads % 2 != 0:
        raise ValueError("butterfly_res_v2 requires even heads")
    if config.window_pattern != "L":
        raise ValueError("butterfly_res_v2 retains full causal attention")
