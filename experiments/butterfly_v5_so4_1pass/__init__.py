"""Scalable ButterflyRes v5-SO4-1Pass (butterfly_v5_so4_1pass):
Single-Kernel Fused Reversible 4-Stream Lie-Algebra SO(4) Working-Memory Highway.

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Synthesizes the full per-channel highway expressivity of butterfly_v4_so4 with the 1-kernel single-pass
speed & VRAM envelope of butterfly_v4_cavity:
  1. Full 4-Stream SO(4) Highway (G=24, Dh=64, 100% dim SO(4) coverage in 2 sublayers)
  2. Full Per-Channel R_c/W_c + Linear p=0 Writes + 3-Role QKV + x0-Anchor (exact Step-0 identity!)
  3. Bounded Symmetric Lie-Group Carry: gamma(g) = exp(c_g * tanh((g_0 + g) / c_g)) (kappa <= 2.72)
  4. 0-Clock Uncaged SO(4) + 1/M-Scaled Continuous Depth Basis (psi1, psi2)
  5. 1-Kernel Fused Engine: 14 zero-load O(Dh)-invariant geometric features (m, e_x, r_x, rho_x, rho_g)
     in-register via W_geo + dual-bank global content router (W_y1_attn / W_y1_mlp -> W_y2) ->
     3x-5x less HBM traffic on X_HAT/GX, single-warp (num_warps=1), K=4L FP16 reversible anchors!
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from nanochat.flash_attention import flash_attn
from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from .fused_ops import silu_rmsnorm, temporal_mix_past3
from .kernels import (
    ReversibleV5SO4Box,
    can_use_v5_so4_triton,
    ref_v5_so4_step,
    triton_v5_so4_seed,
    triton_v5_so4_step,
)

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _depth_phase(step: int, total_steps: int) -> tuple[float, float]:
    if total_steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(total_steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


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


class ButterflyV5SO4SharedBank(nn.Module):
    """Shared 1/M-scaled depth basis, Layer-0 3-role readout, and dual Attn/MLP global W_y1 banks."""

    def __init__(self, width: int, groups: int, attn_roles: int, wy_rank: int, n_sub: int):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.dh = self.width // self.groups
        self.attn_roles = int(attn_roles)
        self.wy_rank = int(wy_rank)
        self.n_sub = int(n_sub)
        self.n_layers = max(1, self.n_sub // 2)

        self.R_c0 = nn.Parameter(torch.empty(self.attn_roles, self.groups, 4, self.dh))
        self.alpha_x0_0 = nn.Parameter(torch.empty(self.attn_roles, self.groups))
        self.theta_base = nn.Parameter(torch.empty(self.groups, 4))
        self.theta_lin = nn.Parameter(torch.empty(self.groups, 4))
        self.theta_quad = nn.Parameter(torch.empty(self.groups, 4))

        if self.wy_rank > 0:
            self.W_y1_attn = nn.Parameter(torch.empty(self.wy_rank, self.width))
            self.W_y1_mlp = nn.Parameter(torch.empty(self.wy_rank, self.width))
        else:
            self.register_parameter("W_y1_attn", None)
            self.register_parameter("W_y1_mlp", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.R_c0.device.type == "meta":
            return
        eta_r = torch.randn_like(self.R_c0) * 0.02
        self.R_c0.copy_(0.25 + eta_r - eta_r.mean(dim=-2, keepdim=True))
        self.alpha_x0_0.zero_()
        self.theta_base.zero_()
        self.theta_lin.zero_()
        self.theta_quad.zero_()
        if self.W_y1_attn is not None:
            nn.init.normal_(self.W_y1_attn, std=self.width ** -0.5)
            nn.init.normal_(self.W_y1_mlp, std=self.width ** -0.5)

    def eval_theta_static(self, psi1: float, psi2: float, delta_theta0: torch.Tensor) -> torch.Tensor:
        inv_m = 1.0 / float(max(1, self.n_sub))
        tb = _GradScaleFn.apply(self.theta_base, inv_m).float()
        tl = _GradScaleFn.apply(self.theta_lin, inv_m).float()
        tq = _GradScaleFn.apply(self.theta_quad, inv_m).float()
        return tb + psi1 * tl + psi2 * tq + delta_theta0.float()

    def project_y(self, y_mix: torch.Tensor, is_attn: bool) -> torch.Tensor:
        w1 = self.W_y1_attn if is_attn else self.W_y1_mlp
        w1_scaled = _GradScaleFn.apply(w1, 1.0 / float(self.n_layers))
        return silu_rmsnorm(F.linear(y_mix, w1_scaled.to(y_mix.dtype)), eps=1e-6)


class ButterflyV5SO4Sublayer(nn.Module):
    def __init__(
        self,
        width: int,
        groups: int,
        n_roles_out: int,
        wy_rank: int,
        temporal_size: int,
        sublayer_idx: int,
        n_sub: int,
    ):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.dh = self.width // self.groups
        self.n_roles_out = int(n_roles_out)
        self.c_dim = 12 + 4 * self.n_roles_out
        self.wy_rank = int(wy_rank)
        self.use_temporal = temporal_size >= 1
        self.sublayer_idx = int(sublayer_idx)
        self.is_attn = (self.sublayer_idx % 2 == 0)
        self.reverse_bf = (self.sublayer_idx % 2 == 1)
        self.psi1, self.psi2 = _depth_phase(self.sublayer_idx, n_sub)

        self.W_c = nn.Parameter(torch.empty(self.groups, 4, self.dh))
        self.R_c_next = nn.Parameter(torch.empty(self.n_roles_out, self.groups, 4, self.dh))
        self.theta_0 = nn.Parameter(torch.empty(self.groups, 4))
        self.g_0 = nn.Parameter(torch.empty(self.groups, 4))
        self.W_geo = nn.Parameter(torch.empty(self.groups, 14, self.c_dim))
        self.alpha_x0 = nn.Parameter(torch.empty(self.n_roles_out, self.groups))
        if self.wy_rank > 0:
            self.W_y2 = nn.Parameter(torch.empty(self.groups * self.c_dim, self.wy_rank))
        else:
            self.register_parameter("W_y2", None)
        if self.use_temporal:
            self.W_t = nn.Parameter(torch.empty(self.width, 1, temporal_size))
        else:
            self.register_parameter("W_t", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.W_c.device.type == "meta":
            return
        eta_w = torch.randn_like(self.W_c) * 0.02
        self.W_c.copy_(1.0 + eta_w - eta_w.mean(dim=-2, keepdim=True))
        eta_r = torch.randn_like(self.R_c_next) * 0.02
        self.R_c_next.copy_(0.25 + eta_r - eta_r.mean(dim=-2, keepdim=True))
        self.theta_0.zero_()
        self.g_0.zero_()
        self.W_geo.zero_()
        self.alpha_x0.zero_()
        if self.W_y2 is not None:
            self.W_y2.zero_()
        if self.W_t is not None:
            self.W_t.zero_()

    def build_controls(self, shared: ButterflyV5SO4SharedBank, y_mix: torch.Tensor):
        B, T, _ = y_mix.shape
        theta_static = shared.eval_theta_static(self.psi1, self.psi2, self.theta_0)
        if self.W_y2 is not None:
            hy = shared.project_y(y_mix, self.is_attn)
            scale = self.wy_rank ** -0.5
            ctrl_dyn = (F.linear(hy, self.W_y2.to(hy.dtype)) * scale).view(B, T, self.groups, self.c_dim)
        else:
            ctrl_dyn = None
        return theta_static, ctrl_dyn


class ButterflyV5SO4Model(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        attn_roles = int(config.option("attn_roles"))
        wy_rank = int(config.option("wy_rank"))
        tsize = int(config.option("temporal_size"))
        anchor_every = int(config.option("anchor_every"))
        c_g = float(config.option("c_g"))
        theta_scale = float(config.option("theta_scale"))

        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.attn_roles = attn_roles
        self.use_temporal = tsize >= 1
        self.anchor_every = max(1, anchor_every)
        self.c_g = c_g
        self.theta_scale = theta_scale
        self.n_sub = 2 * config.n_layer

        shared = ButterflyV5SO4SharedBank(
            width=config.width, groups=groups, attn_roles=attn_roles, wy_rank=wy_rank, n_sub=self.n_sub,
        )
        sublayers = []
        for s in range(self.n_sub):
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            n_roles_out = attn_roles if next_is_attn else 1
            sublayers.append(
                ButterflyV5SO4Sublayer(
                    width=config.width, groups=groups, n_roles_out=n_roles_out,
                    wy_rank=wy_rank, temporal_size=tsize, sublayer_idx=s, n_sub=self.n_sub,
                )
            )
        modules = [shared]
        if self.use_temporal:
            modules.append(ButterflyPastTemporalSeed(config.width, tsize))
        self._sublayer_offset = len(modules)
        modules.extend(sublayers)
        self.residual_maps = nn.ModuleList(modules)

    def _attention_branch(self, u_attn, idx, physical):
        c = self.config
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        if self.attn_roles == 3:
            u_q, u_k, u_v = u_attn[0], u_attn[1], u_attn[2]
            B, T, _ = u_q.shape
            xq, xk, xv = norm(u_q), norm(u_k), norm(u_v)
        else:
            B, T, _ = u_attn.shape
            xq = xk = xv = norm(u_attn)
        q = attn.c_q(xq).view(B, T, attn.n_head, attn.head_dim)
        k = attn.c_k(xk).view(B, T, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(xv).view(B, T, attn.n_kv_head, attn.head_dim)
        if ve is not None:
            ve = ve.to(xv.dtype).view(B, T, attn.n_kv_head, attn.head_dim)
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

    def _unpack_u(self, u_tensor: torch.Tensor, n_roles: int, B: int, T: int, D: int):
        if n_roles == 1:
            return u_tensor[0].reshape(B, T, D)
        return tuple(u_tensor[ri].reshape(B, T, D) for ri in range(n_roles))

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, Dh = self.bf_groups, self.bf_dh
        shared: ButterflyV5SO4SharedBank = self.residual_maps[0]
        x0_t = self.residual_maps[1](x0) if self.use_temporal else x0
        sublayers = self.residual_maps[self._sublayer_offset :]
        n_sub = len(sublayers)

        if can_use_v5_so4_triton(x0, Dh):
            box = ReversibleV5SO4Box()
            u_cur_t, tok = triton_v5_so4_seed(x0, x0_t, shared.R_c0, shared.alpha_x0_0, G, box)
            x0_det = x0.detach().contiguous().view(B, T, G, Dh)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: ButterflyV5SO4Sublayer = sublayers[s]
                y = self._attention_branch(u_cur, idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u_cur))
                y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
                theta_static, ctrl_dyn = rm.build_controls(shared, y_mix)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_v5_so4_step(
                    tok, x0_det, y_mix.view(B, T, G, Dh),
                    theta_static, rm.g_0, rm.W_c, rm.R_c_next, rm.W_geo, rm.alpha_x0, ctrl_dyn,
                    box, is_anchor, self.theta_scale, self.c_g, rm.reverse_bf,
                )
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # Pure-PyTorch exact reference path (CPU, FakeTensor, FLOP accounting, & 26L parity checks)
        x0g = x0.view(B, T, G, Dh)
        x0tg = x0_t.view(B, T, G, Dh)
        X = torch.cat((
            x0g.unsqueeze(3).expand(B, T, G, 2, Dh),
            x0tg.unsqueeze(3).expand(B, T, G, 2, Dh),
        ), dim=3).float()
        rc0f, ax0f = shared.R_c0.float(), shared.alpha_x0_0.float()
        u0_list = [
            ((rc0f[ri] * X).sum(dim=-2) + ax0f[ri][None, None, :, None] * x0g.float()).to(x0.dtype)
            for ri in range(self.attn_roles)
        ]
        u_cur = self._unpack_u(torch.stack(u0_list, dim=0), self.attn_roles, B, T, D)
        for s in range(n_sub):
            rm = sublayers[s]
            y = self._attention_branch(u_cur, idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u_cur))
            y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
            theta_static, ctrl_dyn = rm.build_controls(shared, y_mix)
            X, u_next_t = ref_v5_so4_step(
                X, x0g, y_mix.view(B, T, G, Dh),
                theta_static, rm.g_0, rm.W_c, rm.R_c_next, rm.W_geo, rm.alpha_x0, ctrl_dyn,
                self.theta_scale, self.c_g, rm.reverse_bf,
            )
            u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return u_cur, None


model = ButterflyV5SO4Model


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 4:
        raise ValueError("butterfly_v5_so4_1pass requires streams=4")
    if config.option("attn_roles") not in (1, 3):
        raise ValueError("butterfly_v5_so4_1pass requires attn_roles in {1, 3}")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v5_so4_1pass retains full causal attention")
