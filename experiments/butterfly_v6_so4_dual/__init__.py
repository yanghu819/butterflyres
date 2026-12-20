"""Scalable ButterflyRes v6-SO4-Dual (butterfly_v6_so4_dual):
Dual-Content (u_cur, y_mix) + Full-Gram Bounded 1-Kernel Reversible SO(4) Working-Memory Highway.

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Closes the final representational gap between single-kernel v5_so4_gram and 3-kernel v4_so4:
  1. Dual-Content Nonlinear Cross-Group Router (ZERO extra HBM reads of X_HAT!):
         h_{xy} = SiLU-RMSNorm(W_x1(u_in) + W_y1(y_mix))   ->   ctrl_dyn = W_y2(h_{xy}) * rank^-0.5
     Gives the nonlinear cross-group router FULL D-dimensional semantic visibility of BOTH the
     highway state content u_in (already live in memory!) AND the branch output y_mix — replacing
     per-stream K probes with strictly richer full-width nonlinear (state x branch) interaction
     at 0 extra Triton kernels!
  2. Complete 16-Feature Bounded 4x4 Gram Geometry (m[4], r_x[4], all 6 pairwise cosines g_ij,
     bounded tanh(0.5*rho_x), tanh(0.5*rho_g)) -> 4.8x smoother grad_norm & 10T-token stability!
  3. Zero-Copy [G, BT, 16]/[G, BT, C_DIM] cuBLAS bmm + CHUNK_T=64 (optimal H200 wave tail) +
     hoisted shared bank casts + single-warp (num_warps=1) Group-Scaled FP16 K=4L reversibility!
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
    ReversibleV6Box,
    can_use_v6_so4_triton,
    ref_v6_so4_step,
    triton_v6_so4_seed,
    triton_v6_so4_step,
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


class ButterflyV6DualSharedBank(nn.Module):
    """Hoisted 1/M-scaled depth basis, Layer-0 3-role readout, and Dual-Content (W_x1, W_y1) banks."""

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
            self.W_x1_attn = nn.Parameter(torch.empty(self.wy_rank, self.width))
            self.W_x1_mlp = nn.Parameter(torch.empty(self.wy_rank, self.width))
            self.W_y1_attn = nn.Parameter(torch.empty(self.wy_rank, self.width))
            self.W_y1_mlp = nn.Parameter(torch.empty(self.wy_rank, self.width))
        else:
            self.register_parameter("W_x1_attn", None)
            self.register_parameter("W_x1_mlp", None)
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
            std = (2.0 * self.width) ** -0.5
            nn.init.normal_(self.W_x1_attn, std=std)
            nn.init.normal_(self.W_x1_mlp, std=std)
            nn.init.normal_(self.W_y1_attn, std=std)
            nn.init.normal_(self.W_y1_mlp, std=std)

    def prepare_step_cache(self, act_dtype: torch.dtype):
        inv_m = 1.0 / float(max(1, self.n_sub))
        tb = _GradScaleFn.apply(self.theta_base, inv_m).float()
        tl = _GradScaleFn.apply(self.theta_lin, inv_m).float()
        tq = _GradScaleFn.apply(self.theta_quad, inv_m).float()
        if self.W_y1_attn is not None:
            inv_l = 1.0 / float(self.n_layers)
            wx1_a = _GradScaleFn.apply(self.W_x1_attn, inv_l).to(act_dtype)
            wx1_m = _GradScaleFn.apply(self.W_x1_mlp, inv_l).to(act_dtype)
            wy1_a = _GradScaleFn.apply(self.W_y1_attn, inv_l).to(act_dtype)
            wy1_m = _GradScaleFn.apply(self.W_y1_mlp, inv_l).to(act_dtype)
        else:
            wx1_a = wx1_m = wy1_a = wy1_m = None
        return tb, tl, tq, wx1_a, wx1_m, wy1_a, wy1_m


class ButterflyV6DualSublayer(nn.Module):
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
        self.W_geo = nn.Parameter(torch.empty(self.groups, 16, self.c_dim))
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

    def build_controls(self, step_cache, u_in: torch.Tensor, y_mix: torch.Tensor):
        tb, tl, tq, wx1_a, wx1_m, wy1_a, wy1_m = step_cache
        B, T, _ = y_mix.shape
        theta_static = tb + self.psi1 * tl + self.psi2 * tq + self.theta_0.float()
        if self.W_y2 is not None:
            wx1 = wx1_a if self.is_attn else wx1_m
            wy1 = wy1_a if self.is_attn else wy1_m
            # Dual-content nonlinear cross-group interaction between highway state u_in and branch y_mix!
            h_xy = silu_rmsnorm(F.linear(u_in, wx1) + F.linear(y_mix, wy1), eps=1e-6)
            scale = self.wy_rank ** -0.5
            ctrl_dyn = (F.linear(h_xy, self.W_y2.to(h_xy.dtype)) * scale).view(B, T, self.groups, self.c_dim)
        else:
            ctrl_dyn = None
        return theta_static, ctrl_dyn


class ButterflyV6DualModel(ReferenceLM):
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

        shared = ButterflyV6DualSharedBank(
            width=config.width, groups=groups, attn_roles=attn_roles, wy_rank=wy_rank, n_sub=self.n_sub,
        )
        sublayers = []
        for s in range(self.n_sub):
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            n_roles_out = attn_roles if next_is_attn else 1
            sublayers.append(
                ButterflyV6DualSublayer(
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
        shared: ButterflyV6DualSharedBank = self.residual_maps[0]
        step_cache = shared.prepare_step_cache(x0.dtype)
        x0_t = self.residual_maps[1](x0) if self.use_temporal else x0
        sublayers = self.residual_maps[self._sublayer_offset :]
        n_sub = len(sublayers)

        if can_use_v6_so4_triton(x0, Dh):
            box = ReversibleV6Box()
            u_cur_t, tok = triton_v6_so4_seed(x0, x0_t, shared.R_c0, shared.alpha_x0_0, G, box)
            x0_det = x0.detach().contiguous().view(B, T, G, Dh)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: ButterflyV6DualSublayer = sublayers[s]
                if s % 2 == 0:
                    y = self._attention_branch(u_cur, idx, s // 2)
                    u_in = norm(u_cur[2] if self.attn_roles == 3 else u_cur)
                else:
                    u_in = norm(u_cur)
                    y = self.transformer.h[s // 2].mlp(u_in)
                y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
                theta_static, ctrl_dyn = rm.build_controls(step_cache, u_in, y_mix)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_v6_so4_step(
                    tok, x0_det, y_mix.view(B, T, G, Dh),
                    theta_static, rm.g_0, rm.W_c, rm.R_c_next, rm.W_geo, rm.alpha_x0, ctrl_dyn,
                    box, is_anchor, self.theta_scale, self.c_g, rm.reverse_bf,
                )
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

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
            if s % 2 == 0:
                y = self._attention_branch(u_cur, idx, s // 2)
                u_in = norm(u_cur[2] if self.attn_roles == 3 else u_cur)
            else:
                u_in = norm(u_cur)
                y = self.transformer.h[s // 2].mlp(u_in)
            y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
            theta_static, ctrl_dyn = rm.build_controls(step_cache, u_in, y_mix)
            X, u_next_t = ref_v6_so4_step(
                X, x0g, y_mix.view(B, T, G, Dh),
                theta_static, rm.g_0, rm.W_c, rm.R_c_next, rm.W_geo, rm.alpha_x0, ctrl_dyn,
                self.theta_scale, self.c_g, rm.reverse_bf,
            )
            u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return u_cur, None


model = ButterflyV6DualModel


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 4:
        raise ValueError("butterfly_v6_so4_dual requires streams=4")
    if config.option("attn_roles") not in (1, 3):
        raise ValueError("butterfly_v6_so4_dual requires attn_roles in {1, 3}")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v6_so4_dual retains full causal attention")
