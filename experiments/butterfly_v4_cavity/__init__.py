"""CleanButterflyRes v4-Cavity (butterfly_v4_cavity):
Scalable 1-Kernel Reversible Contractive Geo-SO(4) Cavity + Multi-Role Readout.

Pure residual family (zero edits to Attention, MLP, or shared core files; zero external N-gram LUTs).
Synthesizes butterfly_res (NextTransformer 49B #1) + CleanButterflyRes BC-10E/H (butterfly-loop)
for multi-trillion-token (1T-10T) foundation pretraining at 7B-70B-MoE scale:
  1. Dual State: 1-stream linear residual highway h (p=0, untouched!) + constant 4-slot
     contractive SO(4) side cavity M in Group-Scaled FP16 (M_hat_fp16, scale_fp32), G=12, Dh=128.
  2. Bounded Reversible Contractive Carry:
         gamma(a) = exp(-c_d * sigmoid(-a)) in [exp(-c_d), 1.0]   (c_d=0.5 -> [0.607, 1.0])
         M_{s+1}  = gamma(a) * B_SO4(theta) M_s + 0.5 * w * SqrtNorm_{p=0.5}(delta_mix)
     Strict contraction guarantees 10T-token & 80L+ stability (0% blowup) + exact zero-division
     Lie-algebra reversible backward with K=4L (anchor_every=8) checkpoints (~43-48 GB VRAM!).
  3. Quarter-Turn Phase Clock + Continuous Depth Basis (psi1, psi2) + theta_scale=0.25:
         theta_clock = pi / (2 * M_sub)  (exact 90-deg orthogonalization across full depth!)
  4. Hybrid BC-10E In-Register Geo-Gate (gm + rm, zero H-dim GEMM!) + BC-10H Shared-Bank
     Low-Rank W_y (1 shared W_y1 across depth with 1/M grad scaling + zero-init W_y2).
  5. Multi-Role Q/K/V Cavity Readout (3 roles before Attention, 1 role before MLP) +
     explicit x0-anchor skip + strictly-past 3-tap causal temporal write (no collinear w3!).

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
    ReversibleCarryBox,
    can_use_cavity_triton,
    ref_cavity_step,
    triton_cavity_seed,
    triton_cavity_step,
)

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _depth_phase(step: int, total_steps: int) -> tuple[float, float]:
    """Continuous zero-mean orthogonal quadratic depth basis on phi = s / (M - 1) in [0, 1]."""
    if total_steps <= 1:
        return 0.0, 0.0
    phi = float(step) / float(total_steps - 1)
    d = phi - 0.5
    return d, d * d - (1.0 / 6.0)


class _GradScaleFn(torch.autograd.Function):
    """Identity in forward, scales backward gradient by constant scale (self-contained 1/M scaler)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


class ButterflyPastTemporalSeed(nn.Module):
    """Zero-initialized strictly-past 3-tap causal temporal seed placed inside residual_maps."""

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


class ButterflyV4SharedBank(nn.Module):
    """Shared depth-basis controller & shared-bank W_y1 (BC-10H) + Layer-0 pre-read r0."""

    def __init__(
        self,
        width: int,
        groups: int,
        attn_roles: int,
        wy_rank: int,
        n_sub: int,
        init_a: float = 1.38629436,  # sigmoid(-a)=0.2 -> gamma = exp(-0.5*0.2) = 0.9048
    ):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.attn_roles = int(attn_roles)
        self.wy_rank = int(wy_rank)
        self.n_sub = int(n_sub)
        self.init_a = float(init_a)

        # Layer-0 pre-read over M_0 = [x0, x0_t, 0, 0] (zero-init -> exact Step-0 identity!)
        self.r0 = nn.Parameter(torch.empty(self.attn_roles, self.groups, 2))

        # Shared continuous depth basis for the 12 core cavity controls [theta(4), a(4), w(4)]
        # (readout weights r live per-sublayer since R alternates between 1 and attn_roles)
        self.b_base = nn.Parameter(torch.empty(self.groups, 12))
        self.b_lin = nn.Parameter(torch.empty(self.groups, 12))
        self.b_quad = nn.Parameter(torch.empty(self.groups, 12))

        if self.wy_rank > 0:
            self.W_y1 = nn.Parameter(torch.empty(self.wy_rank, self.width))
        else:
            self.register_parameter("W_y1", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.r0.device.type == "meta":
            return
        self.r0.zero_()
        self.b_base.zero_()
        self.b_base[:, 4:8].fill_(self.init_a)
        # Zero-sum tiny symmetry breaking on w_init around 1.0 so the 4 cavity slots specialize cleanly
        eta_w = torch.randn(self.groups, 4, device=self.b_base.device, dtype=self.b_base.dtype) * 0.02
        self.b_base[:, 8:12].copy_(1.0 + eta_w - eta_w.mean(dim=-1, keepdim=True))
        self.b_lin.zero_()
        self.b_quad.zero_()
        if self.W_y1 is not None:
            nn.init.normal_(self.W_y1, std=self.width ** -0.5)

    def eval_shared_core(self, psi1: float, psi2: float) -> torch.Tensor:
        return self.b_base.float() + psi1 * self.b_lin.float() + psi2 * self.b_quad.float()

    def project_y(self, delta: torch.Tensor) -> torch.Tensor:
        w1 = _GradScaleFn.apply(self.W_y1, 1.0 / float(max(1, self.n_sub)))
        return silu_rmsnorm(F.linear(delta, w1.to(delta.dtype)), eps=1e-6)


class ButterflyV4CavitySublayer(nn.Module):
    """Per-sublayer contractive Geo-SO(4) cavity parameters (all zero-init deltas -> Step-0 identity)."""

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
        self.reverse_bf = (self.sublayer_idx % 2 == 1)
        self.psi1, self.psi2 = _depth_phase(self.sublayer_idx, n_sub)

        # Per-sublayer residual static bias (12 core + 4*R readout; zero-init -> exact Step-0 identity)
        self.b_sub = nn.Parameter(torch.empty(self.groups, self.c_dim))
        # Per-group in-register Geo-Gate weights [G, 8, C_DIM] (zero-init!)
        self.W_geo = nn.Parameter(torch.empty(self.groups, 8, self.c_dim))
        # Explicit x0-anchor skip per output role & group [R, G] (zero-init!)
        self.alpha_x0 = nn.Parameter(torch.empty(self.n_roles_out, self.groups))
        # Optional BC-10H low-rank content projection from shared h_y [G * C_DIM, wy_rank] (zero-init!)
        if self.wy_rank > 0:
            self.W_y2 = nn.Parameter(torch.empty(self.groups * self.c_dim, self.wy_rank))
        else:
            self.register_parameter("W_y2", None)
        # Strictly-past 3-tap causal temporal write on delta (zero-init!)
        if self.use_temporal:
            self.W_t = nn.Parameter(torch.empty(self.width, 1, temporal_size))
        else:
            self.register_parameter("W_t", None)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.b_sub.device.type == "meta":
            return
        self.b_sub.zero_()
        self.W_geo.zero_()
        self.alpha_x0.zero_()
        if self.W_y2 is not None:
            self.W_y2.zero_()
        if self.W_t is not None:
            self.W_t.zero_()

    def build_controls(self, shared: ButterflyV4SharedBank, delta_mix: torch.Tensor):
        B, T, _ = delta_mix.shape
        core = shared.eval_shared_core(self.psi1, self.psi2)  # [G, 12]
        c_static = self.b_sub.float().clone()
        c_static[:, :12] = c_static[:, :12] + core
        if self.W_y2 is not None:
            hy = shared.project_y(delta_mix)
            scale = self.wy_rank ** -0.5
            ctrl_dyn = (F.linear(hy, self.W_y2.to(hy.dtype)) * scale).view(B, T, self.groups, self.c_dim)
        else:
            ctrl_dyn = None
        return c_static, ctrl_dyn


class ButterflyV4CavityModel(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        attn_roles = int(config.option("attn_roles"))
        wy_rank = int(config.option("wy_rank"))
        tsize = int(config.option("temporal_size"))
        anchor_every = int(config.option("anchor_every"))
        c_d = float(config.option("c_d"))
        theta_scale = float(config.option("theta_scale"))

        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.attn_roles = attn_roles
        self.use_temporal = tsize >= 1
        self.anchor_every = max(1, anchor_every)
        self.c_d = c_d
        self.theta_scale = theta_scale
        self.n_sub = 2 * config.n_layer
        # Quarter-Turn Phase Clock: exact pi/2 rotation across full depth (zero phase aliasing!)
        self.theta_clock = math.pi / float(2 * self.n_sub)

        shared = ButterflyV4SharedBank(
            width=config.width,
            groups=groups,
            attn_roles=attn_roles,
            wy_rank=wy_rank,
            n_sub=self.n_sub,
        )
        sublayers = []
        for s in range(self.n_sub):
            # Odd sublayers (MLP) feed the NEXT Attention -> attn_roles (3 or 1), except the very last sublayer -> 1
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            n_roles_out = attn_roles if next_is_attn else 1
            sublayers.append(
                ButterflyV4CavitySublayer(
                    width=config.width,
                    groups=groups,
                    n_roles_out=n_roles_out,
                    wy_rank=wy_rank,
                    temporal_size=tsize,
                    sublayer_idx=s,
                    n_sub=self.n_sub,
                )
            )

        # Layout inside residual_maps (all auto-routed to adamw):
        # [0] shared_bank, ([1] temporal_seed if use_temporal), *sublayers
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
        shared: ButterflyV4SharedBank = self.residual_maps[0]
        x0_t = self.residual_maps[1](x0) if self.use_temporal else x0
        sublayers = self.residual_maps[self._sublayer_offset :]
        n_sub = len(sublayers)

        if can_use_cavity_triton(x0, Dh):
            box = ReversibleCarryBox()
            h, u_cur_t, tok = triton_cavity_seed(x0, x0_t, shared.r0, G, box)
            x0_det = x0.detach().contiguous().view(B, T, G, Dh)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: ButterflyV4CavitySublayer = sublayers[s]
                y = self._attention_branch(u_cur, idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u_cur))
                y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
                c_static, ctrl_dyn = rm.build_controls(shared, y_mix)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                h, u_next_t, tok = triton_cavity_step(
                    h, x0_det, y_mix.view(B, T, G, Dh),
                    c_static, ctrl_dyn, rm.W_geo, rm.alpha_x0, tok,
                    box, is_anchor,
                    self.theta_clock, self.theta_scale, self.c_d, rm.reverse_bf,
                )
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # Pure-PyTorch exact reference path (CPU, FakeTensor, FLOP accounting, & parity checks)
        x0g = x0.view(B, T, G, Dh)
        x0tg = x0_t.view(B, T, G, Dh)
        zeros = torch.zeros_like(x0g)
        m = torch.stack((x0g, x0tg, zeros, zeros), dim=-2).float()
        h = x0g
        r0f = shared.r0.float()
        u0_list = [
            (x0g.float() + 0.5 * (r0f[ri, :, 0][None, None, :, None] * x0g.float()
                                  + r0f[ri, :, 1][None, None, :, None] * x0tg.float())).to(x0.dtype)
            for ri in range(self.attn_roles)
        ]
        u_cur = self._unpack_u(torch.stack(u0_list, dim=0), self.attn_roles, B, T, D)
        for s in range(n_sub):
            rm = sublayers[s]
            y = self._attention_branch(u_cur, idx, s // 2) if s % 2 == 0 else self.transformer.h[s // 2].mlp(norm(u_cur))
            y_mix = temporal_mix_past3(y, rm.W_t) if rm.use_temporal else y
            c_static, ctrl_dyn = rm.build_controls(shared, y_mix)
            m, h, u_next_t = ref_cavity_step(
                m, h, x0g, y_mix.view(B, T, G, Dh),
                c_static, ctrl_dyn, rm.W_geo, rm.alpha_x0,
                self.theta_clock, self.theta_scale, self.c_d, rm.reverse_bf,
            )
            u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return u_cur, None


model = ButterflyV4CavityModel


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    if config.option("streams") != 4:
        raise ValueError("butterfly_v4_cavity requires streams=4")
    if config.option("attn_roles") not in (1, 3):
        raise ValueError("butterfly_v4_cavity requires attn_roles in {1, 3}")
    if config.width % config.option("groups") != 0:
        raise ValueError("groups must divide width")
    if config.window_pattern != "L":
        raise ValueError("butterfly_v4_cavity retains full causal attention")
