"""Clean-CLB v24c (`clean_clb_v24c`): Canonical Kaiming-Minimal Zero-Copy Walsh-Hadamard 4-Stream `xh` Probe + Isotropic `1/K_h` Disjoint-Cat Linear `h` Pure-Residual MIMO Bus.

100% PURE RESIDUAL PRIMITIVE — ZERO non-residual hacks & ZERO edits to NextTransformer/moe/:
  - ZERO XSA/XDA modifications, ZERO PhraseShift, ZERO PolySwiGLU, ZERO ButterflyO, ZERO cross-plugin imports.
  - Preserves FULL `expert_width=384, shared_expert_width=768` on d768 (`+0.8581%` FLOPs at `rank_h=16`)
    and `expert_width=512, shared_expert_width=1024` on d1024 (`+0.8774%` FLOPs at `rank_h=16`).

Canonical Unification & Kaiming Subtraction of `v20a` (`@5000 = 0.9612` All-Time MoE SOTA, `d1024 @2000 = 0.9741`) + `v22` (`575.4k / 371.4k tok/s` Systems Record & Unified 2.88B `11c7493`) (#201, #202, #203):
  1. Zero-Copy 4-Stream Walsh-Hadamard `xh` Semantic Observability (`full_stream_enc in {0, 1}`):
     - `xh [BT, G, 4, Dh]` is already unit-RMS in contiguous BF16 HBM. Folding symmetric `H_4` across 4 independently
       unit-RMS sphere-normalized slices `w_unit[0..3]` at folded scale `(16 * D * K_h)**-0.5` along `dim=2`
       (`[rank_h, G, 4, Dh] -> [rank_h, 4*D]`) matches `xh.view(B, T, 4*D)` with `+0.000 GiB` extra VRAM, `0` transpose
       kernels, and `0` `fast_inv_rms_y(u)` calls on `sublayer_idx >= 1` (`sublayer_idx == 0` uses `m_x = 1` at
       `(D * K_h)**-0.5` for 100% Step-2 parameter liveness).
  2. Exact Isotropic `1/K_h` Folded Disjoint `cat([h_x, h_y1 (, h_y2)])` (`K_h = (1 + write_ports) * rank_h`, `0` post-cat mul):
     - `W_2 [G*c_dim, K_h]` is optimized by coordinate-wise scale-invariant Adam inside an isotropic Euclidean L2-ball
       `sum_{j=1}^{K_h} W_{2,i,j}^2`. Symmetric curvature & step sensitivity across all `K_h` columns holds iff every
       coordinate `j = 1..K_h` has equal variance `E[h_j^2] === 1 / K_h` (`E[||h||_2^2] === 1.0000`).
     - Folding `K_h**-0.5` directly into the encoder weights (`enc_xh = (16 * D * K_h)**-0.5`, `enc_1 = (D * K_h)**-0.5`) is:
         * 100% mathematically identical (`< 1e-14` FP64 fwd & bwd) to `0.9612`-Champion `v20a` on BOTH `W=1` and `W=2`, AND
         * 100% mathematically identical (`< 1e-14` FP64 fwd & bwd) to Unified 2.88B `Clean-CLB v22` (`11c7493`) on `W=1`
           (where `K_h = 2 * rank_h`, so `16 * D * K_h === 32 * D * rank_h` and `D * K_h === 2 * D * rank_h`),
       while eliminating `v20a`'s post-`cat` multiplication kernel (`575,406 tok/s [0.775x, +17.1% vs #1 MoRE]` on d768).
  3. Final Kaiming Option Subtraction (#203 §2): deletes all falsified/dead knobs (`channel_rc`, `port_mimo`, `use_gram`,
     `alpha_rc`, `w2_rms_ball`, `per_role_gn`), leaving only the 8-option canonical live set, un-checkpoints lightweight
     `ffn.shared` at `d1024` `mb=8` (`< 60M` elements -> `371,392 tok/s`, `112.94 / 140.40 GiB`), and reuses cold-verified
     `v17` `kernels_s4.py` verbatim (`0` Triton kernel lines changed, `0` spills/SMEM).
"""
from __future__ import annotations

import math
import os

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils.checkpoint import checkpoint as _ckpt

from moe import model as moe_model
from moe.model import MoELM, half_rope

from .kernels_s4 import (
    C_CTRL,
    C_OUT,
    P0_CAP,
    RC_CAP,
    RC_INIT_SPAN,
    Y_ENC_EPS,
    can_use_v24c_triton,
    fast_inv_rms_y,
    phi_rat_ref,
    ref_v24c_seed,
    ref_v24c_step,
    triton_v24c_seed,
    triton_v24c_step,
    v24c_f_dim,
)

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
USE_COMPILE = os.environ.get("CLB_COMPILE", "1") != "0"
C_W2_RMS = C_CTRL / math.sqrt(48.0)  # 0.05412658773652742 -> exact FP64 identity to v23 at K_h=48, K_h-invariant!


def _can_run_compiled(x: torch.Tensor, training: bool, allow_compile: bool = True) -> bool:
    return (
        allow_compile
        and USE_COMPILE
        and os.environ.get("CLB_COMPILE", "1") != "0"
        and training
        and torch.is_grad_enabled()
        and x.is_cuda
        and x.device.type != "meta"
        and x.dtype in (torch.bfloat16, torch.float32)
        and not torch.compiler.is_compiling()
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
    )


def _pure_shared_gated_norm3(
    u_stack: torch.Tensor,
    norm_w: torch.Tensor | None,
    down_w: torch.Tensor,
    up_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = u_stack.shape[-1]
    n_stack = F.rms_norm(u_stack, (D,), norm_w, eps)
    gate = torch.sigmoid(F.linear(F.silu(F.linear(n_stack[0], down_w)), up_w)).to(n_stack.dtype)
    out = n_stack * gate.unsqueeze(0)
    return out[0], out[1], out[2]


def _pure_ctrl_and_params(
    xh: torch.Tensor,
    u: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor | None,
    w_enc_1d: torch.Tensor,
    w2_1d: torch.Tensor,
    w_geo_1d: torch.Tensor,
    p0_1d: torch.Tensor,
    rc_1d: torch.Tensor,
    m_x: int,
    write_ports: int,
    roles_out: int,
    groups: int,
    dh: int,
    rank_h: int,
    f_dim: int,
    norm_eps: float,
    alpha_ctrl: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = y1.shape
    dt = y1.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    m_in = m_x + write_ports
    k_h = (1 + write_ports) * rank_h
    p0_dim = 10 + 4 * write_ports
    c_dim = p0_dim + 4 * roles_out
    d_kh = float(D * k_h)
    enc_1_scale = d_kh ** -0.5

    # 1. Independent unit-RMS sphere normalization on all `m_in` encoder slices in ONE 3-D op
    wf = w_enc_1d.view(m_in, rank_h, D).to(acc_dt)
    w_unit = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-8)

    # Fold K_h^-0.5 directly into tiny encoder weight scales -> 0 post-cat mul, exact isotropic E[h_j^2] === 1/K_h!
    if m_x == 4:
        w0, w1, w2, w3 = (w_unit[:4].view(4, rank_h, groups, dh) * ((16.0 * d_kh) ** -0.5)).unbind(dim=0)
        wx_4d = torch.stack(
            (w0 + w1 + w2 + w3, w0 + w1 - w2 - w3, w0 - w1 + w2 - w3, w0 - w1 - w2 + w3),
            dim=2,
        ).reshape(rank_h, 4 * D).to(dt)
        xh_4d = xh.view(B, T, 4 * D)
        xh_dt = xh_4d if xh_4d.dtype == dt else xh_4d.to(dt)
        h_x = F.linear(xh_dt, wx_4d)
    else:
        inv_u = fast_inv_rms_y(u, eps=norm_eps)
        wx_1d = (w_unit[0] * enc_1_scale).to(dt)
        h_x = (F.linear(u, wx_1d).to(acc_dt) * inv_u).to(dt)

    inv_y1 = fast_inv_rms_y(y1, eps=Y_ENC_EPS)
    wy1 = (w_unit[m_x] * enc_1_scale).to(dt)
    h_y1 = (F.linear(y1, wy1).to(acc_dt) * inv_y1).to(dt)

    if write_ports == 2 and y2 is not None:
        inv_y2 = fast_inv_rms_y(y2, eps=Y_ENC_EPS)
        wy2 = (w_unit[m_x + 1] * enc_1_scale).to(dt)
        h_y2 = (F.linear(y2, wy2).to(acc_dt) * inv_y2).to(dt)
        h = torch.cat((h_x, h_y1, h_y2), dim=-1)
    else:
        h = torch.cat((h_x, h_y1), dim=-1)

    # 2. Single alpha_ctrl across pure isotropic L2-ball (W_2, W_geo), elementwise P0_CAP (p_0), and scalar R_c_next
    w2_av = w2_1d.view(groups * c_dim, k_h).to(acc_dt) * alpha_ctrl
    w2_eff = (w2_av * (C_W2_RMS * torch.rsqrt(C_W2_RMS * C_W2_RMS + w2_av.square().mean(dim=-1, keepdim=True)))).to(dt)
    ctrl_sem = F.linear(h, w2_eff).to(acc_dt).view(B, T, groups, c_dim).contiguous()

    wg_av = w_geo_1d.view(groups, f_dim, c_dim).to(acc_dt) * alpha_ctrl
    wg_eff = (wg_av * (C_CTRL * torch.rsqrt(C_CTRL * C_CTRL + wg_av.square().sum(dim=1, keepdim=True)))).contiguous()

    p0_av = p0_1d.view(groups, p0_dim).to(acc_dt) * alpha_ctrl
    p0_eff = (p0_av * (P0_CAP * torch.rsqrt(P0_CAP * P0_CAP + p0_av * p0_av))).contiguous()

    rc_v = rc_1d.view(roles_out, groups, 4).to(acc_dt)
    rc_c = rc_v - rc_v.mean(dim=-1, keepdim=True)
    bd = phi_rat_ref(rc_c * alpha_ctrl, RC_CAP)
    rc_eff = (0.25 + (bd - bd.mean(dim=-1, keepdim=True))).contiguous()

    return p0_eff, rc_eff, wg_eff, ctrl_sem


def _ctrl_v24c_w1_m1(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_v24c_w2_m1(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_v24c_w1_m4(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_v24c_w2_m4(*args):
    return _pure_ctrl_and_params(*args)


_compiled_shared_gated_norm3 = torch.compile(_pure_shared_gated_norm3)
_COMPILED_CTRL_V24C = {
    (1, 1): torch.compile(_ctrl_v24c_w1_m1),
    (2, 1): torch.compile(_ctrl_v24c_w2_m1),
    (1, 4): torch.compile(_ctrl_v24c_w1_m4),
    (2, 4): torch.compile(_ctrl_v24c_w2_m4),
}


def should_d1024_ckpt(x: torch.Tensor, width: int) -> bool:
    """Selective activation checkpointing ONLY on d1024+ large micro-batches (never d768/Fake/eval)."""
    return (
        torch.is_grad_enabled()
        and x.is_cuda
        and x.device.type != "meta"
        and not isinstance(x, FakeTensor)
        and _len_torch_dispatch_stack() == 0
        and (x.shape[0] * x.shape[1] * int(width) >= 30_000_000)
    )


def should_d1024_shared_ckpt(x: torch.Tensor, width: int) -> bool:
    """Checkpoint lightweight ffn.shared ONLY on ultra-large micro-batches (>= 60M token-width elements, mb >= 16)."""
    return should_d1024_ckpt(x, width) and (x.shape[0] * x.shape[1] * int(width) >= 60_000_000)


def safe_moe_attention(q, k, v, masks, window):
    """Route active TorchDispatchMode (e.g. step-0 ControlFlowAuditMode) through eager_attention()."""
    if q.is_cuda and _len_torch_dispatch_stack() > 0 and not isinstance(q, FakeTensor):
        with moe_model.eager_attention():
            return moe_model.attention(q, k, v, masks.get(window))
    return moe_model.attention(q, k, v, masks.get(window))


def shared_gated_norm3_stack(
    norm_mod: nn.Module,
    gn_mod: nn.Module,
    u_stack: torch.Tensor,
    training: bool = False,
    allow_compile: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched RMSNorm over [3, B, T, D] + shared Marin GatedNorm broadcast from role 0."""
    can_pure = (
        isinstance(norm_mod, nn.RMSNorm)
        and isinstance(getattr(gn_mod, "down", None), nn.Linear)
        and gn_mod.down.bias is None
        and isinstance(getattr(gn_mod, "up", None), nn.Linear)
        and gn_mod.up.bias is None
    )
    if can_pure and _can_run_compiled(u_stack, training=training, allow_compile=allow_compile):
        return _compiled_shared_gated_norm3(
            u_stack, norm_mod.weight, gn_mod.down.weight, gn_mod.up.weight, float(norm_mod.eps)
        )
    n_stack = norm_mod(u_stack)
    gate = torch.sigmoid(gn_mod.up(F.silu(gn_mod.down(n_stack[0])))).to(n_stack.dtype)
    out = n_stack * gate.unsqueeze(0)
    return out[0], out[1], out[2]


class DecoupledPureAttention(nn.Module):
    """Exact unmodified Marin Attention accepting decoupled `(u_Q, u_K, u_V)` residual reads (0 extra ops)."""

    def __init__(self, config, layer: int):
        super().__init__()
        self.config, self.layer = config, layer
        d, hd = config.width, config.head_dim
        self.long = layer in config.long_layers
        self.q = nn.Linear(d, config.heads * hd, bias=False)
        self.k = nn.Linear(d, config.kv_heads * hd, bias=False)
        self.v = nn.Linear(d, config.kv_heads * hd, bias=False)
        self.o = nn.Linear(config.heads * hd, d, bias=False)
        self.head_gate = nn.Linear(d, config.heads, bias=False)

    def forward(self, x, cos_sin, masks):
        if isinstance(x, tuple):
            xq, xk, xv = x
            xg = xq
        else:
            xq = xk = xv = xg = x
        B, T, _ = xq.shape
        c = self.config
        q = self.q(xq).view(B, T, c.heads, c.head_dim)
        k = self.k(xk).view(B, T, c.kv_heads, c.head_dim)
        v = self.v(xv).view(B, T, c.kv_heads, c.head_dim)
        if self.long:
            r = c.rope_dims
            shifted = torch.cat((torch.zeros_like(k[:, :1, :, r:]), k[:, :-1, :, r:]), dim=1)
            shifted = shifted.masked_fill(masks.starts[:, :, None, None], 0)
            k = torch.cat((k[..., :r], shifted), dim=-1)
        q = half_rope(F.rms_norm(q, (c.head_dim,), eps=c.qk_norm_eps), cos_sin, c.rope_dims) * c.qk_mult
        k = half_rope(F.rms_norm(k, (c.head_dim,), eps=c.qk_norm_eps), cos_sin, c.rope_dims)
        y = safe_moe_attention(q, k, v, masks, c.window(self.layer))
        own = v.repeat_interleave(c.heads // c.kv_heads, dim=2)
        y = y - ((y * own).sum(-1, keepdim=True) / ((own * own).sum(-1, keepdim=True) + 1e-6)) * own
        y = y * (2 * torch.sigmoid(self.head_gate(xg))).unsqueeze(-1).to(y.dtype)
        return self.o(y.reshape(B, T, -1))


class CleanCLBV24cSeed(nn.Module):
    """0-Parameter Layer-0 multi-stream replicator (bit-exact Step-0 baseline identity)."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh

    def forward(self, x0: torch.Tensor):
        if can_use_v24c_triton(x0, self.dh, self.streams):
            xh, sc = triton_v24c_seed(x0, self.groups)
            return xh, sc, x0
        xh, sc = ref_v24c_seed(x0, self.groups)
        return xh, sc, x0


class CleanCLBV24cSublayer(nn.Module):
    """1-Kernel Zero-Copy 4-Stream Walsh-Hadamard Observable Isotropic `1/K_h` Disjoint-Cat Closed-Loop SO(4) Transition."""

    def __init__(self, config, sublayer_idx: int, write_ports: int = 1, roles_out: int = 3):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh
        self.rank_h = int(config.option("rank_h"))
        self.alpha_ctrl = float(config.option("alpha_ctrl"))
        self.full_stream_enc = bool(int(config.option("full_stream_enc")))
        self.norm_eps = float(config.norm_eps)
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = bool((sublayer_idx % 2) == 1)
        self.write_ports = int(write_ports)
        self.roles_out = int(roles_out)

        # Universal block-depth carry bound (#161 §2.2): min(0.08, 1.8 / n_layers) -> 0.08 on d768/d1024, 0.07826/0.0750 on 2.88B
        n_layers = float(max(1, int(config.layers)))
        eps_pos_req = float(config.option("eps_pos"))
        self.eps_pos = min(eps_pos_req, 1.8 / n_layers) if eps_pos_req > 0.0 else 0.0
        self.eps_neg = float(config.option("eps_neg"))

        # Sublayer 0 receives replicated s4_seed(x0) forever -> m_x == 1 ensures 100% Step-2 liveness!
        self.m_x = 4 if (self.full_stream_enc and self.sublayer_idx > 0) else 1
        self.m_in = self.m_x + self.write_ports
        self.k_h = (1 + self.write_ports) * self.rank_h
        self.p0_dim = 10 + 4 * self.write_ports
        self.c_dim = self.p0_dim + 4 * self.roles_out
        self.f_dim = v24c_f_dim(self.write_ports, use_gram=True, port_mimo=False)
        rc_numel = self.roles_out * self.groups * self.streams

        # ALL parameters stored as 1-D tensors inside `.router.*` (numel % 8 == 0 -> 0.0e+00 Step-0 RNG identity)
        self.router = nn.Module()
        self.router.W_enc = nn.Parameter(torch.empty(self.m_in * self.rank_h * self.width))
        self.router.W_2 = nn.Parameter(torch.empty(self.groups * self.c_dim * self.k_h))
        self.router.W_geo = nn.Parameter(torch.empty(self.groups * self.f_dim * self.c_dim))
        self.router.p_0 = nn.Parameter(torch.empty(self.groups * self.p0_dim))
        self.router.R_c_next = nn.Parameter(torch.empty(rc_numel))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        # Exact v20a sublayer seed (5400 + sublayer_idx) -> 100% bit-identical to 0.9612-SOTA v20a across W=1 & W=2!
        g = (
            generator
            if generator is not None
            else torch.Generator(device=self.router.W_enc.device).manual_seed(5400 + self.sublayer_idx)
        )
        self.router.W_enc.normal_(0.0, 1.0, generator=g)
        self.router.W_2.zero_()
        self.router.W_geo.zero_()
        self.router.p_0.zero_()

        # Full Unlocked Walsh-Hadamard R_c_next = 0.25 +- 0.05 (scaled by alpha_ctrl -> rc_sep = 0.1414 at Step 0)
        raw_span = RC_INIT_SPAN / self.alpha_ctrl
        if self.roles_out == 3:
            basis = torch.tensor(
                [
                    [1.0, 1.0, -1.0, -1.0],
                    [1.0, -1.0, 1.0, -1.0],
                    [1.0, -1.0, -1.0, 1.0],
                ],
                device=self.router.R_c_next.device,
                dtype=torch.float32,
            ) * raw_span
        else:
            basis = torch.linspace(
                -raw_span, raw_span, self.streams, device=self.router.R_c_next.device, dtype=torch.float32
            ).unsqueeze(0)
        rc_init = basis.unsqueeze(1).expand(self.roles_out, self.groups, self.streams).contiguous()
        self.router.R_c_next.copy_(rc_init.reshape(-1).to(self.router.R_c_next.dtype))

    def forward(
        self,
        xh: torch.Tensor,
        sc: torch.Tensor,
        y: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        u_ref: torch.Tensor,
    ):
        if self.write_ports == 2:
            y1, y2 = y
        else:
            y1, y2 = y, None
        dt = y1.dtype
        u_dt = u_ref if u_ref.dtype == dt else u_ref.to(dt)
        y2_dt = (y2 if y2.dtype == dt else y2.to(dt)) if y2 is not None else None
        B, T, _ = y1.shape
        G, Dh = self.groups, self.dh
        y1g = y1.view(B, T, G, Dh)
        y2g = y2_dt.view(B, T, G, Dh) if y2_dt is not None else y1g.new_empty((0,))

        fn = (
            _COMPILED_CTRL_V24C[(self.write_ports, self.m_x)]
            if _can_run_compiled(y1, training=self.training)
            else _pure_ctrl_and_params
        )
        p0_eff, rc_eff, wg_eff, ctrl_sem = fn(
            xh,
            u_dt,
            y1,
            y2_dt,
            self.router.W_enc,
            self.router.W_2,
            self.router.W_geo,
            self.router.p_0,
            self.router.R_c_next,
            self.m_x,
            self.write_ports,
            self.roles_out,
            self.groups,
            self.dh,
            self.rank_h,
            self.f_dim,
            self.norm_eps,
            self.alpha_ctrl,
        )

        if can_use_v24c_triton(y1, Dh, self.streams):
            return triton_v24c_step(
                xh, sc, y1g, y2g,
                p0_eff, rc_eff, wg_eff, ctrl_sem,
                self.eps_pos, self.eps_neg, self.reverse_bf, self.write_ports,
                True, False,
            )

        return ref_v24c_step(
            xh, sc, y1g, y2g,
            p0_eff, rc_eff, wg_eff, ctrl_sem,
            self.eps_pos, self.eps_neg, self.reverse_bf, self.write_ports,
            True, False,
        )


class CleanCLBV24cBlock(nn.Module):
    def __init__(self, inner_block, config, layer: int):
        super().__init__()
        self.block = inner_block
        self.layer = int(layer)
        self.width = int(config.width)
        self.first = (layer == 0)
        self.last = (layer == config.layers - 1)
        has_shared = getattr(inner_block.ffn, "shared", None) is not None
        self.dual_moe_write = bool(int(config.option("dual_moe_write"))) and has_shared

        self.seed = CleanCLBV24cSeed(config) if self.first else None
        self.attn_clb = CleanCLBV24cSublayer(config, sublayer_idx=2 * layer, write_ports=1, roles_out=3)
        self.ffn_clb = CleanCLBV24cSublayer(
            config,
            sublayer_idx=2 * layer + 1,
            write_ports=2 if self.dual_moe_write else 1,
            roles_out=1 if self.last else 3,
        )

    def _run_attn_stack(self, u_stack, cos_sin, masks, allow_compile: bool):
        blk = self.block
        aq, ak, av = shared_gated_norm3_stack(
            blk.attn_norm, blk.attn_gated, u_stack, training=self.training, allow_compile=allow_compile
        )
        return blk.attn((aq, ak, av), cos_sin, masks)

    def _run_attn_single(self, u, cos_sin, masks):
        blk = self.block
        a_base = blk.attn_gated(blk.attn_norm(u))
        return blk.attn((a_base, a_base, a_base), cos_sin, masks)

    def _run_experts(self, m_exp, index, gates):
        B, T, d = m_exp.shape
        return self.block.ffn.experts(m_exp.reshape(-1, d), index, gates).view(B, T, d)

    def _run_shared(self, m_shr):
        return self.block.ffn.shared(m_shr)

    def forward(self, state, cos_sin, masks):
        if self.first:
            xh, sc, u_in = self.seed(state)
        else:
            xh, sc, u_in = state

        blk = self.block
        u_ref = u_in[0] if u_in.dim() == 4 else u_in
        use_ckpt = self.training and should_d1024_ckpt(u_ref, self.width)
        use_shr_ckpt = self.training and should_d1024_shared_ckpt(u_ref, self.width)

        if u_in.dim() == 4:
            if use_ckpt:
                y_a = _ckpt(lambda s: self._run_attn_stack(s, cos_sin, masks, False), u_in, use_reentrant=False)
            else:
                y_a = self._run_attn_stack(u_in, cos_sin, masks, True)
        else:
            if use_ckpt:
                y_a = _ckpt(lambda a: self._run_attn_single(a, cos_sin, masks), u_in, use_reentrant=False)
            else:
                y_a = self._run_attn_single(u_in, cos_sin, masks)

        xh, sc, u_ffn_stack = self.attn_clb(xh, sc, y_a, u_ref)
        m_exp, m_rot, m_shr = shared_gated_norm3_stack(
            blk.mlp_norm, blk.mlp_gated, u_ffn_stack, training=self.training, allow_compile=True
        )

        B, T, d = m_exp.shape
        ffn = blk.ffn
        # Router ALWAYS runs outside checkpoint so Marin QB buffers update exactly once!
        ffn.router.tokens_per_row = T
        index, gates, aux = ffn.router(m_rot.reshape(-1, d))
        ffn.last_aux = aux

        if use_ckpt and (self.layer % 2 == 0):
            y_exp = _ckpt(lambda me, g: self._run_experts(me, index, g), m_exp, gates, use_reentrant=False)
        else:
            y_exp = self._run_experts(m_exp, index, gates)

        u_ffn_ref = u_ffn_stack[0]
        if self.dual_moe_write:
            if use_shr_ckpt:
                y_shr = _ckpt(self._run_shared, m_shr, use_reentrant=False)
            else:
                y_shr = self._run_shared(m_shr)
            xh, sc, u_next_stack = self.ffn_clb(xh, sc, (y_exp, y_shr), u_ffn_ref)
        else:
            if ffn.shared is not None:
                if use_shr_ckpt:
                    y_f = y_exp + _ckpt(self._run_shared, m_shr, use_reentrant=False)
                else:
                    y_f = y_exp + self._run_shared(m_shr)
            else:
                y_f = y_exp
            xh, sc, u_next_stack = self.ffn_clb(xh, sc, y_f, u_ffn_ref)

        if self.last:
            return u_next_stack[0]
        return (xh, sc, u_next_stack)


def mixer(config, layer):
    return DecoupledPureAttention(config, layer)


block = CleanCLBV24cBlock
model = MoELM


def init(lm: nn.Module) -> None:
    for m in lm.modules():
        if isinstance(m, CleanCLBV24cSublayer):
            m.reset_parameters()


def check(config) -> None:
    assert C_CTRL == 0.375 and P0_CAP == 0.50 and C_OUT == 0.50 and RC_CAP == 1.0
    streams = config.option("streams")
    dh = config.option("dh")
    rank_h = config.option("rank_h")
    dual_w = config.option("dual_moe_write")
    full_stream_enc = config.option("full_stream_enc")
    if type(streams) is not int or streams != 4:
        raise ValueError("Clean-CLB v24c requires streams == 4")
    if type(dh) is not int or dh <= 0 or (config.width % dh) != 0:
        raise ValueError(f"dh ({dh}) must divide width ({config.width})")
    if (config.width // dh) % 4 != 0:
        raise ValueError(f"groups ({config.width // dh}) must be divisible by 4 for 8-way FSDP2 sharding")
    if type(rank_h) is not int or rank_h <= 0 or (rank_h % 4) != 0:
        raise ValueError(f"rank_h must be a positive multiple of 4, got {rank_h!r}")
    val = config.option("alpha_ctrl")
    if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
        raise ValueError(f"alpha_ctrl must be finite and positive, got {val!r}")
    for k, v in (("dual_moe_write", dual_w), ("full_stream_enc", full_stream_enc)):
        if type(v) is not int or v not in (0, 1):
            raise ValueError(f"{k} must be 0 or 1, got {v!r}")
    for name in ("eps_pos", "eps_neg"):
        val = config.option(name)
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and non-negative")
