"""Clean-CLB S=4 on Hybrid GDN+MHA (`gdn_clean_clb`).

Replaces the additive residual stream on the official 24-layer 3:1 GDN:MHA hybrid schedule
(18x `LinearMixer(kind="gdn", backend="fla_chunk64")` + 6x native full softmax Attention, `window_pattern = "L"`,
`mlp_width = 5504`) with 48 untied Clean-CLB S=4 closed-loop Cayley SO(4) residual transitions:
  - Zero-copy 4-stream Walsh-Hadamard `xh` probe (`full_stream_enc = 1`, `rank_h = 24`, `K_h = 48`) +
    isotropic `1 / K_h` disjoint-cat linear `h = cat([h_x, h_y])`.
  - Scale-free 15-D geometric posterior `phi(X, Y)` + rational ball caps (`C = 0.50`, `ALPHA_CTRL = 2.0`) +
    2-stage Butterfly-Cayley `SO(4)` rotation + depth-bounded carry `eps_pos = min(eps_pos_opt, 1.8 / 24)` +
    static scalar `[R, G, 4]` readout basis (`R = 3` on the 6 softmax Attention layers, `R = 1` on the 18 GDN & 24 MLP sublayers).

Zero temporal convolutions added to residual transitions, zero n-gram tables, zero cross-depth x0 skips,
zero edits to shared backbone or GDN mixer code.
"""
from __future__ import annotations

from dataclasses import replace
import math
import os

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from nanochat.flash_attention import flash_attn
from nexttransformer.models import backbone
from nexttransformer.models.linear import LinearMixer, init_gdn_gate
from nexttransformer.models.lm import ReferenceLM

try:
    from nexttransformer.runtime.speedups import patches as _speedup_patches
except Exception:  # pragma: no cover
    _speedup_patches = None

from .kernels_s4 import (
    Y_ENC_EPS,
    can_use_v17_triton,
    fast_inv_rms_y,
    phi_rat_ref,
    ref_v17_seed,
    ref_v17_step,
    triton_v17_seed,
    triton_v17_step,
)

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
USE_COMPILE = os.environ.get("CLB_COMPILE", "1") != "0"
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")

STREAMS = 4
DH = 64
ALPHA_CTRL = 2.0
ALPHA_RC = 1.0
C_CTRL = 0.50
P0_CAP = 0.50
RC_CAP = 1.0
ENC_STD = 0.125
RC_INIT_SPAN = 0.05
EPS_POS = 0.08
EPS_NEG = 0.68
P0_DIM = 14          # [t(6), u_gamma(4), dw_0(4)]
F_DIM = 15           # [m(4), r_cay(4), gram(6), g_rel(1)]


def _opt(config, key: str, default):
    opts = getattr(config, "options", None)
    if isinstance(opts, dict) and key in opts:
        return opts[key]
    if isinstance(opts, (tuple, list)):
        d = dict(opts)
        if key in d:
            return d[key]
    try:
        val = config.option(key)
        return default if val is None else val
    except Exception:
        return default


def _speedups_active() -> bool:
    return _speedup_patches is not None and getattr(backbone.norm, "__name__", "") == "fast_norm"


def _can_run_compiled(x: torch.Tensor, training: bool) -> bool:
    return (
        USE_COMPILE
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


def _pure_ctrl_and_params(
    xh: torch.Tensor,
    u_hat: torch.Tensor,
    y: torch.Tensor,
    w_enc_1d: torch.Tensor,
    w2_1d: torch.Tensor,
    w_geo_1d: torch.Tensor,
    p0_1d: torch.Tensor,
    rc_1d: torch.Tensor,
    roles_out: int,
    groups: int,
    rank_h: int,
    dh: int,
    m_x: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = y.shape
    dt = y.dtype
    acc_dt = torch.float64 if dt == torch.float64 else torch.float32
    c_dim = P0_DIM + 4 * roles_out
    k_h = 2 * rank_h
    d_kh = float(D * k_h)
    enc_1_scale = d_kh ** -0.5

    wf = w_enc_1d.view(m_x + 1, rank_h, D).to(acc_dt)
    w_unit = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-8)

    if m_x == 4:
        w0, w1, w2, w3 = (w_unit[:4].view(4, rank_h, groups, dh) * ((16.0 * d_kh) ** -0.5)).unbind(dim=0)
        wx_4d = torch.stack(
            (w0 + w1 + w2 + w3, w0 + w1 - w2 - w3, w0 - w1 + w2 - w3, w0 - w1 - w2 + w3),
            dim=2,
        ).reshape(rank_h, 4 * D).to(dt)
        xh_in = xh.view(B, T, 4 * D)
        if xh_in.dtype != dt:
            xh_in = xh_in.to(dt)
        h_x = F.linear(xh_in, wx_4d)
    else:
        u_in = u_hat if u_hat.dtype == dt else u_hat.to(dt)
        wx_1d = (w_unit[0] * enc_1_scale).to(dt)
        h_x = F.linear(u_in, wx_1d)

    wy_1d = (w_unit[m_x] * enc_1_scale).to(dt)
    h_y = (F.linear(y, wy_1d).to(acc_dt) * fast_inv_rms_y(y, eps=Y_ENC_EPS)).to(dt)
    h = torch.cat((h_x, h_y), dim=-1)

    w2_av = w2_1d.view(groups, c_dim, k_h).to(acc_dt) * ALPHA_CTRL
    w2_eff = (w2_av * (C_CTRL * torch.rsqrt(C_CTRL * C_CTRL + w2_av.square().mean(dim=-1, keepdim=True)))).reshape(
        groups * c_dim, k_h
    ).to(dt)
    ctrl_sem = F.linear(h, w2_eff).to(acc_dt).view(B, T, groups, c_dim).contiguous()

    p0_av = p0_1d.view(groups, P0_DIM).to(acc_dt) * ALPHA_CTRL
    p0_eff = (p0_av * (P0_CAP * torch.rsqrt(P0_CAP * P0_CAP + p0_av * p0_av))).contiguous()

    wg_av = w_geo_1d.view(groups, F_DIM, c_dim).to(acc_dt) * ALPHA_CTRL
    wg_eff = (wg_av * (C_CTRL * torch.rsqrt(C_CTRL * C_CTRL + wg_av.square().sum(dim=1, keepdim=True)))).contiguous()

    rc_v = rc_1d.view(roles_out, groups, STREAMS).to(acc_dt)
    rc_c = rc_v - rc_v.mean(dim=-1, keepdim=True)
    bd = phi_rat_ref(rc_c * ALPHA_RC, RC_CAP)
    rc_eff = (0.25 + (bd - bd.mean(dim=-1, keepdim=True))).contiguous()

    return p0_eff, rc_eff, wg_eff, ctrl_sem


def _ctrl_gdn_m1(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_gdn_m4(*args):
    return _pure_ctrl_and_params(*args)


_COMPILED_CTRL_GDN = {
    1: torch.compile(_ctrl_gdn_m1),
    4: torch.compile(_ctrl_gdn_m4),
}


class GdnCleanCLBSublayer(nn.Module):
    """Scale-free closed-loop Cayley SO(4) residual transition for Hybrid GDN+MHA Transformers."""

    def __init__(
        self,
        width: int,
        rank_h: int,
        roles_out: int,
        sublayer_idx: int,
        depth: int,
        dh: int = DH,
        full_stream_enc: bool = True,
        eps_pos_req: float = EPS_POS,
        eps_neg: float = EPS_NEG,
    ):
        super().__init__()
        self.width = int(width)
        self.dh = int(dh)
        self.groups = self.width // self.dh
        self.rank_h = int(rank_h)
        self.k_h = 2 * self.rank_h
        self.roles_out = int(roles_out)
        self.sublayer_idx = int(sublayer_idx)
        self.depth = int(max(1, depth))
        self.full_stream_enc = bool(full_stream_enc)
        self.m_x = STREAMS if (self.full_stream_enc and self.sublayer_idx > 0) else 1
        self.reverse_bf = bool(sublayer_idx % 2 == 1)
        self.c_dim = P0_DIM + 4 * self.roles_out
        ep = float(eps_pos_req)
        self.eps_pos = min(ep, 1.8 / float(self.depth)) if ep > 0.0 else 0.0
        self.eps_neg = float(eps_neg)
        G = self.groups
        rc_numel = self.roles_out * G * STREAMS
        self.W_enc = nn.Parameter(torch.empty((self.m_x + 1) * self.rank_h * self.width))
        self.W_2 = nn.Parameter(torch.empty(G * self.c_dim * self.k_h))
        self.W_geo = nn.Parameter(torch.empty(G * F_DIM * self.c_dim))
        self.p_0 = nn.Parameter(torch.empty(G * P0_DIM))
        self.R_c_next = nn.Parameter(torch.empty(rc_numel))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.W_enc.device.type == "meta":
            return
        gen = torch.Generator(device=self.W_enc.device).manual_seed(5300 + self.sublayer_idx)
        self.W_enc.normal_(0.0, ENC_STD, generator=gen)
        self.W_2.zero_()
        self.W_geo.zero_()
        self.p_0.zero_()
        span = RC_INIT_SPAN / ALPHA_RC
        dev = self.R_c_next.device
        if self.roles_out == 3:
            basis = torch.tensor(
                [[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0], [1.0, -1.0, -1.0, 1.0]],
                device=dev,
                dtype=torch.float32,
            ) * span
        else:
            basis = torch.linspace(-span, span, STREAMS, device=dev, dtype=torch.float32).unsqueeze(0)
        rc = basis.unsqueeze(1).expand(self.roles_out, self.groups, STREAMS).contiguous()
        self.R_c_next.copy_(rc.reshape(-1).to(self.R_c_next.dtype))

    def forward(self, xh: torch.Tensor, sc: torch.Tensor, y: torch.Tensor, u_hat: torch.Tensor):
        B, T, _ = y.shape
        yg = y.view(B, T, self.groups, self.dh)
        ctrl_args = (
            xh, u_hat, y,
            self.W_enc, self.W_2, self.W_geo, self.p_0, self.R_c_next,
            self.roles_out, self.groups, self.rank_h, self.dh, self.m_x,
        )
        if _can_run_compiled(y, self.training):
            p0_eff, rc_eff, wg_eff, ctrl_sem = _COMPILED_CTRL_GDN[self.m_x](*ctrl_args)
        else:
            p0_eff, rc_eff, wg_eff, ctrl_sem = _pure_ctrl_and_params(*ctrl_args)

        step_args = (
            xh, sc, yg,
            p0_eff, rc_eff, wg_eff, ctrl_sem,
            self.eps_pos, self.eps_neg, self.reverse_bf, True,
        )
        if can_use_v17_triton(y, self.dh, STREAMS):
            return triton_v17_step(*step_args)
        return ref_v17_step(*step_args)


def clb_seed(x0: torch.Tensor, groups: int):
    if can_use_v17_triton(x0, x0.shape[-1] // groups, STREAMS):
        return triton_v17_seed(x0, groups)
    return ref_v17_seed(x0, groups)


class GdnCleanCLBModel(ReferenceLM):
    """Official 3:1 GDN+MHA Hybrid ReferenceLM trunk with Clean-CLB S=4 closed-loop Cayley SO(4) residual transitions."""

    def __init__(self, config):
        super().__init__(config)
        self.attn_roles = int(_opt(config, "attn_roles", 3))
        self.rank_h = int(_opt(config, "rank_h", 24))
        self.clb_dh = int(_opt(config, "dh", DH))
        self.full_stream_enc = bool(int(_opt(config, "full_stream_enc", 1)))
        self.eps_pos_req = float(_opt(config, "eps_pos", EPS_POS))
        self.eps_neg_req = float(_opt(config, "eps_neg", EPS_NEG))
        self.clb_groups = config.width // self.clb_dh
        self._setup_mixers(config)
        self.virtual_ids = list(range(config.n_layer))
        self._build_residual_maps(config)

    def _setup_mixers(self, config) -> None:
        self.hybrid_period = int(_opt(config, "hybrid_period", 4))
        self.is_full_attn = [(i % self.hybrid_period) == (self.hybrid_period - 1) for i in range(config.n_layer)]
        for i, blk in enumerate(self.transformer.h):
            if not self.is_full_attn[i]:
                lin_cfg = replace(config, method="gdn", backend="fla_chunk64", options=())
                blk.attn = LinearMixer(lin_cfg, i, kind="gdn")
                if not config.value_embeddings:
                    blk.attn.ve_gate = None

    def _build_residual_maps(self, config) -> None:
        n_virtual = len(self.virtual_ids)
        self.n_sub = 2 * n_virtual
        maps = []
        for s in range(self.n_sub):
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            roles_out = (
                self.attn_roles
                if (next_is_attn and self.is_full_attn[(s + 1) // 2])
                else 1
            )
            maps.append(GdnCleanCLBSublayer(
                width=config.width, rank_h=self.rank_h, roles_out=roles_out,
                sublayer_idx=s, depth=n_virtual, dh=self.clb_dh,
                full_stream_enc=self.full_stream_enc,
                eps_pos_req=self.eps_pos_req, eps_neg=self.eps_neg_req,
            ))
        self.residual_maps = nn.ModuleList(maps)

    def _attention_branch(self, u_cur, idx, physical: int, virtual: int):
        c = self.config
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx) if str(physical) in self.value_embeds else None
        if not self.is_full_attn[physical]:
            u_normed = backbone.norm(u_cur)
            T = u_normed.shape[1]
            cos_sin = (self.cos[:, :T], self.sin[:, :T])
            window = (c.sequence_len, 0)
            y = attn(u_normed, ve.to(u_normed.dtype) if ve is not None else None, cos_sin, window, None).to(u_normed.dtype)
            self._record(
                "block", physical=physical, virtual=virtual, window=window[0], tokens=idx.numel(), sequence_len=T,
                ve=ve is not None, mixer="gdn", residual=c.method,
            )
            return y, u_normed

        window = self._window(physical, c.n_layer)
        u_normed = backbone.norm(u_cur)
        if u_normed.dim() == 3:
            T = u_normed.shape[1]
            cos_sin = (self.cos[:, :T], self.sin[:, :T])
            y = attn(u_normed, ve.to(u_normed.dtype) if ve is not None else None, cos_sin, window, None)
            u_hat = u_normed
        else:
            _, B, T, _ = u_normed.shape
            xq, xk, xv = u_normed[0], u_normed[1], u_normed[2]
            q = attn.c_q(xq).view(B, T, attn.n_head, attn.head_dim)
            k = attn.c_k(xk).view(B, T, attn.n_kv_head, attn.head_dim)
            v = attn.c_v(xv).view(B, T, attn.n_kv_head, attn.head_dim)
            use_fast = _speedups_active() and not isinstance(q, FakeTensor) and _len_torch_dispatch_stack() == 0
            if ve is not None:
                ve = ve.to(xv.dtype).view(B, T, attn.n_kv_head, attn.head_dim)
                gate = 3 * torch.sigmoid(attn.ve_gate(xv[..., :attn.ve_gate_channels]))
                if use_fast:
                    v = _speedup_patches.value_residual(v, gate, ve)
                else:
                    v = v + gate.unsqueeze(-1) * ve
            cos, sin = self.cos[:, :T], self.sin[:, :T]
            if use_fast:
                q = _speedup_patches.rope_norm_scale(q, cos, sin)
                k = _speedup_patches.rope_norm_scale(k, cos, sin)
            else:
                q, k = backbone.apply_rotary_emb(q, cos, sin), backbone.apply_rotary_emb(k, cos, sin)
                q, k = backbone.norm(q) * 1.2, backbone.norm(k) * 1.2
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
            y = attn.c_proj(y.contiguous().view(B, T, -1))
            u_hat = xq
        self._record(
            "block", physical=physical, virtual=virtual, window=window[0], tokens=idx.numel(),
            sequence_len=u_hat.shape[-2], ve=ve is not None, mixer="softmax", residual=c.method,
        )
        return y, u_hat

    def _run_branch(self, u_cur, idx, s: int):
        virtual = s // 2
        physical = self.virtual_ids[virtual]
        if s % 2 == 0:
            return self._attention_branch(u_cur, idx, physical, virtual)
        u_normed = backbone.norm(u_cur)
        return self.transformer.h[physical].mlp(u_normed), u_normed

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        xh, sc = clb_seed(x0, self.clb_groups)
        u_cur = x0
        for s, rm in enumerate(self.residual_maps):
            y, u_hat = self._run_branch(u_cur, idx, s)
            xh, sc, u_stack = rm(xh, sc, y, u_hat)
            u_cur = u_stack[0] if rm.roles_out == 1 else u_stack
            self._record("residual_map", sublayer=s, streams=STREAMS, tokens=idx.numel())
        return u_cur, None


model = GdnCleanCLBModel


@torch.no_grad()
def init(lm) -> None:
    for blk in lm.transformer.h:
        if isinstance(blk.attn, LinearMixer) and getattr(blk.attn, "kind", "") == "gdn":
            init_gdn_gate(blk.attn.log_decay, blk.attn.dt_bias)
    for m in lm.residual_maps:
        m.reset_parameters()


def check_core(config) -> None:
    rank_h = _opt(config, "rank_h", 24)
    roles = _opt(config, "attn_roles", 3)
    dh = _opt(config, "dh", DH)
    fse = _opt(config, "full_stream_enc", 1)
    if type(rank_h) is not int or rank_h <= 0:
        raise ValueError("rank_h must be a positive integer")
    if roles not in (1, 3):
        raise ValueError("attn_roles must be 1 or 3")
    if fse not in (0, 1):
        raise ValueError("full_stream_enc must be 0 or 1")
    if type(dh) is not int or dh <= 0 or config.width % dh != 0:
        raise ValueError(f"dh ({dh}) must divide width ({config.width})")
    for name, default in (("eps_pos", EPS_POS), ("eps_neg", EPS_NEG)):
        val = _opt(config, name, default)
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and non-negative, got {val!r}")


def check(config) -> None:
    check_core(config)
    p = _opt(config, "hybrid_period", 4)
    if type(p) is not int or p < 2 or (config.n_layer % p) != 0:
        raise ValueError(f"hybrid_period ({p}) must divide n_layer ({config.n_layer})")
    if config.window_pattern != "L":
        raise ValueError("gdn_clean_clb retains full window_pattern='L'")
