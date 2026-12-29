"""Clean-CLB v13 (`clean_clb_v13`): Zero-RNG-Pollution Scale-Free 1-Kernel Pure-Residual MIMO Bus.

100% PURE RESIDUAL PRIMITIVE — ZERO non-residual hacks & ZERO edits to NextTransformer/moe/:
  - ZERO XSA/XDA modifications, ZERO PhraseShift, ZERO PolySwiGLU, ZERO ButterflyO, ZERO cross-plugin imports.
  - Preserves FULL `expert_width=384, shared_expert_width=768` on d768 (`<= +0.94%` FLOPs) and
    `expert_width=512, shared_expert_width=1024` on d1024 (`<= +0.96%` FLOPs).

Synthesizes the audited strengths of `v7_pure_r3` (`@2000=1.0613, @5000=0.9635, d1024 @2000=0.9794`) and
`v12c` (`gn_max=0.442, 2L parity 5.2e-3, MIMO W=2 steep post-1k slope`) by resolving all 5 audited gaps:
  1. Zero-RNG-Pollution 1-D `.router.*` parameter storage: `initialize_parameters()` runs `ones_()` on 1-D
     tensors (0 CUDA Philox draws) -> bit-exact Step-0 backbone parity with official `baseline` across all arms
     and seeds, while keeping clean dim-0 FSDP2 sharding (`numel % 8 == 0`) and Marin Adam (`wd=0`) routing.
  2. Unshackled drift-proof actuators on direct `fp32` backward: restores `R_c_next` radius `1.0`, eliminates
     `v12`'s `w >= 0.25` parked-stream write leakage & `w <= 1.75` highway-scale starvation (`"v7_linear"` and
     C^2 zero-crossing `"wide_zero_cross"` `w in (-0.25, 2.75), dr_cap=1.25`).
  3. `14 + W` pure scale-free, BOS-safe geometric invariants: adds per-port `g_rel_k = (e_yk - s^2)/(e_yk + s^2 + 1e-6)`
     (homogeneous degree 0, ZERO `S_REF`, exact 0 gradient at XSA-BOS `y=0`) + sharper `Y_GEO_EPS = 1e-3`.
  4. BOS-safe, variance-balanced semantic controller: `Y_ENC_EPS = 1e-4` (tames XSA-BOS `y=0` without crushing early
     `y` encoder variance) + `(2D)^-0.5` on `u` and `(2WD)^-0.5` on `y_1..y_W` so `Var(z) === 1.0` for W in {1, 2}.
  5. Direct `fp32` backward + 0-param `Seed` + native scalar `[R,G,4]` `R_c_next` + batched `shared_gated_norm3_stack`.

3-Arm Orthogonal Tournament via clean options:
  - `v13a` (Anchor): `dual_moe_write=0, rank_h=44, w_lock_mode="v7_linear"`.
  - `v13b` (+MIMO W=2): `dual_moe_write=1, rank_h=38, w_lock_mode="v7_linear"`.
  - `v13c` (+Wide Zero-Cross Lock): `dual_moe_write=1, rank_h=38, w_lock_mode="wide_zero_cross"`.
"""
from __future__ import annotations

import math

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils.checkpoint import checkpoint as _ckpt

from moe import model as moe_model
from moe.model import MoELM, half_rope

from .kernels_s4 import (
    RC_CAP,
    Y_ENC_EPS,
    can_use_v13_triton,
    carry_gamma_ref,
    fast_inv_rms_y,
    phi_rat_ref,
    ref_v13_seed,
    ref_v13_step,
    triton_v13_seed,
    triton_v13_step,
)

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack


def _row_sphere(w: torch.Tensor, target_rms: float, dtype: torch.dtype) -> torch.Tensor:
    wf = w.float()
    return (wf * (torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-8) * float(target_rms))).to(dtype)


def _rat_ball(w: torch.Tensor, radius: float, dim: int, dtype: torch.dtype) -> torch.Tensor:
    wf = w.float()
    m = float(radius)
    if m <= 0.0:
        return wf.to(dtype)
    return (wf * (m * torch.rsqrt(m * m + wf.square().sum(dim=dim, keepdim=True)))).to(dtype)


def _bounded_sum1_rc(rc: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact sum-to-1 unit-radius scalar readout [R, G, 4] fp32: 1/4 + center(phi_1.0(alpha * center(rc)))."""
    rc_c = rc.float() - rc.float().mean(dim=-1, keepdim=True)
    bd = phi_rat_ref(rc_c * float(alpha), RC_CAP)
    bd = bd - bd.mean(dim=-1, keepdim=True)
    return (0.25 + bd).contiguous()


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched RMSNorm over [3, B, T, D] + 1 shared Marin rank-16 GatedNorm gate (+0.0000% FLOPs)."""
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


class CleanCLBV13Seed(nn.Module):
    """0-Parameter Layer-0 multi-stream replicator (bit-exact Step-0 baseline identity)."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh

    def forward(self, x0: torch.Tensor):
        if can_use_v13_triton(x0, self.dh, self.streams):
            xh, sc = triton_v13_seed(x0, self.groups)
            return xh, sc, x0
        xh, sc = ref_v13_seed(x0, self.groups)
        return xh, sc, x0


class CleanCLBV13Sublayer(nn.Module):
    """1-Kernel Scale-Free Closed-Loop SO(4) Transition (`W in {1,2}` write ports, `R in {1,3}` read roles)."""

    def __init__(self, config, sublayer_idx: int, write_ports: int = 1, roles_out: int = 3):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh
        self.rank_h = int(config.option("rank_h"))
        self.alpha_ctrl = float(config.option("alpha_ctrl"))
        self.ball_m = float(config.option("ball_m"))
        self.rc_init_span = float(config.option("rc_init_span"))
        self.w_lock_mode_str = str(config.option("w_lock_mode"))
        self.w_lock_mode = 0 if self.w_lock_mode_str == "v7_linear" else 1
        self.norm_eps = float(config.norm_eps)
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = bool((sublayer_idx % 2) == 1)
        self.write_ports = int(write_ports)
        self.roles_out = int(roles_out)

        L = float(max(1, config.layers))
        eps_pos_req = float(config.option("eps_pos"))
        self.eps_pos = min(eps_pos_req, 1.8 / L) if eps_pos_req > 0.0 else 0.0
        self.eps_neg = float(config.option("eps_neg"))

        self.m_in = 1 + self.write_ports
        self.p0_dim = 10 + 4 * self.write_ports
        self.c_dim = self.p0_dim + 4 * self.roles_out
        self.f_dim = 14 + self.write_ports
        self.enc_u_rms = (2.0 * float(self.width)) ** -0.5
        self.enc_y_rms = (2.0 * float(self.write_ports * self.width)) ** -0.5
        self.e_rms = (float(self.groups * 4)) ** -0.5

        # ALL parameters stored as 1-D tensors inside `.router.*`:
        #   1. `moe.model.initialize_parameters` runs `ones_()` on 1-D params (ZERO Philox RNG draws!)
        #      -> bit-exact Step-0 backbone identity with official `baseline` across all seeds & arms.
        #   2. Every numel is divisible by 8 -> clean FSDP2 dim-0 sharding.
        #   3. `.router.` namespace + 1-D -> Marin pure Adam (`wd=0`), zero core optim edits.
        self.router = nn.Module()
        self.router.W_enc = nn.Parameter(torch.empty(self.m_in * self.rank_h * self.width))
        if self.sublayer_idx > 0:
            self.router.W_e = nn.Parameter(torch.empty(self.rank_h * self.groups * 4))
        else:
            self.router.register_parameter("W_e", None)
        self.router.W_2 = nn.Parameter(torch.empty(self.groups * self.c_dim * self.rank_h))
        self.router.W_geo = nn.Parameter(torch.empty(self.groups * self.f_dim * self.c_dim))
        self.router.p_0 = nn.Parameter(torch.empty(self.groups * self.p0_dim))
        self.router.R_c_next = nn.Parameter(torch.empty(self.roles_out * self.groups * self.streams))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        g = generator if generator is not None else torch.Generator(device=self.router.W_enc.device).manual_seed(5300 + self.sublayer_idx)
        self.router.W_enc.normal_(0.0, 1.0, generator=g)
        if self.router.W_e is not None:
            self.router.W_e.normal_(0.0, 1.0, generator=g)
        self.router.W_2.zero_()
        self.router.W_geo.zero_()
        self.router.p_0.zero_()

        raw_span = float(self.rc_init_span) / max(float(self.alpha_ctrl), 1e-6)
        if self.roles_out == 3:
            basis = torch.tensor(
                [
                    [1.0, 1.0, -1.0, -1.0],   # Role 0: u_expert / u_Q
                    [1.0, -1.0, 1.0, -1.0],   # Role 1: u_router / u_K
                    [1.0, -1.0, -1.0, 1.0],   # Role 2: u_shared / u_V
                ],
                device=self.router.R_c_next.device,
                dtype=torch.float32,
            ) * raw_span
        else:
            basis = torch.linspace(-raw_span, raw_span, self.streams, device=self.router.R_c_next.device, dtype=torch.float32).unsqueeze(0)
        rc_3d = basis.unsqueeze(1).expand(self.roles_out, self.groups, self.streams).contiguous()
        self.router.R_c_next.copy_(rc_3d.reshape(-1).to(self.router.R_c_next.dtype))

    def _build_ctrl_sem(
        self,
        u: torch.Tensor,
        y1: torch.Tensor,
        y2: torch.Tensor | None,
        r_prev: torch.Tensor | None,
    ) -> torch.Tensor:
        B, T, D = y1.shape
        dt = y1.dtype
        w_enc_raw = self.router.W_enc.view(self.m_in, self.rank_h, self.width)
        wu = _row_sphere(w_enc_raw[0], self.enc_u_rms, dt)
        wy1 = _row_sphere(w_enc_raw[1], self.enc_y_rms, dt)

        use_fast = dt in (torch.bfloat16, torch.float32) and can_use_v13_triton(y1, self.dh, self.streams)
        if use_fast:
            inv_u = fast_inv_rms_y(u, eps=self.norm_eps).to(dt)
            inv_y1 = fast_inv_rms_y(y1, eps=Y_ENC_EPS).to(dt)
            z = F.linear(u.to(dt), wu) * inv_u + F.linear(y1, wy1) * inv_y1
            if self.write_ports == 2 and y2 is not None:
                wy2 = _row_sphere(w_enc_raw[2], self.enc_y_rms, dt)
                inv_y2 = fast_inv_rms_y(y2, eps=Y_ENC_EPS).to(dt)
                z = z + F.linear(y2.to(dt), wy2) * inv_y2
        else:
            u_bar = F.rms_norm(u, (D,), eps=self.norm_eps)
            y1f = y1.float()
            y1_bar = (y1f * torch.rsqrt(y1f.square().mean(dim=-1, keepdim=True) + Y_ENC_EPS)).to(dt)
            z = F.linear(u_bar.to(dt), wu) + F.linear(y1_bar, wy1)
            if self.write_ports == 2 and y2 is not None:
                wy2 = _row_sphere(w_enc_raw[2], self.enc_y_rms, dt)
                y2f = y2.float()
                y2_bar = (y2f * torch.rsqrt(y2f.square().mean(dim=-1, keepdim=True) + Y_ENC_EPS)).to(dt)
                z = z + F.linear(y2_bar, wy2)

        if r_prev is not None and self.router.W_e is not None:
            we = _row_sphere(self.router.W_e.view(self.rank_h, self.groups * 4), self.e_rms, dt)
            z = z + F.linear(r_prev.reshape(B, T, self.groups * 4).to(dt), we)

        h = z * (float(self.rank_h) ** -0.5)
        w2_eff = _rat_ball(self.router.W_2.view(self.groups * self.c_dim, self.rank_h), self.ball_m, dim=-1, dtype=dt)
        return (F.linear(h, w2_eff).float() * self.alpha_ctrl).view(B, T, self.groups, self.c_dim).contiguous()

    def forward(
        self,
        xh: torch.Tensor,
        sc: torch.Tensor,
        y: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        u_bar: torch.Tensor,
        r_prev: torch.Tensor | None = None,
    ):
        if self.write_ports == 2:
            y1, y2 = y
        else:
            y1, y2 = y, None
        B, T, D = y1.shape
        G, Dh = self.groups, self.dh
        y1g = y1.view(B, T, G, Dh)
        y2g = y2.view(B, T, G, Dh) if y2 is not None else y1g.new_empty((0,))

        p0_f = self.router.p_0.view(G, self.p0_dim).float() * self.alpha_ctrl
        if self.w_lock_mode == 0:
            p0_eff = torch.cat((p0_f[:, :10], carry_gamma_ref(p0_f[:, 10:], 0.5, 0.5)), dim=-1).contiguous()
        else:
            p0_eff = p0_f.contiguous()

        rc_eff = _bounded_sum1_rc(self.router.R_c_next.view(self.roles_out, G, self.streams), self.alpha_ctrl)
        wg_eff = (
            _rat_ball(self.router.W_geo.view(G, self.f_dim, self.c_dim), self.ball_m, dim=1, dtype=torch.float32)
            * self.alpha_ctrl
        ).contiguous()
        ctrl_sem = self._build_ctrl_sem(u_bar, y1, y2, r_prev)

        if can_use_v13_triton(y1, Dh, self.streams):
            xh_o, sc_o, u_stack, r_out = triton_v13_step(
                xh, sc, y1g, y2g,
                p0_eff, rc_eff, wg_eff, ctrl_sem,
                self.eps_pos, self.eps_neg, self.reverse_bf, self.write_ports, self.w_lock_mode,
            )
            return xh_o, sc_o, u_stack, r_out.detach()

        xh_o, sc_o, u_stack, r_out = ref_v13_step(
            xh, sc, y1g, y2g,
            p0_eff, rc_eff, wg_eff, ctrl_sem,
            self.eps_pos, self.eps_neg, self.reverse_bf, self.write_ports, self.w_lock_mode,
        )
        return xh_o, sc_o, u_stack, r_out


class CleanCLBV13Block(nn.Module):
    def __init__(self, inner_block, config, layer: int):
        super().__init__()
        self.block = inner_block
        self.layer = int(layer)
        self.width = int(config.width)
        self.first = (layer == 0)
        self.last = (layer == config.layers - 1)
        has_shared = getattr(inner_block.ffn, "shared", None) is not None
        self.dual_moe_write = bool(int(config.option("dual_moe_write"))) and has_shared

        self.seed = CleanCLBV13Seed(config) if self.first else None
        self.attn_clb = CleanCLBV13Sublayer(config, sublayer_idx=2 * layer, write_ports=1, roles_out=3)
        self.ffn_clb = CleanCLBV13Sublayer(
            config,
            sublayer_idx=2 * layer + 1,
            write_ports=2 if self.dual_moe_write else 1,
            roles_out=1 if self.last else 3,
        )

    def _run_attn_stack(self, u_stack, cos_sin, masks):
        blk = self.block
        aq, ak, av = shared_gated_norm3_stack(blk.attn_norm, blk.attn_gated, u_stack)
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
            r_prev = None
        else:
            xh, sc, u_in, r_prev = state

        blk = self.block
        use_ckpt = self.training and should_d1024_ckpt(u_in[0] if u_in.dim() == 4 else u_in, self.width)

        if u_in.dim() == 4:
            u_bar = u_in.mean(dim=0)
            if use_ckpt:
                y_a = _ckpt(lambda s: self._run_attn_stack(s, cos_sin, masks), u_in, use_reentrant=False)
            else:
                y_a = self._run_attn_stack(u_in, cos_sin, masks)
        else:
            u_bar = u_in
            if use_ckpt:
                y_a = _ckpt(lambda a: self._run_attn_single(a, cos_sin, masks), u_in, use_reentrant=False)
            else:
                y_a = self._run_attn_single(u_in, cos_sin, masks)

        xh, sc, u_ffn_stack, r_prev = self.attn_clb(xh, sc, y_a, u_bar, r_prev)
        m_exp, m_rot, m_shr = shared_gated_norm3_stack(blk.mlp_norm, blk.mlp_gated, u_ffn_stack)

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

        u_ffn_bar = u_ffn_stack.mean(dim=0)
        if self.dual_moe_write:
            if use_ckpt:
                y_shr = _ckpt(self._run_shared, m_shr, use_reentrant=False)
            else:
                y_shr = self._run_shared(m_shr)
            xh, sc, u_next_stack, r_prev = self.ffn_clb(xh, sc, (y_exp, y_shr), u_ffn_bar, r_prev)
        else:
            if ffn.shared is not None:
                if use_ckpt:
                    y_f = y_exp + _ckpt(self._run_shared, m_shr, use_reentrant=False)
                else:
                    y_f = y_exp + self._run_shared(m_shr)
            else:
                y_f = y_exp
            xh, sc, u_next_stack, r_prev = self.ffn_clb(xh, sc, y_f, u_ffn_bar, r_prev)

        if self.last:
            return u_next_stack[0]
        return (xh, sc, u_next_stack, r_prev)


def mixer(config, layer):
    return DecoupledPureAttention(config, layer)


block = CleanCLBV13Block
model = MoELM


def init(lm: nn.Module) -> None:
    for m in lm.modules():
        if isinstance(m, CleanCLBV13Sublayer):
            m.reset_parameters()


def check(config) -> None:
    streams = config.option("streams")
    dh = config.option("dh")
    rank_h = config.option("rank_h")
    dual_w = config.option("dual_moe_write")
    w_lock = config.option("w_lock_mode")
    if type(streams) is not int or streams != 4:
        raise ValueError("Clean-CLB v13 requires streams == 4")
    if type(dh) is not int or dh <= 0 or (config.width % dh) != 0:
        raise ValueError(f"dh ({dh}) must divide width ({config.width})")
    if (config.width // dh) % 4 != 0:
        raise ValueError(f"groups ({config.width // dh}) must be divisible by 4 for 8-way FSDP2 sharding")
    if type(rank_h) is not int or rank_h <= 0:
        raise ValueError("rank_h must be a positive integer")
    if type(dual_w) is not int or dual_w not in (0, 1):
        raise ValueError(f"dual_moe_write must be 0 or 1, got {dual_w!r}")
    if w_lock not in ("v7_linear", "wide_zero_cross"):
        raise ValueError(f"w_lock_mode must be 'v7_linear' or 'wide_zero_cross', got {w_lock!r}")
    for name in ("alpha_ctrl",):
        val = config.option(name)
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("eps_pos", "eps_neg", "ball_m", "rc_init_span"):
        val = config.option(name)
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} must be finite and non-negative")
