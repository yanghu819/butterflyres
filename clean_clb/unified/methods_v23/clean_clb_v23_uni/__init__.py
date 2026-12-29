"""Clean-CLB Unified v23 (`clean_clb_v23_uni`): Canonical Kaiming-Minimal Zero-Copy Walsh-Hadamard 4-Stream `xh` Probe + Isotropic `1/K_h` Disjoint-Cat Linear `h` + Scalar `[R, G, 4]` `R_c_next` (`#236`, `#237`).

100% Pure-Residual Cross-Family Architectural Unification across Marin MoE (`99541fd`) + NextTransformer 2.88B (`Dense`, `Hybrid GDN+MHA`, `Looped Hyperloop`):
  1. Zero-Copy Walsh-Hadamard 4-Stream `xh` Probe (`full_stream_enc in {0, 1}`, `+0.000 GiB` extra VRAM, `0` kernel edits):
     - Reuses cold-verified `v17` `kernels_s4.py` byte-for-byte (`SHA256 = 1e5fa82d...`, `0`-byte diff, `0` spills/SMEM).
     - `xh` is `[B*T, G, 4, Dh]` in contiguous BF16 HBM: unit-RMS sphere-normalizes all `m_x + 1` encoder slices
       independently across `D` in one 3-D op and folds symmetric `H_4` + `K_h**-0.5` directly into the tiny
       `[rank_h, G, 4, Dh]` weight tensor at universal isotropic `1/K_h` scale `(16 * D * K_h)**-0.5` (`m_x = 4`)
       and `(D * K_h)**-0.5` (`m_x = 1` & `y`), character-for-character matching Canonical MoE `clean_clb_v23` (`99541fd`)
       on `W = 1` (`K_h = 2 * rank_h`) with `0` post-cat multiply and `xh.view(B, T, 4 * D)` 100% zero-copy.
     - `sublayer_idx == 0` uses `m_x = 1` (on unit-RMS `u_hat`) because parameter-free `s4_seed(x0)` replicates all 4 streams
       identically forever (`X_0 === X_1 === X_2 === X_3`), guaranteeing `100%` Step-3 parameter liveness across every slice.
  2. Universal Isotropic `1/K_h` Folded Disjoint `cat([h_x, h_y])` (`K_h = 2 * rank_h`, `0` post-cat mul, ZERO `h`-ball choke):
     - Keeps 4-stream `H_4` state-location codes (`h_x`) and incoming branch writes (`h_y`) in disjoint `W_2` column subspaces
       (`E[h_j^2] === 1 / K_h` across all `j = 1..K_h`, `E[||h_x||_2^2] === 0.5000`, `E[||h_y||_2^2] === 0.5000`,
       `E[||h||_2^2] === 1.0000`), preventing late-horizon stream/write aliasing past 1B tokens.
  3. Final Kaiming Subtraction — Delete `channel_rc` Completely (`ch = 0` Fixed Scalar-Per-Group `[R, G, 4]` `R_c_next`):
     - Eliminates `1.27M` unconstrained `wd=0` per-channel `[R, G, 4, 64]` coordinates that drifted `rc_min < 0` and blew up
       `sc_max` `10x`, automatically selecting `CHANNEL_RC=False` (`0` `GPART_RC` buffer/loop) inside `kernels_s4.py` to
       protect `rc_min >= +0.05` (`CORE-64`) and restore full scalar-readout throughput (`~398k tok/s` Dense), while unifying
       2.88B `R_c_next` `[R, G, 4]` 100% with Canonical MoE `clean_clb_v23` (`99541fd`).
  4. Uniform Block-Depth `eps_pos = min(_opt(config, "eps_pos", 0.08), 1.8 / depth)` + `ALPHA_CTRL = 2.0` + `ALPHA_RC = 1.0`:
     - Matches MoE `99541fd` line 336 verbatim (`0.078261` Dense `23L`, `0.0750` Hyperloop `24V` & Hybrid GDN `24L`),
       with `.mean(-1)` RMS-ball on `W_2`, `.sum(1)` L2-ball on `W_geo`, and `p_0` at `C = 0.50` (`ALPHA_CTRL = 2.0`) plus
       calm `ALPHA_RC = 1.0` on scalar `R_c_next` (`RC_CAP = 1.0`).

ZERO XSA/XDA, ZERO PhraseShift, ZERO PolyReLU2, ZERO ButterflyO, ZERO PassGauge, ZERO edits to nexttransformer core.
"""
from __future__ import annotations

import json
import math
import os

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from nanochat.flash_attention import flash_attn
from nexttransformer.models import backbone
from nexttransformer.models.lm import ReferenceLM

try:
    from nexttransformer.runtime.speedups import patches as _speedup_patches
except Exception:  # pragma: no cover
    _speedup_patches = None

from .kernels_s4 import (
    C_OUT,
    Y_ENC_EPS,
    can_use_v17_triton,
    carry_gamma_ref,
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
ALPHA_CTRL = 2.0     # Fast wakeup on (W_2, W_geo, p_0) -> preserves Step-1 SO(4) stream-symmetry breaking
ALPHA_RC = 1.0       # Calm static scalar readout basis R_c_next [R, G, 4] -> protects deepest rc_min >= +0.05 & CORE-64
C_CTRL = 0.50        # Universal half-unit physical radius on W_2 RMS-ball & W_geo L2-ball (== P0_CAP == C_OUT == 0.50)
P0_CAP = 0.50        # Uniform rational cap on static p_0
RC_CAP = 1.0         # Unit-radius centered rational cap on static readout basis R_c_next
ENC_STD = 0.125      # Pre-sphere encoder std -> angular step ~ 0.24 * adam_lr on NextTransformer
RC_INIT_SPAN = 0.05  # span = RC_INIT_SPAN / ALPHA_RC preserves exact Step-0 rc_eff = 0.25 +- 0.05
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

    # 1. Independent unit-RMS sphere normalization on all `m_x + 1` encoder slices in ONE 3-D op
    wf = w_enc_1d.view(m_x + 1, rank_h, D).to(acc_dt)
    w_unit = wf * torch.rsqrt(wf.square().mean(dim=-1, keepdim=True) + 1e-8)

    # Fold K_h^-0.5 directly into tiny encoder weight scales -> 0 post-cat mul, exact isotropic E[h_j^2] === 1/K_h!
    if m_x == 4:
        w0, w1, w2, w3 = (w_unit[:4].view(4, rank_h, groups, dh) * ((16.0 * d_kh) ** -0.5)).unbind(dim=0)
        wx_4d = torch.stack(
            (w0 + w1 + w2 + w3, w0 + w1 - w2 - w3, w0 - w1 + w2 - w3, w0 - w1 - w2 + w3),
            dim=2,  # -> [rank_h, G, 4, Dh], exact zero-copy layout match to xh [BT, G, 4, Dh]!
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

    # Disjoint isotropic 1/K_h linear h (0 post-cat mul, ZERO h-ball choke):
    # E[||h_x||_2^2] === 0.5000, E[||h_y||_2^2] === 0.5000 -> E[||h||_2^2] === 1.0000, K_h === 2 * rank_h
    h = torch.cat((h_x, h_y), dim=-1)

    # 2. (W_2, W_geo, p_0) at ALPHA_CTRL = 2.0 under C_CTRL = P0_CAP = 0.50; scalar [R, G, 4] R_c_next at ALPHA_RC = 1.0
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


def _ctrl_v23_m1(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_v23_m4(*args):
    return _pure_ctrl_and_params(*args)


_COMPILED_CTRL_V23 = {
    1: torch.compile(_ctrl_v23_m1),
    4: torch.compile(_ctrl_v23_m4),
}


class UnifiedCLBV23Sublayer(nn.Module):
    """Canonical scale-free SO(4) transition: zero-copy 4-stream Hadamard `xh` + isotropic `1/K_h` disjoint-cat `h` + scalar `[R, G, 4]` `R_c_next`."""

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
        # Sublayer s == 0 receives s4_seed(x0) where X_0 === X_1 === X_2 === X_3 forever -> m_x = 1
        self.m_x = STREAMS if (self.full_stream_enc and self.sublayer_idx > 0) else 1
        self.reverse_bf = bool(sublayer_idx % 2 == 1)
        self.c_dim = P0_DIM + 4 * self.roles_out
        # Uniform block-depth eps_pos = min(eps_pos_req, 1.8 / depth) — matches MoE 99541fd line 336 verbatim (`#237` §1)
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
        self._diag_buf = None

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

    @torch.no_grad()
    def p0_eff_diag(self) -> torch.Tensor:
        p0_av = self.p_0.detach().view(self.groups, P0_DIM).float() * ALPHA_CTRL
        return p0_av * (P0_CAP * torch.rsqrt(P0_CAP * P0_CAP + p0_av * p0_av))

    @torch.no_grad()
    def rc_eff_diag(self) -> torch.Tensor:
        rc = self.R_c_next.detach().view(self.roles_out, self.groups, STREAMS).float()
        rc_c = rc - rc.mean(dim=-1, keepdim=True)
        bd = phi_rat_ref(rc_c * ALPHA_RC, RC_CAP)
        return 0.25 + (bd - bd.mean(dim=-1, keepdim=True))

    def forward(self, xh: torch.Tensor, sc: torch.Tensor, y: torch.Tensor, u_hat: torch.Tensor):
        B, T, _ = y.shape
        yg = y.view(B, T, self.groups, self.dh)
        ctrl_args = (
            xh, u_hat, y,
            self.W_enc, self.W_2, self.W_geo, self.p_0, self.R_c_next,
            self.roles_out, self.groups, self.rank_h, self.dh, self.m_x,
        )
        if _can_run_compiled(y, self.training):
            p0_eff, rc_eff, wg_eff, ctrl_sem = _COMPILED_CTRL_V23[self.m_x](*ctrl_args)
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


class CleanCLBV23UniModel(ReferenceLM):
    """Canonical Unified NextTransformer v23 trunk: Zero-Copy 4-Stream Hadamard `xh` + Isotropic `1/K_h` Disjoint-Cat `h` + Scalar `[R, G, 4]` `R_c_next`."""

    def __init__(self, config):
        super().__init__(config)
        self.attn_roles = int(_opt(config, "attn_roles", 3))
        self.rank_h = int(_opt(config, "rank_h", 26))
        self.clb_dh = int(_opt(config, "dh", DH))
        self.full_stream_enc = bool(int(_opt(config, "full_stream_enc", 1)))
        self.eps_pos_req = float(_opt(config, "eps_pos", EPS_POS))
        self.eps_neg_req = float(_opt(config, "eps_neg", EPS_NEG))
        self.clb_groups = config.width // self.clb_dh
        self._setup_mixers(config)
        self.virtual_ids = self._virtual_schedule(config)
        self._build_residual_maps(config)
        self._diag_enabled = os.environ.get("BF_DIAG", "0") == "1"
        self._diag_every = int(os.environ.get("BF_DIAG_EVERY", "250"))
        self._diag_armed = False
        n = self.n_sub
        self._probe_subs = sorted({min(4, n - 1), n // 2, n - 1})

    def _setup_mixers(self, config) -> None:
        pass

    def _virtual_schedule(self, config) -> list[int]:
        return list(range(config.n_layer))

    def _is_softmax_virtual(self, virtual: int) -> bool:
        return True

    def _build_residual_maps(self, config) -> None:
        n_virtual = len(self.virtual_ids)
        self.n_sub = 2 * n_virtual
        maps = []
        for s in range(self.n_sub):
            next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            roles_out = (
                self.attn_roles
                if (next_is_attn and self._is_softmax_virtual((s + 1) // 2))
                else 1
            )
            maps.append(UnifiedCLBV23Sublayer(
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
        capture = self._diag_armed and self.training and torch.is_grad_enabled() and x0.is_cuda
        for s, rm in enumerate(self.residual_maps):
            y, u_hat = self._run_branch(u_cur, idx, s)
            xh, sc, u_stack = rm(xh, sc, y, u_hat)
            u_cur = u_stack[0] if rm.roles_out == 1 else u_stack
            if capture and s in self._probe_subs:
                self._record_probe(rm, xh, sc)
            self._record("residual_map", sublayer=s, streams=STREAMS, tokens=idx.numel())
        return u_cur, None

    @torch.no_grad()
    def _record_probe(self, rm: UnifiedCLBV23Sublayer, xh: torch.Tensor, sc: torch.Tensor) -> None:
        G, Dh = self.clb_groups, self.clb_dh
        xh_sub = xh.detach().float().view(-1, G, STREAMS, Dh)[::64][:256]
        sc_sub = sc.detach().float().view(-1, G, 1, 1)[::64][:256]
        X = xh_sub * sc_sub
        Xs = X.permute(0, 2, 1, 3).reshape(-1, STREAMS, G * Dh)
        Xn = F.normalize(Xs, dim=-1)
        sim = Xn @ Xn.transpose(-1, -2)
        mask = ~torch.eye(STREAMS, dtype=torch.bool, device=sim.device)
        eig = torch.linalg.eigvalsh(Xs @ Xs.transpose(-1, -2)).clamp_min(1e-12)
        pe = eig / eig.sum(dim=-1, keepdim=True)
        xh_rms = xh_sub.square().mean(dim=(0, 1, 3)).sqrt()
        p0 = rm.p0_eff_diag()
        gam0 = carry_gamma_ref(p0[:, 6:10], rm.eps_pos, rm.eps_neg)
        w0 = 1.0 + p0[:, 10:14]
        rc = rm.rc_eff_diag()
        deg_all = 2.0 * torch.atan((0.5 * p0[:, :6]).abs()) * (180.0 / math.pi)
        deg_adj = float(deg_all[:, [0, 5, 1]].square().mean().sqrt())
        deg_jump = float(deg_all[:, [2, 3, 4]].square().mean().sqrt())
        w2_av = rm.W_2.detach().float().view(G, rm.c_dim, rm.k_h) * ALPHA_CTRL
        w2_rms = w2_av.square().mean(dim=-1).sqrt()
        b_sat = float((w2_rms / torch.sqrt(C_CTRL * C_CTRL + w2_rms.square())).max())
        rc_flat = rc.reshape(rm.roles_out, -1, STREAMS)
        rc_sep = 0.0
        if rm.roles_out == 3:
            rc_sep = float(
                ((rc_flat[0] - rc_flat[1]).norm(dim=-1) + (rc_flat[0] - rc_flat[2]).norm(dim=-1) + (rc_flat[1] - rc_flat[2]).norm(dim=-1)).mean() / 3.0
            )
        h4_cos = 0.0
        if rm.m_x == 4:
            wf_d = rm.W_enc.detach().float().view(5, rm.rank_h, rm.width)[:4]
            wf_n = F.normalize(wf_d.reshape(4, -1), dim=-1)
            h4_cos = round(float(((wf_n @ wf_n.T).abs().sum() - 4.0) / 12.0), 4)
        rm._diag_buf = {
            "cos": round(float(sim[:, mask].mean()), 4),
            "erank": round(float((-(pe * pe.log()).sum(dim=-1)).exp().mean()), 3),
            "xh_rms": [round(float(xh_rms[i]), 3) for i in range(STREAMS)],
            "sc_p50": round(float(sc.detach().float().median()), 3),
            "sc_max": round(float(sc.detach().float().max()), 2),
            "t0_deg": round(float(deg_all.mean()), 2),
            "deg_adj": round(deg_adj, 3),
            "deg_jump": round(deg_jump, 3),
            "gam_slot": [round(float(gam0[:, i].median()), 4) for i in range(STREAMS)],
            "w0_slot": [round(float(w0[:, i].median()), 4) for i in range(STREAMS)],
            "rc_min": round(float(rc.min()), 4),
            "rc_sep": round(rc_sep, 4),
            "bsat_mx": round(b_sat, 4),
            "h4_cos": h4_cos,
            "wgeo": round(float(rm.W_geo.detach().float().square().mean().sqrt()), 5),
            "w2": round(float(rm.W_2.detach().float().square().mean().sqrt()), 5),
        }

    def set_step(self, step: int) -> None:
        super().set_step(step)
        if not self._diag_enabled:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        if step == 1 or (step > 0 and step % self._diag_every == 0):
            with torch.no_grad():
                buckets = {"attn": 0.0, "mlp": 0.0, "clb_ctrl": 0.0, "clb_prior": 0.0}
                for name, p in self.named_parameters():
                    if p.grad is None:
                        continue
                    g2 = float(p.grad.detach().float().square().sum())
                    if "residual_maps" in name:
                        buckets["clb_ctrl" if name.endswith((".W_enc", ".W_2", ".W_geo")) else "clb_prior"] += g2
                    elif ".attn." in name or "value_embeds" in name:
                        buckets["attn"] += g2
                    elif ".mlp." in name:
                        buckets["mlp"] += g2
                probes = {f"s{s}": self.residual_maps[s]._diag_buf for s in self._probe_subs
                          if self.residual_maps[s]._diag_buf is not None}
                print(json.dumps({"event": "bf_diag", "step": int(step),
                                  "gn": {k: round(math.sqrt(v), 5) for k, v in buckets.items()},
                                  "probes": probes}, separators=(",", ":")), flush=True)
                for m in self.residual_maps:
                    m._diag_buf = None
        nxt = step + 1
        self._diag_armed = (nxt == 1) or (nxt % self._diag_every == 0)


model = CleanCLBV23UniModel


@torch.no_grad()
def init(lm) -> None:
    for m in lm.residual_maps:
        m.reset_parameters()


def check_core(config) -> None:
    raw_opts = getattr(config, "options", None)
    opts_dict = dict(raw_opts) if isinstance(raw_opts, (dict, tuple, list)) else {}
    if "channel_rc" in opts_dict:
        raise ValueError("channel_rc was deleted in canonical Clean-CLB v23 (scalar [R, G, 4] R_c_next only)")
    rank_h = _opt(config, "rank_h", 26)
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
    if config.window_pattern != "L":
        raise ValueError("clean_clb_v23_uni (dense) retains full causal attention")
