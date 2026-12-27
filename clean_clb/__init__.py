"""Clean Closed-Loop Butterfly Residual (Clean-CLB).

Pure Markovian, Zero-x0, 4-Equation Closed-Loop Working Memory with Pure-Rational State Dynamics & Invariants:
  1. Multi-Stream Readout (0 x0, 1-Role Strict Drop-In or 3-Role Q/K/V):
       u_l^{(r)} = sum_i (R_{c,l,i}^{(r)} + dr_{l,i}^{(r)}) * X_{l,i},   Y_l = F_l(RMSNorm(u_l))
  2. Cross-Group Dual-Order Closed-Loop Controller f(X_l, Y_l):
       z_l = W_u u_bar_l + W_y RMSNorm(Y_l) [+ W_phi vec(phi(X_l, Y_l))]
       (t_l, u_{gamma,l}, w_l, dr_{l+1}) = p_{0,l} + C_sem(z_l) + W_geo * phi(X_l, Y_l)
       - p_{0,l} = [t_0=0, u_0=0, w_0=1 +/- 0.03] (scalar write prior; zero W_c bloat)
       - phi:   2nd-order intra-group Inverse-Cayley invariants in [-1, 1]:
                m_i = <xh_i, y_hat>/Dh, r_cay_i = (E_i-1)/(E_i+1), g_ij (S=4) or c_i (S=8), f14, f15
  3. Bounded Orthogonal Cayley + Asymmetric C^2 Zero-Curvature Rational Carry (zero sin/cos/exp/log/tanh):
       X_{l+1} = diag(gamma(u_{gamma,l})) * B_Cayley(t_l) * X_l + w_l * Y_l
       gamma(u) = 1 + c(u) * u / sqrt(c(u)^2 + u^2),  c(u) = c_+ (u>=0) else c_-
       (tight depth-capped c_+ prevents norm runaway; unclamped c_- preserves 1-step deep erasure at 100+L)
  4. Exact Analytical Reversible Inversion (FP32 backward scratch buffers):
       X_l = B_Cayley(-t_l) * diag(gamma(u_{gamma,l})^{-1}) * (X_{l+1} - w_l * Y_l)
"""
from __future__ import annotations

import json
import math
import os
from typing import Optional

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor
from torch.utils.checkpoint import checkpoint as grad_checkpoint

try:
    from nanochat.flash_attention import flash_attn
    from nexttransformer.models import backbone
    from nexttransformer.models.lm import ReferenceLM
    _HAS_NEXTTRANSFORMER = True
except Exception:
    flash_attn = None
    backbone = None
    ReferenceLM = nn.Module
    _HAS_NEXTTRANSFORMER = False
try:
    from nexttransformer.runtime.speedups import patches as _speedup_patches
except Exception:
    _speedup_patches = None

from .kernels_s2 import (
    ReversibleCLBS2Box,
    ref_clb_s2_step,
    triton_clb_s2_direct_step,
    triton_clb_s2_seed,
    triton_clb_s2_step,
)
from .kernels_s4 import (
    ReversibleCLBS4Box,
    can_use_clb_triton,
    carry_gamma_ref,
    fast_inv_rms_y,
    fast_rms_norm_y,
    ref_clb_s4_step,
    silu_rmsnorm,
    triton_clb_direct_seed_generic,
    triton_clb_s4_direct_seed,
    triton_clb_s4_direct_step,
    triton_clb_s4_seed,
    triton_clb_s4_step,
)
from .kernels_s8 import (
    ReversibleCLBS8Box,
    ref_clb_s8_feat26,
    ref_clb_s8_step,
    triton_clb_s8_direct_feat26,
    triton_clb_s8_direct_seed,
    triton_clb_s8_direct_step,
    triton_clb_s8_feat26,
    triton_clb_s8_rev_step,
    triton_clb_s8_seed,
)

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _speedups_active() -> bool:
    return _speedup_patches is not None and getattr(backbone.norm, "__name__", "") == "fast_norm"


def _opt(config, key: str, default):
    opts = getattr(config, "options", None)
    if isinstance(opts, dict) and key in opts:
        return opts[key]
    try:
        val = config.option(key)
        return default if val is None else val
    except Exception:
        return default


def _gauss_zerosum_(param: torch.Tensor, center: float, std: float, stream_dim: int = -2) -> None:
    acc_dt = torch.float64 if param.dtype == torch.float64 else torch.float32
    eta = torch.randn_like(param, dtype=acc_dt) * std
    eta = eta - eta.mean(dim=stream_dim, keepdim=True)
    param.copy_((center + eta).to(param.dtype))


class CleanCLBSeedHead(nn.Module):
    """Layer-0 readout head."""

    def __init__(self, width: int, groups: int, streams: int, attn_roles: int, read_mode: str):
        super().__init__()
        self.groups = int(groups)
        self.streams = int(streams)
        self.dh = int(width) // self.groups
        self.attn_roles = int(attn_roles)
        self.scalar_read = (read_mode == "scalar")

        d_last = 1 if self.scalar_read else self.dh
        self.R_c0 = nn.Parameter(torch.empty(self.attn_roles, self.groups, self.streams, d_last))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.R_c0.device.type == "meta":
            return
        _gauss_zerosum_(self.R_c0, center=1.0 / self.streams, std=0.02, stream_dim=-2)

    def rc_full(self) -> torch.Tensor:
        if self.scalar_read:
            return self.R_c0.expand(self.attn_roles, self.groups, self.streams, self.dh).contiguous()
        return self.R_c0


class CleanCLBSublayer(nn.Module):
    """Single pure-Markovian Clean-CLB transition + next-sublayer readout (100% PP-local, zero x0)."""

    def __init__(
        self,
        width: int,
        groups: int,
        streams: int,
        n_roles_out: int,
        read_mode: str,
        rank_h: int,
        ctrl_act: str,
        use_geo: bool,
        use_wphi: bool,
        use_y_fb: bool,
        sublayer_idx: int,
        upcycle_init: bool = False,
    ):
        super().__init__()
        self.width = int(width)
        self.groups = int(groups)
        self.streams = int(streams)
        self.dh = self.width // self.groups
        self.n_roles_out = int(n_roles_out)
        self.scalar_read = (read_mode == "scalar")
        self.rank_h = int(rank_h)
        self.ctrl_act = str(ctrl_act)
        self.use_geo = bool(use_geo)
        self.use_wphi = bool(use_wphi)
        self.use_y_fb = bool(use_y_fb)
        self.reverse_bf = (int(sublayer_idx) % 2 == 1)
        self.upcycle_init = bool(upcycle_init)

        self.n_wings = 1 if self.streams == 2 else (6 if self.streams == 4 else 12)
        self.p0_dim = self.n_wings + 2 * self.streams      # [t_0, u_0, w_0]
        self.c_dim = self.p0_dim + self.streams * self.n_roles_out
        self.f_dim = 7 if self.streams == 2 else (16 if self.streams == 4 else 26)
        self.phi_in_dim = self.groups * self.f_dim

        # 1. Static transition prior p_0 = [t_0=0, u_0=0, w_0=1+/-0.03]
        self.p_0 = nn.Parameter(torch.empty(self.groups, self.p0_dim))
        # 2. Next-sublayer readout basis R_c_next
        r_last = 1 if self.scalar_read else self.dh
        self.R_c_next = nn.Parameter(torch.empty(self.n_roles_out, self.groups, self.streams, r_last))
        # 3. 2nd-order intra-group collision skip W_geo * phi(X, Y)
        if self.use_geo:
            self.W_geo = nn.Parameter(torch.empty(self.groups, self.f_dim, self.c_dim))
        else:
            self.register_parameter("W_geo", None)
        # 4. 1st-order cross-group semantic & state controller C_sem(u_bar, RMSNorm(Y), vec(phi))
        if self.rank_h > 0:
            self.W_u = nn.Parameter(torch.empty(self.rank_h, self.width))
            if self.use_y_fb:
                self.W_y = nn.Parameter(torch.empty(self.rank_h, self.width))
            else:
                self.register_parameter("W_y", None)
            if self.use_wphi:
                self.W_phi = nn.Parameter(torch.empty(self.rank_h, self.phi_in_dim))
            else:
                self.register_parameter("W_phi", None)
            self.W_2 = nn.Parameter(torch.empty(self.groups * self.c_dim, self.rank_h))
        else:
            for name in ("W_u", "W_y", "W_phi", "W_2"):
                self.register_parameter(name, None)

        self._diag_buf: dict[str, float] | None = None

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.p_0.device.type == "meta":
            return
        self.p_0.zero_()
        w0 = self.p_0[:, self.n_wings + self.streams :]
        if self.upcycle_init:
            # Exact Step-0 loss identity for pretrained Dense/MoE upcycling:
            # w_0 = 1.0 identically (zero cross-term sum(eta_r * eta_w)) while zero-sum R_c
            # (std=0.02) breaks stream symmetry on Backward Step 1 (avoiding dL/dt = 0 saddle).
            w0.fill_(1.0)
        else:
            _gauss_zerosum_(w0, center=1.0, std=0.03, stream_dim=-1)
        _gauss_zerosum_(self.R_c_next, center=1.0 / self.streams, std=0.02, stream_dim=-2)
        if self.W_geo is not None:
            self.W_geo.zero_()
        if self.W_u is not None:
            fan_mult = 1.0 + (1.0 if self.W_y is not None else 0.0) + (1.0 if self.W_phi is not None else 0.0)
            nn.init.normal_(self.W_u, std=(fan_mult * self.width) ** -0.5)
            if self.W_y is not None:
                nn.init.normal_(self.W_y, std=(fan_mult * self.width) ** -0.5)
            if self.W_phi is not None:
                nn.init.normal_(self.W_phi, std=(fan_mult * self.phi_in_dim) ** -0.5)
            self.W_2.zero_()

    def rc_full(self) -> torch.Tensor:
        if self.scalar_read:
            return self.R_c_next.expand(self.n_roles_out, self.groups, self.streams, self.dh).contiguous()
        return self.R_c_next

    def build_ctrl_sem(
        self,
        u_bar: torch.Tensor,
        y: torch.Tensor,
        phi_flat: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.W_u is None:
            return None
        B, T, D = y.shape
        dt = y.dtype
        u_in = u_bar if u_bar.dtype == dt else u_bar.to(dt)
        wu = self.W_u if self.W_u.dtype == dt else self.W_u.to(dt)
        z = F.linear(u_in, wu)
        if self.W_y is not None:
            wy = self.W_y if self.W_y.dtype == dt else self.W_y.to(dt)
            if dt in (torch.bfloat16, torch.float32):
                # Linearity of RMSNorm (no affine weight): (y / RMS(y)) @ W_y^T == (y @ W_y^T) / RMS(y).
                # Avoids materializing & rereading a full [B, T, D] normalized y tensor (saves 67 MB/block @ 8B).
                inv_y = fast_inv_rms_y(y, eps=1e-6).to(dt)
                z = z + F.linear(y, wy) * inv_y
            else:
                y_norm = fast_rms_norm_y(y, eps=1e-6).to(dt)
                z = torch.addmm(z.reshape(-1, self.rank_h), y_norm.reshape(-1, D), wy.t()).view(B, T, self.rank_h)
        if self.W_phi is not None and phi_flat is not None:
            wp = self.W_phi if self.W_phi.dtype == dt else self.W_phi.to(dt)
            pf = phi_flat if phi_flat.dtype == dt else phi_flat.to(dt)
            z = torch.addmm(z.reshape(-1, self.rank_h), pf.reshape(-1, self.phi_in_dim), wp.t()).view(B, T, self.rank_h)

        inv_sqrt_r = self.rank_h ** -0.5
        if self.ctrl_act == "silu_rmsnorm":
            h = silu_rmsnorm(z, eps=1e-6, scale=inv_sqrt_r)
        else:
            h = z * inv_sqrt_r
        w2 = self.W_2 if self.W_2.dtype == h.dtype else self.W_2.to(h.dtype)
        return F.linear(h, w2).view(B, T, self.groups, self.c_dim)


class CleanCLBModel(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        attn_roles = int(config.option("attn_roles"))
        read_mode = str(config.option("read_mode"))
        rank_h = int(config.option("rank_h"))
        ctrl_act = str(config.option("ctrl_act"))
        use_geo = bool(config.option("use_geo"))
        use_wphi = bool(config.option("use_wphi"))
        use_y_fb = bool(config.option("use_y_fb"))
        use_rot = bool(config.option("use_rot"))
        eps_req = float(config.option("eps_gamma"))
        eps_neg_req = float(config.option("eps_neg"))
        anchor_every = int(config.option("anchor_every"))
        save_x_in = bool(_opt(config, "save_x_in", False)) or (os.environ.get("CLB_SAVE_X_IN", "0") == "1")
        upcycle_init = bool(_opt(config, "upcycle_init", False)) or (os.environ.get("CLB_UPCYCLE_INIT", "0") == "1")
        block_stride = int(_opt(config, "block_stride", int(os.environ.get("CLB_BLOCK_STRIDE", "1"))))

        L = float(max(1, config.n_layer))
        # Depth-cap ONLY positive carry eps_pos to prevent multi-layer exponential norm runaway;
        # keep negative erasure eps_neg unclamped so 1-step slot erasure stays sharp at 100+L (1T scale).
        self.eps_pos = min(eps_req, 9.0 / L) if eps_req > 0.0 else 0.0
        self.eps_neg = eps_neg_req if eps_neg_req > 0.0 else self.eps_pos
        self.bf_streams = streams
        self.bf_groups = groups
        self.bf_dh = config.width // groups
        self.attn_roles = attn_roles
        self.use_y_fb = use_y_fb
        self.use_rot = use_rot
        self.anchor_every = max(1, anchor_every)
        self.save_x_in = save_x_in
        self.upcycle_init = upcycle_init
        self.block_stride = block_stride
        self.n_sub = config.n_layer if block_stride == 2 else (2 * config.n_layer)

        seed_head = CleanCLBSeedHead(
            width=config.width, groups=groups, streams=streams,
            attn_roles=attn_roles, read_mode=read_mode,
        )
        sublayers = []
        for s in range(self.n_sub):
            if block_stride == 2:
                next_is_attn = (s + 1 < self.n_sub)
            else:
                next_is_attn = (s % 2 == 1) and (s + 1 < self.n_sub)
            n_roles_out = attn_roles if next_is_attn else 1
            sublayers.append(
                CleanCLBSublayer(
                    width=config.width, groups=groups, streams=streams,
                    n_roles_out=n_roles_out, read_mode=read_mode, rank_h=rank_h,
                    ctrl_act=ctrl_act, use_geo=use_geo, use_wphi=use_wphi,
                    use_y_fb=use_y_fb, sublayer_idx=s, upcycle_init=upcycle_init,
                )
            )
        self.residual_maps = nn.ModuleList([seed_head, *sublayers])

        self._diag_enabled = os.environ.get("BF_DIAG", "0") == "1"
        self._diag_every = int(os.environ.get("BF_DIAG_EVERY", "25"))
        self._diag_armed = False
        self._probe_subs = {min(4, self.n_sub - 1), self.n_sub // 2, self.n_sub - 1}

    def set_step(self, step: int) -> None:
        super().set_step(step)
        if not self._diag_enabled:
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        if step == 1 or (step > 0 and step % self._diag_every == 0):
            with torch.no_grad():
                buckets = {"attn": 0.0, "mlp": 0.0, "resid_op": 0.0, "router": 0.0}
                for name, p in self.named_parameters():
                    if p.grad is None:
                        continue
                    g2 = float(p.grad.detach().float().square().sum().item())
                    if "residual_maps" in name:
                        buckets["router" if name.endswith((".W_geo", ".W_2")) else "resid_op"] += g2
                    elif ".attn." in name or "value_embeds" in name:
                        buckets["attn"] += g2
                    elif ".mlp." in name:
                        buckets["mlp"] += g2
                probes = {
                    f"s{s}": self.residual_maps[1 + s]._diag_buf
                    for s in sorted(self._probe_subs)
                    if self.residual_maps[1 + s]._diag_buf is not None
                }
                print(
                    json.dumps(
                        {"event": "bf_diag", "step": int(step), "gn": {k: round(math.sqrt(v), 5) for k, v in buckets.items()}, "probes": probes},
                        separators=(",", ":"),
                    ),
                    flush=True,
                )
                for m in self.residual_maps[1:]:
                    m._diag_buf = None
        nxt = step + 1
        self._diag_armed = (nxt == 1) or (nxt % self._diag_every == 0)

    @torch.no_grad()
    def _record_probe_tensor(self, rm: CleanCLBSublayer, X_new: torch.Tensor) -> None:
        G, S, Dh = self.bf_groups, self.bf_streams, self.bf_dh
        Xs = X_new[:, ::8].detach().float().permute(0, 1, 3, 2, 4).reshape(-1, S, G * Dh)[:64]
        Xn = F.normalize(Xs, dim=-1)
        sim = torch.matmul(Xn, Xn.transpose(-1, -2))
        mask = ~torch.eye(S, dtype=torch.bool, device=sim.device)
        cos_ij = float(sim[:, mask].mean().item())
        gram = torch.matmul(Xs, Xs.transpose(-1, -2))
        eig = torch.linalg.eigvalsh(gram).clamp_min(1e-12)
        pe = eig / eig.sum(dim=-1, keepdim=True)
        erank = float((-(pe * pe.log()).sum(dim=-1)).exp().mean().item())
        X_sub = X_new[:, ::8].detach().float()
        x_bar = X_sub.mean(dim=-2)
        sig_xb = float(x_bar.square().mean().item())
        dx_r = float((X_sub - x_bar.unsqueeze(-2)).square().mean().item() / max(1e-8, sig_xb))
        p0 = rm.p_0.detach().float()
        deg0 = float((2.0 * torch.atan((0.5 * p0[:, :rm.n_wings]).abs()) * (180.0 / math.pi)).mean().item()) if self.use_rot else 0.0
        gam0 = carry_gamma_ref(p0[:, rm.n_wings : rm.n_wings + S], self.eps_pos, self.eps_neg)
        rm._diag_buf = {
            "cos": round(cos_ij, 4),
            "erank": round(erank, 3),
            "rms": round(float(Xs.square().mean().sqrt().item()), 3),
            "dx_r": round(dx_r, 4),
            "max_r": round(float(X_sub.abs().max().item()) / max(1e-6, math.sqrt(sig_xb)), 2),
            "t0_deg": round(deg0, 2),
            "g0_p50": round(float(gam0.median().item()), 3),
            "wgeo": round(float(rm.W_geo.detach().float().square().mean().sqrt().item()), 4) if rm.W_geo is not None else 0.0,
        }

    def _attention_branch_with_ubar(self, u_attn, idx, physical):
        c = self.config
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        u_normed = backbone.norm(u_attn)

        if self.attn_roles == 1:
            T = u_normed.shape[1]
            cos_sin = (self.cos[:, :T], self.sin[:, :T])
            ve_in = ve.to(u_normed.dtype) if ve is not None else None
            y = attn(u_normed, ve_in, cos_sin, window, None)
            self._record(
                "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
            )
            return y, u_normed

        _, B, T, _ = u_normed.shape
        xq, xk, xv = u_normed[0], u_normed[1], u_normed[2]
        u_bar = u_normed.mean(dim=0)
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
        self._record(
            "block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
            sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method,
        )
        return y, u_bar

    def _unpack_u(self, u_tensor: torch.Tensor, n_roles: int, B: int, T: int, D: int):
        if n_roles == 1:
            return u_tensor[0].reshape(B, T, D)
        return u_tensor.reshape(n_roles, B, T, D)

    def _run_branch(self, u_cur, idx, s: int):
        if self.block_stride == 2:
            # Block-level strided Clean-CLB (1 residual op per Transformer block -> 50% fewer kernel ops):
            # Attention uses standard additive residual mid-block; Clean-CLB wraps y_block = y_attn + y_mlp.
            y_attn, u_bar = self._attention_branch_with_ubar(u_cur, idx, s)
            u_base = u_cur.mean(dim=0) if self.attn_roles > 1 else u_cur
            h_mid = u_base + y_attn
            y_mlp = self.transformer.h[s].mlp(backbone.norm(h_mid))
            return y_attn + y_mlp, u_bar
        if s % 2 == 0:
            return self._attention_branch_with_ubar(u_cur, idx, s // 2)
        u_bar = backbone.norm(u_cur)
        return self.transformer.h[s // 2].mlp(u_bar), u_bar

    def _ordinary_hidden(self, idx):
        x0 = self._embed_reference(idx)
        B, T, D = x0.shape
        G, S, Dh = self.bf_groups, self.bf_streams, self.bf_dh
        seed_head: CleanCLBSeedHead = self.residual_maps[0]
        sublayers = self.residual_maps[1:]
        n_sub = len(sublayers)
        capture = self._diag_armed and self.training and torch.is_grad_enabled() and x0.is_cuda

        # ---- Fast Path 0: S=2 1-Warp Fused Triton Engine (4x less state HBM than S=8) ----
        if S == 2 and can_use_clb_triton(x0, Dh, S, direct=self.save_x_in):
            if self.save_x_in:
                xh, sc, u_cur_t = triton_clb_direct_seed_generic(x0, seed_head.rc_full(), G, 2)
                u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
                for s in range(n_sub):
                    rm: CleanCLBSublayer = sublayers[s]
                    y, u_bar = self._run_branch(u_cur, idx, s)
                    ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                    xh, sc, u_next_t = triton_clb_s2_direct_step(
                        xh, sc, y.view(B, T, G, Dh),
                        rm.p_0, rm.rc_full(), rm.W_geo, ctrl_sem,
                        self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot,
                    )
                    if capture and s in self._probe_subs:
                        self._record_probe_tensor(rm, xh.float() * sc.unsqueeze(-1).unsqueeze(-1))
                    u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                    self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
                return u_cur, None
            box = ReversibleCLBS2Box()
            u_cur_t, tok = triton_clb_s2_seed(x0, seed_head.rc_full(), G, box)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: CleanCLBSublayer = sublayers[s]
                y, u_bar = self._run_branch(u_cur, idx, s)
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_clb_s2_step(
                    tok, y.view(B, T, G, Dh),
                    rm.p_0, rm.rc_full(), rm.W_geo, ctrl_sem,
                    box, is_anchor, self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot,
                )
                if capture and s in self._probe_subs:
                    self._record_probe_tensor(rm, box.x_hat.float() * box.scale.unsqueeze(-1).unsqueeze(-1))
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # ---- Fast Path A: S=4 1-Warp Fused Triton Engine (Reversible OR Stateless Direct) ----
        if S == 4 and can_use_clb_triton(x0, Dh, S, direct=self.save_x_in):
            if self.save_x_in:
                xh, sc, u_cur_t = triton_clb_s4_direct_seed(x0, seed_head.rc_full(), G)
                u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
                for s in range(n_sub):
                    rm: CleanCLBSublayer = sublayers[s]
                    y, u_bar = self._run_branch(u_cur, idx, s)
                    ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                    xh, sc, u_next_t = triton_clb_s4_direct_step(
                        xh, sc, y.view(B, T, G, Dh),
                        rm.p_0, rm.rc_full(), rm.W_geo, ctrl_sem,
                        self.eps_pos, self.eps_neg,
                        rm.reverse_bf, self.use_y_fb, self.use_rot,
                    )
                    if capture and s in self._probe_subs:
                        self._record_probe_tensor(rm, xh.float() * sc.unsqueeze(-1).unsqueeze(-1))
                    u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                    self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
                return u_cur, None
            box = ReversibleCLBS4Box()
            u_cur_t, tok = triton_clb_s4_seed(x0, seed_head.rc_full(), G, box)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: CleanCLBSublayer = sublayers[s]
                y, u_bar = self._run_branch(u_cur, idx, s)
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_clb_s4_step(
                    tok, y.view(B, T, G, Dh),
                    rm.p_0, rm.rc_full(), rm.W_geo, ctrl_sem,
                    box, is_anchor, self.eps_pos, self.eps_neg,
                    rm.reverse_bf, self.use_y_fb, self.use_rot,
                )
                if capture and s in self._probe_subs:
                    self._record_probe_tensor(rm, box.x_hat.float() * box.scale.unsqueeze(-1).unsqueeze(-1))
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # ---- Fast Path B: S=8 1-Warp Triton Engine (Reversible OR Stateless Direct for GB300/MoE) ----
        if S == 8 and can_use_clb_triton(x0, Dh, S, direct=self.save_x_in):
            if self.save_x_in:
                xh, sc, u_cur_t = triton_clb_s8_direct_seed(x0, seed_head.rc_full(), G)
                u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
                for s in range(n_sub):
                    rm: CleanCLBSublayer = sublayers[s]
                    y, u_bar = self._run_branch(u_cur, idx, s)
                    yg = y.view(B, T, G, Dh)
                    need_geo = rm.W_geo is not None
                    need_flat = rm.W_phi is not None
                    if need_geo or need_flat:
                        f26_g, phi_flat = triton_clb_s8_direct_feat26(
                            xh, sc, yg, self.use_y_fb, need_geo, need_flat,
                        )
                        ctrl_geo_g = torch.bmm(f26_g, rm.W_geo.to(y.dtype)) if need_geo else None
                    else:
                        phi_flat = None
                        ctrl_geo_g = None
                    ctrl_sem = rm.build_ctrl_sem(u_bar, y, phi_flat)
                    xh, sc, u_next_t = triton_clb_s8_direct_step(
                        xh, sc, yg, rm.p_0, rm.rc_full(), ctrl_sem, ctrl_geo_g,
                        self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_rot,
                    )
                    if capture and s in self._probe_subs:
                        self._record_probe_tensor(rm, xh.float() * sc.unsqueeze(-1).unsqueeze(-1))
                    u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                    self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
                return u_cur, None
            box = ReversibleCLBS8Box()
            u_cur_t, tok = triton_clb_s8_seed(x0, seed_head.rc_full(), G, box)
            u_cur = self._unpack_u(u_cur_t, self.attn_roles, B, T, D)
            for s in range(n_sub):
                rm: CleanCLBSublayer = sublayers[s]
                y, u_bar = self._run_branch(u_cur, idx, s)
                yg = y.view(B, T, G, Dh)
                need_geo = rm.W_geo is not None
                need_flat = rm.W_phi is not None
                if need_geo or need_flat:
                    f26_g, phi_flat, tok_mid = triton_clb_s8_feat26(
                        tok, yg, box, self.use_y_fb, need_geo, need_flat,
                    )
                    ctrl_geo_g = torch.bmm(f26_g, rm.W_geo.to(y.dtype)) if need_geo else None
                else:
                    tok_mid = tok
                    phi_flat = None
                    ctrl_geo_g = None
                ctrl_sem = rm.build_ctrl_sem(u_bar, y, phi_flat)
                is_anchor = (s == n_sub - 1) or ((s + 1) % self.anchor_every == 0)
                u_next_t, tok = triton_clb_s8_rev_step(
                    tok_mid, yg, rm.p_0, rm.rc_full(), ctrl_sem, ctrl_geo_g,
                    box, is_anchor, self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_rot,
                )
                if capture and s in self._probe_subs:
                    self._record_probe_tensor(rm, box.x_hat.float() * box.scale.unsqueeze(-1).unsqueeze(-1))
                u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
                self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
            if not torch.is_grad_enabled():
                box.clear()
            return u_cur, None

        # ---- Exact Reference & G=1 Vectorized Path (checkpointed on CUDA training to save VRAM) ----
        use_ckpt = (
            self.training
            and torch.is_grad_enabled()
            and x0.is_cuda
            and not isinstance(x0, FakeTensor)
            and _len_torch_dispatch_stack() == 0
            and os.environ.get("CLB_TRITON", "1") != "0"
        )
        acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
        x0g_ref = x0.view(B, T, G, Dh)
        X = x0g_ref.unsqueeze(3).expand(B, T, G, S, Dh).to(acc_dt)
        rc0f = seed_head.R_c0.to(acc_dt)
        u0_list = [(rc0f[ri].sum(dim=-2)[None, None, :, :] * x0g_ref.to(acc_dt)).to(x0.dtype) for ri in range(self.attn_roles)]
        u_cur = self._unpack_u(torch.stack(u0_list, dim=0), self.attn_roles, B, T, D)

        for s in range(n_sub):
            rm = sublayers[s]
            y, u_bar = self._run_branch(u_cur, idx, s)
            yg = y.view(B, T, G, Dh)

            if S == 2:
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                if use_ckpt:
                    def _step2(X_i, y_i, cs_i, _rm=rm):
                        return ref_clb_s2_step(
                            X_i, y_i, _rm.p_0, _rm.R_c_next, _rm.W_geo, cs_i,
                            self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot,
                        )
                    if ctrl_sem is not None:
                        X, u_next_t = grad_checkpoint(_step2, X, yg, ctrl_sem, use_reentrant=False)
                    else:
                        X, u_next_t = grad_checkpoint(lambda a, b: _step2(a, b, None), X, yg, use_reentrant=False)
                else:
                    X, u_next_t = ref_clb_s2_step(
                        X, yg, rm.p_0, rm.R_c_next, rm.W_geo, ctrl_sem,
                        self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot,
                    )
            elif S == 4:
                ctrl_sem = rm.build_ctrl_sem(u_bar, y)
                if use_ckpt:
                    def _step4(X_i, y_i, cs_i, _rm=rm):
                        return ref_clb_s4_step(
                            X_i, y_i, _rm.p_0, _rm.R_c_next, _rm.W_geo, cs_i,
                            self.eps_pos, self.eps_neg,
                            _rm.reverse_bf, self.use_y_fb, self.use_rot,
                        )
                    if ctrl_sem is not None:
                        X, u_next_t = grad_checkpoint(_step4, X, yg, ctrl_sem, use_reentrant=False)
                    else:
                        X, u_next_t = grad_checkpoint(lambda a, b: _step4(a, b, None), X, yg, use_reentrant=False)
                else:
                    X, u_next_t = ref_clb_s4_step(
                        X, yg, rm.p_0, rm.R_c_next, rm.W_geo, ctrl_sem,
                        self.eps_pos, self.eps_neg,
                        rm.reverse_bf, self.use_y_fb, self.use_rot,
                    )
            else:
                def _step8(X_i, u_b_i, y_i, _rm=rm):
                    need_f26 = (_rm.W_geo is not None) or (_rm.W_phi is not None)
                    f26_i = ref_clb_s8_feat26(X_i, y_i, self.use_y_fb) if need_f26 else None
                    phi_flat = f26_i.to(y_i.dtype).reshape(B, T, G * 26) if (_rm.W_phi is not None and f26_i is not None) else None
                    cs_i = _rm.build_ctrl_sem(u_b_i, y_i.reshape(B, T, D), phi_flat)
                    cg_i = torch.einsum("btgf,gfc->btgc", f26_i.to(y_i.dtype), _rm.W_geo.to(y_i.dtype)) if (_rm.W_geo is not None and f26_i is not None) else None
                    ctrl_i = cg_i if cs_i is None else (cs_i if cg_i is None else (cs_i + cg_i))
                    return ref_clb_s8_step(
                        X_i, y_i, _rm.p_0, _rm.R_c_next, ctrl_i,
                        self.eps_pos, self.eps_neg, _rm.reverse_bf, self.use_rot,
                    )
                if use_ckpt:
                    X, u_next_t = grad_checkpoint(_step8, X, u_bar, yg, use_reentrant=False)
                else:
                    X, u_next_t = _step8(X, u_bar, yg)

            if capture and s in self._probe_subs:
                self._record_probe_tensor(rm, X)
            u_cur = self._unpack_u(u_next_t, rm.n_roles_out, B, T, D)
            self._record("residual_map", sublayer=s, streams=S, tokens=idx.numel())
        return u_cur, None


model = CleanCLBModel


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()


def check(config):
    streams = int(config.option("streams"))
    if streams not in (2, 4, 8):
        raise ValueError("clean_clb requires streams in {2, 4, 8}")
    if int(config.option("attn_roles")) not in (1, 3):
        raise ValueError("clean_clb requires attn_roles in {1, 3}")
    if str(config.option("read_mode")) not in ("channel", "scalar"):
        raise ValueError("clean_clb requires read_mode in {'channel', 'scalar'}")
    if str(config.option("ctrl_act")) not in ("silu_rmsnorm", "linear"):
        raise ValueError("clean_clb requires ctrl_act in {'silu_rmsnorm', 'linear'}")
    if bool(config.option("use_wphi")) and streams != 8:
        raise ValueError("use_wphi is supported on streams=8")
    if int(_opt(config, "block_stride", 1)) not in (1, 2):
        raise ValueError("clean_clb requires block_stride in {1, 2}")
    if config.width % int(config.option("groups")) != 0:
        raise ValueError("groups must divide width")
    if float(config.option("eps_gamma")) < 0.0 or float(config.option("eps_gamma")) >= 0.50:
        raise ValueError("eps_gamma must be in [0.0, 0.50)")
    if float(config.option("eps_neg")) < 0.0 or float(config.option("eps_neg")) >= 0.90:
        raise ValueError("eps_neg must be in [0.0, 0.90)")
    if config.window_pattern != "L":
        raise ValueError("clean_clb retains full causal attention")
