"""Framework-Agnostic Drop-In Clean-CLB Wrappers for TorchTitan / FSDP2 / MoE / HuggingFace Upcycling.

Zero external dependencies beyond PyTorch + Triton. Designed for `torch.compile(fullgraph=True)`
on 8B FP8 Dense and sparse MoE backbones (stateless `save_x_in=True` via `torch.library.custom_op`).

Quick 5-Line Integration Example (Block-Strided `block_stride=2`, `1-Role`, `torch.compile`-safe):
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep, split_clean_clb_param_groups

    seed = CleanCLBSeed(width=D, streams=4, dh=64, attn_roles=1)
    steps = nn.ModuleList([
        CleanCLBStep(width=D, n_layer=L, layer_idx=i, streams=4, dh=64,
                     n_roles_out=1, rank_h=64, use_wphi=False, upcycle_init=False)
        for i in range(L)
    ])

    # Inside forward (compiles with ZERO graph breaks under torch.compile(fullgraph=True)!):
    xh, sc, u = seed(x0)
    for i, block in enumerate(blocks):
        u_norm = rms_norm(u)
        y_attn = block.attn(u_norm)
        y_mlp = block.mlp(rms_norm(u + y_attn))
        xh, sc, u = steps[i](xh, sc, y_attn + y_mlp, u_norm)
    # Final hidden state is `u` (strictly Markovian, zero x0 skip, zero PP cross-stage buffers!).

Optimizer Routing (CRITICAL for Muon / MuonH backbones):
    Zero-initialized projections (`W_2`, `W_geo`) MUST be routed to AdamW (NOT Muon/MuonH,
    whose hyperball update preserves initial Frobenius norm |W|=0!). Use
    `is_clean_clb_param(name)` or `split_clean_clb_param_groups(model, ...)`.
"""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch import nn

from . import CleanCLBSeedHead, CleanCLBSublayer
from .kernels_s2 import ref_clb_s2_step, triton_clb_s2_direct_step
from .kernels_s4 import (
    can_use_clb_triton,
    carry_gamma_ref,
    ref_clb_s4_step,
    triton_clb_direct_seed_generic,
    triton_clb_s4_direct_step,
)
from .kernels_s8 import (
    ref_clb_s8_feat26,
    ref_clb_s8_step,
    triton_clb_s8_direct_feat26,
    triton_clb_s8_direct_step,
)

_CLB_IDENTITY_SUFFIXES = (".R_c0", ".R_c_next", ".p_0")
_CLB_ROUTER_SUFFIXES = (".W_u", ".W_y", ".W_phi", ".W_2", ".W_geo")


def _unpack_u(u_t: torch.Tensor, n_roles: int, B: int, T: int, D: int) -> torch.Tensor:
    return u_t[0].reshape(B, T, D) if n_roles == 1 else u_t.reshape(n_roles, B, T, D)


def is_clean_clb_param(name: str) -> bool:
    """Return True if `name` belongs to Clean-CLB (must be routed to Adam/AdamW, never Muon/MuonH)."""
    return (
        any(name.endswith(s) for s in _CLB_IDENTITY_SUFFIXES)
        or any(name.endswith(s) for s in _CLB_ROUTER_SUFFIXES)
        or ".clb_" in f".{name}"
        or ".residual_maps." in f".{name}"
    )


def split_clean_clb_param_groups(
    named_parameters: Iterable[tuple[str, nn.Parameter]],
    lr: float,
    router_lr_mult: float = 1.0,
    router_wd: float = 0.01,
) -> tuple[list[dict], list[tuple[str, nn.Parameter]]]:
    """Separate Clean-CLB parameters into recommended AdamW groups + remaining backbone params.

    - Identity-anchored params (`R_c0`, `R_c_next`, `p_0`): `weight_decay = 0.0`, `lr = lr * router_lr_mult`.
    - Router 2D projections (`W_u`, `W_y`, `W_phi`, `W_2`, `W_geo`): `weight_decay = router_wd`,
      `lr = lr * router_lr_mult` (use `router_lr_mult = 3.0` + 50-step warmup for pretrained upcycling).
    Returns `(clb_adam_groups, backbone_named_params)`.
    """
    id_params, router_params, backbone_params = [], [], []
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        if any(name.endswith(s) for s in _CLB_IDENTITY_SUFFIXES):
            id_params.append(p)
        elif any(name.endswith(s) for s in _CLB_ROUTER_SUFFIXES):
            router_params.append(p)
        else:
            backbone_params.append((name, p))
    groups = []
    if id_params:
        groups.append({"params": id_params, "lr": lr * router_lr_mult, "weight_decay": 0.0, "name": "clb_identity"})
    if router_params:
        groups.append({"params": router_params, "lr": lr * router_lr_mult, "weight_decay": router_wd, "name": "clb_router"})
    return groups, backbone_params


class CleanCLBSeed(nn.Module):
    """Drop-in Layer-0 stream initializer (stateless `torch.compile(fullgraph=True)` compatible)."""

    def __init__(
        self,
        width: int,
        streams: int = 4,
        dh: int = 64,
        attn_roles: int = 1,
        read_mode: str = "channel",
        scale_locked: bool = False,
    ):
        super().__init__()
        if streams not in (2, 4, 8):
            raise ValueError(f"streams ({streams}) must be one of (2, 4, 8)")
        if width % dh != 0:
            raise ValueError(f"width ({width}) must be divisible by dh ({dh})")
        self.width = int(width)
        self.streams = int(streams)
        self.groups = self.width // int(dh)
        self.dh = int(dh)
        self.attn_roles = int(attn_roles)
        self.scale_locked = bool(scale_locked)
        eff_read_mode = "scalar" if self.scale_locked else read_mode
        # Named `.router` so `".router." in name` auto-routes to Adam in NextTransformer/Marin MuonH!
        self.router = CleanCLBSeedHead(
            width=self.width, groups=self.groups, streams=self.streams,
            attn_roles=self.attn_roles, read_mode=eff_read_mode,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.router.reset_parameters()

    def _effective_rc0(self) -> torch.Tensor:
        if not self.scale_locked:
            return self.router.rc_full()
        rc = self.router.R_c0
        rc_sum1 = (1.0 / self.streams) + (rc - rc.mean(dim=-2, keepdim=True))
        return rc_sum1.expand(self.attn_roles, self.groups, self.streams, self.dh).contiguous()

    def forward(self, x0: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        B, T, D = x0.shape
        G, S, Dh = self.groups, self.streams, self.dh
        rc0_eff = self._effective_rc0()
        if can_use_clb_triton(x0, Dh, S, direct=True):
            xh, sc, u_t = triton_clb_direct_seed_generic(x0, rc0_eff, G, S)
            return xh, sc, _unpack_u(u_t, self.attn_roles, B, T, D)
        acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
        x0g = x0.view(B, T, G, Dh).to(acc_dt)
        X = x0g.unsqueeze(3).expand(B, T, G, S, Dh)
        rc0f = rc0_eff.to(acc_dt)
        u0_list = [(rc0f[ri].sum(dim=-2)[None, None, :, :] * x0g).to(x0.dtype) for ri in range(self.attn_roles)]
        return X, None, _unpack_u(torch.stack(u0_list, dim=0), self.attn_roles, B, T, D)


class CleanCLBStep(nn.Module):
    """Drop-in single-step Clean-CLB closed-loop transition (`torch.compile(fullgraph=True)` & FSDP2 safe).

    Can wrap either a single sublayer (`block_stride=1`) or a full Transformer block (`block_stride=2`,
    passing `y = y_attn + y_mlp` and `u_bar = rms_norm(u)`).
    """

    def __init__(
        self,
        width: int,
        n_layer: int,
        layer_idx: int,
        streams: int = 4,
        dh: int = 64,
        n_roles_out: int = 1,
        read_mode: str = "channel",
        rank_h: int = 64,
        ctrl_act: str = "silu_rmsnorm",
        use_geo: bool = True,
        use_wphi: bool = False,
        use_y_fb: bool = True,
        use_rot: bool = True,
        eps_pos: Optional[float] = None,
        eps_neg: float = 0.68,
        upcycle_init: bool = False,
        scale_locked: bool = False,
    ):
        super().__init__()
        if streams not in (2, 4, 8):
            raise ValueError(f"streams ({streams}) must be one of (2, 4, 8)")
        if width % dh != 0:
            raise ValueError(f"width ({width}) must be divisible by dh ({dh})")
        self.width = int(width)
        self.streams = int(streams)
        self.groups = self.width // int(dh)
        self.dh = int(dh)
        self.n_roles_out = int(n_roles_out)
        self.use_y_fb = bool(use_y_fb)
        self.use_rot = bool(use_rot)
        self.scale_locked = bool(scale_locked)
        eps_req = (0.06 if n_roles_out == 1 else 0.12) if eps_pos is None else float(eps_pos)
        self.eps_pos = min(eps_req, 9.0 / float(max(1, n_layer))) if eps_req > 0.0 else 0.0
        self.eps_neg = float(eps_neg) if eps_neg > 0.0 else self.eps_pos

        # Named `.router` so `".router." in name` auto-routes to Adam in MuonH!
        eff_read_mode = "scalar" if self.scale_locked else read_mode
        self.router = CleanCLBSublayer(
            width=self.width, groups=self.groups, streams=self.streams,
            n_roles_out=self.n_roles_out, read_mode=eff_read_mode,
            rank_h=rank_h, ctrl_act=ctrl_act, use_geo=use_geo,
            use_wphi=(use_wphi and self.streams == 8), use_y_fb=use_y_fb,
            sublayer_idx=layer_idx, upcycle_init=upcycle_init,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.router.reset_parameters()
        if self.scale_locked:
            # Store raw w_0 offset around 0 so carry_gamma_ref(w_raw, 0.5, 0.5) starts at exact 1.0 in (0.5, 1.5)
            with torch.no_grad():
                ws = self.router.n_wings + self.streams
                self.router.p_0[:, ws:].zero_()

    def _effective_params(self, cs: Optional[torch.Tensor]):
        rm = self.router
        if not self.scale_locked:
            return rm.p_0, rm.rc_full(), rm.W_geo, cs
        S = self.streams
        rc = rm.R_c_next
        rc_eff = ((1.0 / S) + (rc - rc.mean(dim=-2, keepdim=True))).expand(self.n_roles_out, self.groups, S, self.dh).contiguous()
        ws = rm.n_wings + S
        p0d = rm.p0_dim
        p0_eff = torch.cat((rm.p_0[:, :ws], carry_gamma_ref(rm.p_0[:, ws:p0d], 0.5, 0.5)), dim=-1)
        wg = rm.W_geo
        if wg is not None:
            dr_parts = []
            for ri in range(self.n_roles_out):
                sl = wg[:, :, p0d + ri * S : p0d + (ri + 1) * S]
                dr_parts.append(sl - sl.mean(dim=-1, keepdim=True))
            wg_eff = torch.cat((wg[:, :, :p0d], *dr_parts), dim=-1)
        else:
            wg_eff = None
        if cs is not None:
            dr_parts = []
            for ri in range(self.n_roles_out):
                sl = cs[..., p0d + ri * S : p0d + (ri + 1) * S]
                dr_parts.append(sl - sl.mean(dim=-1, keepdim=True))
            cs_eff = torch.cat((cs[..., :p0d], *dr_parts), dim=-1)
        else:
            cs_eff = None
        return p0_eff, rc_eff, wg_eff, cs_eff

    def forward(
        self,
        xh: torch.Tensor,
        sc: Optional[torch.Tensor],
        y: torch.Tensor,
        u_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        B, T, D = y.shape
        G, S, Dh = self.groups, self.streams, self.dh
        rm = self.router
        yg = y.view(B, T, G, Dh)

        if sc is not None and can_use_clb_triton(y, Dh, S, direct=True):
            if S == 2:
                cs_raw = rm.build_ctrl_sem(u_bar, y)
                p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
                xh, sc, u_t = triton_clb_s2_direct_step(
                    xh, sc, yg, p0_e, rc_e, wg_e, cs_e,
                    self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot,
                )
            elif S == 4:
                cs_raw = rm.build_ctrl_sem(u_bar, y)
                p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
                xh, sc, u_t = triton_clb_s4_direct_step(
                    xh, sc, yg, p0_e, rc_e, wg_e, cs_e,
                    self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_y_fb, self.use_rot,
                )
            else:
                need_geo = rm.W_geo is not None
                need_flat = rm.W_phi is not None
                if need_geo or need_flat:
                    f26_g, phi_flat = triton_clb_s8_direct_feat26(xh, sc, yg, self.use_y_fb, need_geo, need_flat)
                else:
                    f26_g, phi_flat = None, None
                cs_raw = rm.build_ctrl_sem(u_bar, y, phi_flat)
                p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
                cg = torch.bmm(f26_g, wg_e.to(y.dtype)) if (need_geo and f26_g is not None) else None
                xh, sc, u_t = triton_clb_s8_direct_step(
                    xh, sc, yg, p0_e, rc_e, cs_e, cg,
                    self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_rot,
                )
            return xh, sc, _unpack_u(u_t, self.n_roles_out, B, T, D)

        # CPU / non-Triton exact FP32 reference fallback
        X = xh
        if S == 2:
            cs_raw = rm.build_ctrl_sem(u_bar, y)
            p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
            X, u_t = ref_clb_s2_step(X, yg, p0_e, rc_e, wg_e, cs_e, self.eps_pos, self.eps_neg, self.use_y_fb, self.use_rot)
        elif S == 4:
            cs_raw = rm.build_ctrl_sem(u_bar, y)
            p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
            X, u_t = ref_clb_s4_step(X, yg, p0_e, rc_e, wg_e, cs_e, self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_y_fb, self.use_rot)
        else:
            need_f26 = (rm.W_geo is not None) or (rm.W_phi is not None)
            f26 = ref_clb_s8_feat26(X, yg, self.use_y_fb) if need_f26 else None
            pf = f26.to(y.dtype).reshape(B, T, G * 26) if (rm.W_phi is not None and f26 is not None) else None
            cs_raw = rm.build_ctrl_sem(u_bar, y, pf)
            p0_e, rc_e, wg_e, cs_e = self._effective_params(cs_raw)
            cg = torch.einsum("btgf,gfc->btgc", f26.to(y.dtype), wg_e.to(y.dtype)) if (wg_e is not None and f26 is not None) else None
            ctrl = cg if cs_e is None else (cs_e if cg is None else (cs_e + cg))
            X, u_t = ref_clb_s8_step(X, yg, p0_e, rc_e, ctrl, self.eps_pos, self.eps_neg, rm.reverse_bf, self.use_rot)
        return X, None, _unpack_u(u_t, self.n_roles_out, B, T, D)
