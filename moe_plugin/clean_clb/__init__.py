"""Clean Closed-Loop Butterfly Residual (Clean-CLB v11) — 3 Equations, 0 MuonH Collectives, 1 Triton Kernel.

Zero edits to moe/optim.py, moe/model.py, or any shared core file:
  1. Column-Spherical Scale-Free Closed-Loop Trunk (in `.router.` -> local Adam, 0 NCCL collectives, 0 norm drift):
       y_tilde_g = y_g / sqrt(||y_g||_rms^2 + 0.0625 * sc_g^2 + 1e-8)
       W_x_hat = W_x / (sqrt(2*S*D) * RMS_col(W_x)),   W_y_hat = W_y / (sqrt(2*D) * RMS_col(W_y))
       z_l = x_hat_l @ W_x_hat + y_tilde_l @ W_y_hat
       h_l = (1.15 / sqrt(r)) * SiLU(z_l) / sqrt(mean(SiLU(z_l)^2) + 0.0625)   (singularity-free soft-floor RMSNorm)
  2. Single-GEMM Macro + Zero-Mean Sub-Group Decoder (stream-major layout for coalesced Triton v4 I/O):
       W_2_eff = 0.5 * phi_3(mean(W_2)) + phi_3(W_2 - mean(W_2))
       b_eff   = bcast(phi_4(b_glob)) + 0.5 * phi_4(b_grp - mean(b_grp))
       c_l     = h_l @ W_2_eff^T + b_eff = [c_rot, u_w, dr]  (fp32 directly into Triton!)
  3. Fused Alternating Cayley SO(4) + Closed-Loop Selective Write + Gauge-Free Convex Readout:
       X_{l+1,g} = B_Cayley(phi_{c_t}(0.5 * c_rot)) X_{l,g} + 2 * sig_rat(u_w) * y_{l,g}
       u_{l+1,g} = sum_s softmax_s(0.5 * phi_8(r_c - mean_s r_c) + 2.0 * dr) * X_{l+1,g,s}
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from moe.model import MoELM

from .kernels_s4 import (
    can_use_moe_clb_triton,
    phi_rat_ref,
    ref_clb_step,
    sig_rat_ref,
    triton_s4_seed,
    triton_s4_step,
)


def _rat_ball(w: torch.Tensor, radius: float, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Pure-rational Euclidean ball projection phi_M(w) = M * w / sqrt(M^2 + ||w||_2^2)."""
    wf = w.float()
    m = float(radius)
    return (wf * (m * torch.rsqrt(m * m + wf.square().sum(dim=dim, keepdim=True)))).to(dtype)


def _col_rms_norm(w: torch.Tensor, inv_scale: float, dtype: torch.dtype) -> torch.Tensor:
    """Exact per-column hyperball lock: ||w_hat[:, j]||_2 === sqrt(rows) * inv_scale forever in plain Adam."""
    wf = w.float()
    return (wf * (inv_scale * torch.rsqrt(wf.square().mean(dim=0, keepdim=True) + 1e-8))).to(dtype)


def _damped_zero_sum_rc(rc: torch.Tensor) -> torch.Tensor:
    """0.5x damped per-channel zero-sum readout logits: 0.5 * phi_8(rc - mean_s rc)."""
    rc_c = rc.float() - rc.float().mean(dim=1, keepdim=True)
    return (0.5 * _rat_ball(rc_c, 8.0, dim=1, dtype=torch.float32)).contiguous()


def _cyclic_rc_init_(param: torch.Tensor, shift: int, eff_span: float = 0.35) -> None:
    """Cyclic zero-sum stream symmetry breaker scaled 2x for 0.5x damped readout -> step-0 eff_span ~= 0.35."""
    with torch.no_grad():
        s = param.size(1)
        vals = torch.linspace(-2.0 * eff_span, 2.0 * eff_span, s, device=param.device, dtype=torch.float32)
        vals = torch.roll(vals, shifts=int(shift) % s)
        param.copy_(vals.view(1, s, 1).expand_as(param).to(param.dtype))


class CleanCLBSeed(nn.Module):
    """Layer-0 multi-stream replicator (u0 === x0 identically under convex softmax readout)."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.groups = self.width // self.dh

    def forward(self, x0: torch.Tensor):
        B, T, _ = x0.shape
        G, S, Dh = self.groups, self.streams, self.dh
        if can_use_moe_clb_triton(x0, Dh, S):
            xh, sc = triton_s4_seed(x0, G)
            return xh, sc, x0
        acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
        X = x0.view(B, T, G, Dh).to(acc_dt).unsqueeze(3).expand(B, T, G, S, Dh)
        return X, None, x0


class CleanCLBSublayer(nn.Module):
    """Conserved 3-equation, 0-MuonH-collective, 1-kernel Closed-Loop Butterfly sublayer."""

    def __init__(self, config, sublayer_idx: int):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.sub_groups = int(config.option("sub_groups"))
        self.groups = self.width // self.dh
        self.rank = int(config.option("rank"))
        self.c_t = float(config.option("c_t"))
        self.write_mode = int(config.option("write_mode"))
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = bool((sublayer_idx % 2) == 1)

        self.n_wings = 6 if self.streams == 4 else 1
        self.rw_slots = 2 * self.streams  # S write + S read per sub-group
        self.glob_dim = self.n_wings + self.rw_slots + (1 if self.write_mode == 1 else 0)
        self.per_g_raw = self.n_wings + (self.rw_slots + (1 if self.write_mode == 1 else 0)) * self.sub_groups

        # ALL 6 controller parameters inside `.router.` -> local Marin Adam (0 MuonH collectives, 0 NS launches!)
        self.router = nn.Module()
        self.router.W_x = nn.Parameter(torch.empty(self.streams * self.width, self.rank))
        self.router.W_y = nn.Parameter(torch.empty(self.width, self.rank))
        self.router.W_2 = nn.Parameter(torch.empty(self.groups, self.per_g_raw, self.rank))
        self.router.b_glob = nn.Parameter(torch.empty(self.glob_dim))
        self.router.b_grp = nn.Parameter(torch.empty(self.groups, self.per_g_raw))
        self.router.r_c = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        dev = self.router.W_x.device
        if dev.type == "meta":
            return
        g = torch.Generator(device=dev).manual_seed(4300 + self.sublayer_idx)
        # Unit-normal init: Adam step (5.25e-3) rotates each column by a smooth 0.525% per step!
        self.router.W_x.normal_(0.0, 1.0, generator=g)
        self.router.W_y.normal_(0.0, 1.0, generator=g)
        self.router.W_2.zero_()
        self.router.b_glob.zero_()
        self.router.b_grp.zero_()
        _cyclic_rc_init_(self.router.r_c, shift=self.sublayer_idx, eff_span=0.35)

    def _build_ctrl(self, x_flat: torch.Tensor, yg: torch.Tensor, sc_g: torch.Tensor) -> torch.Tensor:
        B, T, G, Dh = yg.shape
        S, K, nw = self.streams, self.sub_groups, self.n_wings
        D = G * Dh

        # 1. State-relative scale-free y_tilde + column-spherical trunk (0 MuonH collectives, 0 norm drift!)
        yf = yg.float()
        y_tilde = (yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.0625 * sc_g.square() + 1e-8)).reshape(B, T, D)
        wx_hat = _col_rms_norm(self.router.W_x, (2.0 * S * D) ** -0.5, x_flat.dtype)
        wy_hat = _col_rms_norm(self.router.W_y, (2.0 * D) ** -0.5, yg.dtype)
        with torch.amp.autocast(device_type=yg.device.type, enabled=False):
            z = (x_flat @ wx_hat).float() + (y_tilde.to(yg.dtype) @ wy_hat).float()

        # Soft-floor RMSNorm(SiLU): bounded Jacobian everywhere on R^r (zero negative-valley LayerNorm spike!)
        a = F.silu(z)
        h = a * ((1.15 / math.sqrt(self.rank)) * torch.rsqrt(a.square().mean(dim=-1, keepdim=True) + 0.0625))

        # 2. Orthogonal macro + group-centered decoder weights (stream-major: [t(nw), uw(S,K), dr(S,K)(, ug(K))])
        w2 = self.router.W_2.float()
        wt = w2[:, :nw, :]
        wt_m = wt.mean(dim=0, keepdim=True)
        wt_eff = 0.5 * _rat_ball(wt_m, 3.0, dim=-1, dtype=torch.float32) + _rat_ball(wt - wt_m, 3.0, dim=-1, dtype=torch.float32)

        wrw_end = nw + 2 * S * K
        wrw = w2[:, nw:wrw_end, :].view(G, 2, S, K, self.rank)
        wrw_m = wrw.mean(dim=(0, 3), keepdim=True)
        wrw_eff = (
            0.5 * _rat_ball(wrw_m, 3.0, dim=-1, dtype=torch.float32)
            + _rat_ball(wrw - wrw_m, 3.0, dim=-1, dtype=torch.float32)
        ).reshape(G, 2 * S * K, self.rank)

        bg = phi_rat_ref(self.router.b_glob.float(), 4.0)
        b_grp = self.router.b_grp.float()
        bt_g = b_grp[:, :nw]
        bt_eff = bg[:nw].view(1, nw) + 0.5 * phi_rat_ref(bt_g - bt_g.mean(dim=0, keepdim=True), 4.0)

        brw_g = b_grp[:, nw:wrw_end].view(G, 2, S, K)
        brw_eff = (
            bg[nw:nw + 2 * S].view(1, 2, S, 1)
            + 0.5 * phi_rat_ref(brw_g - brw_g.mean(dim=(0, 3), keepdim=True), 4.0)
        ).reshape(G, 2 * S * K)

        if self.write_mode == 1:
            wg = w2[:, wrw_end:, :]  # [G, K, r]
            wg_m = wg.mean(dim=(0, 1), keepdim=True)
            wg_eff = 0.5 * _rat_ball(wg_m, 3.0, dim=-1, dtype=torch.float32) + _rat_ball(wg - wg_m, 3.0, dim=-1, dtype=torch.float32)
            bg_g = b_grp[:, wrw_end:]
            bg_eff = bg[-1].view(1, 1) + 0.5 * phi_rat_ref(bg_g - bg_g.mean(dim=(0, 1), keepdim=True), 4.0)
            w2_tot = torch.cat((wt_eff, wrw_eff, wg_eff), dim=1).reshape(G * self.per_g_raw, self.rank)
            b_tot = torch.cat((bt_eff, brw_eff, bg_eff), dim=1)
        else:
            w2_tot = torch.cat((wt_eff, wrw_eff), dim=1).reshape(G * self.per_g_raw, self.rank)
            b_tot = torch.cat((bt_eff, brw_eff), dim=1)

        # Single GEMM -> fp32 ctrl (write_mode=0 passes straight into Triton with 0 Python post-ops!)
        with torch.amp.autocast(device_type=yg.device.type, enabled=False):
            c = F.linear(h.to(yg.dtype), w2_tot.to(yg.dtype)).view(B, T, G, self.per_g_raw).float() + b_tot[None, None, :, :]
        if self.write_mode == 0:
            return c

        # write_mode=1 ablation: amplitude-unlocked simplex w = 2 * sig_rat(u_gamma) * softmax(u_w) / RMS(softmax(u_w))
        c_t = c[..., :nw]
        u_w = c[..., nw:nw + S * K].view(B, T, G, S, K)
        dr = c[..., nw + S * K:wrw_end]
        u_g = c[..., wrw_end:]  # [B, T, G, K]
        p = F.softmax(u_w, dim=3)
        w_dir = p * torch.rsqrt(p.square().mean(dim=3, keepdim=True) + 1e-12)
        w = (2.0 * sig_rat_ref(u_g).unsqueeze(3) * w_dir).reshape(B, T, G, S * K)
        return torch.cat((c_t, w, dr), dim=-1)

    def forward(self, xh: torch.Tensor, sc: torch.Tensor | None, y: torch.Tensor):
        B, T, D = y.shape
        G, S, Dh = self.groups, self.streams, self.dh
        yg = y.view(B, T, G, Dh)
        rc_eff = _damped_zero_sum_rc(self.router.r_c)
        direct_w = (self.write_mode == 1)

        if sc is not None and can_use_moe_clb_triton(y, Dh, S):
            ctrl = self._build_ctrl(xh.view(B, T, S * D), yg, sc.view(B, T, G, 1))
            return triton_s4_step(
                xh, sc, yg, rc_eff, ctrl,
                self.c_t, self.reverse_bf, direct_w=direct_w, sub_groups=self.sub_groups,
            )

        acc_dt = torch.float64 if y.dtype == torch.float64 else torch.float32
        xf = xh.to(acc_dt)
        inv_x = torch.rsqrt(xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6)
        sc_g = (1.0 / inv_x).squeeze(-2).float()
        xh_ref = (xf * inv_x).to(y.dtype)
        ctrl = self._build_ctrl(xh_ref.reshape(B, T, S * D), yg, sc_g)
        x_out, u_next = ref_clb_step(
            xh, yg, rc_eff, ctrl,
            self.c_t, self.reverse_bf, direct_w=direct_w, sub_groups=self.sub_groups,
        )
        return x_out, None, u_next.reshape(B, T, D)


class CleanCLBMoEBlock(nn.Module):
    """Wraps one MoE Block's attention and FFN inside the block's single FSDP2 unit."""

    def __init__(self, inner_block, config, layer: int):
        super().__init__()
        self.block = inner_block
        self.first = (layer == 0)
        self.last = (layer == config.layers - 1)
        self.seed = CleanCLBSeed(config) if self.first else None
        self.attn_clb = CleanCLBSublayer(config, sublayer_idx=2 * layer)
        self.ffn_clb = CleanCLBSublayer(config, sublayer_idx=2 * layer + 1)

    def forward(self, state, cos_sin, masks):
        xh, sc, u = self.seed(state) if self.first else state
        blk = self.block
        y_a = blk.attn(blk.attn_gated(blk.attn_norm(u)), cos_sin, masks)
        xh, sc, u = self.attn_clb(xh, sc, y_a)
        y_f = blk.ffn(blk.mlp_gated(blk.mlp_norm(u)))
        xh, sc, u = self.ffn_clb(xh, sc, y_f)
        return u if self.last else (xh, sc, u)


def init(lm: nn.Module) -> None:
    for m in lm.modules():
        if isinstance(m, CleanCLBSublayer):
            m.reset_parameters()


block = CleanCLBMoEBlock
model = MoELM


def check(config) -> None:
    streams = config.option("streams")
    dh = config.option("dh")
    sub_groups = config.option("sub_groups")
    rank = config.option("rank")
    c_t = config.option("c_t")
    write_mode = config.option("write_mode")
    if type(streams) is not int or streams not in (2, 4):
        raise ValueError("streams must be 2 or 4")
    if type(dh) is not int or dh <= 0 or (config.width % dh) != 0:
        raise ValueError(f"dh ({dh}) must divide width ({config.width})")
    if type(sub_groups) is not int or sub_groups not in (1, 4) or (dh % sub_groups) != 0:
        raise ValueError(f"sub_groups ({sub_groups}) must be 1 or 4 and divide dh ({dh})")
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if type(c_t) not in (int, float) or not math.isfinite(c_t) or c_t < 0:
        raise ValueError("c_t must be finite and non-negative")
    if type(write_mode) is not int or write_mode not in (0, 1):
        raise ValueError("write_mode must be 0 or 1")
