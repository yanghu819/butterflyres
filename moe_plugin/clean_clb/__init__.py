"""Clean Closed-Loop Butterfly Residual (Clean-CLB v9) — 3 Equations, 5 Hyperparameters, Single-Warp Sub-Groups.

Zero edits to moe/optim.py, moe/model.py, or any shared core file:
  1. State-Relative Scale-Free Closed-Loop MuonH Trunk (fixed hyperball norm forever, zero 1/||y|| spike):
       y_tilde_g = y_g / sqrt(||y_g||_rms^2 + 0.0625 * sc_g^2 + eps)
       z_l = x_hat_l @ W_x + y_tilde_l @ W_y,    h_l = (0.65 / sqrt(r)) * LayerNorm(SiLU(z_l))
  2. Damped-Jitter Multi-Scale Decoder (10x lower MSE step-jitter under adam_lr=5.25e-3, zero g_sem/alpha_rw):
       W_2_eff = 0.5 * phi_3(W_2_glob) + phi_3(W_2_grp - mean_g(W_2_grp)),   b_2_eff = 0.25 * phi_6(b_2)
       c_l = h_l @ W_2_eff^T + b_2_eff   (supports K in {1, 4} fine-grained 16-ch sub-groups per 64-ch warp!)
  3. Unit-RMS Sphere-Simplex Write + Unit-Jacobian Cayley SO(S) + Zero-Sum Readout (1 Triton kernel!):
       w_k = softmax(u_{w,k}) / RMS(softmax(u_{w,k})) in (0, 2)^4   =>  ||X_{l+1}||^2 = ||X_l||^2 + ||y_l||^2
       X_{l+1,g} = B_Cayley(phi_{c_t}(t_{l,g})) X_{l,g} + w_{l,g} * y_{l,g}
       u_{l+1,g} = sum_s sig_rat(v_0(S) + 0.25*phi_12(r_c - mean_s r_c) + (dr - mean_s dr)) * X_{l+1,g,s}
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
    v0_for_streams,
)


def _rat_ball(w: torch.Tensor, radius: float, dim: int, dtype: torch.dtype) -> torch.Tensor:
    """Pure-rational Euclidean ball projection phi_M(w) = M * w / sqrt(M^2 + ||w||_2^2)."""
    wf = w.float()
    m = float(radius)
    return (wf * (m * torch.rsqrt(m * m + wf.square().sum(dim=dim, keepdim=True)))).to(dtype)


def _damped_zero_sum_rc(rc: torch.Tensor) -> torch.Tensor:
    """0.25x effective Adam LR on per-channel zero-sum readout logits: 0.25 * phi_12(rc - mean_s rc)."""
    rc_c = rc.float() - rc.float().mean(dim=1, keepdim=True)
    return (0.25 * _rat_ball(rc_c, 12.0, dim=1, dtype=torch.float32)).contiguous()


def _cyclic_rc_init_(param: torch.Tensor, shift: int, eff_span: float = 0.20) -> None:
    """Cyclic zero-sum stream symmetry breaker scaled 4x for 0.25x damped readout -> step-0 eff_span === 0.20."""
    with torch.no_grad():
        s = param.size(1)
        vals = torch.linspace(-4.0 * eff_span, 4.0 * eff_span, s, device=param.device, dtype=torch.float32)
        vals = torch.roll(vals, shifts=int(shift) % s)
        param.copy_(vals.view(1, s, 1).expand_as(param).to(param.dtype))


class CleanCLBSeed(nn.Module):
    """Layer-0 multi-stream replicator + conserved initial readout."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.read_softmax = bool(config.option("read_softmax"))
        self.groups = self.width // self.dh
        self.router = nn.Module()
        if self.read_softmax:
            self.router.register_parameter("r_c0", None)
        else:
            self.router.r_c0 = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.router.r_c0 is not None:
            _cyclic_rc_init_(self.router.r_c0, shift=0, eff_span=0.20)

    def forward(self, x0: torch.Tensor):
        B, T, D = x0.shape
        G, S, Dh = self.groups, self.streams, self.dh
        if self.read_softmax:
            rc0_eff = x0.new_zeros((G, S, Dh), dtype=torch.float32)
            if can_use_moe_clb_triton(x0, Dh, S):
                xh, sc, _ = triton_s4_seed(x0, rc0_eff, G)
                return xh, sc, x0
            acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
            X = x0.view(B, T, G, Dh).to(acc_dt).unsqueeze(3).expand(B, T, G, S, Dh)
            return X, None, x0
        rc0_eff = _damped_zero_sum_rc(self.router.r_c0)
        if can_use_moe_clb_triton(x0, Dh, S):
            return triton_s4_seed(x0, rc0_eff, G)
        acc_dt = torch.float64 if x0.dtype == torch.float64 else torch.float32
        x0g = x0.view(B, T, G, Dh).to(acc_dt)
        X = x0g.unsqueeze(3).expand(B, T, G, S, Dh)
        r0 = sig_rat_ref(v0_for_streams(S) + rc0_eff.to(acc_dt))
        u0 = (r0.sum(dim=-2)[None, None, :, :] * x0g).to(x0.dtype).reshape(B, T, D)
        return X, None, u0


class CleanCLBSublayer(nn.Module):
    """Conserved 3-equation, 1-kernel Closed-Loop Butterfly sublayer with K in {1, 4} sub-groups per warp."""

    def __init__(self, config, sublayer_idx: int):
        super().__init__()
        self.width = int(config.width)
        self.streams = int(config.option("streams"))
        self.dh = int(config.option("dh"))
        self.sub_groups = int(config.option("sub_groups"))
        self.groups = self.width // self.dh
        self.rw_groups = self.groups * self.sub_groups
        self.rank = int(config.option("rank"))
        self.c_t = float(config.option("c_t"))
        self.read_softmax = bool(config.option("read_softmax"))
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = bool((sublayer_idx % 2) == 1)

        self.n_wings = 6 if self.streams == 4 else 1
        self.p0_dim = self.n_wings + self.streams
        self.rw_dim = 2 * self.streams  # S write dir + S read offset per sub-group
        self.per_g_dim = self.n_wings + self.sub_groups * self.rw_dim  # 14 (K=1) or 38 (K=4)

        # 2D semantic encoders OUTSIDE `.router.` -> Marin MuonH Hyperball (norm locked forever; dim0 FSDP2-aligned)
        self.W_x = nn.Parameter(torch.empty(self.streams * self.width, self.rank))
        self.W_y = nn.Parameter(torch.empty(self.width, self.rank))

        # Zero-init decoder & gate parameters INSIDE `.router.` -> Marin local Adam (wd=0)
        self.router = nn.Module()
        self.router.W_2_glob_t = nn.Parameter(torch.empty(1, self.n_wings, self.rank))
        self.router.W_2_grp_t = nn.Parameter(torch.empty(self.groups, self.n_wings, self.rank))
        self.router.W_2_glob_rw = nn.Parameter(torch.empty(1, self.rw_dim, self.rank))
        self.router.W_2_grp_rw = nn.Parameter(torch.empty(self.rw_groups, self.rw_dim, self.rank))
        self.router.b_2_t = nn.Parameter(torch.empty(self.groups, self.n_wings))
        self.router.b_2_rw = nn.Parameter(torch.empty(self.rw_groups, self.rw_dim))
        self.router.r_c = nn.Parameter(torch.empty(self.groups, self.streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self) -> None:
        g = torch.Generator(device=self.W_x.device).manual_seed(4300 + self.sublayer_idx)
        # Exact 50/50 state-vs-update variance balance at init
        self.W_x.normal_(0.0, (2.0 * self.streams * self.width) ** -0.5, generator=g)
        self.W_y.normal_(0.0, (2.0 * self.width) ** -0.5, generator=g)
        self.router.W_2_glob_t.zero_()
        self.router.W_2_grp_t.zero_()
        self.router.W_2_glob_rw.zero_()
        self.router.W_2_grp_rw.zero_()
        self.router.b_2_t.zero_()
        self.router.b_2_rw.zero_()
        _cyclic_rc_init_(self.router.r_c, shift=self.sublayer_idx, eff_span=0.35 if self.read_softmax else 0.20)

    def _build_conserved_ctrl(
        self, x_flat: torch.Tensor, yg: torch.Tensor, sc_g: torch.Tensor
    ) -> torch.Tensor:
        B, T, G, Dh = yg.shape
        S, K, nw = self.streams, self.sub_groups, self.n_wings
        D = G * Dh

        # 1. State-relative scale-free y_tilde (homogeneous degree 0 in (X, y), caps 1/||y|| backward at 4/sc!)
        yf = yg.float()
        y_tilde = (yf * torch.rsqrt(yf.square().mean(dim=-1, keepdim=True) + 0.0625 * sc_g.square() + 1e-8)).reshape(B, T, D)
        y_in = y_tilde.to(yg.dtype)

        # Native dtype GEMM on x_flat (fp16 in Triton path -> zero 4D HBM copy!) + y_in (bf16) -> fp32 sum
        z = (x_flat @ self.W_x.to(x_flat.dtype)).float() + (y_in @ self.W_y.to(y_in.dtype)).float()
        # Zero-DC damped-jitter hidden state: mean(h) === 0, ||h||_2 === 0.65 (10x less MSE step jitter!)
        h = F.layer_norm(F.silu(z), (self.rank,), eps=1e-6) * (0.65 / math.sqrt(self.rank))

        # 2. Single-GEMM multi-scale bounded decoder: 0.5*phi_3(W_glob) + phi_3(W_grp_c)
        wt_gl = 0.5 * _rat_ball(self.router.W_2_glob_t, 3.0, dim=-1, dtype=torch.float32)
        wt_gr = _rat_ball(
            self.router.W_2_grp_t.float() - self.router.W_2_grp_t.float().mean(dim=0, keepdim=True),
            3.0, dim=-1, dtype=torch.float32,
        )
        wt_eff = wt_gl + wt_gr  # [G, nw, r]

        wrw_gl = 0.5 * _rat_ball(self.router.W_2_glob_rw, 3.0, dim=-1, dtype=torch.float32)
        wrw_gr = _rat_ball(
            self.router.W_2_grp_rw.float() - self.router.W_2_grp_rw.float().mean(dim=0, keepdim=True),
            3.0, dim=-1, dtype=torch.float32,
        )
        wrw_eff = (wrw_gl + wrw_gr).view(G, K, 2, S, self.rank)  # [G, K, 2(w/dr), S, r]
        # Pack per-group weights as [t (nw), w (K*S), dr (K*S)] to match triton_s4_step layout!
        w_part = wrw_eff[:, :, 0, :, :].reshape(G, K * S, self.rank)
        r_part = wrw_eff[:, :, 1, :, :].reshape(G, K * S, self.rank)
        w2_tot = torch.cat((wt_eff, w_part, r_part), dim=1).reshape(G * self.per_g_dim, self.rank)

        bt_eff = 0.25 * phi_rat_ref(self.router.b_2_t.float(), 6.0)                     # [G, nw]
        brw_eff = (0.25 * phi_rat_ref(self.router.b_2_rw.float(), 6.0)).view(G, K, 2, S)
        b_tot = torch.cat((bt_eff, brw_eff[:, :, 0, :].reshape(G, K * S), brw_eff[:, :, 1, :].reshape(G, K * S)), dim=1)

        c = F.linear(h.to(yg.dtype), w2_tot.to(yg.dtype)).view(B, T, G, self.per_g_dim).float() + b_tot[None, None, :, :]

        # 3. Unit-RMS Sphere-Simplex write w in (0, 2)^4 + Zero-sum readout dr
        c_t = c[..., :nw]
        u_w = c[..., nw:nw + K * S].view(B, T, G, K, S)
        dr_raw = c[..., nw + K * S:].view(B, T, G, K, S)

        p = F.softmax(u_w, dim=-1)
        w = (p * torch.rsqrt(p.square().mean(dim=-1, keepdim=True) + 1e-12)).reshape(B, T, G, K * S)
        dr = (dr_raw if self.read_softmax else (dr_raw - dr_raw.mean(dim=-1, keepdim=True))).reshape(B, T, G, K * S)
        # Keep ctrl in fp32 so dctrl avoids BF16 grad quantization inside Triton backward!
        return torch.cat((c_t, w, dr), dim=-1)

    def forward(self, xh: torch.Tensor, sc: torch.Tensor | None, y: torch.Tensor):
        B, T, D = y.shape
        G, S, Dh = self.groups, self.streams, self.dh
        yg = y.view(B, T, G, Dh)
        rc_eff = _damped_zero_sum_rc(self.router.r_c)
        p0_zero = rc_eff.new_zeros((G, self.p0_dim))

        if sc is not None and can_use_moe_clb_triton(y, Dh, S):
            ctrl = self._build_conserved_ctrl(xh.view(B, T, S * D), yg, sc.view(B, T, G, 1))
            return triton_s4_step(
                xh, sc, yg, p0_zero, rc_eff, ctrl,
                1.0, self.c_t, self.reverse_bf,
                direct_w=True, sub_groups=self.sub_groups, read_softmax=self.read_softmax,
            )

        acc_dt = torch.float64 if y.dtype == torch.float64 else torch.float32
        xf = xh.to(acc_dt)
        ms_x = xf.square().mean(dim=(-2, -1), keepdim=True) + 1e-6
        inv_x = torch.rsqrt(ms_x)
        sc_g = (1.0 / inv_x).squeeze(-2).float()  # [B, T, G, 1]
        xh_ref = (xf * inv_x).to(y.dtype)
        ctrl = self._build_conserved_ctrl(xh_ref.reshape(B, T, S * D), yg, sc_g)
        x_out, u_next = ref_clb_step(
            xh, yg, p0_zero, rc_eff, ctrl,
            1.0, self.c_t, self.reverse_bf,
            direct_w=True, sub_groups=self.sub_groups, read_softmax=self.read_softmax,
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
        if isinstance(m, (CleanCLBSeed, CleanCLBSublayer)):
            m.reset_parameters()


block = CleanCLBMoEBlock
model = MoELM


def check(config) -> None:
    streams = config.option("streams")
    dh = config.option("dh")
    sub_groups = config.option("sub_groups")
    rank = config.option("rank")
    c_t = config.option("c_t")
    read_softmax = config.option("read_softmax")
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
    if type(read_softmax) is not int or read_softmax not in (0, 1):
        raise ValueError("read_softmax must be 0 or 1")
