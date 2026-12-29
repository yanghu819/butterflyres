"""Standalone Drop-In Canonical `Clean-CLB v23` Wrapper (`CleanCLBV23Seed`, `CleanCLBV23Step`).

100% Pure-Residual Cross-Family Canonical `Clean-CLB v23` (`1c86ff1` / `f382eed` / `99541fd` on `W=1`):
  - Zero `NextTransformer` or `nanochat` dependency; reuses frozen `v17/v23` `kernels_s4.py` byte-for-byte
    (`SHA256 = 1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47`, `0` kernel duplication).
  - 4-stream zero-copy Walsh-Hadamard `xh` probe (`full_stream_enc=True` -> `m_x=1` at `sublayer_idx==0`,
    `m_x=4` at `sublayer_idx>=1`) + isotropic `1 / K_h` folded disjoint-`cat` linear `h` (`K_h = 2 * rank_h`,
    `0` post-cat multiply, exact 50/50 Parseval balance).
  - Scalar `[R, G, 4]` static readout basis `R_c_next` (`channel_rc` deleted -> `CHANNEL_RC=False` in Triton),
    15-D scale-free geometric posterior `phi(X, Y)`, rational ball caps (`C = 0.50`, `ALPHA_CTRL = 2.0`,
    `ALPHA_RC = 1.0`), and uniform depth-scaled carry `eps_pos = min(eps_pos_req, 1.8 / depth)`, `eps_neg = 0.68`.
  - Universal Zero-Loss Scratch & Pretrained Upcycling Init (`W_2 = W_geo = p_0 = 0`, sum-to-1 `R_c_next`
    `0.25 + linspace(-0.05, +0.05, 4)`): exact `0.000e+00` FP64 (`< 5e-5` BF16) Step-0 loss identity to a standard
    residual trunk while breaking stream gradient symmetry on Step-0 backward so all `SO(4)` wings and all `W_enc`
    slices wake cleanly by Step 2.
  - `torch.compile(fullgraph=True)` & FSDP2 FP32-master-weight safe (`cast_clb_v23_fp32_`, `shard_clb_v23_fp32_`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch._C as _C
from torch import nn
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensor

from clean_clb.kernels_s4_v23_opt import (
    triton_v23_opt_seed,
    triton_v23_opt_step,
)


def _load_frozen_v23_kernels_s4():
    mod_name = "_clean_clb_v23_frozen_kernels_s4"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    k_path = Path(__file__).resolve().parent / "unified" / "methods_v23" / "clean_clb_v23_uni" / "kernels_s4.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(k_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load frozen v23 kernels_s4.py from {k_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


_kernels_s4 = _load_frozen_v23_kernels_s4()
C_OUT = _kernels_s4.C_OUT
Y_ENC_EPS = _kernels_s4.Y_ENC_EPS
can_use_v17_triton = _kernels_s4.can_use_v17_triton
carry_gamma_ref = _kernels_s4.carry_gamma_ref
fast_inv_rms_y = _kernels_s4.fast_inv_rms_y
phi_rat_ref = _kernels_s4.phi_rat_ref
ref_v17_seed = _kernels_s4.ref_v17_seed
ref_v17_step = _kernels_s4.ref_v17_step
triton_v17_seed = _kernels_s4.triton_v17_seed
triton_v17_step = _kernels_s4.triton_v17_step

_len_torch_dispatch_stack = _C._len_torch_dispatch_stack
USE_COMPILE = os.environ.get("CLB_COMPILE", "1") != "0"

V23_KERNELS_SHA256 = "1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47"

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

_V23_PARAM_NAMES = frozenset(("W_enc", "W_2", "W_geo", "p_0", "R_c_next"))


def verify_v23_kernels_sha256() -> Tuple[bool, str]:
    """Verify the imported `kernels_s4.py` matches the frozen `1c86ff1` / `f382eed` SHA256 byte-for-byte."""
    k_path = inspect.getsourcefile(_kernels_s4)
    if not k_path or not os.path.isfile(k_path):
        return False, ""
    with open(k_path, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    return (got == V23_KERNELS_SHA256), got


def is_clean_clb_v23_param(name: str) -> bool:
    """Return True if `name` is one of the 5 1-D Canonical `Clean-CLB v23` parameters (route to AdamW, `wd=0.0`)."""
    return name.rsplit(".", 1)[-1] in _V23_PARAM_NAMES


def cast_clb_v23_fp32_(model: nn.Module) -> List["CleanCLBV23Step"]:
    """Keep `CleanCLBV23Step` master parameters in FP32 after `model.to(bfloat16)` so `lr ~ 8e-5` never stalls in BF16 ULPs."""
    steps = [m for m in model.modules() if isinstance(m, CleanCLBV23Step)]
    for st in steps:
        st.float()
    return steps


def shard_clb_v23_fp32_(steps: Sequence["CleanCLBV23Step"], reshard_after_forward: bool = False) -> None:
    """Shard `CleanCLBV23Step` modules with FP32 `MixedPrecisionPolicy` (`cast_forward_inputs=False` so `(xh, y, u)` stay BF16!)."""
    if not steps:
        return
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_kw = dict(param_dtype=torch.float32, reduce_dtype=torch.float32)
    if "cast_forward_inputs" in inspect.signature(MixedPrecisionPolicy).parameters:
        mp_kw["cast_forward_inputs"] = False
    mp_fp32 = MixedPrecisionPolicy(**mp_kw)
    for st in steps:
        fully_shard(st, mp_policy=mp_fp32, reshard_after_forward=reshard_after_forward)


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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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


def _ctrl_v23_m1(*args):
    return _pure_ctrl_and_params(*args)


def _ctrl_v23_m4(*args):
    return _pure_ctrl_and_params(*args)


_COMPILED_CTRL_V23 = {
    1: torch.compile(_ctrl_v23_m1),
    4: torch.compile(_ctrl_v23_m4),
}


class CleanCLBV23Seed(nn.Module):
    """Parameter-free Layer-0 stream initializer (`xh [B*T, G, 4, 64]` bf16, `sc [B*T, G]` fp32, `u0 === x0`)."""

    def __init__(self, width: int, dh: int = DH, opt_kernel: bool = False):
        super().__init__()
        if dh != DH or width % dh != 0:
            raise ValueError(f"width ({width}) must be divisible by dh={DH} (got dh={dh})")
        self.width = int(width)
        self.dh = int(dh)
        self.groups = self.width // self.dh
        self.opt_kernel = bool(opt_kernel)

    def forward(self, x0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if can_use_v17_triton(x0, self.dh, STREAMS):
            use_opt = self.opt_kernel or (os.environ.get("CLB_GATHER", "0") == "1")
            xh, sc = triton_v23_opt_seed(x0, self.groups) if use_opt else triton_v17_seed(x0, self.groups)
        else:
            xh, sc = ref_v17_seed(x0, self.groups)
        return xh, sc, x0


class CleanCLBV23Step(nn.Module):
    """Standalone Canonical `Clean-CLB v23` transition (`0.000e+00` FP64 equivalence to `1c86ff1` / `f382eed`)."""

    def __init__(
        self,
        width: int,
        depth: int,
        sublayer_idx: int,
        rank_h: int,
        roles_out: int = 1,
        dh: int = DH,
        full_stream_enc: bool = True,
        eps_pos: float = EPS_POS,
        eps_neg: float = EPS_NEG,
        upcycle_init: bool = False,
        opt_kernel: bool = False,
    ):
        super().__init__()
        if dh != DH or width % dh != 0:
            raise ValueError(f"width ({width}) must be divisible by dh={DH} (got dh={dh})")
        if roles_out not in (1, 3):
            raise ValueError(f"roles_out must be 1 or 3, got {roles_out}")
        if int(rank_h) <= 0:
            raise ValueError(f"rank_h must be positive, got {rank_h}")
        self.width = int(width)
        self.dh = int(dh)
        self.groups = self.width // self.dh
        self.rank_h = int(rank_h)
        self.k_h = 2 * self.rank_h
        self.roles_out = int(roles_out)
        self.sublayer_idx = int(sublayer_idx)
        self.depth = int(max(1, depth))
        self.full_stream_enc = bool(full_stream_enc)
        self.upcycle_init = bool(upcycle_init)
        self.opt_kernel = bool(opt_kernel)
        self.m_x = STREAMS if (self.full_stream_enc and self.sublayer_idx > 0) else 1
        self.reverse_bf = bool(self.sublayer_idx % 2 == 1)
        self.c_dim = P0_DIM + 4 * self.roles_out
        ep = float(eps_pos)
        self.eps_pos = min(ep, 1.8 / float(self.depth)) if ep > 0.0 else 0.0
        self.eps_neg = float(eps_neg)

        G = self.groups
        rc_numel = self.roles_out * G * STREAMS
        self.W_enc = nn.Parameter(torch.empty((self.m_x + 1) * self.rank_h * self.width, dtype=torch.float32))
        self.W_2 = nn.Parameter(torch.empty(G * self.c_dim * self.k_h, dtype=torch.float32))
        self.W_geo = nn.Parameter(torch.empty(G * F_DIM * self.c_dim, dtype=torch.float32))
        self.p_0 = nn.Parameter(torch.empty(G * P0_DIM, dtype=torch.float32))
        self.R_c_next = nn.Parameter(torch.empty(rc_numel, dtype=torch.float32))
        self._last_ctrl_snap: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self.reset_parameters()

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

    def forward(
        self,
        xh: torch.Tensor,
        sc: torch.Tensor,
        y: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        *,
        u_is_unit_rms: bool = False,
        record_ctrl: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = y.shape
        if self.m_x == 1:
            if u is None:
                raise ValueError("CleanCLBV23Step with m_x == 1 requires `u` (pre-norm hidden or unit-RMS u_hat)")
            u_hat = u if u_is_unit_rms else F.rms_norm(u, (self.width,), eps=Y_ENC_EPS)
        else:
            # Unused when m_x == 4 (reads xh.view(B, T, 4*D) zero-copy directly; 0 norm kernels!)
            u_hat = y

        ctrl_args = (
            xh, u_hat, y,
            self.W_enc, self.W_2, self.W_geo, self.p_0, self.R_c_next,
            self.roles_out, self.groups, self.rank_h, self.dh, self.m_x,
        )
        if _can_run_compiled(y, self.training):
            p0_eff, rc_eff, wg_eff, ctrl_sem = _COMPILED_CTRL_V23[self.m_x](*ctrl_args)
        else:
            p0_eff, rc_eff, wg_eff, ctrl_sem = _pure_ctrl_and_params(*ctrl_args)

        if record_ctrl:
            with torch.no_grad():
                # Subsample token axis for negligible memory footprint during periodic diagnostic steps
                cs_sub = ctrl_sem.detach().float().reshape(-1, self.groups, self.c_dim)
                if cs_sub.size(0) > 128:
                    cs_sub = cs_sub[:: max(1, cs_sub.size(0) // 128)][:128]
                self._last_ctrl_snap = (p0_eff.detach().float(), rc_eff.detach().float(), cs_sub)

        yg = y.view(B, T, self.groups, self.dh)
        step_args = (
            xh, sc, yg,
            p0_eff, rc_eff, wg_eff, ctrl_sem,
            self.eps_pos, self.eps_neg, self.reverse_bf, True,
        )
        if can_use_v17_triton(y, self.dh, STREAMS):
            use_opt = self.opt_kernel or (os.environ.get("CLB_GATHER", "0") == "1") or (os.environ.get("CLB_BWD_CHUNK_T", "") != "")
            xh_out, sc_out, u_stack = triton_v23_opt_step(*step_args) if use_opt else triton_v17_step(*step_args)
        else:
            xh_out, sc_out, u_stack = ref_v17_step(*step_args)
        u_out = u_stack[0] if self.roles_out == 1 else u_stack
        return xh_out, sc_out, u_out


@torch.no_grad()
def collect_v23_steps_mri(steps: Iterable[CleanCLBV23Step]) -> Dict[str, float]:
    """Summarize rotation degrees, carry gamma spectrum, and deepest/global `rc_min` across `CleanCLBV23Step`s."""
    from clean_clb.diagnostics import compute_ctrl_mri

    st_list = list(steps)
    rots, gams, writes, rc_mins = [], [], [], []
    for st in st_list:
        snap = st._last_ctrl_snap
        if snap is None:
            continue
        p0_e, rc_e, cs = snap  # p0_e: [G, 14], rc_e: [R, G, 4], cs: [N, G, C]
        raw_t = p0_e.unsqueeze(0)[..., :6] + cs[..., :6]
        u_g = p0_e.unsqueeze(0)[..., 6:10] + cs[..., 6:10]
        u_w = cs[..., 10:14]
        dw = (0.5 * u_w) * torch.rsqrt(0.25 + u_w * u_w)
        w1 = 1.0 + p0_e.unsqueeze(0)[..., 10:14] + dw
        gam = carry_gamma_ref(u_g, st.eps_pos, st.eps_neg)
        rots.append(raw_t)
        gams.append(gam)
        writes.append(w1)
        rc_mins.append(float(rc_e.amin().item()))
        st._last_ctrl_snap = None

    if not rots:
        return {}
    out = compute_ctrl_mri(
        rot=torch.stack(rots, dim=0),
        gamma=torch.stack(gams, dim=0),
        write=torch.stack(writes, dim=0),
        rot_kind="cayley",
    )
    out["rc_min_global"] = round(min(rc_mins), 4)
    out["rc_min_deep"] = round(rc_mins[-1], 4)
    return out
