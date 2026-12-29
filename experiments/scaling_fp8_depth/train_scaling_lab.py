#!/usr/bin/env python3
"""Issue #1 Axes 1.1 (1.5B->4B Scaling), 1.4 (64L Deep-Thin & 8-Loop), and 1.5 (Native FP8 Stability).

Clean, zero-mock-data FSDP2 + torchao Native FP8 trainer on the official NextTransformer ClimbMix-400B corpus
(`$NEXTT_RESOURCES`, pinned rev `915333b4...`, official 32K BPE tokenizer
`sha256 06258dc0...`, held-out `shard_06542.parquet` exact BPB evaluation).

Supported Architectures (`--arch`):
  - `dense`      : Standard Pre-Norm SwiGLU Transformer
  - `mhc`        : 4-stream Sinkhorn Birkhoff mHC (G=1, S=4, 10 Sinkhorn iters, Issue #1 baseline)
  - `tier2_bfo`  : Dense + 1-Kernel Fused Triton ButterflyO (all L) + Top-2 ButterflyRoPE
  - `clb_v23`    : Canonical four-stream Clean-CLB with optional full stream sensing
  - `clb_s4`     : Clean-CLB v2.1 (S=4, 1-Role, Dh=64, scale_locked=True, ctrl_act="linear") + optional ButterflyO
  - `haar_s4`    : Kaiming 1-Eq Double-Householder Haar-CLB S=4 + optional ButterflyO

Supported Scales (`--scale`):
  - `1.5b`       : 24L, D=2048, H=16, H_kv=8, Dh=128, FFN=5632  (~1.28B params, Axis 1.5 FP8 stability)
  - `64l_deep`   : 64L, D=1152, H=18, H_kv=6, Dh=64,  FFN=3072  (~0.99B params, 128 sublayers, Axis 1.4 deep-thin!)
  - `loop8`      : 8L core x 8 recurrent passes (= 64L effective depth, Ouro-style, Axis 1.4 recurrent!)
  - `4b`         : 32L, D=3072, H=24, H_kv=8, Dh=128, FFN=8192  (~3.46B params, Axis 1.1 + 1.5 4B FP8 scaling!)

Logs rich stability diagnostics: `val_bpb`, `max_grad_norm(500+)`, spike count (>3x rolling median),
pre-`o_proj` activation outlier ratio `max(|y|)/RMS(y)` (directly testing ButterflyO FP8 outlier smoothing!),
and layer-wise hidden norm growth `||h_L|| / ||h_0||`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from butterfly_res.butterfly_o import ButterflyO, ButterflyRoPE
from experiments.checkpoints import load_ckpt, save_ckpt
from clean_clb.diagnostics import compute_ctrl_mri, compute_loop_mri, compute_stream_mri
from clean_clb.kernels_haar_fp8 import FP8_BIAS, HaarCLBStep
from clean_clb.kernels_s4 import carry_gamma_ref
from clean_clb.v23_wrapper import (
    CleanCLBV23Seed,
    CleanCLBV23Step,
    cast_clb_v23_fp32_,
    collect_v23_steps_mri,
    is_clean_clb_v23_param,
    shard_clb_v23_fp32_,
)
from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep, is_clean_clb_param

_STOP = False


def _on_sigterm(signum, frame):
    global _STOP
    _STOP = True


SCALE_PRESETS = {
    "1.5b":     dict(n_layer=24, d=2048, n_head=16, n_kv_head=8, ffn=5632, loops=1, clb_rh=64, v23_rh=24),
    "64l_deep": dict(n_layer=64, d=1152, n_head=18, n_kv_head=6, ffn=3072, loops=1, clb_rh=48, v23_rh=14),
    "loop8":    dict(n_layer=8,  d=1536, n_head=12, n_kv_head=6, ffn=4096, loops=8, clb_rh=64, v23_rh=16),
    "4b":       dict(n_layer=32, d=3072, n_head=24, n_kv_head=8, ffn=8192, loops=1, clb_rh=96, v23_rh=32),
}


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, T, H, Dh], cos/sin: [1, T, 1, Dh//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class MHCSublayer(nn.Module):
    """Standard Sinkhorn Birkhoff 4-stream mHC (G=1, S=4, 10 Sinkhorn iters) for Issue #1 Axis 1.4/1.5 control."""

    def __init__(self, d: int, streams: int = 4, sinkhorn_iters: int = 10):
        super().__init__()
        self.s = streams
        self.iters = sinkhorn_iters
        self.proj = nn.Linear(streams * d, streams * streams + 2 * streams, bias=False)
        nn.init.normal_(self.proj.weight, std=0.01)
        self.alpha = nn.Parameter(torch.full((3,), 0.01))
        self.b_res = nn.Parameter(torch.eye(streams) * 4.0)
        self.b_pre = nn.Parameter(torch.full((streams,), -math.log(streams - 1)))
        self.b_post = nn.Parameter(torch.zeros(streams))

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: [B, T, S, S] -> doubly stochastic matrix
        P = torch.exp(logits.float() - logits.float().amax(dim=(-2, -1), keepdim=True))
        for _ in range(self.iters):
            P = P / (P.sum(dim=-1, keepdim=True) + 1e-6)
            P = P / (P.sum(dim=-2, keepdim=True) + 1e-6)
        return P

    def read(self, X: torch.Tensor):
        # X: [B, T, S, D]
        B, T, S, D = X.shape
        flat = F.rms_norm(X.reshape(B, T, S * D), (S * D,), eps=1e-6)
        raw = self.proj(flat).float()
        h_res_l, h_pre_l, h_post_l = raw.split((S * S, S, S), dim=-1)
        H_res = self._sinkhorn(self.alpha[0] * h_res_l.view(B, T, S, S) + self.b_res)
        H_pre = torch.sigmoid(self.alpha[1] * h_pre_l + self.b_pre)
        H_post = 2.0 * torch.sigmoid(self.alpha[2] * h_post_l + self.b_post)
        u = torch.einsum("bts,btsd->btd", H_pre.to(X.dtype), X)
        return u, H_res.to(X.dtype), H_post.to(X.dtype)

    def write(self, X: torch.Tensor, y: torch.Tensor, H_res: torch.Tensor, H_post: torch.Tensor) -> torch.Tensor:
        return torch.einsum("btij,btjd->btid", H_res, X) + H_post.unsqueeze(-1) * y.unsqueeze(-2)


class AttnBranch(nn.Module):
    def __init__(self, d: int, n_head: int, n_kv_head: int, use_bfo: bool, use_bf_rope: bool):
        super().__init__()
        self.d = d
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = d // n_head
        self.attn_norm = RMSNorm(d)
        self.q_proj = nn.Linear(d, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.bf_o = ButterflyO(n_head, self.head_dim, theta_scale=4.0) if use_bfo else None
        self.bf_rope = ButterflyRoPE(d, n_head, n_kv_head, self.head_dim, rank=32) if use_bf_rope else None
        self._last_pre_oproj_outlier: float = 0.0

    def forward(self, u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, record_outlier: bool = False):
        B, T, D = u.shape
        un = self.attn_norm(u)
        q = apply_rope(self.q_proj(un).view(B, T, self.n_head, self.head_dim), cos, sin)
        k = apply_rope(self.k_proj(un).view(B, T, self.n_kv_head, self.head_dim), cos, sin)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-6)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-6)
        v = self.v_proj(un).view(B, T, self.n_kv_head, self.head_dim)
        if self.bf_rope is not None:
            q, k = self.bf_rope(q, k, un)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        ).transpose(1, 2)
        if self.bf_o is not None:
            y = self.bf_o(y)
        y_flat = y.reshape(B, T, D)
        if record_outlier:
            with torch.no_grad():
                yf = y_flat.detach().float()
                rms = yf.square().mean().sqrt().item() + 1e-8
                self._last_pre_oproj_outlier = float(yf.abs().max().item() / rms)
        return self.o_proj(y_flat), un


class MlpBranch(nn.Module):
    def __init__(self, d: int, ffn: int):
        super().__init__()
        self.mlp_norm = RMSNorm(d)
        self.w13 = nn.Linear(d, 2 * ffn, bias=False)
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward(self, h: torch.Tensor):
        hn = self.mlp_norm(h)
        g, up = self.w13(hn).chunk(2, dim=-1)
        return self.w2(F.silu(g) * up), hn


class TransformerBlock(nn.Module):
    def __init__(self, d: int, n_head: int, n_kv_head: int, ffn: int, use_bfo: bool, use_bf_rope: bool):
        super().__init__()
        self.attn = AttnBranch(d, n_head, n_kv_head, use_bfo=use_bfo, use_bf_rope=use_bf_rope)
        self.mlp = MlpBranch(d, ffn)

    @property
    def _last_pre_oproj_outlier(self) -> float:
        return self.attn._last_pre_oproj_outlier

    def forward(self, u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, record_outlier: bool = False):
        ya, un = self.attn(u, cos, sin, record_outlier=record_outlier)
        ym, _ = self.mlp(u + ya)
        return ya + ym, un


class ScalingLM(nn.Module):
    def __init__(self, arch: str, scale: str, vocab_size: int = 32768, use_bfo_with_clb: bool = False, clb_stride: int = 1, haar_fp8_mem: bool = True, loop_boundary_rot: float = 0.0, clb_rank_h: int = 0, clb_fse: int = 1):
        super().__init__()
        if arch == "clb_v23" and use_bfo_with_clb:
            raise ValueError("arch='clb_v23' is strictly pure Canonical Clean-CLB v23 (0 ButterflyO allowed)")
        p = SCALE_PRESETS[scale]
        self.arch = arch
        self.scale = scale
        self.n_layer = p["n_layer"]
        self.loops = p["loops"]
        self.eff_layers = self.n_layer * self.loops
        self.d = p["d"]
        self.n_head = p["n_head"]
        self.head_dim = self.d // self.n_head
        self.clb_stride = int(clb_stride)

        self.embed = nn.Embedding(vocab_size, self.d)
        nn.init.normal_(self.embed.weight, std=0.02)
        use_bfo = (arch == "tier2_bfo") or (use_bfo_with_clb and arch in ("clb_s4", "haar_s4"))
        use_rope = (arch == "tier2_bfo")
        self.blocks = nn.ModuleList([
            TransformerBlock(self.d, p["n_head"], p["n_kv_head"], p["ffn"],
                             use_bfo=use_bfo, use_bf_rope=(use_rope and i >= self.n_layer - 2))
            for i in range(self.n_layer)
        ])
        self.final_norm = RMSNorm(self.d)
        self.lm_head = nn.Linear(self.d, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=self.d ** -0.5)

        self.mhc_subs = None
        self.clb_seed = None
        self.clb_steps = None
        if arch == "mhc":
            self.mhc_subs = nn.ModuleList([MHCSublayer(self.d, streams=4) for _ in range(2 * self.eff_layers)])
        elif arch == "clb_v23":
            n_sub = self.eff_layers if self.clb_stride == 2 else 2 * self.eff_layers
            rh = int(clb_rank_h) if int(clb_rank_h) > 0 else int(p["v23_rh"])
            self.clb_seed = CleanCLBV23Seed(self.d, dh=64)
            self.clb_steps = nn.ModuleList([
                CleanCLBV23Step(
                    width=self.d, depth=self.eff_layers, sublayer_idx=i, rank_h=rh,
                    roles_out=1, dh=64, full_stream_enc=bool(clb_fse),
                    eps_pos=0.08, eps_neg=0.68,
                )
                for i in range(n_sub)
            ])
        elif arch == "clb_s4":
            n_sub = self.eff_layers if self.clb_stride == 2 else 2 * self.eff_layers
            self.clb_seed = CleanCLBSeed(self.d, streams=4, dh=64, attn_roles=1, scale_locked=True)
            self.clb_steps = nn.ModuleList([
                CleanCLBStep(self.d, n_layer=self.eff_layers, layer_idx=i, streams=4, dh=64,
                             n_roles_out=1, rank_h=p["clb_rh"], ctrl_act="linear",
                             use_wphi=False, eps_pos=0.06, eps_neg=0.50, scale_locked=True)
                for i in range(n_sub)
            ])
        elif arch == "haar_s4":
            n_sub = self.eff_layers if self.clb_stride == 2 else 2 * self.eff_layers
            sub_per_loop = self.n_layer if self.clb_stride == 2 else 2 * self.n_layer
            self.clb_steps = nn.ModuleList([
                HaarCLBStep(self.d, n_layer=self.eff_layers, layer_idx=i, dh=64, rank_h=p["clb_rh"],
                            eps_pos=0.06, eps_neg=0.50, use_fp8_memory=haar_fp8_mem)
                for i in range(n_sub)
            ])
            # Carbon-High Loop-Boundary 20-deg Register-Advance Prior (preserves Rank-4 round-robin write seeds!)
            if self.loops > 1 and loop_boundary_rot > 0.0:
                with torch.no_grad():
                    for i, st in enumerate(self.clb_steps):
                        lp = i // sub_per_loop
                        # At each loop handoff boundary (last sublayer of loop r < R-1), rotate fg <-> scratch by ~20 deg!
                        if ((i + 1) % sub_per_loop == 0) and (lp < self.loops - 1):
                            slot = lp % 3
                            st.router.p_0[:, slot] = float(loop_boundary_rot)       # a[slot]
                            st.router.p_0[:, 3 + ((slot + 1) % 3)] = -0.5 * float(loop_boundary_rot)  # b[next]

        self._cos_cache: tuple[int, torch.Tensor, torch.Tensor] | None = None
        self._last_norm_ratio: float = 1.0
        self._last_mri: dict[str, float] = {}

    def _get_rope(self, T: int, device: torch.device, dtype: torch.dtype):
        if self._cos_cache is None or self._cos_cache[0] < T or self._cos_cache[1].device != device:
            inv_freq = 1.0 / (100000.0 ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
            t = torch.arange(T, device=device, dtype=torch.float32)
            freqs = torch.outer(t, inv_freq)
            cos = freqs.cos().to(dtype).view(1, T, 1, self.head_dim // 2)
            sin = freqs.sin().to(dtype).view(1, T, 1, self.head_dim // 2)
            self._cos_cache = (T, cos, sin)
        return self._cos_cache[1][:, :T].to(dtype), self._cos_cache[2][:, :T].to(dtype)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor, record_diag: bool = False) -> torch.Tensor:
        B, T = idx.shape
        x0 = self.embed(idx)
        cos, sin = self._get_rope(T, x0.device, x0.dtype)
        norm0 = x0.detach().float().square().mean().sqrt().item() + 1e-8 if record_diag else 1.0
        h_seq: list[torch.Tensor] = [x0.detach()] if record_diag else []
        mri_stream: dict[str, float] = {}
        snap_every = max(1, self.n_layer // 8) if self.loops == 1 else self.n_layer

        if self.arch in ("dense", "tier2_bfo"):
            u = x0
            for _lp in range(self.loops):
                for bi, blk in enumerate(self.blocks):
                    yb, _ = blk(u, cos, sin, record_outlier=record_diag)
                    u = u + yb
                    if record_diag and self.loops == 1 and ((bi + 1) % snap_every == 0 or bi == self.n_layer - 1):
                        h_seq.append(u.detach())
                if record_diag and self.loops > 1:
                    h_seq.append(u.detach())
        elif self.arch == "mhc":
            X = x0.unsqueeze(-2).expand(B, T, 4, self.d).clone()
            s_idx = 0
            for _lp in range(self.loops):
                for bi, blk in enumerate(self.blocks):
                    u_a, hr, hp = self.mhc_subs[s_idx].read(X)
                    ya, _ = blk.attn(u_a, cos, sin, record_outlier=record_diag)
                    X = self.mhc_subs[s_idx].write(X, ya, hr, hp)
                    s_idx += 1
                    u_m, hr, hp = self.mhc_subs[s_idx].read(X)
                    ym, _ = blk.mlp(u_m)
                    X = self.mhc_subs[s_idx].write(X, ym, hr, hp)
                    s_idx += 1
                    if record_diag and self.loops == 1 and ((bi + 1) % snap_every == 0 or bi == self.n_layer - 1):
                        h_seq.append(X.mean(dim=-2).detach())
                if record_diag and self.loops > 1:
                    h_seq.append(X.mean(dim=-2).detach())
            if record_diag:
                mri_stream = compute_stream_mri(X)
            u = X.mean(dim=-2)
        elif self.arch == "clb_v23":
            xh, sc, u = self.clb_seed(x0)
            s_idx = 0
            for _lp in range(self.loops):
                for bi, blk in enumerate(self.blocks):
                    if self.clb_stride == 2:
                        u_in = u
                        yb, _ = blk(u_in, cos, sin, record_outlier=record_diag)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, yb, u_in, record_ctrl=record_diag)
                        s_idx += 1
                    else:
                        u_a = u
                        ya, _ = blk.attn(u_a, cos, sin, record_outlier=record_diag)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, ya, u_a, record_ctrl=record_diag)
                        s_idx += 1
                        u_m = u
                        ym, _ = blk.mlp(u_m)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, ym, u_m, record_ctrl=record_diag)
                        s_idx += 1
                    if record_diag and self.loops == 1 and ((bi + 1) % snap_every == 0 or bi == self.n_layer - 1):
                        h_seq.append(u.detach())
                if record_diag and self.loops > 1:
                    h_seq.append(u.detach())
            if record_diag:
                g_cnt = self.d // 64
                x_full = (xh.detach().float() * sc.detach().float().unsqueeze(-1).unsqueeze(-1)).view(B, T, g_cnt, 4, 64)
                mri_stream = compute_stream_mri(x_full, x0_anchor=x0.detach().view(B, T, g_cnt, 64))
                mri_stream["sc_max"] = round(float(sc.detach().float().amax().item()), 4)
                mri_stream.update(collect_v23_steps_mri(self.clb_steps))
        elif self.arch == "clb_s4":
            xh, sc, u = self.clb_seed(x0)
            s_idx = 0
            for _lp in range(self.loops):
                for bi, blk in enumerate(self.blocks):
                    if self.clb_stride == 2:
                        yb, un = blk(u, cos, sin, record_outlier=record_diag)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, yb, un)
                        s_idx += 1
                    else:
                        ya, un = blk.attn(u, cos, sin, record_outlier=record_diag)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, ya, un)
                        s_idx += 1
                        ym, mn = blk.mlp(u)
                        xh, sc, u = self.clb_steps[s_idx](xh, sc, ym, mn)
                        s_idx += 1
                    if record_diag and self.loops == 1 and ((bi + 1) % snap_every == 0 or bi == self.n_layer - 1):
                        h_seq.append(u.detach())
                if record_diag and self.loops > 1:
                    h_seq.append(u.detach())
            if record_diag:
                x_full = (xh.detach().float() * sc.detach().float().unsqueeze(-1).unsqueeze(-1)) if sc is not None else xh.detach().float()
                mri_stream = compute_stream_mri(x_full)
        elif self.arch == "haar_s4":
            m_st, m_sc = self.clb_steps[0].init_memory(x0)
            u = x0
            s_idx = 0
            ctrl_snaps = []
            for _lp in range(self.loops):
                for bi, blk in enumerate(self.blocks):
                    if self.clb_stride == 2:
                        yb, un = blk(u, cos, sin, record_outlier=record_diag)
                        u, m_st, m_sc = self.clb_steps[s_idx](u, m_st, m_sc, yb, un, record_ctrl=record_diag)
                        if record_diag and self.clb_steps[s_idx]._last_ctrl_out is not None:
                            ctrl_snaps.append(self.clb_steps[s_idx]._last_ctrl_out)
                        s_idx += 1
                    else:
                        ya, un = blk.attn(u, cos, sin, record_outlier=record_diag)
                        u, m_st, m_sc = self.clb_steps[s_idx](u, m_st, m_sc, ya, un, record_ctrl=record_diag)
                        if record_diag and self.clb_steps[s_idx]._last_ctrl_out is not None:
                            ctrl_snaps.append(self.clb_steps[s_idx]._last_ctrl_out)
                        s_idx += 1
                        ym, mn = blk.mlp(u)
                        u, m_st, m_sc = self.clb_steps[s_idx](u, m_st, m_sc, ym, mn, record_ctrl=record_diag)
                        if record_diag and self.clb_steps[s_idx]._last_ctrl_out is not None:
                            ctrl_snaps.append(self.clb_steps[s_idx]._last_ctrl_out)
                        s_idx += 1
                    if record_diag and self.loops == 1 and ((bi + 1) % snap_every == 0 or bi == self.n_layer - 1):
                        h_seq.append(u.detach())
                if record_diag and self.loops > 1:
                    h_seq.append(u.detach())
            if record_diag:
                G, Dh = self.d // 64, 64
                u_g = u.detach().view(B, T, G, Dh)
                m_raw = m_st[0] if isinstance(m_st, tuple) else m_st
                if m_sc is not None:
                    bias_inv = (1.0 / FP8_BIAS) if getattr(self.clb_steps[0], "use_fp8_memory", False) else 1.0
                    m_full = m_raw.detach().float() * (bias_inv * m_sc.detach().float().unsqueeze(-1).unsqueeze(-1))
                else:
                    m_full = m_raw.detach().float()
                mri_stream = compute_stream_mri(u_fg=u_g, m_mem=m_full, x0_anchor=x0.detach().view(B, T, G, Dh))
                if ctrl_snaps:
                    c_all = torch.stack(ctrl_snaps, dim=0)  # [L, B, T, G, 14]
                    st0 = self.clb_steps[0]
                    gam = carry_gamma_ref(c_all[..., 6:10].float(), st0.eps_pos, st0.eps_neg)
                    mri_stream.update(compute_ctrl_mri(rot=c_all[..., :6], gamma=gam, write=c_all[..., 10:14], rot_kind="haar_dh"))

        if record_diag:
            self._last_norm_ratio = float((u.detach().float().square().mean().sqrt().item() + 1e-8) / norm0)
            mri = compute_loop_mri(h_seq)
            mri.update(mri_stream)
            self._last_mri = mri
        logits = self.lm_head(self.final_norm(u))
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))


class ClimbMix32KLoader:
    """Streams real ClimbMix-400B shards tokenized with the official NextTransformer 32K BPE tokenizer."""

    def __init__(self, resources_dir: Path, seq_len: int, rank: int, world: int, is_val: bool = False):
        self.seq_len = int(seq_len)
        self.rank = int(rank)
        self.world = int(world)
        tok_dir = resources_dir / "tokenizer"
        with open(tok_dir / "tokenizer.pkl", "rb") as f:
            self.enc = pickle.load(f)
        self.token_bytes = torch.load(tok_dir / "token_bytes.pt", map_location="cpu", weights_only=True)
        self.bos_id = self.enc.encode_single_token("<|bos|>")

        data_dir = resources_dir / "base_data_climbmix"
        if is_val:
            self.shards = [data_dir / "shard_06542.parquet"]
        else:
            all_s = sorted(data_dir.glob("shard_*.parquet"))
            self.shards = [s for s in all_s if s.name != "shard_06542.parquet"]
        self._buf: list[int] = []
        self._shard_idx = rank % len(self.shards) if not is_val else 0
        self._rg_idx = 0
        self._pf = None
        self.is_val = is_val

    def _refill(self, min_tokens: int):
        while len(self._buf) < min_tokens:
            if self._pf is None:
                self._pf = pq.ParquetFile(self.shards[self._shard_idx])
                self._rg_idx = self.rank if self.is_val else 0
            if self._rg_idx >= self._pf.num_row_groups:
                self._pf = None
                step = 1 if self.is_val else self.world
                self._shard_idx = (self._shard_idx + step) % len(self.shards)
                continue
            texts = self._pf.read_row_group(self._rg_idx, columns=["text"]).column("text").to_pylist()
            self._rg_idx += self.world if self.is_val else 1
            encoded = self.enc.encode_ordinary_batch(texts, num_threads=4)
            bos = self.bos_id
            for ids in encoded:
                self._buf.append(bos)
                self._buf.extend(ids)

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        need = batch_size * self.seq_len + 1
        self._refill(need)
        chunk = self._buf[:need]
        del self._buf[: batch_size * self.seq_len]
        arr = np.asarray(chunk, dtype=np.int64)
        x = torch.from_numpy(arr[:-1].reshape(batch_size, self.seq_len))
        y = torch.from_numpy(arr[1:].reshape(batch_size, self.seq_len))
        return x, y

    def reset(self):
        self._buf.clear()
        self._pf = None
        self._shard_idx = 0 if self.is_val else (self.rank % len(self.shards))
        self._rg_idx = 0


def apply_fp8(model: nn.Module, recipe: str = "tensorwise") -> int:
    from torchao.float8 import convert_to_float8_training, Float8LinearConfig
    cfg = Float8LinearConfig.from_recipe_name(recipe)
    n = 0

    def filt(mod: nn.Module, fqn: str) -> bool:
        nonlocal n
        if not isinstance(mod, nn.Linear):
            return False
        # Strictly quantize 2D backbone Attention/MLP projections; keep lm_head, ButterflyO, ButterflyRoPE,
        # Clean-CLB & mHC small routers in FP32/BF16 (CONTRACT.md §3 & Issue #1 §2.4!)
        if fqn == "lm_head" or "bf_rope" in fqn or "mhc_subs" in fqn or "clb_" in fqn or ".router." in fqn:
            return False
        if mod.in_features % 16 == 0 and mod.out_features % 16 == 0:
            n += 1
            return True
        return False

    convert_to_float8_training(model, config=cfg, module_filter_fn=filt)
    return n


@torch.no_grad()
def eval_bpb(model: nn.Module, val_loader: ClimbMix32KLoader, n_batches: int, batch_size: int, device: torch.device) -> float:
    model.eval()
    val_loader.reset()
    tok_bytes = val_loader.token_bytes.to(device)
    total_nats = torch.zeros(1, device=device, dtype=torch.float64)
    total_bytes = torch.zeros(1, device=device, dtype=torch.float64)
    for _ in range(n_batches):
        x, y = val_loader.next_batch(batch_size)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        b = tok_bytes[y].double().sum()
        total_nats += loss.double() * y.numel()
        total_bytes += b
    dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    model.train()
    return float((total_nats / (math.log(2.0) * total_bytes)).item())


def main():
    signal.signal(signal.SIGTERM, _on_sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--resources", type=Path, default=Path(os.environ.get("NEXTT_RESOURCES", "data/resources_official")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scale", type=str, required=True, choices=list(SCALE_PRESETS.keys()))
    ap.add_argument("--arch", type=str, required=True, choices=["dense", "mhc", "tier2_bfo", "clb_s4", "haar_s4", "clb_v23"])
    ap.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp8"])
    ap.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["tensorwise", "rowwise"])
    ap.add_argument("--bfo-with-clb", action="store_true")
    ap.add_argument("--clb-stride", type=int, default=1, choices=[1, 2])
    ap.add_argument("--clb-rank-h", type=int, default=0, help="Override Clean-CLB v23 rank_h (0 = scale preset)")
    ap.add_argument("--clb-fse", type=int, default=1, choices=[0, 1], help="Clean-CLB v23 full_stream_enc (default 1)")
    ap.add_argument("--haar-fp8-mem", action="store_true", default=True)
    ap.add_argument("--no-haar-fp8-mem", dest="haar_fp8_mem", action="store_false")
    ap.add_argument("--loop-boundary-rot", type=float, default=0.0, help="Loop-handoff Double-Householder rotation prior (e.g. 0.35 for ~20 deg)")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)  # 8 * 8 * 8 * 2048 = 1,048,576 tok/step
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=0.0, help="0.0 = unclipped (pure stability stress test!)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-batches", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--smoke-gate", action="store_true")
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    torch.manual_seed(42)
    model = ScalingLM(
        args.arch, args.scale, use_bfo_with_clb=args.bfo_with_clb, clb_stride=args.clb_stride,
        haar_fp8_mem=args.haar_fp8_mem, loop_boundary_rot=args.loop_boundary_rot,
        clb_rank_h=args.clb_rank_h, clb_fse=args.clb_fse,
    ).to(device=device, dtype=torch.bfloat16)
    v23_steps = cast_clb_v23_fp32_(model)
    n_params = sum(p.numel() for p in model.parameters())
    n_fp8 = apply_fp8(model, args.fp8_recipe) if args.precision == "fp8" else 0
    if args.precision == "fp8":
        assert n_fp8 > 0, "FP8 requested but 0 Linear layers were converted!"

    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    split_sub = (args.arch == "mhc") or (args.arch in ("clb_s4", "haar_s4", "clb_v23") and args.clb_stride == 1)
    for blk in model.blocks:
        if split_sub:
            fully_shard(blk.attn, mp_policy=mp)
            fully_shard(blk.mlp, mp_policy=mp)
        else:
            fully_shard(blk, mp_policy=mp)
    if v23_steps:
        shard_clb_v23_fp32_(v23_steps, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp)

    # Parameter groups: wd=0 on norms, embeddings, ButterflyO.theta, CLB identity params, and ALL 5 v23 1-D params!
    dec, nodec, clb_dec, clb_nodec, v23_nodec = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if args.arch == "clb_v23" and is_clean_clb_v23_param(n):
            v23_nodec.append(p)
        elif is_clean_clb_param(n) or ".bf_o." in n or "bf_rope" in n or "clb_" in n:
            if n.endswith((".R_c0", ".R_c_next", ".p_0", ".theta")) or p.ndim < 2:
                clb_nodec.append(p)
            else:
                clb_dec.append(p)
        elif p.ndim < 2 or "norm" in n or "embed" in n:
            nodec.append(p)
        else:
            dec.append(p)
    groups = [{"params": dec, "lr": args.lr, "weight_decay": args.wd}, {"params": nodec, "lr": args.lr, "weight_decay": 0.0}]
    if clb_dec:
        groups.append({"params": clb_dec, "lr": args.lr, "weight_decay": 0.01})
    if clb_nodec:
        groups.append({"params": clb_nodec, "lr": args.lr, "weight_decay": 0.0})
    if v23_nodec:
        groups.append({"params": v23_nodec, "lr": args.lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    start_step = load_ckpt(args.out_dir, model, opt)

    fwd = torch.compile(model, fullgraph=False) if args.compile else model
    train_loader = ClimbMix32KLoader(args.resources, args.seq_len, rank, world, is_val=False)
    val_loader = ClimbMix32KLoader(args.resources, args.seq_len, rank, world, is_val=True)

    # Fast-forward train loader deterministically on resume
    for _ in range(start_step * args.accum):
        train_loader.next_batch(args.micro_batch)

    if rank == 0:
        cfg_d = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        cfg_d.update({"gpu": torch.cuda.get_device_name(device), "world": world, "n_params": n_params, "n_fp8_lin": n_fp8})
        (args.out_dir / "resolved_config.json").write_text(json.dumps(cfg_d, indent=2) + "\n")
        print(f"=== SCALING LAB | {args.scale} | {args.arch} | {args.precision}({n_fp8}) | params={n_params/1e9:.3f}B | GPU={torch.cuda.get_device_name(device)} | resume={start_step} ===", flush=True)

    metrics_path = args.out_dir / "metrics.jsonl"
    toks_per_step = world * args.micro_batch * args.accum * args.seq_len
    gn_hist: list[float] = []
    max_gn_500 = 0.0
    n_spikes = 0
    t_last_save = time.time()

    for step in range(start_step, args.steps):
        time_save_req = int((time.time() - t_last_save) > 720.0)
        sync_flags = torch.tensor([int(_STOP), time_save_req], device=device, dtype=torch.int32)
        dist.all_reduce(sync_flags, op=dist.ReduceOp.MAX)
        if bool(sync_flags[0].item()):
            save_ckpt(args.out_dir, step, model, opt, rank)
            break
        time_save_sync = bool(sync_flags[1].item())
        t0 = time.perf_counter()
        # Cosine LR schedule
        if step < args.warmup:
            lr_mult = float(step + 1) / float(max(1, args.warmup))
        else:
            prog = min(1.0, float(step - args.warmup) / float(max(1, args.steps - args.warmup)))
            lr_mult = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_mult

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        want_diag = ((step + 1) % 50 == 0) or (step == 0)
        for mi in range(args.accum):
            x, y = train_loader.next_batch(args.micro_batch)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = fwd(x, y, record_diag=(want_diag and mi == 0)) / args.accum
            l.backward()
            loss_acc += float(l.detach().item())

        if args.grad_clip > 0.0:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item())
        opt.step()
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0

        lt = torch.tensor([loss_acc], device=device, dtype=torch.float64)
        dist.all_reduce(lt, op=dist.ReduceOp.AVG)
        tloss = float(lt.item())
        step_done = step + 1
        tokens_done = step_done * toks_per_step

        if step_done >= 500:
            max_gn_500 = max(max_gn_500, gn)
            if len(gn_hist) >= 20:
                med = sorted(gn_hist[-50:])[len(gn_hist[-50:]) // 2]
                if gn > 3.0 * max(med, 1e-4):
                    n_spikes += 1
        gn_hist.append(gn)

        if rank == 0 and (step_done <= 5 or step_done % 25 == 0 or step_done == args.steps):
            out_max = max((b._last_pre_oproj_outlier for b in model.blocks), default=0.0)
            tps = toks_per_step / max(dt_s, 1e-6)
            pgb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "event": "train", "step": step_done, "tokens": tokens_done, "loss": tloss,
                "gn": gn, "max_gn_500": max_gn_500, "spikes_500": n_spikes,
                "pre_oproj_outlier_max": round(out_max, 2), "norm_ratio": round(model._last_norm_ratio, 3),
                "s_step": round(dt_s, 4), "tok_s": round(tps, 1), "peak_gib": round(pgb, 2),
                "mri": dict(model._last_mri),
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            mri_s = ""
            if model._last_mri:
                m = model._last_mri
                parts = []
                if "erank" in m:
                    parts.append(f"sRank={m['erank']:.2f}/gMax={m.get('g_max',0):.2f}/mU={m.get('rho_m_u',0):.2f}")
                if "rot_deg_mean" in m:
                    parts.append(f"rot={m['rot_deg_mean']:.1f}±{m.get('rot_deg_std',0):.1f}°/g10={m.get('gam_p10',1):.2f}")
                if "rc_min_global" in m:
                    parts.append(f"rcMin={m['rc_min_global']:.3f}/scMx={m.get('sc_max',1):.1f}")
                if "loop_cos_last" in m:
                    parts.append(f"lCos={m['loop_cos_last']:.3f}/lRank={m.get('loop_state_eff_rank',0):.2f}")
                if parts:
                    mri_s = " | " + " ".join(parts)
            print(f"step {step_done:5d}/{args.steps} | {tokens_done/1e9:.2f}B | loss={tloss:.4f} | gn={gn:.3f} (max500={max_gn_500:.3f}, spk={n_spikes}) | out={out_max:.1f}x | nr={model._last_norm_ratio:.2f}{mri_s} | {dt_s:.2f}s ({tps/1e3:.1f}k) | {pgb:.1f}G", flush=True)

        if step_done % args.eval_every == 0 or step_done == args.steps:
            bpb = eval_bpb(model, val_loader, args.val_batches, args.micro_batch, device)
            if rank == 0:
                rec = {"event": "val", "step": step_done, "tokens": tokens_done, "val_bpb": bpb, "max_gn_500": max_gn_500, "spikes_500": n_spikes}
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[VAL step {step_done:5d}] {args.scale}/{args.arch}/{args.precision} val_bpb={bpb:.6f} max_gn_500={max_gn_500:.3f} spikes={n_spikes}", flush=True)

        need_save = (step_done % args.save_every == 0) or (step_done == args.steps) or time_save_sync
        if args.smoke_gate and step_done == 7:
            need_save = True
        if need_save:
            save_ckpt(args.out_dir, step_done, model, opt, rank)
            t_last_save = time.time()
            if args.smoke_gate and step_done == 7:
                bpb_before = eval_bpb(model, val_loader, 4, args.micro_batch, device)
                rstep = load_ckpt(args.out_dir, model, opt)
                bpb_after = eval_bpb(model, val_loader, 4, args.micro_batch, device)
                diff = abs(bpb_before - bpb_after)
                if rank == 0:
                    print(f"[SMOKE_GATE] step={rstep} save->reload bpb_before={bpb_before:.8f} bpb_after={bpb_after:.8f} diff={diff:.2e}", flush=True)
                assert rstep == 7 and diff < 1e-6, f"Reload parity failed: diff={diff}"
                break

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
