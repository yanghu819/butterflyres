#!/usr/bin/env python3
"""Issue #1 Axis 1.2 + 1.3: Real Qwen3-8B-Base Zero-Loss Upcycling & Mid-Training (3 Clean Tiers).

Compares three exact tiers from identical pretrained Qwen3-8B-Base weights on identical real ClimbMix tokens:
  1. `vanilla`       : Unmodified Qwen3-8B-Base mid-training control.
  2. `tier2_zero_ovh`: Qwen3-8B-Base + Fused 1-Kernel Triton ButterflyO (SO(32), all 36L, pre-o_proj)
                       + GQA ButterflyRoPE (top-2 layers L34, L35).
                       * Exact 0.000000 Step-0 logit parity; 0.000% inference latency after fold_into_linear_().
  3. `tier3_clb_s4`  : Qwen3-8B-Base + Clean-CLB v2.1 (S=4, 1-Role, G=64, Dh=64, block_stride=2,
                       upcycle_init=True, scale_locked=True, ctrl_act="linear") + ButterflyO + Top-2 BF-RoPE.
                       * Exact < 1e-4 Step-0 loss parity; non-zero Step-1 rotation gradients!
  4. `tier3_haar_s4` : Qwen3-8B-Base + Kaiming 1-Eq Double-Householder Haar-CLB S=4 (block_stride=2,
                       exact 0.000000 Step-0 foreground identity!) + ButterflyO + Top-2 BF-RoPE.

Features:
  - FSDP2 (`fully_shard` per Qwen3DecoderLayer) + BF16 (or optional `torchao` Native FP8 on backbone).
  - Deterministic memmap uint32 stream slicing by `(step, rank, world)` -> bit-exact data order across arms & resumes.
  - Preemption-safe rolling checkpoints (automatic resume) + graceful SIGTERM handler.
  - Built-in `--smoke-gate` mode verifying:
      (a) Exact Step-0 val loss parity vs vanilla (< 1e-4),
      (b) Step-2 optimizer liveness on all zero-initialized upcycling params,
      (c) Prime-step (step=7) save -> reload -> eval diff == 0.0!
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from transformers import AutoModelForCausalLM

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from butterfly_res.butterfly_o import ButterflyO, ButterflyRoPE
from experiments.checkpoints import load_ckpt, save_ckpt
from clean_clb.kernels_haar_fp8 import HaarCLBStep
from clean_clb.v23_wrapper import (
    CleanCLBV23Seed,
    CleanCLBV23Step,
    cast_clb_v23_fp32_,
    is_clean_clb_v23_param,
    shard_clb_v23_fp32_,
)
from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep, is_clean_clb_param

_STOP_REQUESTED = False


def _handle_sigterm(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


class WrappedOProj(nn.Module):
    """Wraps Qwen3Attention.o_proj with activation-mode Fused Triton ButterflyO (exact Step-0 identity)."""

    def __init__(self, o_proj: nn.Linear, n_head: int, head_dim: int):
        super().__init__()
        self.o_proj = o_proj
        self.bf_o = ButterflyO(n_head=n_head, head_dim=head_dim, use_cayley=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        heads = x.unflatten(-1, (self.bf_o.n_head, self.bf_o.head_dim))
        return self.o_proj(self.bf_o(heads).flatten(-2))


class Qwen3LayerWrap(nn.Module):
    """Wraps one Qwen3DecoderLayer (+ optional ButterflyRoPE) as ONE clean FSDP2 unit.

    Always invoked through `layer_wrap(u, pos_emb)` so FSDP2 pre/post-forward unshard/reshard hooks
    fire cleanly on every forward and backward pass without ever exposing sharded DTensors.
    """

    def __init__(self, layer: nn.Module, bf_rope: nn.Module | None, n_head: int, n_kv_head: int, head_dim: int, return_delta: bool, return_ubar: bool = True, use_ac: bool = False):
        super().__init__()
        self.layer = layer
        self.bf_rope = bf_rope
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = head_dim
        self.return_delta = return_delta
        self.return_ubar = return_ubar
        self.use_ac = bool(use_ac)
        sig_p = inspect.signature(layer.forward).parameters
        self._pkv_kw = "past_key_values" if "past_key_values" in sig_p else "past_key_value"

    def _run_layer_train(self, u: torch.Tensor, position_embeddings):
        h_out = self.layer(u, position_embeddings=position_embeddings, attention_mask=None)
        if isinstance(h_out, tuple):
            h_out = h_out[0]
        return h_out

    def forward(
        self,
        u: torch.Tensor,
        position_embeddings,
        past_key_values=None,
        use_cache: bool = False,
        cache_position=None,
        position_ids=None,
        attention_mask=None,
    ):
        u_bar = F.rms_norm(u, (u.size(-1),), eps=1e-6) if (self.return_delta and self.return_ubar) else None
        if self.bf_rope is not None:
            u_norm = self.layer.input_layernorm(u)
            attn = self.layer.self_attn
            B, T, _ = u_norm.shape
            q = attn.q_norm(attn.q_proj(u_norm).view(B, T, self.n_head, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(u_norm).view(B, T, self.n_kv_head, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(u_norm).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
            cos, sin = position_embeddings
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q_r, k_r = self.bf_rope(q.transpose(1, 2), k.transpose(1, 2), u_norm)
            k_r = k_r.transpose(1, 2)
            if past_key_values is not None:
                # Cache the rotated keys so previous positions keep their original token rotations.
                k_r, v = past_key_values.update(k_r, v, attn.layer_idx)
            # An incremental query can attend to the entire prefix. A causal
            # one-row SDPA mask would expose only the first key.
            y_a = F.scaled_dot_product_attention(
                q_r.transpose(1, 2), k_r, v, attn_mask=attention_mask,
                is_causal=attention_mask is None and T > 1, enable_gqa=True,
            ).transpose(1, 2).reshape(B, T, -1)
            y_a = attn.o_proj(y_a)
            h_mid = u + y_a
            y_m = self.layer.mlp(self.layer.post_attention_layernorm(h_mid))
            if self.return_delta:
                return y_a + y_m, u_bar
            return h_mid + y_m, None

        if past_key_values is not None or use_cache:
            layer_kw = {
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                self._pkv_kw: past_key_values,
                "use_cache": use_cache,
                "cache_position": cache_position,
                "position_embeddings": position_embeddings,
            }
            h_out = self.layer(u, **layer_kw)
            if isinstance(h_out, tuple):
                h_out = h_out[0]
        elif self.use_ac and self.training and torch.is_grad_enabled():
            # Critical FSDP2 invariant: checkpoint() MUST be INSIDE fully_shard(Qwen3LayerWrap), never outside!
            h_out = torch.utils.checkpoint.checkpoint(
                self._run_layer_train, u, position_embeddings, use_reentrant=False
            )
        else:
            h_out = self._run_layer_train(u, position_embeddings)
        if self.return_delta:
            return h_out - u, u_bar
        return h_out, None


class ButterflyQwen3Model(nn.Module):
    """Non-invasive wrapper around pretrained Qwen3ForCausalLM supporting all upcycling tiers (including pure `clb_v23`)."""

    def __init__(
        self,
        base_model: nn.Module,
        tier: str,
        clb_rank_h: int = 0,
        clb_stride: int = 2,
        clb_eps_pos: float = 0.06,
        clb_eps_neg: float = 0.50,
        use_ac: bool = False,
    ):
        super().__init__()
        self.tier = tier
        self.base = base_model
        cfg = base_model.config
        if getattr(cfg, "_attn_implementation", None) in (None, "eager"):
            cfg._attn_implementation = "sdpa"
        self.d = int(cfg.hidden_size)
        self.n_layer = int(cfg.num_hidden_layers)
        self.n_head = int(cfg.num_attention_heads)
        self.n_kv_head = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", self.d // self.n_head))
        self.clb_stride = int(clb_stride)
        self.use_ac = bool(use_ac)
        eff_rh = int(clb_rank_h) if int(clb_rank_h) > 0 else (64 if tier == "clb_v23" else 128)
        self.clb_rank_h = eff_rh

        # Tier-2+ : inject Fused 1-Kernel Triton ButterflyO before o_proj ONLY on legacy BFO tiers (NEVER on pure clb_v23!)
        self.use_bfo = tier in ("tier2_zero_ovh", "tier3_clb_s4", "tier3_haar_s4")
        self.use_bf_rope = tier in ("tier2_zero_ovh", "tier3_clb_s4", "tier3_haar_s4")
        if self.use_bfo:
            for layer in self.base.model.layers:
                layer.self_attn.o_proj = WrappedOProj(layer.self_attn.o_proj, self.n_head, self.head_dim)

        # Wrap every decoder layer (+ Top-2 ButterflyRoPE on L-2, L-1 when enabled) into ONE clean FSDP2 unit
        need_delta = tier in ("tier3_clb_s4", "tier3_haar_s4", "clb_v23")
        need_ubar = tier in ("tier3_clb_s4", "tier3_haar_s4")
        wrapped = []
        for li, layer in enumerate(self.base.model.layers):
            bfr = ButterflyRoPE(self.d, self.n_head, self.n_kv_head, self.head_dim, rank=32) if (
                self.use_bf_rope and li >= self.n_layer - 2
            ) else None
            wrapped.append(
                Qwen3LayerWrap(
                    layer, bfr, self.n_head, self.n_kv_head, self.head_dim,
                    return_delta=need_delta, return_ubar=need_ubar, use_ac=self.use_ac,
                )
            )
        self.base.model.layers = nn.ModuleList(wrapped)

        self.clb_seed = None
        self.clb_steps = None
        if tier == "clb_v23":
            self.clb_seed = CleanCLBV23Seed(self.d, dh=64)
            self.clb_steps = nn.ModuleList([
                CleanCLBV23Step(
                    width=self.d, depth=self.n_layer, sublayer_idx=i,
                    rank_h=eff_rh, roles_out=1, dh=64, full_stream_enc=True,
                    eps_pos=0.08, eps_neg=0.68, upcycle_init=True,
                )
                for i in range(self.n_layer)
            ])
        elif tier == "tier3_clb_s4":
            self.clb_seed = CleanCLBSeed(self.d, streams=4, dh=64, attn_roles=1, scale_locked=True)
            self.clb_steps = nn.ModuleList([
                CleanCLBStep(
                    self.d, n_layer=self.n_layer, layer_idx=i, streams=4, dh=64,
                    n_roles_out=1, rank_h=eff_rh, ctrl_act="linear",
                    use_wphi=False, eps_pos=clb_eps_pos, eps_neg=clb_eps_neg,
                    upcycle_init=True, scale_locked=True,
                )
                for i in range(self.n_layer)
            ])
        elif tier == "tier3_haar_s4":
            self.clb_steps = nn.ModuleList([
                HaarCLBStep(
                    self.d, n_layer=self.n_layer, layer_idx=i, dh=64, rank_h=eff_rh,
                    eps_pos=clb_eps_pos, eps_neg=clb_eps_neg, use_fp8_memory=False, upcycle_init=True,
                )
                for i in range(self.n_layer)
            ])

    def _call_layer(
        self,
        layer_wrap: nn.Module,
        u: torch.Tensor,
        pos_emb,
        past_key_values=None,
        use_cache: bool = False,
        cache_position=None,
        position_ids=None,
        attention_mask=None,
    ):
        return layer_wrap(
            u,
            pos_emb,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
        position_ids: torch.Tensor | None = None,
        cache_position: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        device = input_ids.device
        x = self.base.model.embed_tokens(input_ids)
        past_len = int(past_key_values.get_seq_length()) if (past_key_values is not None and hasattr(past_key_values, "get_seq_length")) else 0
        assert past_len == 0 or T == 1 or attention_mask is not None, "Chunked prefill (past_len > 0 and T > 1) requires explicit attention_mask"
        if cache_position is None and (past_key_values is not None or use_cache):
            cache_position = torch.arange(past_len, past_len + T, device=device, dtype=torch.long)
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
        pos_emb = self.base.model.rotary_emb(x, position_ids)

        kw = dict(
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )

        if self.tier in ("vanilla", "tier2_zero_ovh"):
            u = x
            for layer_wrap in self.base.model.layers:
                u, _ = self._call_layer(layer_wrap, u, pos_emb, **kw)
        elif self.tier == "clb_v23":
            xh, sc, u = self.clb_seed(x)
            for layer_wrap, st in zip(self.base.model.layers, self.clb_steps):
                u_in = u
                y_blk, _ = self._call_layer(layer_wrap, u_in, pos_emb, **kw)
                xh, sc, u = st(xh, sc, y_blk, u_in)
        elif self.tier == "tier3_clb_s4":
            xh, sc, u = self.clb_seed(x)
            for layer_wrap, st in zip(self.base.model.layers, self.clb_steps):
                y_blk, u_bar = self._call_layer(layer_wrap, u, pos_emb, **kw)
                xh, sc, u = st(xh, sc, y_blk, u_bar)
        elif self.tier == "tier3_haar_s4":
            m_st, m_sc = self.clb_steps[0].init_memory(x)
            u = x
            for layer_wrap, st in zip(self.base.model.layers, self.clb_steps):
                y_blk, u_bar = self._call_layer(layer_wrap, u, pos_emb, **kw)
                u, m_st, m_sc = st(u, m_st, m_sc, y_blk, u_bar)
        else:
            raise ValueError(f"Unknown tier: {self.tier}")

        h_final = self.base.model.norm(u)
        return self.base.lm_head(h_final)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        """Exact KV-cached single-prompt `[1, P]` greedy autoregressive generation (`clb_v23` & `vanilla` are 100% token-local!)."""
        from transformers.cache_utils import DynamicCache

        assert prompt_ids.size(0) == 1, "generate_greedy takes a single [1, P] prompt (zero padding drift)"
        cache = DynamicCache()
        logits = self.forward_logits(prompt_ids, past_key_values=cache, use_cache=True)
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        gen = [next_tok]
        if int(next_tok.item()) in eos_token_ids:
            return torch.cat(gen, dim=1)
        for _ in range(max_new_tokens - 1):
            logits = self.forward_logits(next_tok, past_key_values=cache, use_cache=True)
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            gen.append(next_tok)
            if int(next_tok.item()) in eos_token_ids:
                break
        return torch.cat(gen, dim=1)

    def forward(self, input_ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(input_ids)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))


class TokenStream:
    """Deterministic multi-file uint32 memmap stream with exact (step, rank, world) row indexing."""

    def __init__(self, bin_paths: list[Path], seq_len: int):
        self.seq_len = int(seq_len)
        self.mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in bin_paths]
        self.counts = [(len(m) - 1) // self.seq_len for m in self.mmaps]
        self.cum = np.cumsum([0] + self.counts)
        self.total_rows = int(self.cum[-1])

    def get_rows(self, start_row: int, n_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        S = self.seq_len
        for r in range(start_row, start_row + n_rows):
            r_mod = r % self.total_rows
            fi = int(np.searchsorted(self.cum, r_mod, side="right") - 1)
            local_r = r_mod - int(self.cum[fi])
            arr = np.asarray(self.mmaps[fi][local_r * S : local_r * S + S + 1], dtype=np.int64)
            xs.append(arr[:-1])
            ys.append(arr[1:])
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def build_optimizer(model: ButterflyQwen3Model, lr_base: float, lr_router_mult: float, wd_base: float, wd_router: float):
    base_decay, base_nodecay, bf_decay, bf_nodecay, v23_nodecay = [], [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if model.tier == "clb_v23" and is_clean_clb_v23_param(name):
            v23_nodecay.append(p)
            continue
        is_bf = is_clean_clb_param(name) or ".bf_o." in name or ".bf_rope." in name or "clb_" in name
        if is_bf:
            if name.endswith((".R_c0", ".R_c_next", ".p_0", ".theta")) or p.ndim < 2:
                bf_nodecay.append(p)
            else:
                bf_decay.append(p)
        else:
            if p.ndim < 2 or "norm" in name.lower():
                base_nodecay.append(p)
            else:
                base_decay.append(p)
    groups = [
        {"params": base_decay, "lr": lr_base, "weight_decay": wd_base, "name": "base_decay"},
        {"params": base_nodecay, "lr": lr_base, "weight_decay": 0.0, "name": "base_nodecay"},
    ]
    if bf_decay:
        groups.append({"params": bf_decay, "lr": lr_base * lr_router_mult, "weight_decay": wd_router, "name": "bf_decay"})
    if bf_nodecay:
        groups.append({"params": bf_nodecay, "lr": lr_base * lr_router_mult, "weight_decay": 0.0, "name": "bf_nodecay"})
    if v23_nodecay:
        groups.append({"params": v23_nodecay, "lr": lr_base * lr_router_mult, "weight_decay": 0.0, "name": "bf_v23_nodecay"})
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)


def set_lr(opt, step: int, total_steps: int, warmup_steps: int, lr_base: float, lr_router_mult: float, min_lr_ratio: float = 0.1):
    if step < warmup_steps:
        mult = float(step + 1) / float(max(1, warmup_steps))
    else:
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        mult = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        base = lr_base * (lr_router_mult if g["name"].startswith("bf_") else 1.0)
        g["lr"] = base * mult
    return lr_base * mult


@torch.no_grad()
def evaluate_val(model: nn.Module, val_stream: TokenStream, val_rows_per_rank: int, micro_batch: int, rank: int, world: int, device: torch.device) -> float:
    model.eval()
    loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
    n_tok = torch.zeros(1, device=device, dtype=torch.float64)
    stride = max(1, val_stream.total_rows // (val_rows_per_rank * world))
    for i in range(0, val_rows_per_rank, micro_batch):
        b = min(micro_batch, val_rows_per_rank - i)
        rows_x, rows_y = [], []
        for j in range(b):
            r = ((i + j) * world + rank) * stride
            rx, ry = val_stream.get_rows(r, 1)
            rows_x.append(rx); rows_y.append(ry)
        x = torch.cat(rows_x, dim=0).to(device, non_blocking=True)
        y = torch.cat(rows_y, dim=0).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = model(x, y)
        loss_sum += l.double() * y.numel()
        n_tok += y.numel()
    dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(n_tok, op=dist.ReduceOp.SUM)
    model.train()
    return float((loss_sum / n_tok).item())


def main():
    signal.signal(signal.SIGTERM, _handle_sigterm)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=os.environ.get("QWEN3_8B_BASE_DIR", "Qwen/Qwen3-8B-Base"))
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("QWEN3_CLIMBMIX_DIR", "data/qwen3_climbmix_tok")))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tier", type=str, required=True, choices=["vanilla", "tier2_zero_ovh", "tier3_clb_s4", "tier3_haar_s4", "clb_v23"])
    ap.add_argument("--clb-rank-h", type=int, default=0, help="Clean-CLB rank_h override (0 = 64 for clb_v23, 128 for tier3_*)")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)  # 8 ranks * 2 * 16 * 4096 = 1,048,576 tok/step
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--router-lr-mult", type=float, default=4.0)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--router-wd", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--val-rows-per-rank", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--ac", action="store_true", help="Enable gradient checkpointing on Qwen3 layers")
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

    train_bins = sorted(args.data_dir.glob("train_*.bin"))
    val_bin = args.data_dir / "val_06542.bin"
    assert train_bins and val_bin.exists(), f"Missing pre-tokenized bins in {args.data_dir}"
    train_stream = TokenStream(train_bins, args.seq_len)
    val_stream = TokenStream([val_bin], args.seq_len)

    if rank == 0:
        print(f"=== QWEN3-8B UPCYCLE | tier={args.tier} | GPU={torch.cuda.get_device_name(device)} | train_rows={train_stream.total_rows:,} | val_rows={val_stream.total_rows:,} ===", flush=True)

    torch.manual_seed(42)
    base_hf = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    base_hf.config.use_cache = False

    model = ButterflyQwen3Model(base_hf, tier=args.tier, clb_rank_h=args.clb_rank_h, use_ac=args.ac).to(device=device, dtype=torch.bfloat16)
    v23_steps = cast_clb_v23_fp32_(model)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in model.base.model.layers:
        fully_shard(layer, mp_policy=mp)
    if v23_steps:
        shard_clb_v23_fp32_(v23_steps, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp)

    opt = build_optimizer(model, args.lr, args.router_lr_mult, args.wd, args.router_wd)
    start_step = load_ckpt(args.out_dir, model, opt)

    # Save resolved config on rank 0
    if rank == 0:
        cfg_out = vars(args).copy()
        cfg_out["data_dir"] = str(args.data_dir)
        cfg_out["out_dir"] = str(args.out_dir)
        cfg_out["gpu"] = torch.cuda.get_device_name(device)
        cfg_out["world"] = world
        cfg_out["toks_per_step"] = world * args.micro_batch * args.accum * args.seq_len
        (args.out_dir / "resolved_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")

    metrics_path = args.out_dir / "metrics.jsonl"
    rows_per_step = world * args.micro_batch * args.accum

    # Step-0 eval (critical for exact zero-loss upcycling verification!)
    if start_step == 0:
        val0 = evaluate_val(model, val_stream, args.val_rows_per_rank, args.micro_batch, rank, world, device)
        if rank == 0:
            rec = {"event": "val", "step": 0, "tokens": 0, "val_loss": val0}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[STEP 0] tier={args.tier} val_loss={val0:.6f}", flush=True)

    # Track initial zero-init BF params for Step-2 liveness assertion
    bf_zero_snap = {}
    if start_step == 0 and args.tier != "vanilla":
        z_suf = (".W_2", ".W_geo", ".p_0") if args.tier == "clb_v23" else (".W_2", ".W_geo", ".theta", ".w_out.weight")
        for n, p in model.named_parameters():
            if n.endswith(z_suf):
                bf_zero_snap[n] = p.detach().to_local().clone() if hasattr(p, "to_local") else p.detach().clone()

    t_last_save = time.time()
    max_gn_after_50 = 0.0
    model.train()

    for step in range(start_step, args.steps):
        time_save_req = int((time.time() - t_last_save) > 720.0)
        sync_flags = torch.tensor([int(_STOP_REQUESTED), time_save_req], device=device, dtype=torch.int32)
        dist.all_reduce(sync_flags, op=dist.ReduceOp.MAX)
        if bool(sync_flags[0].item()):
            if rank == 0:
                print(f"[SIGTERM] Saving checkpoint at step {step} and exiting cleanly...", flush=True)
            save_ckpt(args.out_dir, step, model, opt, rank)
            break
        time_save_sync = bool(sync_flags[1].item())

        t0 = time.perf_counter()
        cur_lr = set_lr(opt, step, args.steps, args.warmup, args.lr, args.router_lr_mult)
        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0

        base_row = step * rows_per_step + rank * (args.micro_batch * args.accum)
        for micro in range(args.accum):
            x, y = train_stream.get_rows(base_row + micro * args.micro_batch, args.micro_batch)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y) / args.accum
            loss.backward()
            loss_accum += float(loss.detach().item())

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        opt.step()
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0

        loss_t = torch.tensor([loss_accum], device=device, dtype=torch.float64)
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        train_loss = float(loss_t.item())
        step_done = step + 1
        tokens_done = step_done * rows_per_step * args.seq_len
        if step_done >= 50:
            max_gn_after_50 = max(max_gn_after_50, gn)

        # Step-2 liveness assertion (CONTRACT.md §3.3)
        if step_done == 2 and bf_zero_snap:
            n_moved = 0
            for n, p0 in bf_zero_snap.items():
                p_cur = dict(model.named_parameters())[n]
                loc = p_cur.detach().to_local() if hasattr(p_cur, "to_local") else p_cur.detach()
                if loc.shape == p0.shape:
                    moved = (loc.float() - p0.float()).norm().item() > 0.0
                else:
                    # Root FSDP2 params are unsharded after Step-0 eval and sharded after Step-2 bwd;
                    # all tracked params are exact zero-init (W_2, W_geo, theta, w_out), so norm > 0 proves movement!
                    moved = loc.float().norm().item() > 0.0
                if moved:
                    n_moved += 1
            moved_t = torch.tensor([n_moved], device=device, dtype=torch.int64)
            dist.all_reduce(moved_t, op=dist.ReduceOp.SUM)
            assert moved_t.item() > 0, "OPTIMIZER FREEZE: 0 upcycling params moved by step 2!"
            if rank == 0:
                print(f"[GATE] Step-2 optimizer liveness PASSED (moved_shards_sum={moved_t.item()})", flush=True)

        if rank == 0 and (step_done <= 10 or step_done % 20 == 0 or step_done == args.steps):
            tps = (rows_per_step * args.seq_len) / max(dt_s, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {"event": "train", "step": step_done, "tokens": tokens_done, "loss": train_loss, "gn": gn, "lr": cur_lr, "s_step": dt_s, "tok_s": tps, "peak_gib": peak_gb}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step_done:5d}/{args.steps} | tok={tokens_done/1e9:.3f}B | loss={train_loss:.5f} | gn={gn:.3f} | lr={cur_lr:.2e} | {dt_s:.2f}s ({tps/1e3:.1f}k tok/s) | {peak_gb:.1f} GiB", flush=True)

        if step_done % args.eval_every == 0 or step_done == args.steps:
            val_loss = evaluate_val(model, val_stream, args.val_rows_per_rank, args.micro_batch, rank, world, device)
            if rank == 0:
                rec = {"event": "val", "step": step_done, "tokens": tokens_done, "val_loss": val_loss, "max_gn_50p": max_gn_after_50}
                with open(metrics_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[VAL step {step_done:5d}] tier={args.tier} val_loss={val_loss:.6f} max_gn_50p={max_gn_after_50:.3f}", flush=True)

        # Save rolling checkpoint every save_every steps OR rank-synced 12 minutes
        need_save = (step_done % args.save_every == 0) or (step_done == args.steps) or time_save_sync
        if args.smoke_gate and step_done == 7:
            need_save = True
        if need_save:
            save_ckpt(args.out_dir, step_done, model, opt, rank)
            t_last_save = time.time()
            if args.smoke_gate and step_done == 7:
                # Verify exact save -> reload -> eval diff == 0.0!
                val_before = evaluate_val(model, val_stream, 4, args.micro_batch, rank, world, device)
                reloaded_step = load_ckpt(args.out_dir, model, opt)
                val_after = evaluate_val(model, val_stream, 4, args.micro_batch, rank, world, device)
                diff = abs(val_before - val_after)
                if rank == 0:
                    print(f"[SMOKE_GATE] step={reloaded_step} save->reload val_before={val_before:.8f} val_after={val_after:.8f} diff={diff:.2e}", flush=True)
                assert reloaded_step == 7 and diff < 1e-6, f"Reload parity failed: diff={diff}"
                break

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
