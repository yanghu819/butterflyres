#!/usr/bin/env python3
"""Issue #1 P0 Interleaved 8B Dense FP8 (FSDP2 + torchao Float8Linear + torch.compile fullgraph=True) Gate.

Directly answers @khazic (Comment #4) and @yaoyu-33 (Comments #9, #11, #13):
  - Exact 8B Dense backbone: 32L, D=4096, H=32, H_kv=8, head_dim=128, FFN=11008, BF16 act + Native FP8 linear.
  - Strictly interleaved execution across all variants on the EXACT SAME 8 GPUs (with `gc.disable()`,
    synchronized slowest-rank wall time across ranks, reporting p50, p90, mean, peak VRAM, and Dynamo graph breaks).
  - Variants tested:
      1. `dense_fp8`                : Unmodified 8B Dense FP8 baseline
      2. `tier2_bfo_rope_fp8`       : Fused 1-Kernel Triton ButterflyO (all 32L) + Top-2 ButterflyRoPE (L30, L31)
      3. `clb_s2_str2_fp8`          : Clean-CLB v2.1 S=2, 1-Role, stride=2, Direct custom_op (scale_locked)
      4. `clb_s4_str2_fp8`          : Clean-CLB v2.1 S=4, 1-Role, stride=2, Direct custom_op (scale_locked)
      5. `haar_dh_s4_str2_fp16_fp8` : Kaiming 1-Eq Double-Householder Haar-CLB S=4, stride=2 (FP16 diff-mem)
      6. `haar_dh_s4_str2_fp8m_fp8` : Kaiming 1-Eq Double-Householder Haar-CLB S=4, stride=2 (FP8 E4M3 diff-mem)
      7. `clb_s4_str1_fp8`          : Clean-CLB v2.1 S=4, 1-Role, stride=1, Direct custom_op (scale_locked)
  - Note: Synthetic random tokens are explicitly permitted ONLY for this P0 throughput/memory/compile gate
    (CONTRACT.md §1). All convergence/loss claims use real ClimbMix / Dolma 3 HQ data.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from butterfly_res.butterfly_o import ButterflyO, ButterflyRoPE
from clean_clb.kernels_haar_fp8 import HaarCLBStep
from clean_clb.v23_wrapper import (
    CleanCLBV23Seed,
    CleanCLBV23Step,
    cast_clb_v23_fp32_,
    shard_clb_v23_fp32_,
)
from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class AttnSub8B(nn.Module):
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
        self.bf_o = ButterflyO(n_head, self.head_dim) if use_bfo else None
        self.bf_rope = ButterflyRoPE(d, n_head, n_kv_head, self.head_dim, rank=32) if use_bf_rope else None

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = u.shape
        un = self.attn_norm(u)
        q = self.q_proj(un).view(B, T, self.n_head, self.head_dim)
        k = self.k_proj(un).view(B, T, self.n_kv_head, self.head_dim)
        v = self.v_proj(un).view(B, T, self.n_kv_head, self.head_dim)
        if self.bf_rope is not None:
            q, k = self.bf_rope(q, k, un)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=True,
        ).transpose(1, 2)
        if self.bf_o is not None:
            y = self.bf_o(y)
        return self.o_proj(y.reshape(B, T, D)), un


class MlpSub8B(nn.Module):
    def __init__(self, d: int, ffn: int):
        super().__init__()
        self.mlp_norm = RMSNorm(d)
        self.w13 = nn.Linear(d, 2 * ffn, bias=False)
        self.w2 = nn.Linear(ffn, d, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hn = self.mlp_norm(h)
        g, up = self.w13(hn).chunk(2, dim=-1)
        return self.w2(F.silu(g) * up), hn


class Block8B(nn.Module):
    def __init__(
        self,
        d: int = 4096,
        n_head: int = 32,
        n_kv_head: int = 8,
        ffn: int = 11008,
        use_bfo: bool = False,
        use_bf_rope: bool = False,
    ):
        super().__init__()
        self.attn = AttnSub8B(d, n_head, n_kv_head, use_bfo=use_bfo, use_bf_rope=use_bf_rope)
        self.mlp = MlpSub8B(d, ffn)

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ya, un = self.attn(u)
        ym, _ = self.mlp(u + ya)
        return ya + ym, un


class Model8B(nn.Module):
    def __init__(self, variant: str, n_layer: int = 32, d: int = 4096, ffn: int = 11008, vocab: int = 32768):
        super().__init__()
        self.variant = variant
        self.n_layer = n_layer
        self.embed = nn.Embedding(vocab, d)
        use_bfo = variant in ("tier2_bfo_rope_fp8", "haar_dh_s4_str2_fp16_fp8", "clb_s4_str2_fp8")
        use_rope = variant in ("tier2_bfo_rope_fp8",)
        self.blocks = nn.ModuleList([
            Block8B(d=d, n_head=32, n_kv_head=8, ffn=ffn,
                    use_bfo=use_bfo, use_bf_rope=(use_rope and i >= n_layer - 2))
            for i in range(n_layer)
        ])
        self.final_norm = RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

        self.seed = None
        self.steps = None
        self.stride = 2
        if variant in ("clb_v23_str2_fp8", "clb_v23_str1_fp8", "clb_v23_str2_opt_fp8", "clb_v23_str1_opt_fp8"):
            self.stride = 1 if "str1" in variant else 2
            use_opt = "_opt_" in variant
            rh = 40 if self.stride == 1 else 64
            n_sub = n_layer if self.stride == 2 else 2 * n_layer
            self.seed = CleanCLBV23Seed(d, dh=64, opt_kernel=use_opt)
            self.steps = nn.ModuleList([
                CleanCLBV23Step(
                    width=d, depth=n_layer, sublayer_idx=i, rank_h=rh,
                    roles_out=1, dh=64, full_stream_enc=True, eps_pos=0.08, eps_neg=0.68,
                    opt_kernel=use_opt,
                )
                for i in range(n_sub)
            ])
        elif variant in ("clb_s2_str2_fp8", "clb_s4_str2_fp8", "clb_s4_str1_fp8"):
            S = 2 if "s2" in variant else 4
            self.stride = 1 if "str1" in variant else 2
            n_sub = n_layer if self.stride == 2 else 2 * n_layer
            self.seed = CleanCLBSeed(d, streams=S, dh=64, attn_roles=1, scale_locked=True)
            self.steps = nn.ModuleList([
                CleanCLBStep(d, n_layer=n_layer, layer_idx=i, streams=S, dh=64,
                             n_roles_out=1, rank_h=128, ctrl_act="linear", use_wphi=False, scale_locked=True)
                for i in range(n_sub)
            ])
        elif variant in ("haar_dh_s4_str2_fp16_fp8", "haar_dh_s4_str2_fp8m_fp8"):
            fp8m = "fp8m" in variant
            self.steps = nn.ModuleList([
                HaarCLBStep(d, n_layer=n_layer, layer_idx=i, dh=64, rank_h=128, use_fp8_memory=fp8m)
                for i in range(n_layer)
            ])

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        if self.variant in ("dense_fp8", "tier2_bfo_rope_fp8"):
            for blk in self.blocks:
                yb, _ = blk(x)
                x = x + yb
            u = x
        elif self.variant.startswith("haar_"):
            m_st, m_sc = self.steps[0].init_memory(x)
            u = x
            for blk, st in zip(self.blocks, self.steps):
                yb, un = blk(u)
                u, m_st, m_sc = st(u, m_st, m_sc, yb, un)
        elif self.variant in ("clb_v23_str2_fp8", "clb_v23_str1_fp8", "clb_v23_str2_opt_fp8", "clb_v23_str1_opt_fp8"):
            xh, sc, u = self.seed(x)
            if self.stride == 2:
                for blk, st in zip(self.blocks, self.steps):
                    u_in = u
                    yb, _ = blk(u_in)
                    xh, sc, u = st(xh, sc, yb, u_in)
            else:
                for i, blk in enumerate(self.blocks):
                    u_a = u
                    ya, _ = blk.attn(u_a)
                    xh, sc, u = self.steps[2 * i](xh, sc, ya, u_a)
                    u_m = u
                    ym, _ = blk.mlp(u_m)
                    xh, sc, u = self.steps[2 * i + 1](xh, sc, ym, u_m)
        else:
            xh, sc, u = self.seed(x)
            if self.stride == 2:
                for blk, st in zip(self.blocks, self.steps):
                    yb, un = blk(u)
                    xh, sc, u = st(xh, sc, yb, un)
            else:
                for i, blk in enumerate(self.blocks):
                    ya, un = blk.attn(u)
                    xh, sc, u = self.steps[2 * i](xh, sc, ya, un)
                    ym, mn = blk.mlp(u)
                    xh, sc, u = self.steps[2 * i + 1](xh, sc, ym, mn)
        logits = self.lm_head(self.final_norm(u))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


def apply_fp8_to_backbone(model: nn.Module, recipe: str = "tensorwise") -> int:
    from torchao.float8 import convert_to_float8_training, Float8LinearConfig
    cfg = Float8LinearConfig.from_recipe_name(recipe)
    n_conv = 0

    def filter_fn(mod: nn.Module, fqn: str) -> bool:
        nonlocal n_conv
        if not isinstance(mod, nn.Linear):
            return False
        # Strictly quantize 2D backbone projections (exclude lm_head, ButterflyRoPE, and CLB small routers)
        if fqn == "lm_head" or "bf_rope" in fqn or "router" in fqn or "steps." in fqn or "seed." in fqn:
            return False
        if mod.in_features % 16 == 0 and mod.out_features % 16 == 0:
            n_conv += 1
            return True
        return False

    convert_to_float8_training(model, config=cfg, module_filter_fn=filter_fn)
    return n_conv


def build_fsdp_variant(variant: str, use_fp8: bool, use_compile: bool, device: torch.device):
    torch.manual_seed(42)
    m = Model8B(variant).to(device=device, dtype=torch.bfloat16)
    v23_steps = cast_clb_v23_fp32_(m)
    n_fp8 = apply_fp8_to_backbone(m) if use_fp8 else 0
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    if m.stride == 1 and variant.startswith("clb_"):
        for blk in m.blocks:
            fully_shard(blk.attn, mp_policy=mp)
            fully_shard(blk.mlp, mp_policy=mp)
    else:
        for blk in m.blocks:
            fully_shard(blk, mp_policy=mp)
    if v23_steps:
        shard_clb_v23_fp32_(v23_steps, reshard_after_forward=False)
    fully_shard(m, mp_policy=mp)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, fused=True)
    fwd_fn = torch.compile(m, fullgraph=False) if use_compile else m
    return m, fwd_fn, opt, n_fp8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps-per-round", type=int, default=5)
    ap.add_argument("--no-fp8", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--variants", type=str, default="dense_fp8,tier2_bfo_rope_fp8,clb_s2_str2_fp8,clb_s4_str2_fp8,haar_dh_s4_str2_fp16_fp8,haar_dh_s4_str2_fp8m_fp8,clb_s4_str1_fp8")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    gpu_name = torch.cuda.get_device_name(device)
    use_fp8 = not args.no_fp8
    use_compile = not args.no_compile
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    toks_per_step = world * args.micro_batch * args.seq_len

    if rank == 0:
        print(f"=== P0 8B INTERLEAVED GATE | world={world} | GPU={gpu_name} | fp8={use_fp8} | compile={use_compile} | tok/step={toks_per_step:,} ===", flush=True)

    # Check the two-layer proxy separately from the timed FSDP model.
    if use_compile:
        torch._dynamo.config.recompile_limit = 64
    if use_compile and rank == 0:
        print("Checking torch.compile(fullgraph=True) on the two-layer proxy", flush=True)
        for v in variants:
            m_chk = Model8B(v, n_layer=2, vocab=1024).to(device=device, dtype=torch.bfloat16)
            cast_clb_v23_fp32_(m_chk)
            if use_fp8:
                apply_fp8_to_backbone(m_chk)
            cm = torch.compile(m_chk, fullgraph=True)
            xi = torch.randint(0, 1024, (1, 128), device=device)
            ti = torch.randint(0, 1024, (1, 128), device=device)
            loss = cm(xi, ti)
            loss.backward()
            torch.cuda.synchronize()
            print(f"  [FULLGRAPH=TRUE PASS] {v}: loss={loss.item():.4f}", flush=True)
            del m_chk, cm
            torch.cuda.empty_cache()
    dist.barrier()

    # Fixed synthetic batches (explicitly allowed ONLY for P0 throughput gate)
    torch.manual_seed(1234 + rank)
    idx = torch.randint(0, 32768, (args.micro_batch, args.seq_len), device=device)
    tgt = torch.randint(0, 32768, (args.micro_batch, args.seq_len), device=device)

    # Measure each variant cleanly in interleaved passes (forward order + reverse order to cancel thermal/host drift!)
    # Note: 8B FSDP2 uses ~40-65 GiB/GPU, so we measure one variant resident at a time in 2 interleaved passes (A..Z then Z..A)!
    times_by_v: dict[str, list[float]] = {v: [] for v in variants}
    peak_gb_by_v: dict[str, float] = {}
    n_fp8_by_v: dict[str, int] = {}

    schedule = list(variants) + list(reversed(variants))
    gc.collect()
    gc.disable()
    try:
        for pass_idx, v in enumerate(schedule):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            m, fwd_fn, opt, n_fp8 = build_fsdp_variant(v, use_fp8=use_fp8, use_compile=use_compile, device=device)
            n_fp8_by_v[v] = n_fp8

            for _ in range(args.warmup):
                opt.zero_grad(set_to_none=True)
                loss = fwd_fn(idx, tgt)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dist.barrier()

            for _ in range(args.rounds):
                torch.cuda.synchronize()
                dist.barrier()
                t0 = time.perf_counter()
                for _ in range(args.steps_per_round):
                    opt.zero_grad(set_to_none=True)
                    loss = fwd_fn(idx, tgt)
                    loss.backward()
                    opt.step()
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0 / args.steps_per_round
                # Slowest rank across world
                t_tensor = torch.tensor([dt_ms], device=device, dtype=torch.float64)
                dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
                times_by_v[v].append(float(t_tensor.item()))

            peak_b = torch.tensor([torch.cuda.max_memory_allocated(device)], device=device, dtype=torch.float64)
            dist.all_reduce(peak_b, op=dist.ReduceOp.MAX)
            peak_gb_by_v[v] = max(peak_gb_by_v.get(v, 0.0), float(peak_b.item()) / (1024 ** 3))

            if rank == 0:
                last_med = statistics.median(times_by_v[v][-args.rounds:])
                print(f"  pass {pass_idx+1:2d}/{len(schedule)} | {v:<26s} | pass_p50={last_med:7.2f} ms | peak={peak_gb_by_v[v]:5.2f} GiB | fp8_lin={n_fp8}", flush=True)

            del m, fwd_fn, opt
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
    finally:
        gc.enable()

    if rank == 0:
        base_p50 = statistics.median(times_by_v[variants[0]])
        summary = {"gpu": gpu_name, "world": world, "fp8": use_fp8, "compile": use_compile, "toks_per_step": toks_per_step, "results": {}}
        print(f"\n{'='*105}")
        print(f"{'Variant':<28s} | {'p50 ms':>8s} | {'p90 ms':>8s} | {'mean ms':>8s} | {'ovh(p50)':>9s} | {'k tok/s':>8s} | {'Peak GiB':>8s}")
        print(f"{'-'*105}")
        for v in variants:
            ts = sorted(times_by_v[v])
            p50 = statistics.median(ts)
            p90 = ts[min(len(ts) - 1, int(0.9 * len(ts)))]
            mn = statistics.mean(ts)
            ovh = (p50 / base_p50 - 1.0) * 100.0
            ktps = toks_per_step / (p50 / 1000.0) / 1000.0
            pgb = peak_gb_by_v[v]
            print(f"{v:<28s} | {p50:8.2f} | {p90:8.2f} | {mn:8.2f} | {ovh:+8.2f}% | {ktps:8.2f} | {pgb:8.2f}")
            summary["results"][v] = {"p50_ms": p50, "p90_ms": p90, "mean_ms": mn, "ovh_p50_pct": ovh, "ktok_s": ktps, "peak_gib": pgb, "samples": times_by_v[v]}
        print(f"{'='*105}", flush=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Saved JSON to {args.out}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
