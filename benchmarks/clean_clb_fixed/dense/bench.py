# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""FSDP2 end-to-end comparison. Synthetic tokens are for throughput and memory only."""

import argparse
import gc
import json
import logging
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path

import model as net
import torch
import torch.distributed as dist
import torch.nn.functional as F
from fp8 import check_fp8
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.attention import SDPBackend, sdpa_kernel

from clean_clb.kernels_s4 import _use_gather

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


def options(tier: str) -> dict:
    return dict(
        streams=int(tier[1]) if tier != "dense" else 1,
        rank_h=128 if tier != "dense" else 0,
        roles=1,
        fullgraph=True,
    )


def report(tag: str, **details) -> None:
    if dist.get_rank() == 0:
        log.info("%s %s", tag, json.dumps(details, sort_keys=True))


def distributed_model(tier: str, *, smoke: bool) -> tuple:
    torch.manual_seed(42)
    model = net.Model(tier, smoke=smoke)
    size = sum(p.numel() for p in model.parameters())
    main = set(model.embed.parameters()) | set(model.head.parameters())
    for b in model.blocks:
        main.update(b.weights)
    extra = set(model.parameters()) - main
    nbase = sum(p.numel() for p in main)
    assert smoke or 8_000_000_000 <= nbase < 8_100_000_000
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    for b in model.blocks:
        local = set(b.parameters()) & extra
        fully_shard(b, mp_policy=policy, reshard_after_forward=True, ignored_params=local)
    fully_shard(model, mp_policy=policy, reshard_after_forward=True, ignored_params=extra)
    shard = [p for p in model.parameters() if p not in extra]
    replica = [p for p in model.parameters() if p in extra]
    assert all(p.dtype == torch.float32 for p in replica)
    assert all(hasattr(p, "to_local") for p in shard)
    report(
        "P0_INIT",
        tier=tier,
        params=size,
        backbone=nbase,
        replicated=size - nbase,
        layers=len(model.blocks),
        heads=model.dim // 128,
        **options(tier),
        controllers=sum(1 for name, _ in model.named_parameters() if name.endswith(".W_2")),
    )
    opts = [torch.optim.AdamW(ps, lr=1e-4, fused=True, capturable=True) for ps in (shard, replica) if ps]
    return model, opts, replica, size


def reduce_replica(params: list[torch.nn.Parameter]) -> None:
    # The extra parameters stay in FP32 and are not cast by FSDP2.
    if params:
        grads = [p.grad for p in params]
        assert all(g is not None for g in grads)
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.AVG)
        torch._foreach_copy_(grads, torch._utils._unflatten_dense_tensors(flat, grads))


class Bucket:
    """Reduce complete groups of FP32 gradients while earlier blocks backpropagate."""

    def __init__(self, params: list[torch.nn.Parameter]) -> None:
        self.params = params
        self.count = 0
        self.work = None
        # AdamW owns the flat parameter. Each module still reads its original
        # shape, now backed by the same storage as the optimizer update.
        self.flat = torch.nn.Parameter(torch.cat([p.detach().flatten() for p in params]))
        with torch.no_grad():
            for p, v in zip(params, torch._utils._unflatten_dense_tensors(self.flat, params)):
                p.set_(v)
                p.register_post_accumulate_grad_hook(self.ready)

    def ready(self, _param: torch.nn.Parameter) -> None:
        self.count += 1
        if self.count == len(self.params):
            self.flat.grad = torch._utils._flatten_dense_tensors([x.grad for x in self.params])
            self.work = dist.all_reduce(self.flat.grad, op=dist.ReduceOp.AVG, async_op=True)

    def finish(self) -> None:
        assert self.work is not None and self.count == len(self.params)
        # Wait just before the optimizer consumes the bucket. Earlier blocks
        # can run while this all-reduce is outstanding.
        self.work.wait()
        self.work = None
        self.count = 0
        for p in self.params:
            p.grad = None


def run(
    tier: str,
    tokens: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    smoke: bool,
    warm: int,
    count: int,
    output: Path,
) -> Iterator[None]:
    # Each tier captures a separate graph. Replays use the launch parameters
    # captured here, even after the next tier sets its own environment.
    gather = tier.startswith("g")
    os.environ["CLB_GATHER"] = str(int(gather))
    os.environ["CLB_BWD_CHUNK_T"] = "16" if gather else ""
    if gather and not _use_gather(1):
        raise RuntimeError("The optimized tier requires Triton with tl.gather")
    model, opts, replica, size = distributed_model(tier, smoke=smoke)
    batch, seq = tokens.shape[1:3]
    world = dist.get_world_size()
    buckets = []
    if gather:
        ids = set(replica)
        blocks = list(model.blocks)
        for start in range(0, len(blocks), 8):
            group = [p for block in blocks[start : start + 8] for p in block.parameters() if p in ids]
            buckets.append(Bucket(group))
        assert sum(len(b.params) for b in buckets) == len(replica)
        opts[1] = torch.optim.AdamW([bucket.flat for bucket in buckets], lr=1e-4, fused=True, capturable=True)

    def update(batch_tokens):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        logits = model(batch_tokens[:, :-1].contiguous(), cos, sin)
        loss = F.cross_entropy(logits.float().flatten(0, 1), batch_tokens[:, 1:].reshape(-1))
        loss.backward()
        if buckets:
            for bucket in buckets:
                bucket.finish()
        else:
            reduce_replica(replica)
        for opt in opts:
            opt.step()
        return loss.detach()

    for i in range(warm):
        val = update(tokens[i])
        if i == 0:
            assert torch.isfinite(val).item()
            report("P0_WARM", tier=tier, loss=val.item())
    static_batch = tokens[0].clone()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = update(static_batch)

    def step(i):
        static_batch.copy_(tokens[i])
        graph.replay()
        return captured.clone()

    def updates():
        return [int(next(iter(o.state.values()))["step"].item()) for o in opts]

    assert all(v == warm for v in updates())
    report("P0_CAPTURE", tier=tier, step=updates())
    yield
    for repeat in range(1 if smoke else 12):
        gc.collect()
        for j in range(2):
            val = step(warm + repeat * (count + 2) + j)
        assert torch.isfinite(val).item()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        marks = [torch.cuda.Event(enable_timing=True) for _ in range(count + 1)]
        metrics = []
        start = time.perf_counter()
        marks[0].record()
        for i in range(count):
            metrics.append(step(i + warm + repeat * (count + 2) + 2))
            marks[i + 1].record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        expected = warm + (repeat + 1) * (count + 2)
        assert all(v == expected for v in updates()), (expected, updates())
        if tier != "dense":
            marker = model.blocks[0].step.router.W_2.abs().max().item()
            assert math.isfinite(marker) and marker > 0
        per_step = [a.elapsed_time(b) for a, b in zip(marks, marks[1:])]
        values = torch.stack(metrics).float().cpu().tolist()
        results = [None] * world
        dist.all_gather_object(results, (elapsed * 1000 / count, peak, all(math.isfinite(x) for x in values)))
        assert all(r[2] for r in results)
        worst = max(r[0] for r in results)
        rec = dict(
            captured=True,
            updates=updates(),
            tier=tier,
            repeat=repeat,
            **options(tier),
            params=size,
            steps=count,
            warmup=warm,
            settle_per_window=2,
            tokens_step=batch * (seq - 1) * world,
            ms=worst,
            tokens_s=batch * (seq - 1) * world * 1000 / worst,
            peak_gib=max(r[1] for r in results) / 2**30,
            rank_ms=[round(r[0], 5) for r in results],
            finite=True,
            controller_max=marker if tier != "dense" else None,
        )
        report("P0_RESULT", **rec)
        report("TIME", arm=tier, ms=round(worst, 3), window=repeat)
        record = output / f"{tier}-{repeat}-rank{dist.get_rank()}.json"
        record.write_text(json.dumps(dict(**rec, local_event_ms=per_step, losses=values)))
        yield


def capture_safe_copy() -> None:
    """Use strided copies for this benchmark's evenly sharded dim-0 gradients."""
    # Some FSDP versions synchronize in the copy helper during capture.
    # Verify the replacement against the installed version before using it.
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives

    original = getattr(collectives, "foreach_reduce_scatter_copy_in", None)
    if original is None:
        report("P0_NATIVE_COPY")
        return

    def copy_shards(unsharded_grads, reduce_scatter_input, world_size):
        view = reduce_scatter_input.view(world_size, -1)
        start = 0
        for g in unsharded_grads:
            assert g.size(0) % world_size == 0
            src = g.reshape(world_size, -1)
            view.narrow(1, start, src.size(1)).copy_(src)
            start += src.size(1)
        assert start == view.size(1)

    world = dist.get_world_size()
    samples = [torch.randn(world * n, 128, dtype=torch.bfloat16, device="cuda") for n in (16, 32, 8)]
    ref = torch.empty(sum(x.numel() for x in samples), dtype=torch.float32, device="cuda")
    out = torch.empty_like(ref)
    original(samples, ref, world)
    copy_shards(samples, out, world)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    collectives.foreach_reduce_scatter_copy_in = copy_shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run the small BF16 graph on two GPUs")
    parser.add_argument("--tiers", nargs="+", choices=("dense", "s2", "s4", "g2", "g4"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tiers = args.tiers
    if len(set(tiers)) != len(tiers):
        parser.error("Each tier can only appear once per run")
    if os.environ.get("CLB_TRITON", "1") == "0":
        parser.error("This comparison requires CLB_TRITON=1")
    args.output.mkdir(exist_ok=True, parents=True)
    smoke = args.smoke
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    rank, world = dist.get_rank(), dist.get_world_size()
    if not smoke and (world != 8 or torch.cuda.get_device_capability() < (9, 0)):
        raise RuntimeError("Run the FP8 benchmark with eight Hopper or newer GPUs")
    capture_safe_copy()
    torch.backends.cuda.matmul.allow_tf32 = False
    report(
        "P0_SETUP",
        gpu=torch.cuda.get_device_name(),
        world=world,
        torch=torch.__version__,
        sm=torch.cuda.get_device_capability(),
        mode="smoke-bf16" if smoke else "fp8-e4m3-e5m2",
    )
    if not smoke and rank == 0:
        report("P0_FP8_PARITY", relative_l2=check_fp8())
    dist.barrier()
    torch._dynamo.config.recompile_limit = 32
    net.compute = torch.compile(net.compute, fullgraph=True, dynamic=False)
    b, t, vocab, warm, n = (1, 128, 1024, 2, 4) if smoke else (2, 2048, 32768, 6, 84)
    gen = torch.Generator(device="cuda").manual_seed(709 + rank)
    tokens = torch.randint(vocab, (warm + n, b, t + 1), device="cuda", generator=gen)
    angles = torch.outer(torch.arange(t, device="cuda"), 10000.0 ** (-torch.arange(64, device="cuda") / 64.0))
    cos, sin = [v.view(1, t, 1, 64).bfloat16() for v in (angles.cos(), angles.sin())]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        trials = {
            k: run(k, tokens, cos, sin, smoke=smoke, warm=warm, count=2 if smoke else 5, output=args.output)
            for k in tiers
        }
        for trial in trials.values():
            next(trial)
        # Mirror the first six orders to balance each slot and its reverse.
        for i in range(1 if smoke else 12):
            offset = (i % 6) % len(tiers)
            order = tiers[offset:] + tiers[:offset]
            for tier in order if i < 6 else order[::-1]:
                next(trials[tier])
                dist.barrier()
        for trial in trials.values():
            trial.close()
    breaks = sum(torch._dynamo.utils.counters["graph_break"].values())
    report("P0_BREAK", breaks=breaks, graphs=torch._dynamo.utils.counters["stats"]["unique_graphs"])
    assert breaks == 0
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
