# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run the pinned NextTransformer throughput harness in a dedicated process."""

import math
import os
from types import MethodType

import torch

# NextTransformer detects the grouped GEMM API at import time.
if not hasattr(torch, "_grouped_mm") and hasattr(torch.nn.functional, "grouped_mm"):
    torch._grouped_mm = torch.nn.functional.grouped_mm

import bank
import optimizer
import qb
from moe import throughput as tp
from moe.model import GROUPED_MM
from moe.plugins import config_for


def main() -> None:
    if not GROUPED_MM or os.environ.get("CLB_TRITON", "1") == "0":
        raise RuntimeError("The v6 throughput comparison requires grouped GEMM and Triton")
    cfg = config_for("clean_clb", "d768-240tpp")
    if dict(cfg.options).get("rank_x") != 8:
        raise ValueError("Install the v6 plugin from b120c64 in a fresh NextTransformer checkout")
    if not hasattr(bank.clb, "TUNED"):
        raise ValueError("Apply precision.patch to the v6 plugin before benchmarking")
    tuned = bank.clb.TUNED
    shard, build_opt, measure, update = tp.shard, tp.optimizer, tp.measure, tp.update

    def pack_before_sharding(model, device):
        bank.pack(model)
        if hasattr(model.blocks[0], "attn_clb"):
            # Seed once, then one controller for attention and one for the FFN.
            assert sum(isinstance(m, bank.Bank) for m in model.modules()) == 1 + 2 * len(model.blocks)
        return shard(model, device)

    def build_batched_optimizer(model, track):
        opt = build_opt(model, track)
        opt.step = MethodType(optimizer.step, opt)
        return opt

    def checked_update(*args, **kwargs):
        loss, norm = update(*args, **kwargs)
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise FloatingPointError("Non-finite loss or gradient norm")
        return loss, norm

    def paired_measure(method, track, resources, micro_batch, *args, **kwargs):
        if method not in ("baseline", "clean_clb") or micro_batch not in (4, 8):
            raise ValueError("Use baseline,clean_clb and micro-batch 4 or 8")
        if micro_batch == 4:
            qb.install()
        torch.manual_seed(42)
        result = measure(method, track, resources, micro_batch, *args, **kwargs)
        result["clb_tuned"] = tuned
        return result

    # The throughput module owns the model/optimizer lifecycle. Restrict the
    # hooks to this script. Apply the same Adam implementation to both arms.
    if tuned:
        torch._dynamo.config.recompile_limit = 32
        for cls in (bank.CleanCLBSeed, bank.CleanCLBSublayer):
            cls.forward = torch.compile(cls.forward, fullgraph=True, dynamic=False)
        tp.shard = pack_before_sharding
        tp.optimizer = build_batched_optimizer
    tp.measure = paired_measure
    tp.update = checked_update
    tp.main()


if __name__ == "__main__":
    main()
