# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run the pinned v6 CUDA checks with compiled controllers and an eager reference."""

import argparse
import os
import runpy
import sys
from pathlib import Path

import torch
from moe import model
from moe.methods import clean_clb


def _compile_triton_only(forward):
    compiled = torch.compile(forward, fullgraph=True, dynamic=False)

    def dispatch(*args, **kwargs):
        # The upstream check toggles CLB_TRITON on otherwise identical models.
        fn = forward if os.environ.get("CLB_TRITON") == "0" else compiled
        return fn(*args, **kwargs)

    return dispatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v6", type=Path, help="Path to the pinned ButterflyRes worktree")
    args = parser.parse_args()
    if not clean_clb.TUNED:
        parser.error("Set CLB_TUNED=1 before importing the patched v6 plugin")

    # The verifier imports the plugin directly. Reuse that same module in the
    # plugin registry so the full model sees the compiled classes and custom ops.
    sys.modules["moe_plugin_clean_clb"] = clean_clb
    torch._dynamo.config.recompile_limit = 32
    for cls in (clean_clb.CleanCLBSeed, clean_clb.CleanCLBSublayer):
        cls.forward = _compile_triton_only(cls.forward)

    # Keep the backbone deterministic on GPUs without grouped BF16 GEMM.
    # This only affects verification. The throughput driver uses grouped GEMM.
    model.GROUPED_MM = False
    torch.use_deterministic_algorithms(True)
    with model.eager_attention(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        runpy.run_path(str(args.v6 / "moe_plugin/verify_cuda_parity.py"), run_name="__main__")


if __name__ == "__main__":
    main()
