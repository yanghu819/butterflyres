# Clean-CLB throughput at fixed model shape

These drivers reproduce the setup in [Issue #1](https://github.com/yanghu819/butterflyres/issues/1#issuecomment-8056966541).
Compare each CLB run with plain residuals on the same hardware using
`100 * (ms_clb / ms_baseline - 1)`. The reported numbers cover a short training
window. They do not measure convergence.

## Dense v2.1

For an existing direct S=2 or S=4 model with one readout, set `CLB_GATHER=1`
and `CLB_BWD_CHUNK_T=16` before launching. The first flag enables lane gathers
and a grouped geometry projection in backward. The second sets the existing
tile override. The default kernels, reversible path, three-role readouts and
S=8 keep their existing dispatch. The benchmark also overlaps FP32 controller
gradient reductions with backward in the optimized runs.

Run from the ButterflyRes root with CUDA PyTorch and Triton. The checks below
use PyTorch 2.9.1 and Triton 3.5.1. The small BF16 run exercises FSDP2, block
compilation and whole-step CUDA Graph replay on two GPUs.

```bash
export PYTHONPATH="$PWD" CLB_TRITON=1 NCCL_GRAPH_REGISTER=0
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
bench=benchmarks/clean_clb_fixed/dense/bench.py
uv run python -m pytest -q tests/test_gb300_suite.py -k cuda_gather_direct_gradients
uv run python -m torch.distributed.run --standalone --nproc_per_node=2 "$bench" \
  --smoke --tiers dense s2 g2 s4 g4 --output runs/clb-smoke
```

The full FP8 run uses 32 blocks, width 4096, 2 × 2048 synthetic tokens per
GPU, rank 128 and one CLB update per block. All variants use the same FP8
backbone, seeds and token sequence per rank. The scripts use private FSDP2
and FP8 APIs. The FSDP2 copy helper checks its output against the installed
implementation before capture and requires evenly sharded dimension 0.

| Tier | Residual | Controller reduction |
|---|---|---|
| `dense` | Plain | None |
| `s2`, `s4` | Original direct S=2, S=4 | After backward |
| `g2`, `g4` | Optimized direct S=2, S=4 | As each bucket completes |

On an 80 GB GPU, launch one tier at a time. Average the two baseline runs.
For enough memory to keep several models resident, list multiple tiers in
one launch to interleave their timing windows.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for trial in dense-start s2 g2 g4 s4 dense-end; do
  uv run python -m torch.distributed.run --standalone --nproc_per_node=8 "$bench" \
    --tiers "${trial%-*}" --output "runs/clb-$trial" || exit 1
done
```

Each run warms up for six steps. Each of 12 windows has two settling steps
and five timed steps. Average `ms` across the rank-0 JSON files for a tier.
Each file already records the slowest rank for that window.

## MoE v6

The historical experiment used [v6](https://github.com/yanghu819/butterflyres/tree/b120c64)
with rank 32+8 and two CLB updates per block. The current plugin has a
different controller. Apply the small precision patch only in a detached
v6 worktree, then install that plugin into a **fresh** NextTransformer checkout.
Keep the measured BF16 backbone and the same expert widths (384 and 512).

Start at the ButterflyRes root. Set `NEXTT_REPO` to an absolute path to
[NextTransformer at 9037d07](https://github.com/Interactive-Active-AI/NextTransformer/tree/9037d07e1910605867d37bf95844163f87730b0a)
with its requirements installed. Set `RESOURCES` to the prepared Dolma3 HQ
resource directory containing `moe/train.bin`.

```bash
set -e
bench="$PWD/benchmarks/clean_clb_fixed/moe_v6"
v6="$PWD/../butterflyres-v6-bench"
git worktree add --detach "$v6" b120c64
git -C "$v6" apply --check "$bench/precision.patch"
git -C "$v6" apply "$bench/precision.patch"
test ! -e "$NEXTT_REPO/moe/methods/clean_clb"
cp -R "$v6/moe_plugin/clean_clb" "$NEXTT_REPO/moe/methods/"
cd "$NEXTT_REPO"
export PYTHONPATH="$PWD" CLB_TRITON=1 NANOCHAT_DTYPE=bfloat16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
uv run python -m moe.compute calibrate --method clean_clb --tokens 16 \
  --track d768-240tpp --track d1024-240tpp
uv run python "$bench/qb.py"
uv run python "$bench/optimizer.py"
CLB_TUNED=1 uv run python "$bench/bank.py"
CLB_TUNED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run python "$bench/verify.py" "$v6"
```

The two-layer check uses deterministic math SDPA and per-expert GEMMs
to isolate the CLB comparison. It retains the v6 thresholds. On an RTX A6000
the compiled 32+8 case reached 7.61% worst relative gradient error here and
8.10% with memory-efficient SDPA, just above the 8% limit. Check parity on
the target hardware before drawing training conclusions.

Run each pair in a fresh process. `CLB_TUNED=1` selects the 16-token cap and
FP32 normalized state and combined controls at import time. The driver also
packs the per-sublayer router weights before sharding, compiles the CLB
modules and batches plain Adam in **both** arms. MuonH and AdamH retain their
per-matrix update. The packed layout and optimizer state are for throughput
measurement only. Do not use this driver for checkpointing or resuming training.

```bash
for mode in 0 1; do
  for width in 768 1024; do
    mb=8
    if [ "$width" = 1024 ]; then mb=4; fi
    CLB_TUNED="$mode" uv run python -m torch.distributed.run --standalone \
      --nproc_per_node=8 "$bench/bench.py" --track "d${width}-240tpp" \
      --methods baseline,clean_clb --resources "$RESOURCES" --micro-batch "$mb" \
      --output "d${width}-tuned-${mode}.json"
  done
done
```

The d1024 run pools two microbatches for each eight-row routing quantile
in both arms. The pinned harness measures 30 updates after ten warmups,
trims three samples at each end per rank and reports the slowest rank's
mean as `seconds_per_update`. Use a GPU that supports grouped BF16 GEMM.
