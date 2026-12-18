#!/usr/bin/env bash
# NanoGPT Slowrun Limited Compute Track (1h cap on 8xH100 80GB, 100M FineWeb tokens) — 05d Replay-Safe Pure-Orthogonal Butterfly-1h
# All-30L Weight-Fused SO(14) Butterfly-O + Replay-Safe 15-Skip Static SO(2) Butterfly-UNet + Replay-Safe 5-Site Static SO(2) ButterflyRes (770 pure orthogonal angles)
# + Async DataLoader Prefetch + Aligned 2075-Step 11-Epoch Schedule + 12-Member Diverse GPU-Sharded Trajectory Ensemble
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_1h_05d}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-42}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota_1h.py" \
  --num-epochs 11 --max-train-steps 2075 --align-epochs 1 --seed "$SEED" \
  --use-butterfly 0 --bf-static 1 --bf-stride 6 \
  --bf-o 1 --bf-skip 0 --bf-skip-static 1 --bf-skip-stride 1 \
  --bf-rope 0 --bf-head 0 --bf-swiglu 0 \
  --bf-lr 0.008 --bf-wd 0.0 \
  --xsa-mode off --use-fp8-mlp 0 --use-fp8-attn 0 \
  --logit-avg 0 --skip-mid-evals 1 \
  --trajectory-ensemble 1 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfpure_05d_1h_h100_s${SEED}"
