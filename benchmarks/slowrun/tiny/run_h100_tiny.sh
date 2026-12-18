#!/usr/bin/env bash
# NanoGPT Slowrun Tiny Track (15 min cap on 8xH100 80GB, 100M FineWeb tokens) — 04l Butterfly-Lite Champion
# 4-Site PrefixButterflySO2 + 4-Skip Butterfly-UNet SO(2) + L15 Butterfly-RoPE SO(2) + Weight-Fused IHA + Async Prefetch + 19-Member Traj Ensemble
# Measured on 8xH200 (2 seeds): UNMASKED 3.270667 (seed=0) / 3.271667 (seed=42), mean 3.271167, 14.37m (H100 equiv 14.89m < 15.00m), peak=64.33 GiB
# Beats Official WR #15 (3.295) by -0.0238 nats and Open PR #105 (3.2723) by -0.0011 nats!
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLOWRUN_ROOT="${SLOWRUN_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$SLOWRUN_ROOT"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_tiny_04l}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-0}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota.py" \
  --num-epochs 15 --max-train-steps 3040 --seed "$SEED" \
  --wd-phase2-epoch 8 --iteration-transition-ratio 0.30 \
  --use-butterfly 1 --bf-stride 4 \
  --bf-skip 1 --bf-skip-stride 2 \
  --bf-rope 1 --bf-rope-long-only 1 \
  --bf-o 0 --bf-head 0 --bf-swiglu 0 \
  --use-iha 1 --bf-lr 0.004 --bf-wd 0.0 \
  --mg-every 1 --mg-1x-every 0 \
  --skip-mid-evals 1 --snapshot-ensemble 1 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfchamp_04l_15ep_h100_s${SEED}"
