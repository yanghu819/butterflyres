#!/usr/bin/env bash
# NanoGPT Slowrun Tiny Track (15 min cap on 8xH100 80GB, 100M FineWeb tokens) — 04m 4-Module Butterfly Champion
# 4-Site PrefixButterflySO2 + 4-Skip Butterfly-UNet SO(2) + L15 Butterfly-RoPE SO(2) + 3-Stage Hypercube SO(8) Butterfly-O
# + Weight-Fused IHA + Async Prefetch + 19-Member Traj Ensemble
# Measured on 8xH200 (seed=0): UNMASKED 3.269611 (+CanonMask 3.267094, Ckpt4 3.292865), 14.48m H200, peak=62.85 GiB
# Beats Official WR #15 (3.295) by -0.0254 nats, Open PR #105 (3.2723) by -0.0027 nats, and 04l (BF-O=0) by -0.0011 nats!
# Tip for guaranteed <14.90m cushion on 8xH100: pass MAX_TRAIN_STEPS=2825 (or BF_O=0 for 04l 2-seed 3.2712 in 14.89m H100).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLOWRUN_ROOT="${SLOWRUN_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$SLOWRUN_ROOT"

if [[ ! -f "$SCRIPT_DIR/cuda_kernels.py" ]]; then
  echo "[ERROR] Missing $SCRIPT_DIR/cuda_kernels.py (from qlabs-eng/slowrun/tiny/cuda_kernels.py)." >&2
  echo "        Run step 4 of benchmarks/H100_QUICKSTART.md first:" >&2
  echo "        git clone --depth 1 https://github.com/qlabs-eng/slowrun.git /tmp/slowrun_upstream && cp /tmp/slowrun_upstream/tiny/cuda_kernels.py \"$SCRIPT_DIR/\"" >&2
  exit 1
fi

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_tiny_04m}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-0}"
BF_O="${BF_O:-1}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-3040}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota.py" \
  --num-epochs 15 --max-train-steps "$MAX_TRAIN_STEPS" --seed "$SEED" \
  --wd-phase2-epoch 8 --iteration-transition-ratio 0.30 \
  --use-butterfly 1 --bf-stride 4 \
  --bf-skip 1 --bf-skip-stride 2 \
  --bf-rope 1 --bf-rope-long-only 1 \
  --bf-o "$BF_O" --bf-head 0 --bf-swiglu 0 \
  --use-iha 1 --bf-lr 0.004 --bf-wd 0.0 \
  --mg-every 1 --mg-1x-every 0 \
  --skip-mid-evals 1 --snapshot-ensemble 1 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfchamp_04m_bfo_15ep_h100_s${SEED}"
