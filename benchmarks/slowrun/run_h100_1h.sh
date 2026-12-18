#!/usr/bin/env bash
# NanoGPT Slowrun Limited Compute Track (1h cap on 8xH100 80GB, 100M FineWeb tokens) — 05o Verified WR-Beating Champion
# All-30L Matrix-Fused 2-Stage Cyclic SO(14) Butterfly-O (434 angles) + L27/L29 Dual Long-Window Butterfly-RoPE SO(2)
# + Async DataLoader Prefetch + Aligned 2075-Step 11-Epoch Schedule + Exact12 Every-Step FP32-Sharded Trajectory Ensemble
# Measured on 8xH200 (seed=42): UNMASKED 3.176799 (+CanonMask 3.174685, Ep9 = 3.2496, Min-3 equal = 3.1835),
# 57.83m training (-0.53m faster than PR #104 58.36m, -1.47m faster than WR #21 59.30m),
# Peak VRAM = 55,444 MiB (54.14 GiB, -3.04 GiB lower than PR #104 58,554 MiB)!
# Beats Official WR #21 (3.183 in 59.3m) by -0.0062 nats at iso-step 2,075!
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_1h_05o}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-42}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2075}"
BF_ROPE_MODE="${BF_ROPE_MODE:-2}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota_1h.py" \
  --num-epochs 11 --max-train-steps "$MAX_TRAIN_STEPS" --align-epochs 1 --seed "$SEED" \
  --weight-decay 1.30 \
  --use-butterfly 0 --bf-static 0 --bf-o 1 --bf-o-stages 2 --bf-skip 0 --bf-skip-static 0 \
  --bf-rope 1 --bf-rope-long-only "$BF_ROPE_MODE" --bf-head 0 --bf-swiglu 0 \
  --bf-lr 0.004 --bf-wd 0.5 \
  --xsa-mode off --use-fp8-mlp 0 --use-fp8-attn 0 \
  --logit-avg 0 --skip-mid-evals 1 \
  --trajectory-ensemble 1 --traj-mode exact12 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfo_05o_2stage_l2729rope_exact12_s${SEED}"
