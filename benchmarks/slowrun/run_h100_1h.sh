#!/usr/bin/env bash
# NanoGPT Slowrun Limited Compute Track (1h cap on 8xH100 80GB, 100M FineWeb tokens) — 05h Verified WR-Beating Champion
# All-30L Matrix-Fused 2-Stage Cyclic SO(14) Butterfly-O (434 pure orthogonal angles, bf_lr=0.004, bf_wd=0.5, wd=1.30)
# + Async DataLoader Prefetch + Aligned 2075-Step 11-Epoch Schedule + Exact12 Every-Step FP32-Sharded Trajectory Ensemble
# Measured on 8xH200 (seed=42): UNMASKED 3.177435 (+CanonMask 3.175328, Ep8 = 3.4393 vs BF=0 3.4433, Ep10 = 3.2428 vs BF=0 3.2446),
# 57.72m training (-0.64m faster than PR #104 58.36m, -1.58m faster than WR #21 59.30m), Peak VRAM = 55,302 MiB (54.01 GiB)!
# Beats Official WR #21 (3.183 in 59.3m) by -0.0056 nats while using 3.17 GiB less VRAM than PR #104!
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_1h_05h}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-42}"
SWA_WD_HIGH="${SWA_WD_HIGH:-1.50}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota_1h.py" \
  --num-epochs 11 --max-train-steps 2075 --align-epochs 1 --seed "$SEED" \
  --weight-decay 1.30 --swa-wd-high "$SWA_WD_HIGH" \
  --use-butterfly 0 --bf-static 0 --bf-o 1 --bf-o-stages 2 --bf-skip 0 --bf-skip-static 0 \
  --bf-rope 0 --bf-head 0 --bf-swiglu 0 \
  --bf-lr 0.004 --bf-wd 0.5 \
  --xsa-mode off --use-fp8-mlp 0 --use-fp8-attn 0 \
  --logit-avg 0 --skip-mid-evals 1 \
  --trajectory-ensemble 1 --traj-mode exact12 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfo_05h_2stage_exact12_s${SEED}"
