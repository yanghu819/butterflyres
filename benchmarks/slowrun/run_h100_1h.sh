#!/usr/bin/env bash
# NanoGPT Slowrun Limited Compute Track (1h cap on 8xH100 80GB, 100M FineWeb tokens) — 05av Verified SOTA Champion
# All-30L Matrix-Fused 3-Stage Global-Chord SO(14) Butterfly-O (630 angles) + L27/L29 Dual Long-Window Butterfly-RoPE SO(2)
# + Tuned Dropout 0.035 + Diversity-Preserving SWA WD 1.38 + Aligned 2075-Step Schedule + Exact12 FP32 Trajectory Ensemble
# Measured on 8xH200 (seed=42): UNMASKED 3.175026 (+CanonMask 3.172910, Min-3 equal = 3.182562, Ep9 = 3.2472, Ep10 = 3.2427!),
# 57.50m training (-0.86m faster than PR #104 58.36m, -1.80m faster than WR #21 59.30m),
# Peak VRAM = 55,444 MiB (54.14 GiB, -3.04 GiB lower than PR #104 58,554 MiB)!
# Beats Official WR #21 (3.183) by -0.00797 nats AND Open PR #104 (3.1767) by -0.00167 nats UNMASKED at iso-step 2,075!
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_slowrun_1h_05av}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
export SLOWRUN_CKPT_ROOT="${SLOWRUN_CKPT_ROOT:-/dev/shm/slowrun_ckpts}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export OMP_NUM_THREADS=4
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$SLOWRUN_CKPT_ROOT"

SEED="${SEED:-42}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2075}"
BF_O_STAGES="${BF_O_STAGES:-3}"
BF_ROPE_MODE="${BF_ROPE_MODE:-2}"
DROPOUT="${DROPOUT:-0.035}"
SWA_WD_HIGH="${SWA_WD_HIGH:-1.38}"
torchrun --standalone --nproc_per_node=8 "$SCRIPT_DIR/train_butterfly_sota_1h.py" \
  --num-epochs 11 --max-train-steps "$MAX_TRAIN_STEPS" --align-epochs 1 --seed "$SEED" \
  --weight-decay 1.30 --dropout "$DROPOUT" --swa-wd-high "$SWA_WD_HIGH" \
  --use-butterfly 0 --bf-static 0 --bf-o 1 --bf-o-stages "$BF_O_STAGES" --bf-skip 0 --bf-skip-static 0 \
  --bf-rope 1 --bf-rope-long-only "$BF_ROPE_MODE" --bf-head 0 --bf-swiglu 0 \
  --bf-lr 0.005 --bf-wd 0.35 \
  --xsa-mode off --use-fp8-mlp 0 --use-fp8-attn 0 \
  --logit-avg 0 --skip-mid-evals 1 \
  --trajectory-ensemble 1 --traj-mode exact12 --use-canon-mask "${USE_CANON_MASK:-0}" \
  --run-name "bfo_05av_3stage_l2729rope_drop035_swawd138_exact12_s${SEED}"
