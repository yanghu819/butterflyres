#!/usr/bin/env bash
# Modded-NanoGPT Track 2 (val_loss <= 2.92, n=5, p < 0.01) — T2-BS32-BFO
# ANVIL-2 Full-FP8 + BS32 Smooth Window Schedule + Single-Kernel Register-Fused 3-Stage SO(8) Butterfly-O (192 params)
# Measured on 8xH200 (3020 steps, default): 7.600m (456.00s), val_loss=2.912220 +- 0.003490 (5/5 <= 2.9154, t=-4.99, p=0.00378), peak alloc=60.98 GiB
# Projected on 8xH100 SXM 80GB: ~7.89m Sub-8m at 3020 steps (2.20x WR #18 17.35m) | safe 3100 steps: ~8.10m (p=0.00180) | ultra-safe 3340 steps: ~8.71m (p=3.0e-5)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export DATA_PATH="${DATA_PATH:-$SCRIPT_DIR}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_t2_bs32_bfo}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

export USE_BUTTERFLY=0
export USE_BF_HEAD=0
export USE_BF_LM=0
export USE_BF_SKIP=0
export USE_BF_O="${USE_BF_O:-1}"
export BF_O_LR_MUL=0.5
export MIXED_QK64=0
export MLP_HIDDEN_DIM=4096
export NGRAM_DIM=768
export USE_CDT=0
export STAGE_PRESET=bs32
export SPLIT_EMBED_STAGE=2
export LR_COOLDOWN_FRAC=0.65
export LR_FLOOR=0.10
export ADAM_LR=0.006
export LM_WD_MUL=75.0
export ANVIL_LR=0.020
export ANVIL_WD=1.1
export NGRAM_PERIOD4_START=1200
export NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-2980}"
export NUM_EXTENSION_ITERATIONS="${NUM_EXTENSION_ITERATIONS:-40}"
export VAL_LOSS_EVERY=0

LOG_FILE="${LOG_FILE:-t2_bs32_bfo_verify5.log}"
: > "$LOG_FILE"
for S in 0 1 2 3 4; do
  echo "=== T2-BS32-BFO (SO(8) Butterfly-O, steps=$((NUM_SCHEDULED_ITERATIONS + NUM_EXTENSION_ITERATIONS))) seed=$S ===" | tee -a "$LOG_FILE"
  TRAIN_SEED=$S torchrun --standalone --nproc_per_node=8 train_gpt_medium_anvil.py 2>&1 | tee -a "$LOG_FILE"
done

python3 - "$LOG_FILE" << 'STAT_EOF'
import re, sys, math, statistics
txt = open(sys.argv[1]).read()
hits = re.findall(r"step:\d+/\d+\s+val_loss:([0-9.]+)\s+train_time:([0-9.]+)ms", txt)
vals = [float(v) for v, _ in hits]
times = [float(t) / 1000.0 for _, t in hits]
assert len(vals) >= 2, f"Expected >=2 runs, got {len(vals)}"
n = len(vals)
m, sd = statistics.mean(vals), statistics.stdev(vals)
t_stat = (m - 2.92) / (sd / math.sqrt(n))
tm, tsd = statistics.mean(times), statistics.stdev(times)
print(f"\n[SUMMARY] n={n} | val_loss={m:.6f} +- {sd:.6f} ({sum(v<=2.92 for v in vals)}/{n} <= 2.92) | t(df={n-1})={t_stat:.4f}")
print(f"[SUMMARY] train_time={tm:.3f}s +- {tsd:.3f}s ({tm/60:.3f} min)")
STAT_EOF
