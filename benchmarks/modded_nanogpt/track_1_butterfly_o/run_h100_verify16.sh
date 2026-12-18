#!/usr/bin/env bash
# Modded-NanoGPT Track 1 (val_loss <= 3.28, n=16, p < 0.01) — T1-SOTA-V3
# Single-Kernel Register-Fused SO(6) Butterfly-O + o_scale + Stage-2/3 W2 (42 fp32 params, 1049 steps)
# Measured on 8xH200: 25.580s +- 0.017s, val_loss=3.278456 +- 0.001724 (t=-3.581, p=0.001365), peak=35.69 GiB
# Projected on 8xH100 SXM 80GB: ~27.45s (vs WR #92 39.9s, Open PR #422 27.84s)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export DATA_PATH="${DATA_PATH:-$SCRIPT_DIR}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_t1_bfo}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

export USE_BF_O=1
export STAGE2_BWD_WS=2
export NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-1033}"
export NUM_EXTENSION_ITERATIONS="${NUM_EXTENSION_ITERATIONS:-16}"
export VAL_LOSS_EVERY=0

LOG_FILE="${LOG_FILE:-t1_bfo_verify16.log}"
: > "$LOG_FILE"
for S in $(seq 0 15); do
  echo "=== T1-SOTA-V3 (SO(6) Butterfly-O) seed=$S ===" | tee -a "$LOG_FILE"
  TRAIN_SEED=$S torchrun --standalone --nproc_per_node=8 train_gpt.py 2>&1 | tee -a "$LOG_FILE"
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
t_stat = (m - 3.28) / (sd / math.sqrt(n))
tm, tsd = statistics.mean(times), statistics.stdev(times)
print(f"\n[SUMMARY] n={n} | val_loss={m:.6f} +- {sd:.6f} ({sum(v<=3.28 for v in vals)}/{n} <= 3.28) | t(df={n-1})={t_stat:.4f}")
print(f"[SUMMARY] train_time={tm:.3f}s +- {tsd:.3f}s")
STAT_EOF
