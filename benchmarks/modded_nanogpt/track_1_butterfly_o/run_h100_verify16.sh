#!/usr/bin/env bash
# Modded-NanoGPT Track 1 (val_loss <= 3.28, n=16, p < 0.01) — T1-SOTA-V3
# Single-Kernel Register-Fused SO(6) Butterfly-O + o_scale + Stage-2/3 W2 (42 fp32 params, 1049 steps)
# Measured on 8xH200: 25.580s +- 0.017s, val_loss=3.278456 +- 0.001724 (t=-3.581, p=0.001365), peak=35.69 GiB
# Projected on 8xH100 SXM 80GB: ~27.45s (vs WR #92 39.9s, Open PR #422 27.84s)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
CALLER_PWD="$(pwd)"
cd "$SCRIPT_DIR"

# Smart DATA_PATH auto-detection (caller env -> caller CWD -> repo root -> script dir)
if [[ -z "${DATA_PATH:-}" ]]; then
  for cand in "$CALLER_PWD" "$REPO_ROOT" "$SCRIPT_DIR"; do
    if [[ -f "$cand/data/fineweb10B/fineweb_val_000000.bin" ]]; then
      DATA_PATH="$cand"
      break
    fi
  done
  DATA_PATH="${DATA_PATH:-$REPO_ROOT}"
fi
export DATA_PATH

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/dev/shm/inductor_t1_bfo}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/dev/shm/triton_cache}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

export USE_BF_O=1
export STAGE2_BWD_WS=2
export NUM_SCHEDULED_ITERATIONS="${NUM_SCHEDULED_ITERATIONS:-1033}"
export NUM_EXTENSION_ITERATIONS="${NUM_EXTENSION_ITERATIONS:-16}"
export VAL_LOSS_EVERY=0

python3 - "$DATA_PATH" << 'PREFLIGHT_EOF'
import glob, os, sys
import torch

data_path = sys.argv[1]
n_gpus = torch.cuda.device_count()
assert n_gpus == 8, f"Track 1 requires exactly 8 GPUs, found {n_gpus}"
val_files = sorted(glob.glob(os.path.join(data_path, "data/fineweb10B/fineweb_val_*.bin")))
train_files = sorted(glob.glob(os.path.join(data_path, "data/fineweb10B/fineweb_train_*.bin")))
assert val_files, f"Missing fineweb_val_*.bin under {data_path}/data/fineweb10B (set DATA_PATH)"
assert len(train_files) >= 9, (
    f"Found {len(train_files)} FineWeb10B train shards under {data_path}/data/fineweb10B, "
    "need >= 9 (see benchmarks/H100_QUICKSTART.md)"
)
print(f"[PREFLIGHT] GPUs=8x {torch.cuda.get_device_name(0)} | DATA_PATH={data_path} | train_shards={len(train_files)} OK")
PREFLIGHT_EOF

LOG_FILE="${LOG_FILE:-t1_bfo_verify16.log}"
: > "$LOG_FILE"
for S in $(seq 0 15); do
  echo "=== T1-SOTA-V3 (SO(6) Butterfly-O) seed=$S ===" | tee -a "$LOG_FILE"
  TRAIN_SEED=$S torchrun --standalone --nproc_per_node=8 train_gpt.py 2>&1 | tee -a "$LOG_FILE"
done

python3 - "$LOG_FILE" << 'STAT_EOF'
import math, re, statistics, sys
txt = open(sys.argv[1]).read()
hits = re.findall(r"step:\d+/\d+\s+val_loss:([0-9.]+)\s+train_time:([0-9.]+)ms", txt)
vals = [float(v) for v, _ in hits]
times = [float(t) / 1000.0 for _, t in hits]
assert len(vals) >= 2, f"Expected >=2 runs, got {len(vals)}"
n = len(vals)
df = n - 1
m, sd = statistics.mean(vals), statistics.stdev(vals)
t_stat = (m - 3.28) / (sd / math.sqrt(n))

def student_t_cdf(t: float, nu: int) -> float:
    if t == 0.0:
        return 0.5
    c = math.exp(math.lgamma(0.5 * (nu + 1)) - math.lgamma(0.5 * nu)) / math.sqrt(nu * math.pi)
    a, b, steps = 0.0, abs(t), 4000
    h = (b - a) / steps
    acc = 1.0 + (1.0 + (b * b) / nu) ** (-0.5 * (nu + 1))
    for i in range(1, steps):
        x = i * h
        acc += (4.0 if i & 1 else 2.0) * (1.0 + (x * x) / nu) ** (-0.5 * (nu + 1))
    area = c * (h / 3.0) * acc
    return 0.5 + area if t > 0 else 0.5 - area

p_one_sided = student_t_cdf(t_stat, df)
tm, tsd = statistics.mean(times), statistics.stdev(times)
print(f"\n[SUMMARY] n={n} | val_loss={m:.6f} +- {sd:.6f} ({sum(v <= 3.28 for v in vals)}/{n} <= 3.28) "
      f"| t(df={df})={t_stat:.4f} | one-sided p={p_one_sided:.6g} ({'PASS p<0.01' if p_one_sided < 0.01 else 'FAIL p>=0.01'})")
print(f"[SUMMARY] train_time={tm:.3f}s +- {tsd:.3f}s")
STAT_EOF
