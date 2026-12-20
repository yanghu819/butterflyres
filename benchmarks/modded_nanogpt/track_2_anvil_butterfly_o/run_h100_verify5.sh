#!/usr/bin/env bash
# Modded-NanoGPT Track 2 (val_loss <= 2.92, n=5, p < 0.01) — T2-BS32-BFO
# ANVIL-2 Full-FP8 + BS32 Smooth Window Schedule + Single-Kernel Register-Fused 3-Stage SO(8) Butterfly-O (192 params)
# Measured on 8xH200 (3020 steps, default): 7.600m (456.00s), val_loss=2.912220 +- 0.003490 (5/5 <= 2.9154, t=-4.99, p=0.00378), peak alloc=60.98 GiB
# Projected on 8xH100 SXM 80GB (1.038x-1.073x calibrated range):
#   3020 steps (default): ~7.89-8.16m (2.13x-2.20x WR #18 17.35m)
#   3100 steps (NUM_SCHEDULED_ITERATIONS=3060): ~8.10-8.38m (p=0.00180)
#   3340 steps (NUM_SCHEDULED_ITERATIONS=3300): ~8.71-9.00m (p=3.0e-5)
#
# Usage:
#   # Reproducible 5-seed verification (seeds 0..4):
#   ./run_h100_verify5.sh
#   # Official KellerJordan/modded-nanogpt PR submission pool (n=5 unseeded runs):
#   OFFICIAL_UNSEEDED=1 ./run_h100_verify5.sh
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
export USE_CDT="${USE_CDT:-0}"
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
export VAL_LOSS_EVERY="${VAL_LOSS_EVERY:-0}"

TOTAL_STEPS=$((NUM_SCHEDULED_ITERATIONS + NUM_EXTENSION_ITERATIONS))
MIN_SHARDS=18
if (( TOTAL_STEPS > 3150 )); then
  MIN_SHARDS=20
fi

# Preflight environment, GPU, and FineWeb10B shard checks
python3 - "$DATA_PATH" "$MIN_SHARDS" << 'PREFLIGHT_EOF'
import glob, os, sys
import torch

data_path, min_shards = sys.argv[1], int(sys.argv[2])
n_gpus = torch.cuda.device_count()
assert n_gpus == 8, f"Track 2 requires exactly 8 GPUs, found {n_gpus}"
gpu_name = torch.cuda.get_device_name(0)
total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"[PREFLIGHT] torch={torch.__version__} | GPUs={n_gpus}x {gpu_name} ({total_gib:.1f} GiB)")
if not torch.__version__.startswith("2.10."):
    print(f"[PREFLIGHT][WARN] Certified stack is torch==2.10.0+cu128 (found {torch.__version__})")
for pkg in ("kernels", "tiktoken", "numpy"):
    __import__(pkg)
val_files = sorted(glob.glob(os.path.join(data_path, "data/fineweb10B/fineweb_val_*.bin")))
train_files = sorted(glob.glob(os.path.join(data_path, "data/fineweb10B/fineweb_train_*.bin")))
assert val_files, f"Missing fineweb_val_*.bin under {data_path}/data/fineweb10B (set DATA_PATH)"
assert len(train_files) >= min_shards, (
    f"Found {len(train_files)} FineWeb10B train shards under {data_path}/data/fineweb10B, "
    f"need >= {min_shards} (download range(1, 22) per benchmarks/H100_QUICKSTART.md)"
)
print(f"[PREFLIGHT] DATA_PATH={data_path} | val={len(val_files)} | train_shards={len(train_files)} (>= {min_shards}) OK")
PREFLIGHT_EOF

LOG_FILE="${LOG_FILE:-t2_bs32_bfo_verify5.log}"
: > "$LOG_FILE"

OFFICIAL_UNSEEDED="${OFFICIAL_UNSEEDED:-0}"
N_RUNS="${N_RUNS:-5}"
SEEDS="${SEEDS:-0 1 2 3 4}"

if [[ "$OFFICIAL_UNSEEDED" == "1" ]]; then
  for R in $(seq 1 "$N_RUNS"); do
    echo "=== T2-BS32-BFO (SO(8) Butterfly-O, steps=$TOTAL_STEPS) official unseeded run $R/$N_RUNS ===" | tee -a "$LOG_FILE"
    env -u TRAIN_SEED torchrun --standalone --nproc_per_node=8 train_gpt_medium_anvil.py 2>&1 | tee -a "$LOG_FILE"
  done
else
  for S in $SEEDS; do
    echo "=== T2-BS32-BFO (SO(8) Butterfly-O, steps=$TOTAL_STEPS) seed=$S ===" | tee -a "$LOG_FILE"
    TRAIN_SEED=$S torchrun --standalone --nproc_per_node=8 train_gpt_medium_anvil.py 2>&1 | tee -a "$LOG_FILE"
  done
fi

python3 - "$LOG_FILE" << 'STAT_EOF'
import math, re, statistics, sys

txt = open(sys.argv[1]).read()
hits = re.findall(r"step:\d+/\d+\s+val_loss:([0-9.]+)\s+train_time:([0-9.]+)ms", txt)
mems = re.findall(r"peak memory allocated:\s*(\d+)\s*MiB\s+reserved:\s*(\d+)\s*MiB", txt)
vals = [float(v) for v, _ in hits]
times = [float(t) / 1000.0 for _, t in hits]
assert len(vals) >= 2, f"Expected >=2 completed runs, got {len(vals)}"

n = len(vals)
df = n - 1
m, sd = statistics.mean(vals), statistics.stdev(vals)
t_stat = (m - 2.92) / (sd / math.sqrt(n))

def student_t_cdf(t: float, nu: int) -> float:
    # Exact Simpson integration of Student-t PDF over [0, |t|] (accurate to <1e-12 for all nu >= 1)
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
print(f"\n[SUMMARY] n={n} | val_loss={m:.6f} +- {sd:.6f} ({sum(v <= 2.92 for v in vals)}/{n} <= 2.92) "
      f"| t(df={df})={t_stat:.4f} | one-sided p={p_one_sided:.6g} ({'PASS p<0.01' if p_one_sided < 0.01 else 'FAIL p>=0.01'})")
print(f"[SUMMARY] train_time={tm:.3f}s +- {tsd:.3f}s ({tm / 60:.3f} min)")
if mems:
    max_alloc = max(int(a) for a, _ in mems)
    max_res = max(int(r) for _, r in mems)
    print(f"[SUMMARY] peak VRAM: allocated={max_alloc} MiB ({max_alloc/1024:.2f} GiB) | reserved={max_res} MiB ({max_res/1024:.2f} GiB)")
STAT_EOF
