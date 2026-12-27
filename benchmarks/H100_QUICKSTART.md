# 8×H100 SXM 80GB Speedrun & Slowrun Playbook — ButterflyRes

A turnkey, zero-guesswork guide to reproduce all four **ButterflyRes** leaderboard champions on a single **8×H100 SXM 80GB** node (e.g., RunPod, Lambda, CoreWeave) and collect official PR-ready verification logs.

> **Hardware Transparency:** All development, ablations, and statistical verifications below were measured on `8×H200 141GB` (`PyTorch 2.10.0+cu128`, `CUDA 13.0`, Flash Attention 3) alongside unmodified same-hardware upstream baselines (`PR #422`, `WR #18`, `WR #15`) to establish exact H200→H100 scaling factors (`1.073×` Track 1 ANVIL-2, `1.038×` Track 2 BF16 WR #18 → `1.038×–1.073×` calibrated range for Track 2 ANVIL-2, `1.036×` Slowrun Tiny, `~1.005–1.02×` Slowrun 1h). Every recipe is audited to fit inside **80 GB H100 VRAM** (`35.7–62.9 GiB` peak allocated; Track 2 hardened with shared PyTorch 2.10 `MemPool` + CPU warmup-snapshot offload + post-clock graph release to prevent double-pool reservation on 80 GiB GPUs) and strictly inside each track's **8×H100 wall-clock cap**.

---

## 0. Fast 8×H100 Environment & Data Setup (~15 min)

```bash
# 1. Clone ButterflyRes
git clone https://github.com/yanghu819/butterflyres.git
cd butterflyres

# 2. Create Python 3.12 venv with certified PyTorch 2.10.0+cu128 + FA3 kernels (requires NVIDIA driver >= 580)
#    Note: Do NOT substitute a torch nightly (unpinned FP8/inductor numerics can NaN).
#    Track 2 uses native `kernels-community/flash-attn3` (cu128 / libcudart.so.12) and runs out of the box on CUDA 12.8 images.
#    Track 1 uses `devenpzak/flash-attn3-12864` (requires CUDA 13 runtime `libcudart.so.13`, per upstream ANVIL2).
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy tiktoken kernels==0.16.1 huggingface_hub==1.29.0 datasets wandb

# 3. Download FineWeb10B tokens (for Modded-NanoGPT Track 1 & Track 2)
#    Exact shard counts (incl. async preload): Track 1 needs >=9 shards; Track 2 needs >=18 shards (3020/3100 steps) or >=20 shards (3340 steps).
mkdir -p data/fineweb10B
python3 - << 'PYEOF'
from huggingface_hub import hf_hub_download
hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset", local_dir="data/fineweb10B")
for i in range(1, 22):
    hf_hub_download("kjj0/fineweb10B-gpt2", f"fineweb_train_{i:06d}.bin", repo_type="dataset", local_dir="data/fineweb10B")
PYEOF
export DATA_PATH="$(pwd)"

# 4. Prepare Slowrun 100M FineWeb dataset + upstream CUDA kernel helpers (for Slowrun Tiny & Slowrun 1h)
git clone --depth 1 https://github.com/qlabs-eng/slowrun.git /tmp/slowrun_upstream
cp /tmp/slowrun_upstream/prepare_data.py benchmarks/slowrun/
cp /tmp/slowrun_upstream/tiny/cuda_kernels.py benchmarks/slowrun/tiny/
cp /tmp/slowrun_upstream/fp8_swiglu.py benchmarks/slowrun/ 2>/dev/null || true
(cd benchmarks/slowrun && python3 prepare_data.py)
```

> **Tip:** Point `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `SLOWRUN_CKPT_ROOT` to `/dev/shm/...` (all launch scripts do this automatically) to avoid disk I/O bottlenecks and keep root/SSD disk usage near zero.

---

## 1. Estimated RunPod 8×H100 Budget & Schedule

| Order | Track | Official Requirement | Est. 8×H100 Wall-Clock | Peak VRAM | Target / Baseline |
|---:|---|---|---:|---:|---|
| 1 | **Modded-NanoGPT Track 1** (`T1-SOTA-V3`) | `val_loss <= 3.28`, `n=16`, `p < 0.01` | `~12 min` (`27.45s × 16 + compile`) | `35.7 GiB` | WR #92 `39.9s` / PR `#422` `27.84s` |
| 2 | **Modded-NanoGPT Track 2** (`T2-BS32-BFO-3020`) | `val_loss <= 2.92`, `n=5`, `p < 0.01` | `~44 min` (`7.89–8.16m × 5 + compile`) | `61.0 GiB` | WR #18 `17.35m` (**`2.13×–2.20×` WR #18!**) |
| 3 | **Slowrun Tiny (`15m`)** (`04m 4-Module + SO(8) BF-O`) | `< 15.0m` training, lowest UNMASKED val_loss | `~35 min` (`14.9m × 2 seeds`) | `62.9 GiB` | WR #15 `3.295` / PR `#105` `3.2723` (**`3.2696`**!) |
| 4 | **Slowrun 1h (`60m`)** (`05av 3-Stage SO(14) + L27/29 BF-RoPE`) | `< 60.0m` training, lowest UNMASKED val_loss | `~63 min` (`57.5m × 1 seed + eval`) | `54.1 GiB` | WR #21 `3.183` / PR `#104` `3.1767` *(beaten: **`3.1750`**!)* |
| **Total** | **All 4 Official H100 PR Logs** | — | **`~3.0–3.5 hrs`** *(incl. setup)* | **`<= 64.3 GiB`** | **~$70–$90** on RunPod 8×H100 SXM |

---

## 2. Track-by-Track One-Command Launch & Best Practices

### Track 1 — Modded-NanoGPT Short (`val_loss <= 3.28`, `n=16`, `p < 0.01`)

**Directory:** [`modded_nanogpt/track_1_butterfly_o/`](modded_nanogpt/track_1_butterfly_o/)

```bash
DATA_PATH=/path/to/repo ./benchmarks/modded_nanogpt/track_1_butterfly_o/run_h100_verify16.sh
```

- **Key Innovations (`T1-SOTA-V3`)**:
  1. **Single-Kernel Register-Fused `SO(6)` Butterfly-O + `o_scale`** (`42` fp32 parameters total across 7 attention layers): folds 3-stage `SO(6)` Givens head-mixing (`(0,1)(2,3)(4,5) -> (1,2)(3,4)(5,0)`) + per-head `o_scale` directly inside `GPT._attn_weights()` via batched `unbind(2)` register operations before FP8 casting. Replaces 42 per-layer `einsum` launches (`+373 ms` slow) with **one single fused kernel** (fewer kernel launches than baseline `USE_BF_O=0`, reclaiming **`-350 ms`**!).
  2. **Asymmetric Stage-2/3 Backward Window (`STAGE2_BWD_WS=2`)**: narrows attention backward window to 256 tokens during Stage 2/3, saving **`-64 ms`** with zero loss degradation (`3.2779` vs `3.2778`).
  3. **1,049-Step Schedule (`1033 + 16`)**: stacks PR `#422` + `#423` with `SO(6)` Butterfly-O.
- **Verified 8×H200 Result (`n = 16`, consecutive `seeds 0..15`)**:
  - `val_loss = 3.278456 ± 0.001724` (`12/16 <= 3.28`, one-sided Student-t **`t = -3.5811`, `p = 0.001365 < 0.01`**)
  - `train_time = 25.580 s ± 0.017 s` (`-357.2 ms / -1.38%` faster than same-HW `PR #422` `25.937 s` on **16/16** runs → **`27.454 s` H100 equiv**, **`1.45×` WR #92**)
  - `peak memory allocated = 35,693 MiB` (`+3 MiB` vs baseline)

---

### Track 2 — Modded-NanoGPT Medium (`val_loss <= 2.92`, `n=5`, `p < 0.01`)

**Directory:** [`modded_nanogpt/track_2_anvil_butterfly_o/`](modded_nanogpt/track_2_anvil_butterfly_o/)

```bash
# Default verified champion (3,020 steps -> ~7.89-8.16m H100 = 2.13x-2.20x WR #18, val_loss 2.9122, p=0.00378):
./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh

# Official KellerJordan/modded-nanogpt PR submission pool (n=5 UNSEEDED runs, prints exact one-sided p-value):
OFFICIAL_UNSEEDED=1 ./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh

# High-margin mode (3,100 steps -> ~8.10-8.38m H100 = 2.07x-2.14x WR #18, val_loss 2.9071, p=0.00180):
NUM_SCHEDULED_ITERATIONS=3060 ./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh

# Ultra-conservative margin mode (3,340 steps -> ~8.71-9.00m H100 = 1.93x-1.99x WR #18, val_loss 2.8931, p=3.0e-5):
NUM_SCHEDULED_ITERATIONS=3300 ./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh

# Required Rule 4 same-hardware baseline on the same 8xH100 node (official WR #18 from upstream master):
git clone --depth 1 https://github.com/KellerJordan/modded-nanogpt.git /tmp/modded_upstream
(cd /tmp/modded_upstream && DATA_PATH="$DATA_PATH" torchrun --standalone --nproc_per_node=8 train_gpt_medium.py)
```

- **Key Innovations (`T2-BS32-BFO`)**:
  1. **ANVIL-2 Full-FP8 + 84.6M N-gram + Sampled Softmax + CUDA-Graphed Engine** scaled to GPT-2 Medium (`16L, D=1024, H=8, MLP=4096`), using native `kernels-community/flash-attn3` (`MIXED_QK64=0`, CUDA 12.8 compatible — no CUDA 13 runtime needed!).
  2. **Single-Kernel Register-Fused 3-Stage Radix-2 `SO(8)` Butterfly-O + `o_scale`** (`192` fp32 parameters total across 16 layers): exact 3-stage hypercube Givens rotation `(stride 1 -> 2 -> 4)` folded into `GPT._attn_weights()`. Beat paired `USE_BF_O=0` controls on **both** presets (`bs32 seed=0`: **`2.8909` vs `2.8931`**, `-0.0022` nats; `default seed=0`: `2.9186` vs `2.9188`).
  3. **`STAGE_PRESET=bs32` Smooth Window Schedule**: batch taper `16 -> 24 -> 32 -> 24 -> 24`, full softmax switched on halfway through Stage 2 (`step 1728` at `3020` steps), and Stage 4 trains at the **exact validation window `(11, 27)`** (zero train/eval YaRN gap!). Eliminates the `±0.015` seed variance and Stage-2 FP8 NaN spikes seen on smaller-batch `default` schedules.
  4. **H100 80 GiB Memory & Cloud Hardening *(Empirically Certified under `H100_VRAM_CAP_GIB=79.0`!)***: `StepGraphs` shares a single PyTorch 2.10 `torch.cuda.MemPool` across both pre-capture `WARM_ITERATIONS` and captured graphs (eliminating ~28 GiB double-pool reservation during Stage 2b/3 warmup), offloads the untimed `initial_state` reset snapshot to CPU (~3 GiB saved), releases step graphs off-clock before final `262k`-tok/rank eval, and auto-discovers NVRTC CUDA headers from `$CUDA_HOME`, `/usr/local/cuda`, or PyTorch's bundled `nvidia-cuda-runtime` wheel. **Live Hopper verification under a hard `79.0 GiB` VRAM cap (`seed=0`, 3,020 steps)**: **`peak allocated = 60,894 MiB (59.47 GiB)`**, **`peak reserved = 70,568 MiB (68.91 GiB)`** (`-27.2 GiB` vs pre-fix `98,464 MiB`, `+10.7 GiB` below H100 80GB!), **`val_loss = 2.9078`**, `train_time = 457.36 s`, 0 OOM.
  5. **Stability Sweet Spot**: `ANVIL_LR=0.020`, `ANVIL_WD=1.1`, `LM_WD_MUL=75.0`, `BF_O_LR_MUL=0.5` — **0/5 NaNs** and tight `±0.0034` std across all 5 seeds!
- **Verified 8×H200 Results (`n = 5`, consecutive `seeds 0..4`)** *(H100 projection range: `1.038×` WR #18 lower bound to `1.073×` Track 1 ANVIL-2 HBM3 bandwidth upper bound)*:
  - **Champion (`3,020` steps)**: `2.9073, 2.9100, 2.9133, 2.9151, 2.9154` → **`2.912220 ± 0.003490`** (`5/5 <= 2.9154`, **`t = -4.9853`, `p = 0.003784 < 0.01`**), **`456.003 s ± 0.503 s`** (**`7.600 m` H200 → `~7.89–8.16 m` H100 = `2.13×–2.20×` WR #18 `17.35m`**, **`2.10×–2.17×` Open PR `#427` `17.13m`**), `60.98 GiB` (`62,441 MiB`) peak allocated.
  - **High-margin mode (`3,100` steps)**: `2.9061, 2.9025, 2.9069, 2.9150, 2.9052` → **`2.907140 ± 0.004696`** (`5/5 <= 2.915`, **`t = -6.1234`, `p = 0.001801 < 0.01`**), **`468.278 s ± 0.140 s`** (`7.805 m` H200 → `~8.10–8.38 m` H100, `2.07×–2.14×` WR #18), `60.98 GiB` peak allocated.
  - **Ultra-safe mode (`3,340` steps)**: `2.8909, 2.8960, 2.8975, 2.8912, 2.8899` → **`2.893100 ± 0.003408`** (`5/5 <= 2.90`, **`t = -17.6493`, `p = 0.00003027`**), **`503.211 s ± 0.039 s`** (`8.387 m` H200 → `~8.71–9.00 m` H100, `1.93×–1.99×` WR #18), `60.95 GiB` peak allocated.

---

### Slowrun Tiny (`15 min` H100 Cap, 100M Fixed FineWeb Tokens)

**Directory:** [`slowrun/tiny/`](slowrun/tiny/)

```bash
SEED=0  ./benchmarks/slowrun/tiny/run_h100_tiny.sh
SEED=42 ./benchmarks/slowrun/tiny/run_h100_tiny.sh
```

- **Key Innovations (`04m_bfchamp_bfo_15ep_h100` & `04l_bfchamp_15ep_h100`)**:
  1. **4-Module Butterfly-Lite + `SO(8)` Butterfly-O Architecture**:
     - `4-Site PrefixButterflySO2` (`--bf-stride 4`): norm-preserving orthogonal depth carry every 4 layers;
     - `4-Skip Butterfly-UNet SO(2)` (`--bf-skip 1 --bf-skip-stride 2`): dynamic orthogonal encoder-decoder skip fusion;
     - `L15 Butterfly-RoPE SO(2)` (`--bf-rope 1 --bf-rope-long-only 1`): content-adaptive rotary phase rotation on the full-context final layer;
     - **3-Stage Hypercube `SO(8)` Butterfly-O (`--bf-o 1`, `192` angles)**: weight-fused output-head orthogonal rotation completing IHA's `Q/K/V -> Q/K/V/O` quartet (`-0.0011` nats gain over `04l` at only `+26 MiB` VRAM!);
     - Stacked cleanly with Weight-Fused IHA, MuonEq-R, every-step Meta-Gradient, and `2×` late recurrence (`--iteration-transition-ratio 0.30`).
  2. **Async `ThreadPoolExecutor(1)` DataLoader Epoch Prefetch**: eliminates `1.25 s × 15 = 18.75 s` of main-thread document-shuffle GPU stalls (`step 190: 1434 ms -> 287 ms`), reclaiming the entire Butterfly overhead to land strictly under 15.0 min on H100!
  3. **19-Member 32-Slot GPU-Sharded SWA-Trough + EMA-30 Trajectory Ensemble**: zero extra training compute, fits in `62.85 GiB` VRAM (`64,360 MiB`).
- **Verified 8×H200 Results**:
  - **`04m/04n` (`+ SO(8)` Butterfly-O, 2 seeds)**: `seed=0`: **`3.269611`** (**first sub-`3.270`!**, `+CanonMask 3.267094`, `Ckpt4 3.292865`, `14.48 m` H200); `seed=42`: **`3.272298`** (`+CanonMask 3.269762`, `14.47 m` H200) → **2-seed mean `3.270955 ± 0.001900`** (pass `MAX_TRAIN_STEPS=2825` on H100 for a guaranteed `14.88 m` margin) — beats WR #15 (`3.295`) by **`-0.0240`** and Open PR `#105` (`3.2723`) on **2/2 seeds**!
  - **`04l` (`BF_O=0`, 2-seed H100-strict)**: `seed=0`: **`3.270667`** (`14.38 m` H200 / `14.90 m` H100); `seed=42`: **`3.271667`** (`14.37 m` H200 / `14.89 m` H100) → **2-seed mean `3.271167 ± 0.000707`**.

---

### Slowrun 1h (`60 min` H100 Cap, 100M Fixed FineWeb Tokens)

**Directory:** [`slowrun/`](slowrun/)

```bash
SEED=42 ./benchmarks/slowrun/run_h100_1h.sh
```

- **Key Innovations & Verified SOTA Recipe (`05av_3stage_l2729rope_drop035_swawd138_exact12`)**:
  1. **All-30L Single-Pass Matrix-Fused 3-Stage Global-Chord `SO(14)` Butterfly-O (`630` angles) + Dual Full-Context `L27/L29 Butterfly-RoPE SO(2)` + Diversity-Preserving Regularization (`--bf-o-stages 3 --bf-lr 0.005 --bf-wd 0.35 --weight-decay 1.30 --dropout 0.035 --swa-wd-high 1.38`)**:
     - Builds the exact `14×14` orthogonal matrix `R ∈ SO(14)` (`det = +1`, `orth = 1.19e-7`) via cyclic stride-1 brick-wall + antipodal chord `H/2=7` on registers for 1-pass weight fusion on `c_proj.weight`, paired with content-adaptive `SO(2)` rotary phase mixing on `L27` and `L29` (`100%` `dupe-layers` replay-safe!).
     - Verified ablation laws at iso-step `2,075`: 3-Stage Global-Chord `SO(14)` cuts `Ep9` by `-0.00249` (`3.2496 → 3.2471`), Butterfly-RoPE sweet spot at `L27+L29` (`0L 3.1774 → 1L 3.1769 → 2L 3.1768 → 6L 3.1773`), and lowering `swa_wd_high` (`1.65 → 1.50 → 1.38`) preserves cross-epoch diversity (`3.175598 → 3.175026`!).
  2. **`Exact12` Every-Step FP32-Sharded Trajectory Ensemble (Zero Sketch Error, Zero BF16 Rounding)**:
     - Accumulates exact every-step FP32 running means & bias-corrected EMAs + 5 epoch snapshots (`ep7..ep11`) across 8 sharded GPU buffers and offloads finalized members to CPU in exact FP32 — cutting peak GPU VRAM to **`54.14 GiB`** (`-3.04 GiB` lower than PR `#104`)!
  3. **Verified 8×H200 Result (`seed=42`, iso-step `2,075`, H100-strict)**:
     - **UNMASKED Trajectory-12 (`Exact12`)**: **`3.175026`** (**beats Official WR #21 `3.183` by `-0.00797` nats AND Open PR `#104` `3.1767` by `-0.00167` nats UNMASKED!**) · **`+CanonMask`: `3.172910`** *(first sub-`3.173`!)* · **`Min-3 equal`: `3.182562`** · **`Ep9/Ep10`: `3.2472 / 3.2427`**
     - **`Total training time`: `57.50 m`** (`-0.86 m` faster than PR `#104` `58.36 m`, `-1.80 m` faster than WR #21 `59.30 m`) · **`Peak memory`: `55,444 MiB` (`54.14 GiB`, `-3.04 GiB` below PR `#104`!)**

---

## 3. Critical Gotchas Checklist (Save Hours on H100!)

1. **Never use per-layer `einsum` for Butterfly-O in CUDA-graphed speedruns** — always fuse all layers into a single batched `unbind(2)` register kernel inside `GPT._attn_weights()` (`-350 ms` on Track 1).
2. **Always set `STAGE2_LAST_FULL=1` (or `STAGE_PRESET=bs32`) on Track 2** — leaving sampled softmax `P=24576` on until the batch taper costs `+0.028` nats.
3. **Never drop `max_train_steps=3040` / `wd_phase2_epoch=8` / `iteration_transition_ratio=0.30` on Slowrun Tiny** — shifting the `2×` transition breaks Epoch 11 generalization (`3.282` vs `3.271`).
4. **Never leave `bf_wd=0` dynamic token-conditioned MLPs on 1.44B Slowrun 1h**, and **always guard `dupe-layers` replay passes with `is_replay=True`** so `SO(2)` residual/skip rotations are not triple-applied at step 1132.
5. **Do not over-regularize `Exact12` trajectory ensembles on Slowrun 1h** — raising `--dropout` (`0.065`: `3.1791`) or `--swa-wd-high` (`1.65`: `3.1777`) improves single-checkpoint `Ep11` but collapses cross-epoch diversity; `--weight-decay 1.30 --swa-wd-high 1.38 --dropout 0.035` hits **`3.175026`**.
6. **Always set `SLOWRUN_CKPT_ROOT=/dev/shm/slowrun_ckpts`** — repeated 1.44B / 317M checkpoint saves rapidly fill small cloud root volumes.
