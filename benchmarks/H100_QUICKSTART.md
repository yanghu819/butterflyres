# 8×H100 SXM 80GB Speedrun & Slowrun Playbook — ButterflyRes

A turnkey, zero-guesswork guide to reproduce all four **ButterflyRes** leaderboard champions on a single **8×H100 SXM 80GB** node (e.g., RunPod, Lambda, CoreWeave) and collect official PR-ready verification logs.

> **Hardware Transparency:** All development, ablations, and statistical verifications below were measured on `8×H200 141GB` (`PyTorch 2.10.0+cu128`, `CUDA 13.0`, Flash Attention 3) alongside unmodified same-hardware upstream baselines (`PR #422`, `WR #18`, `WR #15`) to establish exact H200→H100 scaling factors (`1.073×` Track 1, `1.038×` Track 2, `1.036×` Slowrun Tiny, `~1.005–1.02×` Slowrun 1h). Every recipe is audited to fit comfortably inside **80 GB H100 VRAM** (`35.7–64.3 GiB` peak allocated) and strictly inside each track's **8×H100 wall-clock cap**.

---

## 0. Fast 8×H100 Environment & Data Setup (~15 min)

```bash
# 1. Clone ButterflyRes
git clone https://github.com/yanghu819/butterflyres.git
cd butterflyres

# 2. Create Python 3.12 venv with PyTorch 2.10+ (CUDA 12.8/13.0) + FA3 kernels
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy tiktoken kernels huggingface_hub datasets wandb

# 3. Download FineWeb10B tokens (for Modded-NanoGPT Track 1 & Track 2)
# Track 1 needs ~9 shards (fineweb_train_000001..000009.bin + val); Track 2 needs ~18 shards.
mkdir -p data/fineweb10B
python3 - << 'PYEOF'
from huggingface_hub import hf_hub_download
hf_hub_download("kjj0/fineweb10B-gpt2", "fineweb_val_000000.bin", repo_type="dataset", local_dir="data/fineweb10B")
for i in range(1, 20):
    hf_hub_download("kjj0/fineweb10B-gpt2", f"fineweb_train_{i:06d}.bin", repo_type="dataset", local_dir="data/fineweb10B")
PYEOF
export DATA_PATH="$(pwd)"

# 4. Prepare Slowrun 100M FineWeb dataset (for Slowrun Tiny & Slowrun 1h)
git clone --depth 1 https://github.com/qlabs-eng/slowrun.git /tmp/slowrun_upstream
cp /tmp/slowrun_upstream/prepare_data.py benchmarks/slowrun/
(cd benchmarks/slowrun && python3 prepare_data.py)
```

> **Tip:** Point `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `SLOWRUN_CKPT_ROOT` to `/dev/shm/...` (all launch scripts do this automatically) to avoid disk I/O bottlenecks and keep root/SSD disk usage near zero.

---

## 1. Estimated RunPod 8×H100 Budget & Schedule

| Order | Track | Official Requirement | Est. 8×H100 Wall-Clock | Peak VRAM | Target / Baseline |
|---:|---|---|---:|---:|---|
| 1 | **Modded-NanoGPT Track 1** (`T1-SOTA-V3`) | `val_loss <= 3.28`, `n=16`, `p < 0.01` | `~12 min` (`27.45s × 16 + compile`) | `35.7 GiB` | WR #92 `39.9s` / PR `#422` `27.84s` |
| 2 | **Modded-NanoGPT Track 2** (`T2-BS32-BFO`) | `val_loss <= 2.92`, `n=5`, `p < 0.01` | `~45–55 min` (`7.6–8.7m × 5`) | `62.4 GiB` | WR #18 `17.35m` / PR `#427` `17.13m` |
| 3 | **Slowrun Tiny (`15m`)** (`04l Butterfly-Lite`) | `< 15.0m` training, lowest UNMASKED val_loss | `~35 min` (`14.9m × 2 seeds`) | `64.3 GiB` | WR #15 `3.295` / PR `#105` `3.2723` |
| 4 | **Slowrun 1h (`60m`)** (`05d Replay-Safe Pure-BF`) | `< 60.0m` training, lowest UNMASKED val_loss | `~68 min` (`58.0m × 1 seed + eval`) | `60.0 GiB` | WR #21 `3.183` / PR `#104` `3.1767` |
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
# Bulletproof n=5 verified champion (3,340 steps -> ~8.71m H100, val_loss ~2.893, p=3e-5):
DATA_PATH=/path/to/repo ./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh

# Aggressive sub-7.7m H100 frontier mode (2,940 steps -> ~7.65m H100, ~2.27x WR #18):
DATA_PATH=/path/to/repo NUM_SCHEDULED_ITERATIONS=2900 ./benchmarks/modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh
```

- **Key Innovations (`T2-BS32-BFO`)**:
  1. **ANVIL-2 Full-FP8 + 84.6M N-gram + Sampled Softmax + CUDA-Graphed Engine** scaled to GPT-2 Medium (`16L, D=1024, H=8, MLP=4096`).
  2. **Single-Kernel Register-Fused 3-Stage Radix-2 `SO(8)` Butterfly-O + `o_scale`** (`192` fp32 parameters total across 16 layers): exact 3-stage hypercube Givens rotation `(stride 1 -> 2 -> 4)` folded into `GPT._attn_weights()`. Beat paired `USE_BF_O=0` controls on **both** presets (`bs32 seed=0`: **`2.8909` vs `2.8931`**, `-0.0022` nats; `default seed=0`: `2.9186` vs `2.9188`).
  3. **`STAGE_PRESET=bs32` Smooth Window Schedule**: batch taper `16 -> 24 -> 32 -> 24 -> 24`, full softmax switched on halfway through Stage 2 (`step 1914`), and Stage 4 trains at the **exact validation window `(11, 27)`** (zero train/eval YaRN gap!). Eliminates the `±0.015` seed variance and Stage-2 FP8 NaN spikes seen on smaller-batch `default` schedules.
  4. **Stability Sweet Spot**: `ANVIL_LR=0.020`, `ANVIL_WD=1.1`, `LM_WD_MUL=75.0`, `BF_O_LR_MUL=0.5` — **0/5 NaNs** and tight `±0.0034` std across all 5 seeds!
- **Verified 8×H200 Result (`n = 5`, consecutive `seeds 0..4`, 3,340 steps)**:
  - `val_loss`: `2.8909, 2.8960, 2.8975, 2.8912, 2.8899` → **`2.893100 ± 0.003408`** (`5/5 <= 2.90`, **`-0.0269` below `2.92`**, **`t = -17.6493`, `p = 0.00003027 << 0.01`**)
  - `train_time`: **`503.211 s ± 0.039 s`** (`8.387 m` H200 → **`8.707 m` H100 equiv**, **`1.993×` WR #18 `17.35m`**, **`1.967×` Open PR `#427` `17.13m`**)
  - `peak memory allocated`: **`62,417–62,441 MiB`** (`60.95 GiB << 80 GiB` H100)

---

### Slowrun Tiny (`15 min` H100 Cap, 100M Fixed FineWeb Tokens)

**Directory:** [`slowrun/tiny/`](slowrun/tiny/)

```bash
SEED=0  ./benchmarks/slowrun/tiny/run_h100_tiny.sh
SEED=42 ./benchmarks/slowrun/tiny/run_h100_tiny.sh
```

- **Key Innovations (`04l_bfchamp_15ep_h100`)**:
  1. **Strided 3-Module Butterfly-Lite Architecture**:
     - `4-Site PrefixButterflySO2` (`--bf-stride 4`): norm-preserving orthogonal depth carry every 4 layers;
     - `4-Skip Butterfly-UNet SO(2)` (`--bf-skip 1 --bf-skip-stride 2`): dynamic orthogonal encoder-decoder skip fusion;
     - `L15 Butterfly-RoPE SO(2)` (`--bf-rope 1 --bf-rope-long-only 1`): content-adaptive rotary phase rotation on the full-context final layer;
     - Stacked cleanly with Weight-Fused IHA, MuonEq-R, every-step Meta-Gradient, and `2×` late recurrence (`--iteration-transition-ratio 0.30`).
  2. **Async `ThreadPoolExecutor(1)` DataLoader Epoch Prefetch**: eliminates `1.25 s × 15 = 18.75 s` of main-thread document-shuffle GPU stalls (`step 190: 1434 ms -> 287 ms`), reclaiming the entire Butterfly overhead to land strictly under 15.0 min on H100!
  3. **19-Member 32-Slot GPU-Sharded SWA-Trough + EMA-30 Trajectory Ensemble**: zero extra training compute, fits in `64.33 GiB` VRAM.
- **Verified 8×H200 Result (`2 seeds`, H100-strict)**:
  - `seed=0`: UNMASKED **`3.270667`** (`+CanonMask 3.268153`, single-weight `Ckpt4 3.293672`), **`14.38 m` H200 (`14.90 m < 15.00 m` H100)**
  - `seed=42`: UNMASKED **`3.271667`** (`+CanonMask 3.269141`, single-weight `Ckpt4 3.295628`), **`14.37 m` H200 (`14.89 m < 15.00 m` H100)**
  - **2-Seed Mean**: **`3.271167 ± 0.000707`** — beats Official WR #15 (`3.295`) by **`-0.0238`**, same-HW `BF=0` (`3.2738`) by **`-0.0027`**, and Open PR `#105` (`3.2723`) by **`-0.0011`** on **2/2 seeds**!

---

### Slowrun 1h (`60 min` H100 Cap, 100M Fixed FineWeb Tokens)

**Directory:** [`slowrun/`](slowrun/)

```bash
SEED=42 ./benchmarks/slowrun/run_h100_1h.sh
```

- **Key Innovations & Hard-Won 1.44B / 100M-Token Lessons (`05d_replay_safe`)**:
  1. **Why Pure Static Orthogonal Angles (`770` params) Beat Dynamic MLPs (`104K` params) at 1.44B / 100M tokens**:
     - At `14.4` parameters per training token (where official `weight_decay = 1.3`), zero-WD token-conditioned Butterfly MLPs (`05b`) drove `Final train loss` down to `3.545` (vs `3.763` healthy) and overfit Epochs 9–11 (`3.264 -> 3.268 -> 3.282`).
     - Replacing them with **pure orthogonal static angles** — **All-30L Weight-Fused 2-Stage Cyclic `SO(14)` Butterfly-O** (completing IHA's `Q/K/V -> Q/K/V/O` quartet at `~2 ms/step`!) + **Static Group-Wise `SO(2)` Butterfly-UNet Skip** (`15×16 = 240` angles) + **Static Group-Wise `SO(2)` ButterflyRes** (`5×16 = 80` angles) — completely cured overfitting (`Final train loss = 3.781`, monotonic `Ep9 3.263 -> Ep10 3.255`) while matching PR `#104` wall-clock speed (`1,455 ms/step`).
  2. **CRITICAL FIX — Replay-Safe `dupe-layers` (`is_replay=True`)**:
     - In `05c`, replaying decoder layers `15..20` `3×` at Epoch 7 (`step 1132`) also triple-applied Butterfly rotation & skip scaling inside the dupe loop, causing a **`+0.6835` nats loss shock** at `step 1135` (`4.59 -> 5.24` vs PR `#104`'s `4.55`) and a permanent `+0.013` penalty through Epoch 11 (`3.1920`).
     - Gating Butterfly skip/residual steps with `not is_replay` on the 2 extra replay passes in `05d` eliminates the step-1135 shock completely while preserving weight-fused `SO(14)` Butterfly-O across all passes (identical to IHA) and speeding up post-dupe steps!
  3. **Aligned `2,075`-Step 11-Epoch Schedule + Diversity-Preserving 12-Member GPU-Sharded Ensemble**: aligns SWA troughs to exact epoch boundaries (`1698, 1886, 2075`) and concentrates `45%` probability mass on the 3 maximally diverse epoch minima (`min_c1..c3`) + `55%` on complementary cycle/window averages (`ep7_avg, ep8_avg, peak_c2/c3, cyc_avg_c1..c3, late_500, minima_swa_dec`).

---

## 3. Critical Gotchas Checklist (Save Hours on H100!)

1. **Never use per-layer `einsum` for Butterfly-O in CUDA-graphed speedruns** — always fuse all layers into a single batched `unbind(2)` register kernel inside `GPT._attn_weights()` (`-350 ms` on Track 1).
2. **Always set `STAGE2_LAST_FULL=1` (or `STAGE_PRESET=bs32`) on Track 2** — leaving sampled softmax `P=24576` on until the batch taper costs `+0.028` nats.
3. **Never drop `max_train_steps=3040` / `wd_phase2_epoch=8` / `iteration_transition_ratio=0.30` on Slowrun Tiny** — shifting the `2×` transition breaks Epoch 11 generalization (`3.282` vs `3.271`).
4. **Never leave `bf_wd=0` dynamic token-conditioned MLPs on 1.44B Slowrun 1h**, and **always guard `dupe-layers` replay passes with `is_replay=True`** so `SO(2)` residual/skip rotations are not triple-applied at step 1132.
5. **Always set `SLOWRUN_CKPT_ROOT=/dev/shm/slowrun_ckpts`** — repeated 1.44B / 317M checkpoint saves rapidly fill small cloud root volumes.
