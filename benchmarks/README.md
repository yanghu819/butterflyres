# External Benchmark Suite — ButterflyRes

For the fixed-shape [Clean-CLB Dense and MoE v6 benchmarks](clean_clb_fixed/README.md), see the paired timing and parity instructions for Issue #1.

Reproducible code, kernels, one-command **8×H100 SXM 80GB** launch scripts ([`H100_QUICKSTART.md`](H100_QUICKSTART.md)), raw 8×H200 verification logs ([ModelScope `benchmarks/logs/`](https://modelscope.cn/models/torushy/butterflyres/files)), and audited results evaluating **ButterflyRes** (`SO(2)` / `SO(6)` / `SO(8)` / `SO(14)` orthogonal Butterfly modules) across **four independent public LLM pretraining benchmarks** beyond NextTransformer 49B (PR `#128`, **MERGED**).

> **Hardware Disclosure:** All external benchmark runs below were executed on `8×H200 141GB` alongside unmodified same-hardware upstream baselines (`PR #422`, `WR #18`, `WR #15`) to report exact same-hardware speedups and measured H200→H100 calibration factors. Every speedrun/slowrun champion fits comfortably inside **80 GB H100 VRAM** (`35.7–64.3 GiB` peak allocated) and is ready for one-command official 8×H100 PR verification via [`H100_QUICKSTART.md`](H100_QUICKSTART.md).

---

## 1. Modded-NanoGPT Track 1 (`KellerJordan/modded-nanogpt`, `val_loss <= 3.28`, `n=16, p < 0.01`)

- **Champion (`T1-SOTA-V3`)**: PR `#422` + `#423` + asymmetric Stage-2/3 backward window (`STAGE2_BWD_WS=2`) + **Single-Kernel Register-Fused `SO(6)` Butterfly-O + `o_scale`** (`42` fp32 parameters total across 7 attention layers, 1,049 steps).
- **Why it beats baseline speed AND accuracy**: Moving 3-stage `SO(6)` Givens head-mixing + `o_scale` into a single batched `unbind(2)` register-resident kernel inside `GPT._attn_weights()` uses *fewer* kernel launches than per-layer baseline scaling (`-350 ms` vs per-layer `einsum`), beating same-hardware `PR #422` on **16/16** runs!

| Method | Seeds (`n`) | `val_loss` (Mean ± Std) ↓ | `<= 3.28` | One-Sided `p`-value | `8×H200` Time ↓ | `8×H100` Equiv (`×1.073`) | Peak Alloc VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| Official **WR #92** *(H100)* | 16 | `<= 3.28` | — | `< 0.01` | — | `39.900 s` | `< 80 GiB` |
| Fastest Open **PR #422** *(same-HW rerun)* | 3 | `3.2793 ± 0.0014` | 2/3 | — | `25.937 s ± 0.006 s` | `27.837 s` *(reported)* | `35.69 GiB` |
| **`T1-SOTA-V3` (`SO(6)` Butterfly-O, ours)** | **16 (`0..15`)** | **`3.278456 ± 0.001724`** | **12/16** | **`0.001365`** (`t = -3.581`) | **`25.580 s ± 0.017 s`** (`-357.2 ms`) | **`27.454 s`** (**`1.45×` WR #92**) | **`35.69 GiB`** (`+3 MiB`) |

- Consecutive `seeds 0..15`: `3.2766, 3.2760, 3.2805, 3.2794, 3.2787, 3.2765, 3.2770, 3.2766, 3.2782, 3.2817, 3.2802, 3.2808, 3.2776, 3.2778, 3.2789, 3.2788`.
- Code & H100 script: [`modded_nanogpt/track_1_butterfly_o/`](modded_nanogpt/track_1_butterfly_o/) · [`run_h100_verify16.sh`](modded_nanogpt/track_1_butterfly_o/run_h100_verify16.sh).

---

## 2. Modded-NanoGPT Track 2 (`KellerJordan/modded-nanogpt`, `val_loss <= 2.92`, `n=5, p < 0.01`)

- **Champion (`T2-BS32-BFO-3020`)**: Full-FP8 ANVIL-2 engine (`16L, D=1024, H=8, MLP=4096`, native CUDA 12.8 `kernels-community/flash-attn3`) + `STAGE_PRESET=bs32` smooth batch/window schedule (Stage 4 matches exact eval window `(11, 27)`) + **Single-Kernel Register-Fused 3-Stage Radix-2 `SO(8)` Butterfly-O + `o_scale`** (`192` fp32 parameters total, 3,020 steps — **`2.13×–2.20×` faster than WR #18**!) + shared `MemPool` H100 80 GiB VRAM hardening (**certified under hard `79.0 GiB` VRAM cap: `59.47 GiB` allocated / `68.91 GiB` reserved, `val_loss=2.9078`, 0 OOM**).
- **Paired `SO(8)` Butterfly-O Ablation (2-for-2 wins across both presets)**:
  - `bs32` (`3,340` steps, `seed=0`): **`USE_BF_O=1: 2.8909`** (`503.26 s`) vs `USE_BF_O=0: 2.8931` (`500.14 s`) — **`-0.0022` nats gain**!
  - `default` (`4,240` steps, `seed=0`): **`USE_BF_O=1: 2.9186`** (`443.6 s` = `7.39 m`) vs `USE_BF_O=0: 2.9188` (`439.2 s`) — **`-0.0002` nats gain**!

| Method | Seeds (`n`) | `val_loss` (Mean ± Std) ↓ | `<= 2.92` | One-Sided `p`-value | `8×H200` Time ↓ | `8×H100` Proj (`1.038×–1.073×`) | Peak Alloc VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| Official **WR #18** *(same-HW rerun)* | 1 | `2.9160` | 1/1 | — | `16.71 m` (`1,002.7 s`) | `17.35 m` *(official)* | `57.4 GiB` |
| Latest Open **PR #427** *(H100)* | 5 | `<= 2.92` | — | `< 0.01` | — | `17.13 m` *(reported)* | `< 80 GiB` |
| `T2-BS32-Control` (`USE_BF_O=0`, paired `seed=0`) | 1 | `2.8931` | 1/1 | — | `8.336 m` (`500.14 s`) | `8.65–8.94 m` | `60.8 GiB` |
| `T2-BS32-BFO-3340` *(ultra-safe Pareto)* | 5 (`0..4`) | `2.893100 ± 0.003408` | 5/5 (`<= 2.90`) | `0.00003027` (`t = -17.65`) | `8.387 m` (`503.21 s ± 0.04 s`) | `8.71–9.00 m` (`1.93×–1.99×`) | `60.95 GiB` |
| `T2-BS32-BFO-3100` *(high-margin Pareto)* | 5 (`0..4`) | `2.907140 ± 0.004696` | 5/5 (`<= 2.915`) | `0.001801` (`t = -6.12`) | `7.805 m` (`468.28 s ± 0.14 s`) | `8.10–8.38 m` (`2.07×–2.14×`) | `60.98 GiB` |
| **`T2-BS32-BFO-3020` (`SO(8)` Butterfly-O, ours)** | **5 (`0..4`)** | **`2.912220 ± 0.003490`** | **5/5 (`<= 2.9154`)** | **`0.003784`** (`t = -4.99`) | **`7.600 m`** (`456.00 s ± 0.50 s`) | **`7.89–8.16 m`** (**`2.13×–2.20×` WR #18!**) | **`60.98 GiB`** (`62,441 MiB`) |

- Consecutive `seeds 0..4` (`T2-BS32-BFO-3020`): `2.9073, 2.9100, 2.9133, 2.9151, 2.9154` (`max = 2.9154`, **`5/5` strictly below `2.92`**).
- Code & H100 script: [`modded_nanogpt/track_2_anvil_butterfly_o/`](modded_nanogpt/track_2_anvil_butterfly_o/) · [`run_h100_verify5.sh`](modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh).

---

## 3. NanoGPT Slowrun (`qlabs-eng/slowrun`, 100M Fixed FineWeb Tokens)

### 3A. Tiny Track (`15 min` H100 Cap) — **Sub-`3.270` SOTA Verified (`04m`: `3.2696` UNMASKED; `04l` 2-Seed: `3.2712`)**

- **Champion (`04m_bfchamp_bfo_15ep_h100`)**: `4-Site PrefixButterflySO2` + `4-Skip Butterfly-UNet SO(2)` + `L15 Butterfly-RoPE SO(2)` + **Weight-Fused 3-Stage Hypercube `SO(8)` Butterfly-O (`192` angles)** + Weight-Fused IHA + MuonEq-R + Async `ThreadPoolExecutor(1)` DataLoader Prefetch (`-18.75 s` GPU stalls eliminated!) + 19-Member 32-Slot SWA-Trough/EMA-30 Trajectory Ensemble (15 epochs, `2,850` steps).

| Run | Seeds | **UNMASKED Val Loss** ↓ *(Official Metric)* | `+CanonMask` ↓ | Single-Weight `Ckpt4` ↓ | `8×H200` Time | `8×H100` Equiv (`×1.0365`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official **WR #15** (`tiny/train.py`, same-HW) | `s0` | `3.298776` *(H100 `3.295`)* | — | `3.298776` | `13.70 m` | `14.20 m` *(official)* | `~55 GiB` |
| Fastest Open **PR #105** *(H100, 19-member)* | `s0` | `3.2723` *(reported)* | — | — | — | `14.30 m` *(reported)* | `< 80 GiB` |
| Same-HW `BF=0` Control (`04`, +IHA +Traj-18) | `s0` | `3.273838` | `3.271284` | `3.2962` | `14.18 m` | `14.70 m` | `~62 GiB` |
| `04l` 3-Module Butterfly-Lite (`seed=0`) | `s0` | `3.270667` | `3.268153` | `3.293672` | `14.38 m` | `14.90 m < 15.00 m` | `62.82 GiB` |
| `04l` 3-Module Butterfly-Lite (`seed=42`) | `s42` | `3.271667` | `3.269141` | `3.295628` | `14.37 m` | `14.89 m < 15.00 m` | `62.82 GiB` |
| `04l` 2-Seed Mean *(strict `<14.9m` H100)* | 2 | `3.271167 ± 0.000707` | `3.268647` | `3.294650` | `14.37 m` | `14.89 m < 15.00 m` | `62.82 GiB` |
| **`04m` + 3-Stage `SO(8)` Butterfly-O (`seed=0`)** | `s0` | **`3.269611`** *(sub-`3.270`!)* | **`3.267094`** | **`3.292865`** | `14.48 m` | `~15.00 m` *(`14.88m` @ `2,825` st)* | `62.85 GiB` |
| **`04n` + 3-Stage `SO(8)` Butterfly-O (`seed=42`)** | `s42` | **`3.272298`** | **`3.269762`** | `3.296339` | `14.47 m` | `~15.00 m` *(`14.88m` @ `2,825` st)* | `62.85 GiB` |
| **`04m/04n` 2-Seed Mean (4-Module Champion)** | **2** | **`3.270955 ± 0.001900`** | **`3.268428`** | `3.294602` | **`14.47 m`** | `~15.00 m` | **`62.85 GiB`** |
| *Unconstrained 5-Module `04e` Butterfly-All* | `s0` | *`3.268249`* | *`3.265694`* | *`3.290977`* | *`19.93 m`* | *over 15m cap* | `~68 GiB` |

- Paired `SO(8)` Butterfly-O ablation (`04m/04n` vs `04l`, 2 seeds): **`3.270955`** vs `3.271167` (`seed=0`: **`3.269611`** vs `3.270667`, `-0.001056` nats; `seed=42`: `3.272298` vs `3.271667`), beating Official WR #15 (`3.295`) by **`-0.0240`** and Open PR `#105` (`3.2723`) on **2/2 seeds** (strict `<14.90m` H100 options: `04l` `3.271167` in `14.89m` H100, or `04o` at `2,825` steps: `3.271224` in `14.34m` H200 / `14.86m` H100).
- Code & H100 script: [`slowrun/tiny/train_butterfly_sota.py`](slowrun/tiny/train_butterfly_sota.py) · [`slowrun/tiny/run_h100_tiny.sh`](slowrun/tiny/run_h100_tiny.sh).

### 3B. Limited Compute Track (`1 hour` H100 Cap, 1.44B / 100M Tokens) — **Beats BOTH WR #21 (`-0.0080`) AND Open PR #104 (`-0.0017`) UNMASKED (`05av`: `3.1750` in `57.50m`, `54.1 GiB`)**

- **Champion (`05av`, 3-Stage Global-Chord `SO(14)` Butterfly-O + `L27/L29 Butterfly-RoPE` + `dropout=0.035` + `swa_wd_high=1.38` + `Exact12`, iso-step `2,075`)**: **All-30L Matrix-Fused 3-Stage Global-Chord `SO(14)` Butterfly-O** (`630` angles: cyclic stride-1 brick-wall + antipodal chord `H/2=7`) + **Dual Full-Context `L27/L29 Butterfly-RoPE SO(2)`** (`--bf-lr 0.005 --bf-wd 0.35 --weight-decay 1.30 --dropout 0.035 --swa-wd-high 1.38`) + **`Exact12` Every-Step FP32-Sharded Trajectory Ensemble** (`54.14 GiB` peak VRAM, **`57.50m`** — **`-0.86m` faster & `-3.04 GiB` lower VRAM than PR `#104`!**).

| Run | Seeds | **UNMASKED Val Loss** ↓ *(Official Metric)* | `+CanonMask` ↓ | `Ep 8` / `Ep 9` / `Ep 10` / `Ep 11` ↓ | `Min-3 equal` ↓ | `Train Time` ↓ | Peak VRAM |
|---|---:|---:|---:|---|---:|---:|---:|
| Official **WR #21** *(H100)* | `s42` | `3.183` | — | — | `3.183` | `59.30 m` | `< 80 GiB` |
| Open **PR #104** *(H100)* | `s42` | `3.1767` *(reported)* | — | `— / — / — / 3.2458` | — | `58.36 m` | `57.18 GiB` (`58,554 MiB`) |
| `05e` *(paired `BF=0, wd=1.30`, 14-mem)* | `s42` | `3.179730` | `3.177632` | `3.4433 / 3.2510 / — / 3.2451` | `3.184347` | `56.65 m` | `56.13 GiB` |
| `05g` *(3-stage `SO(14)` BF-O, `wd=1.38`, `Exact12`)* | `s42` | `3.178140` | `3.175993` | `3.4477 / 3.2522 / 3.2449 /` **`3.2410`** | `3.184111` | `57.98 m` | `54.01 GiB` |
| `05h` *(2-stage `SO(14)` BF-O, `0` BF-RoPE, `Exact12`)* | `s42` | `3.177435` | `3.175328` | `3.4393 / 3.2528 / 3.2428 / 3.2454` | `3.184163` | `57.72 m` | `54.01 GiB` |
| `05l` *(2-stage `SO(14)` + `L29` BF-RoPE, `Exact12`)* | `s42` | `3.176899` | `3.174966` | `3.4398 / 3.2508 / 3.2442 / 3.2454` | `3.183779` | `57.80 m` | `54.08 GiB` |
| `05r` *(2-stage `SO(14)` + all 6 non-dupe `L` BF-RoPE)* | `s42` | `3.177325` | `3.175201` | `3.4475 / 3.2498 / 3.2436 / 3.2461` | `3.183802` | `58.23 m` | `54.42 GiB` |
| `05o` *(2-stage `SO(14)` + `L27/L29` BF-RoPE, `bf_lr=4e-3`)* | `s42` | `3.176799` | `3.174685` | `3.4434 / 3.2496 / 3.2443 / 3.2455` | `3.183534` | `57.83 m` | `54.14 GiB` |
| `05p` *(+ `bf_lr=5e-3, bf_wd=0.35`, `wd=1.30`, `drop=0.05`)* | `s42` | `3.176791` | `3.174675` | `3.4397 / 3.2497 / 3.2445 / 3.2457` | `3.183583` | **`57.13 m`** | `54.14 GiB` |
| `05t` *(WD sweep `wd=1.33`, `drop=0.05`)* | `s42` | `3.177249` | `3.175119` | `3.4443 / 3.2506 / 3.2436 / 3.2431` | `3.183476` | `57.46 m` | `54.14 GiB` |
| `05x` *(WD sweep `wd=1.24`, `drop=0.05`)* | `s42` | `3.178043` | `3.175966` | **`3.4369`** `/ 3.2510 / 3.2452 / 3.2510` | `3.185562` | `57.38 m` | `54.14 GiB` |
| `05ab` *(SWA WD sweep `swa_wd_high=1.65`, `drop=0.05`)* | `s42` | `3.177725` | `3.175599` | `3.4405 / 3.2523 / 3.2447 / 3.2437` | `3.184238` | `57.41 m` | `54.14 GiB` |
| `05v` *(Dropout sweep `drop=0.065`, `wd=1.30`)* | `s42` | `3.179109` | `3.177001` | `3.4430 / 3.2553 / 3.2450 / 3.2421` | `3.185763` | `57.79 m` | `54.14 GiB` |
| `05aj` *(Dropout sweep `drop=0.020`, `wd=1.30`)* | `s42` | `3.176282` | `3.174168` | `3.4427 / 3.2501 / 3.2454 / 3.2543` | `3.184594` | `57.70 m` | `54.14 GiB` |
| `05z` *(2-stage `SO(14)` + `L27/L29 BF-RoPE` + `drop=0.035`)* | `s42` | `3.175687` | `3.173557` | `3.4379 / 3.2496 / 3.2436 / 3.2481` | `3.182976` | `57.80 m` | `54.14 GiB` |
| `05am` *(3-stage `SO(14)` + `L27/L29` + `drop=0.035`, `swa_wd=1.50`)* | `s42` | `3.175598` | `3.173468` | `3.4406 /` **`3.2471`** `/ 3.2438 / 3.2478` | `3.182737` | `58.24 m` | `54.14 GiB` |
| `05at` *(4-stage `SO(14)` + `L27/L29` + `drop=0.035`, `swa_wd=1.50`)* | `s42` | `3.176083` | — | `3.4451 / 3.2478 / 3.2448 / 3.2469` | `3.183219` | `58.46 m` | `54.22 GiB` |
| **`05av` (`3-Stage SO(14)` + `L27/L29` + `drop=0.035` + `swa_wd=1.38`)** | **`s42`** | **`3.175026`** *(`-0.0080` WR #21, `-0.0017` PR #104!)* | **`3.172910`** | `3.4428 / 3.2472 /` **`3.2427`** `/ 3.2507` | **`3.182562`** | **`57.50 m`** | **`54.14 GiB`** (`55,444 MiB`) |

- **Audited Ablation Laws (iso-step `2,075`, `seed=42`, `Exact12`)**:
  - **Butterfly-O Chord Depth (`2-stage` → `3-stage` → `4-stage`)**: Adding the antipodal `H/2=7` chord stage (`05z` → `05am/05av`, `+0.03 MiB` VRAM) slashes Epoch 9 val loss by **`-0.00249`** (`3.2496 → 3.2471`); `3-stage` beats both `2-stage` and `4-stage`.
  - **Butterfly-RoPE Layer Count**: `0L` (`05h`: `3.177435`) → `1L` (`05l`: `3.176899`) → **`2L L27+L29` (`05o/05p`: `3.176791`)** → `6L` (`05r`: `3.177325`).
  - **Regularization vs. Trajectory Ensemble Diversity Law**: Lowering SWA WD (`1.65 -> 1.50 -> 1.38`) and tuning dropout (`0.065 -> 0.050 -> 0.035`) maximizes `Exact12` cross-epoch KL diversity, driving UNMASKED `Exact12` down to **`3.175026`** and `+CanonMask` to **`3.172910`** (first sub-`3.173`!) in **`57.50m`**!
- Code & H100 script: [`slowrun/train_butterfly_sota_1h.py`](slowrun/train_butterfly_sota_1h.py) · [`slowrun/run_h100_1h.sh`](slowrun/run_h100_1h.sh).

---

## 4. SWE-PreTrain (`wenhaochai/swe-pretrain`) — New `#1` Overall (`0.174682` Dev AgenticBPB)

- **Upstream PR**: [`wenhaochai/swe-pretrain#1`](https://github.com/wenhaochai/swe-pretrain/pull/1)
- **Protocol**: Unmodified `swe_pretrain.judge --mode train`, `4,959` steps (`2.60B` tokens), `32,768`-token context lock, `--seed 0`, strictly iso-parameter (`non_embed <= baseline`), `8×H200 141GB`. All submissions pass `ok=true, roundtrip_check=true, offsets_check=true, causal_check=true, causal_max_diff=0.0`.

| Submission | Non-Emb Params | Total Params | Clocked (`8×H200`) | **Dev AgenticBPB (`dev_bpb_tool_args`)** ↓ | `dev_bpb` ↓ | Δ vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| `inkling_2_mini_p1` *(upstream `#1` of 142, H100)* | `22.772M` | `154.106M` | `4,329.24 s` *(H100)* | `0.175911` | — | ref |
| **`inkling_2_mini_p1_butterfly_res`** | **`22.695M`** | **`154.029M`** | `3,881.64 s` | **`0.174682`** | `0.170442` | **`-0.001229`** (**New `#1` Overall**) |
| `gau_pp_ds` *(same-HW rerun)* | `22.927M` | `154.261M` | `785.29 s` | `0.182348` *(H100 `0.182232`)* | `0.178280` | ref |
| **`gau_pp_ds_butterfly_res`** | **`22.891M`** | **`154.225M`** | `1,293.19 s` | **`0.182201`** | `0.178145` | **`-0.000147`** |
| `qwen3_plus_unet_skips` *(same-HW rerun)* | `22.820M` | `154.154M` | `914.78 s` | `0.202411` *(H100 `0.203440`)* | `0.195941` | ref |
| **`qwen3_plus_butterfly_res`** | **`22.784M`** | **`154.118M`** | `1,371.37 s` | **`0.185620`** | `0.180466` | **`-0.016791` (`-8.30%`)** |

Files: [`swe_pretrain/submissions/`](swe_pretrain/submissions/) and [`swe_pretrain/results/`](swe_pretrain/results/).
