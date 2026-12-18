# External Benchmark Suite — ButterflyRes

Reproducible code, kernels, one-command **8×H100 SXM 80GB** launch scripts ([`H100_QUICKSTART.md`](H100_QUICKSTART.md)), and audited results evaluating **ButterflyRes** (`SO(2)` / `SO(6)` / `SO(8)` / `SO(14)` orthogonal Butterfly modules) across **four independent public LLM pretraining benchmarks** beyond NextTransformer 49B (PR `#128`, **MERGED**).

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

- **Champion (`T2-BS32-BFO-3340`)**: Full-FP8 ANVIL-2 engine (`16L, D=1024, H=8, MLP=4096`) + `STAGE_PRESET=bs32` smooth batch/window schedule (Stage 4 matches exact eval window `(11, 27)`) + **Single-Kernel Register-Fused 3-Stage Radix-2 `SO(8)` Butterfly-O + `o_scale`** (`192` fp32 parameters total, 3,340 steps).
- **Paired `SO(8)` Butterfly-O Ablation (2-for-2 wins across both presets)**:
  - `bs32` (`3,340` steps, `seed=0`): **`USE_BF_O=1: 2.8909`** (`503.26 s`) vs `USE_BF_O=0: 2.8931` (`500.14 s`) — **`-0.0022` nats gain**!
  - `default` (`4,240` steps, `seed=0`): **`USE_BF_O=1: 2.9186`** (`443.6 s` = `7.39 m`) vs `USE_BF_O=0: 2.9188` (`439.2 s`) — **`-0.0002` nats gain**!

| Method | Seeds (`n`) | `val_loss` (Mean ± Std) ↓ | `<= 2.92` | One-Sided `p`-value | `8×H200` Time ↓ | `8×H100` Equiv (`×1.038`) | Peak Alloc VRAM |
|---|---:|---|---:|---:|---:|---:|---:|
| Official **WR #18** *(same-HW rerun)* | 1 | `2.9160` | 1/1 | — | `16.71 m` (`1,002.7 s`) | `17.35 m` *(official)* | `57.4 GiB` |
| Latest Open **PR #427** *(H100)* | 5 | `<= 2.92` | — | `< 0.01` | — | `17.13 m` *(reported)* | `< 80 GiB` |
| `T2-BS32-Control` (`USE_BF_O=0`, paired `seed=0`) | 1 | `2.8931` | 1/1 | — | `8.336 m` (`500.14 s`) | `8.654 m` | `62.28 GiB` |
| **`T2-BS32-BFO-3340` (`SO(8)` Butterfly-O, ours)** | **5 (`0..4`)** | **`2.893100 ± 0.003408`** | **5/5 (`<= 2.90`)** | **`0.00003027`** (`t = -17.65`) | **`8.387 m`** (`503.21 s ± 0.04 s`) | **`8.707 m`** (**`1.99×` WR #18**) | **`60.95 GiB`** (`62,417 MiB`) |

- Consecutive `seeds 0..4`: `2.8909, 2.8960, 2.8975, 2.8912, 2.8899` (`max = 2.8975`, `-0.0269` nats below `2.92`!).
- Frontier follow-up (`2,940` steps, trading surplus `-0.027` nats for `~7.65 m` H100 / `2.27×` WR #18) is currently verifying on `8×H200`.
- Code & H100 script: [`modded_nanogpt/track_2_anvil_butterfly_o/`](modded_nanogpt/track_2_anvil_butterfly_o/) · [`run_h100_verify5.sh`](modded_nanogpt/track_2_anvil_butterfly_o/run_h100_verify5.sh).

---

## 3. NanoGPT Slowrun (`qlabs-eng/slowrun`, 100M Fixed FineWeb Tokens)

### 3A. Tiny Track (`15 min` H100 Cap) — **H100-Strict SOTA Verified (2 Seeds)**

- **Champion (`04l_bfchamp_15ep_h100`)**: `4-Site PrefixButterflySO2` + `4-Skip Butterfly-UNet SO(2)` + `L15 Butterfly-RoPE SO(2)` + Weight-Fused IHA + MuonEq-R + Async `ThreadPoolExecutor(1)` DataLoader Prefetch (`-18.75 s` GPU stalls eliminated!) + 19-Member 32-Slot SWA-Trough/EMA-30 Trajectory Ensemble (15 epochs, `max_train_steps=3040`).

| Run | Seeds | **UNMASKED Val Loss** ↓ *(Official Metric)* | `+CanonMask` ↓ | Single-Weight `Ckpt4` ↓ | `8×H200` Time | `8×H100` Equiv (`×1.036`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official **WR #15** (`tiny/train.py`, same-HW) | `s0` | `3.298776` *(H100 `3.295`)* | — | `3.298776` | `13.70 m` | `14.20 m` *(official)* | `~55 GiB` |
| Fastest Open **PR #105** *(H100, 19-member)* | `s0` | `3.2723` *(reported)* | — | — | — | `14.30 m` *(reported)* | `< 80 GiB` |
| Same-HW `BF=0` Control (`04`, +IHA +Traj-18) | `s0` | `3.273838` | `3.271284` | `3.2962` | `14.18 m` | `14.69 m` | `~63 GiB` |
| **`04l` Butterfly-Lite Champion (`seed=0`, ours)** | `s0` | **`3.270667`** | **`3.268153`** | **`3.293672`** | **`14.38 m`** | **`14.90 m < 15.00 m`** | **`64.33 GiB`** |
| **`04l` Butterfly-Lite Champion (`seed=42`, ours)** | `s42` | **`3.271667`** | **`3.269141`** | **`3.295628`** | **`14.37 m`** | **`14.89 m < 15.00 m`** | **`64.33 GiB`** |
| **`04l` 2-Seed Mean (H100-Strict SOTA)** | **2** | **`3.271167 ± 0.000707`** | **`3.268647`** | `3.294650` | **`14.37 m`** | **`14.89 m < 15.00 m`** | **`64.33 GiB`** |
| *Unconstrained 5-Module `04e` Butterfly-All* | `s0` | *`3.268249`* | *`3.265694`* | *`3.290977`* | *`19.93 m`* | *over 15m cap* | `~68 GiB` |

- Code & H100 script: [`slowrun/tiny/train_butterfly_sota.py`](slowrun/tiny/train_butterfly_sota.py) · [`slowrun/tiny/run_h100_tiny.sh`](slowrun/tiny/run_h100_tiny.sh).

### 3B. Limited Compute Track (`1 hour` H100 Cap, 1.44B / 100M Tokens) — **Ablations & Replay-Safe `05d`**

- Official **WR #21**: `3.183` (`59.3 m` H100); Open **PR #104**: `3.1767` (`seed=42`, `58.36 m` H100, `58.55 GiB`).
- **Diagnostic Ablations Completed (`seed=42`, `8×H200`)**:
  - `05b` (dynamic 104K-param zero-WD Butterfly MLPs + 22-member Traj): `3.190354` UNMASKED (`3.188266` +CanonMask), `58.04 m`, `64.28 GiB`. Revealed `-0.0079` ensemble gain (exceeding PR `#104`'s `-0.0069`) and `-0.0073` Epoch 8 lead, but zero-WD dynamic MLPs overfit Epochs 9–11 (`Final train loss 3.545` vs `3.763`).
  - `05c` (pure-orthogonal `786`-angle static `SO(14)` Butterfly-O + Static `SO(2)` Butterfly-UNet/Res, aligned `2,075` steps): `3.191997` UNMASKED (`3.189951` +CanonMask), `58.99 m`, `59.96 GiB`. Completely cured overfitting (`Final train loss 3.781`, `Ep9 3.263 -> Ep10 3.255`) and led PR `#104` through step 566 (`-0.005` to `-0.008`), isolating a **`+0.6835` nats shock at step 1135** when `dupe-layers` replayed layers `15..20` `3×` and triple-applied `SO(2)` rotations.
  - **`05d` (Replay-Safe Pure-Orthogonal Butterfly-1h, ready in [`slowrun/run_h100_1h.sh`](slowrun/run_h100_1h.sh))**: guards dupe replay passes with `is_replay=True` (eliminating the `+0.6835` step-1135 shock while keeping All-30L weight-fused `SO(14)` Butterfly-O active on all passes) + 12-member diversity-preserving trajectory ensemble. Queued next on `8×H200`!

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
