# External Benchmark Suite — ButterflyRes

Reproducible code, kernels, and audited logs evaluating **ButterflyRes** across three independent public LLM pretraining benchmarks beyond NextTransformer 49B:

---

## 1. SWE-PreTrain (`wenhaochai/swe-pretrain`) — New `#1` Overall (`0.174682` Dev AgenticBPB)

- **Upstream PR**: [`wenhaochai/swe-pretrain#1`](https://github.com/wenhaochai/swe-pretrain/pull/1)
- **Protocol**: Unmodified `swe_pretrain.judge --mode train`, `4,959` steps (`2.60B` tokens), `32,768`-token context lock, `--seed 0`, strictly iso-parameter (`non_embed <= baseline`), evaluated on `8×H200 141GB` (`torch 2.9.1+cu128`).
- **Audit**: Every submission passes `ok=true`, `roundtrip_check=true`, `offsets_check=true`, `causal_check=true`, `causal_max_diff=0.0`, and `scripts/pack.py` (`<= 37 KB`).

| Submission | Non-Emb Params | Total Params | Clocked (`8×H200`) | **Dev AgenticBPB (`dev_bpb_tool_args`)** ↓ | `dev_bpb` ↓ | Δ vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| `inkling_2_mini_p1` *(upstream `#1` of 142, H100)* | `22.772M` | `154.106M` | `4,329.24 s` *(H100)* | `0.175911` | — | ref |
| **`inkling_2_mini_p1_butterfly_res`** | **`22.695M`** | **`154.029M`** | `3,881.64 s` | **`0.174682`** | `0.170442` | **`-0.001229`** (**New `#1` Overall**) |
| `gau_pp_ds` *(same-HW rerun)* | `22.927M` | `154.261M` | `785.29 s` | `0.182348` *(H100 `0.182232`)* | `0.178280` | ref |
| **`gau_pp_ds_butterfly_res`** | **`22.891M`** | **`154.225M`** | `1,293.19 s` | **`0.182201`** | `0.178145` | **`-0.000147`** |
| `qwen3_plus_unet_skips` *(same-HW rerun)* | `22.820M` | `154.154M` | `914.78 s` | `0.202411` *(H100 `0.203440`)* | `0.195941` | ref |
| **`qwen3_plus_butterfly_res`** | **`22.784M`** | **`154.118M`** | `1,371.37 s` | **`0.185620`** | `0.180466` | **`-0.016791` (`-8.30%`)** |

Files: [`swe_pretrain/submissions/`](swe_pretrain/submissions/) and [`swe_pretrain/results/`](swe_pretrain/results/).

---

## 2. NanoGPT Slowrun (`qlabs-eng/slowrun`, Tiny Track, 100M Fixed Tokens)

- **Protocol**: Fixed 100M FineWeb tokens, `--seed 0`, `8×H200 141GB`, `torch 2.10.0+cu128`, `2x` late-transition recurrence, fp8 MTP, XSA, every-step meta-gradient, EMA, and recency-weighted SWA (`Ckpt avg`).
- **Same-hardware baseline**: Unmodified WR #15 `tiny/train.py` (`--seed 0`).

| Run | Params | Epochs | `EMA Val Loss` ↓ | **`Ckpt avg Val Loss`** ↓ | Training Time (`8×H200`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **WR #15 Baseline** (`tiny/train.py`, `seed=0`) | `316.94M` | `15` | `3.317669` | `3.298776` *(official H100 `3.295`)* | `13.70 min` | Same-hardware baseline |
| **Full `#1` `ButterflyRes SO(4)`** (32-sublayer, 3-role Q/K/V) | `318.19M` (`+0.39%`) | `15` | `3.316885` | **`3.293660`** | `23.31 min` | **Beats WR #15 by `-0.0051` nats at equal epochs** (Epoch 1–10 leads by `-0.044` to `-0.075` nats; exceeds 15-min Tiny cap) |
| **`ButterflyRes SO(4)` Block-Level** (16-site, `readout` 2x, `bf_wd=0.25`) | `317.46M` (`+0.17%`) | `12` | **`3.314271`** | `3.305956` | `14.34 min` | **Beats 15-epoch WR #15 EMA (`-0.0034`)** in 12 epochs; Epoch 11 single-epoch `3.3324` beats WR #15 best `3.3354` |
| **`ButterflyRes SO(4)` Block-Level** (16-site, `t=0.42`, `readout` 2x) | `317.46M` (`+0.17%`) | `11` | `3.323525` | `3.309709` | `13.56 min` | Strictly `< 15 min` even on H100; 27% fewer token passes than 15-epoch baseline |

Files: [`slowrun/tiny/`](slowrun/tiny/) and [`slowrun/results/`](slowrun/results/).

---

## 3. Modded-NanoGPT (`KellerJordan/modded-nanogpt`, Track 2 GPT-2 Medium)

- **Protocol**: Target `val_loss <= 2.92` on FineWeb 10B, `TRAIN_SEED=0`, `8×H200 141GB`, `torch 2.10.0+cu128`.
- **Honest Speedrun Roof-Line Audit**: In the infinite-data pure wall-clock speedrun regime (on top of WR #18's 6 stacked residual tricks), multi-stream ButterflyRes consistently improves **sample efficiency** (`-5%` to `-10.8%` tokens), while multi-stream HBM expansion creates a direct wall-clock trade-off.

| Variant | Steps | `val_loss` ↓ | `524k` Step Time | Wall-Clock (`s`) | Peak VRAM | Sample Efficiency vs WR #18 |
|---|---:|---:|---:|---:|---:|---|
| **WR #18 Baseline** (`train_gpt_medium_base.py`) | `4,740` | **`2.9160`** | `240.3 ms` | **`1,002.7 s`** | `57.4 GiB` | Reference (`0%`) |
| **Full `#1` `SO(4)` 32-site** (`e_x/s_r/m/s_y`) | `4,040` | `2.9300` | `350 ms` *(ex-opt)* | `1,500.9 s` | `87.7 GiB` | **`~-10.8%` tokens** (`~4,230` equiv) |
| **Speedrun `SO(2)` 16-block** (`e_x/s_r/m/s_y`, `FusedButterflyAdam`) | `4,040` | `2.9373` | `286.8 ms` (`+19.3%`) | `1,020.5 s` | `64.4 GiB` | **`~-8.0%` tokens** (`~4,360` equiv) |
| **Single-Kernel `FastSO2Butterfly` 16-block** (`W_u+W_y`, zero `XO` reload) | `4,240` | `2.9349` | `265.2 ms` (`+10.4%`) | `992.5 s` | `63.3 GiB` | **`~-5.1%` tokens** (`~4,500` equiv); 16-block Triton kernel `12.66 ms` (`76%` H200 HBM roofline) |
| **Depth-Butterfly 4-site** (`SO(4)/SO(8)`) | `4,340` | `2.9503` | **`247.5 ms` (`+3.0%`)** | `948.5 s` | `59.0 GiB` | Too sparse (4 sites only) |
| **Zero-Expansion `PrefixButterflySO2` + XSA** (`train_gpt_medium_butterfly_wr19.py`) | `4,340` | *running* | `~9.9 ms` (`+4.1%` microbench) | *pending* | — | Sees both streams `(x[:32], m[:32])`, zero `2×` tensor expansion |

Files: [`modded_nanogpt/`](modded_nanogpt/).
