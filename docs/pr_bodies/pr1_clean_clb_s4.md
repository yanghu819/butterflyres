Archived submission notes for [`clean_clb_s4` (#151)](https://github.com/Interactive-Active-AI/NextTransformer/pull/151). The validation commands and test counts below refer to the original `9037d07` base.

## Summary

Adds **`clean_clb_s4`** (`family: "residual"`), a scale-free 4-stream (`S=4`) closed-loop Cayley `SO(4)` orthogonal multi-stream residual architecture with single-kernel BF16 Triton routing (`0` edits to shared `nexttransformer/` core files and `0` intra-layer token-mixer modifications).

Under the official `nextt-reference-50b-v1` (`49.152B` tokens, `46,875` steps, `--formal --speedups exact`) protocol on `8x NVIDIA L20X`, `clean_clb_s4` (`1.358B` params, `4.714 GFLOPs/token`, `+0.8996% <= +1.00%` FLOPs) achieves:
- **`CORE-22 @46,875 = 37.49%` (`0.374881`)**, `#1` overall across all `57` NextTransformer `49.152B` runs (`+4.39 pp` vs `dense_full` `33.10%`, `+2.16 pp` vs `mhc` `35.33%`, `+0.73 pp` vs `S=8 butterfly_res` `36.76%`, `+0.45 pp` vs `1.781B hydra` `37.04%`; `noBoolQ-21 = 38.30%`).
- **`finalBpb = 0.653832`** (`periodic val_bpb @46,875 = 0.656635`, `train_bpb = 0.656034`), `-10.63 mBPB` vs `dense_full` (`0.664460`), `-5.08 mBPB` vs `mhc` (`0.658908`), and `-1.16 mBPB` vs `1.781B hydra` (`0.654993`).

## Mechanism & Calibration (`configs/residual/clean_clb_s4.json`)
- **4-Stream Residual State (`S = 4, D_h = 64, G = 24`)**: Token embeddings broadcast across 4 streams at input; inter-sublayer transport uses a 6-generator skew-symmetric Cayley transform $Q = (I - A)(I + A)^{-1} \in SO(4)$ driven jointly by `[h_x, h_y]` isotropic $1/K_h$ summaries (`full_stream_enc = 0, rank_h = 56`), paired with a bounded match-routed $(1 + g)$ write and scalar `[R, G, 4]` readout (`attn_roles = 3` for `Q/K/V`, `R = 1` for `MLP`).
- **Calibrated Shell**: `layers = 23`, `mlp_width = 6016`, `window_pattern = "L"`, `parameters = 1,357,764,360`, `flops_per_token = 4,714,431,121.77` (`+0.899598%` vs `dense_full`), `control_flow.relative_diff = 0.0`.
- **Systems Footprint (`8x NVIDIA L20X`)**: Single fused BF16 Triton kernel per sublayer (`~495.5–497.4k tok/s`, `55.21 GiB` peak tensor memory, `220.80` GPU-hours).

## Official `49.152B` (`@8,000 -> @46,875`) Trajectory

| Step (`Tokens`) | Periodic `val_bpb` (`41.94M` tok) | `finalBpb` | **`CORE-22`** (`full_core: true`) |
|---:|---:|---:|---:|
| `8,000` (`8.39B`) | `0.766518` | N/A | `23.46%` |
| `16,000` (`16.78B`) | `0.751238` | N/A | `24.99%` |
| `24,000` (`25.17B`) | `0.726859` | N/A | `27.07%` |
| `32,000` (`33.55B`) | `0.701018` | N/A | `30.10%` |
| `40,000` (`41.94B`) | `0.675314` | N/A | `35.69%` |
| **`46,875` (`49.152B`)** | **`0.656635`** | **`0.653832`** | **`37.49%` (`0.374881`)** |

## Official `@46,875` Leaderboard Comparison & Paired 22-Task Bootstrap CIs (`10,000` Resamples)

| Baseline (`@46,875`) | Params | `finalBpb` | `CORE-22` | `clean_clb_s4 - Base` `Δ finalBpb` | Paired `Δ CORE-22` `[95% CI]` (`p <= 0`, `W/T/L`) |
|---|---:|---:|---:|---:|---|
| **`clean_clb_s4` (this PR)** | **`1.358B`** | **`0.653832`** | **`37.49%`** | N/A | N/A |
| `hydra` | `1.781B` | `0.654993` | `37.04%` | **`-1.16 mBPB`** | `+0.45 pp [-0.76, +1.65]` (`p=0.2253`, `13/0/9`) |
| `butterfly_res` (`S=8`) | `1.355B` | `0.652595` | `36.76%` | `+1.24 mBPB` | `+0.73 pp [-0.80, +2.20]` (`p=0.1604`, `11/3/8`) |
| `msar` | `1.35B` | `0.658278` | `36.75%` | **`-4.45 mBPB`** | `+0.74 pp [-0.93, +2.36]` (`p=0.1905`, `14/0/8`) |
| `attnres_full_canon_abcd` | `1.35B` | `0.657754` | `35.99%` | **`-3.92 mBPB`** | **`+1.50 pp [+0.11, +2.99]`** (`p=0.0174`, `15/1/6`) |
| `ngram_canon_attnres` | `1.35B` | `0.655244` | `35.51%` | **`-1.41 mBPB`** | **`+1.98 pp [+0.51, +3.78]`** (`p=0.0026`, `17/1/4`) |
| `mhc` | `1.354B` | `0.658908` | `35.33%` | **`-5.08 mBPB`** | **`+2.16 pp [+0.97, +3.49]`** (`p=0.0001`, `18/1/3`) |
| `simplehc` | `1.354B` | `0.660070` | `35.11%` | **`-6.24 mBPB`** | **`+2.38 pp [+0.85, +4.02]`** (`p=0.0009`, `14/2/6`) |
| `hc` | `1.354B` | `0.661683` | `35.09%` | **`-7.85 mBPB`** | **`+2.39 pp [+0.21, +5.26]`** (`p=0.0143`, `17/0/5`) |
| `attnres` | `1.356B` | `0.660217` | `34.00%` | **`-6.39 mBPB`** | **`+3.49 pp [+0.71, +6.95]`** (`p=0.0027`, `17/2/3`) |
| `dense_full` | `1.356B` | `0.664460` | `33.10%` | **`-10.63 mBPB`** | **`+4.39 pp [+1.18, +9.19]`** (`p=0.0006`, `16/1/5`) |

## Limitations & Trade-Offs
- Single seed (`42`). Reducing stream count from `S=8` (`butterfly_res`) to `S=4` (`clean_clb_s4`) yields `+1.24 mBPB` higher `finalBpb` (`0.653832` vs `0.652595`) in exchange for `+0.73 pp` higher `CORE-22` (`37.49%` vs `36.76%`), `1.43x` higher training throughput, and `-11.2 GiB` lower activation memory; paired 22-task 95% bootstrap CIs overlap with top-3 published runs (`hydra`, `butterfly_res`, `msar`) while strictly excluding `0` against `attnres_full_canon_abcd`, `ngram_canon_attnres`, `mhc`, `simplehc`, `hc`, `attnres`, and `dense_full`.

## Verification
- `python -m nexttransformer.checks.preflight --config configs/residual/clean_clb_s4.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m nexttransformer.audit_run ... --method clean_clb_s4` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[clean_clb_s4]` plugin/compute/reference tests passed)
