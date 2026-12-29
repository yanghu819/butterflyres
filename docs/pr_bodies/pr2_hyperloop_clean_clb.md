Archived submission notes for [`hyperloop_clean_clb` (#152)](https://github.com/Interactive-Active-AI/NextTransformer/pull/152). The validation commands and test counts below refer to the original `9037d07` base.

## Summary

Adds **`hyperloop_clean_clb`** (`family: "looped"`), equipping a `16`-physical-block (`24` virtual layers: `6 prelude + 3x4 tied core loop + 6 coda`, `0.960B` parameters, `SSSL` sliding-window attention) looped Transformer with untied per-virtual-sublayer `S=4` closed-loop Cayley `SO(4)` orthogonal residual controllers (`full_stream_enc = 1, rank_h = 24, attn_roles = 3`, `+0.5720%` FLOPs vs the `SSSL` anchor).

Under the official `nextt-reference-50b-v1` (`49.152B` tokens, `46,875` steps, `--formal`) protocol on `8x NVIDIA L20X`, `hyperloop_clean_clb` ranks **`#1` among all Looped methods at every single evaluation checkpoint (`8k..46,875`)**:
- **`CORE-22 @46,875 = 35.25%` (`0.352489`)** (`noBoolQ-21 = 36.16%`), **`+2.80 pp` (`95% CI [+1.44, +4.37], p < 0.0001`)** over `#1` published Looped `fixed_recursive` (`32.45%`), **`+3.11 pp` (`95% CI [+1.36, +5.33], p < 0.0001`)** over same-shell `hyperloop` (`32.14%`), and **`+2.15 pp`** above **`1.356B` full-attention `dense_full`** (`33.10%`) with `-29.2%` fewer parameters (`960.4M` vs `1,356M`) and `SSSL` attention.
- **`finalBpb = 0.662718`** (`periodic val_bpb @46,875 = 0.665413`, `train_bpb = 0.664721`), **`-12.98 mBPB`** vs `fixed_recursive` (`0.675701`), **`-11.11 mBPB`** vs `hyperloop` (`0.673829`), and **`-1.74 mBPB`** vs `1.356B` full-MHA `dense_full` (`0.664460`).

## Mechanism & Calibration (`configs/looped/hyperloop_clean_clb.json`)
- **Recurrent Pass Disambiguation Without Untying Heavy Weights**: Heavy Attention & SwiGLU weights in the middle `4` physical blocks are tied across `loops = 3` iterations (`6 + 3x4 + 6 = 24` virtual layers), while lightweight per-virtual-sublayer `S=4` `Clean-CLB` controllers (`full_stream_enc = 1, rank_h = 24, dh = 64, attn_roles = 3`) apply closed-loop `SO(4)` orthogonal transport and match-routed writes so recurrent iterations read and write distinct orthogonal subspaces without stream rank collapse.
- **Calibrated Cost**: `blocks = 16`, `mlp_width = 6016`, `window_pattern = "SSSL"`, `parameters = 960,357,562`, `flops_per_token = 4,699,123,804.78` (`+0.571986% <= +1.00%`), `control_flow.relative_diff = 0.0` (`lookup_calls = 4`).
- **Systems Footprint (`8x NVIDIA L20X`)**: `~363.8k tok/s`, `51.96 GiB` peak tensor memory (`300.84` GPU-hours), `grad_norm_max_after_500 = 0.548122`.

## Official `49.152B` (`@8,000 -> @46,875`) Trajectory

| Step (`Tokens`) | Periodic `val_bpb` (`41.94M` tok) | `finalBpb` | **`CORE-22`** (`#1` Looped at `6/6` Ckpts) |
|---:|---:|---:|---:|
| `8,000` (`8.39B`) | `0.770186` | N/A | `22.87%` |
| `16,000` (`16.78B`) | `0.755644` | N/A | `23.40%` |
| `24,000` (`25.17B`) | `0.732176` | N/A | `27.85%` |
| `32,000` (`33.55B`) | `0.707505` | N/A | `29.70%` |
| `40,000` (`41.94B`) | `0.683120` | N/A | `33.61%` |
| **`46,875` (`49.152B`)** | **`0.665413`** | **`0.662718`** | **`35.25%` (`0.352489`)** |

## Official `@46,875` Leaderboard Comparison & Paired 22-Task Bootstrap CIs (`10,000` Resamples)

| Baseline (`@46,875`) | Family / Params | `finalBpb` | `CORE-22` | `Δ finalBpb` | Paired `Δ CORE-22` `[95% CI]` (`p <= 0`, `W/T/L`) |
|---|---|---:|---:|---:|---|
| **`hyperloop_clean_clb` (this PR)** | **`looped` (`0.960B` `SSSL`)** | **`0.662718`** | **`35.25%`** | N/A | N/A |
| `fixed_recursive` (`#1` pub Looped) | `looped` (`0.96B`) | `0.675701` | `32.45%` | **`-12.98 mBPB`** | **`+2.80 pp [+1.44, +4.37]`** (`p < 0.0001`, `18/1/3`) |
| `hyperloop` (same shell) | `looped` (`0.96B` `SSSL`) | `0.673829` | `32.14%` | **`-11.11 mBPB`** | **`+3.11 pp [+1.36, +5.33]`** (`p < 0.0001`, `17/2/3`) |
| `loopformer` | `looped` | `0.6792` *(val)* | `32.03%` | **`-13.79 mBPB`** *(val)* | `+3.22 pp` |
| `dense_full` | `baseline` (`1.356B` full MHA) | `0.664460` | `33.10%` | **`-1.74 mBPB`** | `+2.15 pp [-0.35, +5.73]` (`p=0.0556`, `14/1/7`) |
| `gdn_hybrid` | `hybrid` (`3:1` GDN:MHA) | `0.661963` | `33.37%` | `+0.76 mBPB` | **`+1.88 pp [+0.60, +3.37]`** (`p=0.0013`, `15/2/5`) |
| `gdn_hybrid_swa` (`#1` pub Hybrid) | `hybrid` | `0.662907` | `33.66%` | **`-0.19 mBPB`** | **`+1.59 pp [+0.05, +3.25]`** (`p=0.0202`, `12/2/8`) |
| `sssl` | `others` (`1.356B` non-loop `SSSL`) | `0.6671` *(val)* | `33.78%` | **`-1.69 mBPB`** *(val)* | `+1.47 pp` |
| `hc` / `simplehc` / `mhc` | `residual` (`1.354B` full MHA) | `0.6617 / 0.6601 / 0.6589` | `35.09 / 35.11 / 35.33%` | `+1.03..+3.81 mBPB` | `+0.15 / +0.14 / -0.08 pp` *(statistical tie at `-29%` params)* |

## Limitations & Trade-Offs
- Single seed (`42`). Because `hyperloop_clean_clb` ties its core weights (`960.4M` params vs `1.354B–1.356B` non-looped Dense) and uses `SSSL` sliding-window attention, its `finalBpb` (`0.662718`) is `+1.03..+3.81 mBPB` higher than `1.354B` full-MHA `hc / simplehc / mhc` (`0.661683..0.658908`) while tying them on `CORE-22` (`35.25%` vs `35.09%..35.33%`) and outperforming `1.356B dense_full` (`0.664460 / 33.10%`) on both `finalBpb` and `CORE-22` (paired `CORE-22` 95% CI vs `dense_full` is `[-0.35, +5.73]`, `p = 0.0556`, `14W/1T/7L`).

## Verification
- `python -m nexttransformer.checks.preflight --config configs/looped/hyperloop_clean_clb.json --control-flow` (`PASS`, `relative_diff = 0.0`, `lookup_calls = 4`)
- `python -m nexttransformer.audit_run ... --method hyperloop_clean_clb` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[hyperloop_clean_clb]` tests passed)
