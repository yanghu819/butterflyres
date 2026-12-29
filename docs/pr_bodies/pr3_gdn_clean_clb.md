Archived submission notes for [`gdn_clean_clb` (#153)](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). The validation commands and test counts below refer to the original `9037d07` base.

## Summary

Adds **`gdn_clean_clb`** (`family: "hybrid"`), unifying a `24`-layer `3:1` Gated DeltaNet (chunked linear recurrence) + full Multi-Head Attention (`hybrid_period = 4`) hybrid backbone with scale-free `S=4` closed-loop Cayley `SO(4)` orthogonal residual working memory (`full_stream_enc = 1, rank_h = 24, dh = 64, attn_roles = 3`, `0` intra-layer GDN or MHA mixer modifications).

Under the official `nextt-reference-50b-v1` (`49.152B` tokens, `46,875` steps, `--formal`) protocol on `8x NVIDIA L20X` (`1,390,539,194` params, `4.698 GFLOPs/token`, `+0.5457% <= +1.00%` FLOPs), `gdn_clean_clb` ranks **`#1` among all Hybrid methods across all `6/6` evaluation checkpoints**:
- **`CORE-22 @46,875 = 35.44%` (`0.354426`)** (`noBoolQ-21 = 36.08%`, 6-checkpoint mean = `29.25%`), **`+1.78 pp`** (`[-0.27, +3.80]`, `15W/1T/6L`) over `#1` published Hybrid `gdn_hybrid_swa` (`33.66%`), **`+2.07 pp` (`95% CI [+0.35, +4.02], p = 0.0085`)** over same-shell `gdn_hybrid` (`33.37%`), **`+2.35 pp`** over `1.356B dense_full` (`33.10%`), and **`+0.11..+0.35 pp`** above `1.354B` full-attention `mhc / simplehc / hc` (`35.33% / 35.11% / 35.09%`).
- **`finalBpb = 0.654304`** (`periodic val_bpb @46,875 = 0.657097`, `train_bpb = 0.656530`), **`-8.60 mBPB`** vs `gdn_hybrid_swa` (`0.662907`), **`-7.66 mBPB`** vs `gdn_hybrid` (`0.661963`), **`-10.16 mBPB`** vs `dense_full` (`0.664460`), **`-4.60 mBPB`** vs `mhc` (`0.658908`), and **`-0.69 mBPB`** below `1.781B` full-MHA `hydra` (`0.654993`).

## Mechanism & Calibration (`configs/hybrid/gdn_clean_clb.json`)
- **Cross-Mixer Orthogonal Working Memory**: Routes `S=4` parallel residual streams across heterogeneous linear-recurrent (`GDN`) and softmax (`MHA`) layers via full-stream isotropic $1/K_h$ sensing (`full_stream_enc = 1, rank_h = 24`), issuing `R = 3` role-specific reads (`Q/K/V`) on every 4th full-MHA sublayer and `R = 1` read on GDN and SwiGLU MLP sublayers, coupled by `[h_x, h_y]` Cayley `SO(4)` orthogonal transport and match-routed writes.
- **Calibrated Shell**: `layers = 24`, `mlp_width = 5504`, `window_pattern = "L"`, `parameters = 1,390,539,194`, `flops_per_token = 4,697,894,705.79` (`+0.545681% <= +1.00%`), `control_flow.relative_diff = 0.0` (`lookup_calls = 3`).
- **Systems Footprint (`8x NVIDIA L20X`)**: `~372.1–374.9k tok/s`, `72.22 GiB` peak tensor memory (`293.42` GPU-hours), `grad_norm_max_after_500 = 0.685169`.

## Official `49.152B` (`@8,000 -> @46,875`) Trajectory

| Step (`Tokens`) | Periodic `val_bpb` (`41.94M` tok) | `finalBpb` | **`CORE-22`** (`#1` Hybrid at `6/6` Ckpts) |
|---:|---:|---:|---:|
| `8,000` (`8.39B`) | `0.764208` | N/A | `23.50%` |
| `16,000` (`16.78B`) | `0.748122` | N/A | `24.27%` |
| `24,000` (`25.17B`) | `0.724261` | N/A | `28.78%` |
| `32,000` (`33.55B`) | `0.699722` | N/A | `30.53%` |
| `40,000` (`41.94B`) | `0.675243` | N/A | `33.00%` |
| **`46,875` (`49.152B`)** | **`0.657097`** | **`0.654304`** | **`35.44%` (`0.354426`)** |

## Official `@46,875` Leaderboard Comparison & Paired 22-Task Bootstrap CIs (`10,000` Resamples)

| Baseline (`@46,875`) | Family | `finalBpb` | `CORE-22` | `Δ finalBpb` | Paired `Δ CORE-22` `[95% CI]` (`p <= 0`, `W/T/L`) |
|---|---|---:|---:|---:|---|
| **`gdn_clean_clb` (this PR)** | **`hybrid` (`3:1` GDN:MHA)** | **`0.654304`** | **`35.44%`** | N/A | N/A |
| `gdn_hybrid_swa` (`#1` pub Hybrid) | `hybrid` | `0.662907` | `33.66%` | **`-8.60 mBPB`** | `+1.78 pp [-0.27, +3.80]` (`p=0.0445`, `15/1/6`) |
| `gdn_hybrid` (same `3:1` shell) | `hybrid` | `0.661963` | `33.37%` | **`-7.66 mBPB`** | **`+2.07 pp [+0.35, +4.02]`** (`p=0.0085`, `15/2/5`) |
| `gdn_hybrid_swa512` | `hybrid` | `0.663800` | `33.09%` | **`-9.50 mBPB`** | **`+2.35 pp [+0.82, +4.12]`** (`p=0.0004`, `16/2/4`) |
| `qsa_hybrid` | `hybrid` | `0.663760` | `33.00%` | **`-9.46 mBPB`** | **`+2.44 pp [+0.60, +4.75]`** (`p=0.0025`, `16/1/5`) |
| `moba_hybrid` | `hybrid` | `0.667620` | `32.74%` | **`-13.32 mBPB`** | **`+2.70 pp [+0.81, +4.89]`** (`p=0.0021`, `16/1/5`) |
| `kda_hybrid` | `hybrid` | `0.671160` | `31.54%` | **`-16.86 mBPB`** | **`+3.90 pp [+0.94, +7.68]`** (`p=0.0016`, `17/1/4`) |
| `deltanet_hybrid` | `hybrid` | `0.670325` | `29.90%` | **`-16.02 mBPB`** | **`+5.54 pp [+1.98, +10.06]`** (`p=0.0006`, `19/1/2`) |
| `dense_full` (`1.356B` full MHA) | `baseline` | `0.664460` | `33.10%` | **`-10.16 mBPB`** | `+2.35 pp [-0.45, +5.82]` (`p=0.0549`, `15/0/7`) |
| `mhc` (`1.354B` full MHA) | `residual` | `0.658908` | `35.33%` | **`-4.60 mBPB`** | `+0.11 pp [-1.63, +1.84]` (`p=0.4454`, `11/0/11`) |
| `hydra` (`1.781B` full MHA) | `residual` | `0.654993` | `37.04%` | **`-0.69 mBPB`** | `-1.60 pp [-3.41, +0.04]` (`p=0.9709`, `5/1/16`) |
| `clean_clb_s4` (`1.358B` full MHA) | `residual` | `0.653832` | `37.49%` | `+0.47 mBPB` | `-2.05 pp [-3.98, -0.41]` (`p=0.9943`, `5/0/17`) |

## Limitations & Trade-Offs
- Single seed (`42`). Calibration sets `mlp_width = 5504` (`+0.5457%` FLOPs) to accommodate `S=4` full-stream sensing (`full_stream_enc = 1, rank_h = 24`). Paired `CORE-22` 95% bootstrap CIs strictly exclude `0` against `6/7` published Hybrids (`gdn_hybrid`, `gdn_hybrid_swa512`, `qsa_hybrid`, `moba_hybrid`, `kda_hybrid`, `deltanet_hybrid`; `p <= 0.0085`), while spanning `0` against `1:1` `gdn_hybrid_swa` (`+1.78 pp [-0.27, +3.80], p = 0.0445, 15W/1T/6L`, `-8.60 mBPB`) and `1.356B dense_full` (`+2.35 pp [-0.45, +5.82], p = 0.0549, 15W/0T/7L`, `-10.16 mBPB`), and trailing full-MHA `clean_clb_s4` (`37.49% / 0.653832`) by `-2.05 pp / +0.47 mBPB` due to replacing `75%` (`18/24`) of softmax MHA layers with linear-recurrent GDN.

## Verification
- `python -m nexttransformer.checks.preflight --config configs/hybrid/gdn_clean_clb.json --control-flow` (`PASS`, `relative_diff = 0.0`, `lookup_calls = 3`)
- `python -m nexttransformer.audit_run ... --method gdn_clean_clb` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[gdn_clean_clb]` tests passed)
