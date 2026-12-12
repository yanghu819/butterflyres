# ButterflyRes (`yanghu819/butterflyres`)

Single source of truth for **ButterflyRes** (`butterfly_res` & `v56_sqrtnorm_so8`): reproducing results on **NextTransformer**, comparing against current leaderboard SOTA, and preparing the upstream PR to `Interactive-Active-AI/NextTransformer`.

## Structure

- `overleaf/` — Verified snapshot downloaded from Overleaf (`nexttrans-butterfly`, revision `2026-12-12 17:20 CST`):
  - `main.tex`, `BLOG_AND_REPRO.md`, `install_into_repos.sh`
  - `nextt_butterfly_res/` — `butterfly_res` ($p=0$, verified 49.152B `#1`: `0.652582` Final BPB, `37.30%` 22-task CORE)
  - `nextt_v56_sqrtnorm_so8/` — `v56_sqrtnorm_so8` ($p=0.5$, 9-line unified SO(8) + Walsh-8 + SqrtNorm, `+0.900%` FLOPs)
  - `swe_v56_sqrtnorm/` — SWE-PreTrain 32K `#1` (`0.172399`)
  - `verify/pre_scale_gate.py` — Pre-scale causal / FLOPs / optimizer / save-reload gate

## Target SOTA Comparison (NextTransformer Dense 49.152B)

| Rank | Method | Final BPB (↓) | Val BPB (↓) | 22-Task CORE (↑) | Source |
|---:|---|---:|---:|---:|---|
| 1 | `hydra` | `0.65499` | `0.65775` | `37.04%` | Upstream `NextTransformer` |
| 2 | `msar` | `0.65828` | `0.66104` | `36.75%` | Upstream `NextTransformer` |
| 3 | `attnres_full_canon_abcd` | `0.65775` | `0.66052` | `35.99%` | Upstream `NextTransformer` |
| 6 | `mhc` | `0.65891` | `0.66167` | `35.33%` | Upstream `NextTransformer` |
| 12 | `attnres` | `0.66022` | `0.66296` | `34.00%` | Upstream `NextTransformer` |
| 20 | `dense_full` | `0.66446` | `0.66717` | `33.10%` | Upstream `NextTransformer` |
| **Target** | **`butterfly_res` ($p=0$)** | **`0.65258`** | — | **`37.30%`** | Overleaf reference |
| **Target** | **`v56_sqrtnorm_so8` ($p=0.5$)** | *TBD* | *TBD* | *TBD* | 2.88B + 49.152B evaluation |

## Data & Checkpoints

Large datasets and training checkpoints are stored outside git on ModelScope (`torushy/butterflyres`).
