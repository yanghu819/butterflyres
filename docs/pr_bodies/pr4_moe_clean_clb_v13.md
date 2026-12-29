Archived submission notes for [`clean_clb_v13` (#154)](https://github.com/Interactive-Active-AI/NextTransformer/pull/154). The validation commands and test counts below refer to the original `9037d07` base. [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147) now requires provenance for every evaluation curve. This submission remains a draft pending re-audit.

## Summary

Adds **`clean_clb_v13`** across both official `nextt-moe-v1` tracks (`d768-240tpp` `53,686` updates / `14.07B` tokens and `d1024-240tpp` `64,973` updates / `34.06B` tokens, `--formal`), implementing a scale-free `S=4` closed-loop Cayley `SO(4)` orthogonal multi-stream residual with dual MoE sublayer writes (`W=2`: routed experts + shared expert) and `0` modifications to shared `moe/` core files, `expert_width`, or `shared_expert_width`:

- **`d768-240tpp` (`53,686u`, `1,997,890,944` total / `214,263,168` active params, `+0.9403%` FLOPs)**:
  - **`final val_macro_bpb = 0.759185` (`10,382` full val rows, `#1` among all published `d768-240tpp` methods)**: **`-1.937 mBPB`** vs `#1` published `more` (`0.761122`), **`-2.857 mBPB`** vs `ihc` (`0.762042`), **`-3.688 mBPB`** vs `mhc` (`0.762873`), and **`-11.663 mBPB`** vs `baseline` (`0.770848`).
  - **`final MoE-CORE = 0.252218` (11-task, `#1` among all pure-residual / hyper-connection methods)** and **`scheduled@53,686 MoE-CORE = 0.312896`** (`+0.100 pp` / `+0.256 pp` vs `more` `0.251216 / 0.310340`), while running **`+10.5%` faster than `more`** in same-node `8x NVIDIA L20X` `moe.throughput` (`557,586` vs `504,749 tok/s`).
- **`d1024-240tpp` (`64,973u`, `4,710,156,192` total / `350,177,184` active params, `+0.9542%` FLOPs)**:
  - **`final val_macro_bpb = 0.685479` (`10,382` full val rows, `#1` across all `d1024-240tpp` methods)**: **`-4.716 mBPB`** vs `#1` published `more` (`0.690196`), **`-4.838 mBPB`** vs `mhc` (`0.690317`), **`-5.404 mBPB`** vs `ihc` (`0.690883`), and **`-11.195 mBPB`** vs `baseline` (`0.696674`).
  - **`final MoE-CORE = 0.360580` (`#1` overall)** (`stem 0.3782, know 0.2169, gen 0.4780, long 0.7696`) and **`scheduled MoE-CORE = 0.2828 / 0.3313 / 0.3736 / 0.4247` (`#1` at every quartile `25% / 50% / 75% / 100%`, `+3.20 pp` vs `more` `0.3927`)**, plus **`ruler_mk_niah_4k = 0.7380` (`+27.20 pp` vs `more` `0.4660`)** and **`fda_doc_f1 = 0.5580` (`+4.94 pp` vs `more` `0.5086`)**.

## Official `nextt-moe-v1` Comparisons

### Track A: `d768-240tpp` (`53,686` Updates, `10,382` Full Validation Rows)
| Method | `final_bpb` ↓ | `final_core` (11-Task) | `sched@53,686` (6-Task) | `Δ final_bpb` vs `more` | Notes |
|---|---:|---:|---:|---:|---|
| **`clean_clb_v13` (this PR)** | **`0.759185`** | **`0.252218`** | **`0.312896`** | **`-1.937 mBPB`** | `+0.9403%` FLOPs, `+10.5%` same-node `tok/s` vs `more` |
| `more` | `0.761122` | `0.251216` | `0.310340` | `0.000 mBPB` | `#1` published `final_bpb` |
| `ihc` | `0.762042` | `0.247578` | `0.291990` | `+0.920 mBPB` | `#2` published `final_bpb` |
| `mhc` | `0.762873` | `0.243944` | `0.287450` | `+1.751 mBPB` | `#3` published `final_bpb` |
| `kda_plus` *(linear-attn mixer)* | `0.763752` | `0.253836` | `0.314023` | `+2.630 mBPB` | Replaces short-layer Attention |
| `gdn2` *(linear-attn mixer)* | `0.764353` | `0.252963` | `0.312116` | `+3.231 mBPB` | Replaces short-layer Attention |
| `simplehc` / `hc` / `baseline` | `0.764594 / 0.765918 / 0.770848` | `0.2431 / 0.2418 / 0.2351` | `0.2872 / 0.2832 / 0.2809` | `+3.47..+9.73 mBPB` | Pure residual / hyper-connection baselines |

### Track B: `d1024-240tpp` (`64,973` Updates, `10,382` Full Validation Rows)
| Method | `final_bpb` ↓ | `final_core` (`stem / know / gen / long`) | `sched@64,973` | `clean_clb_v13 - Base` Paired 11-Task `95% CI` (`W/T/L`) |
|---|---:|---:|---:|---|
| **`clean_clb_v13` (this PR)** | **`0.685479`** | **`0.360580`** (`0.3782 / 0.2169 / 0.4780 / 0.7696`) | **`0.424707`** | N/A |
| `more` | `0.690196` | `0.359949` (`0.3753 / 0.2235 / 0.4705 / 0.7597`) | `0.392698` | **`-4.716 mBPB`**, `+0.165 pp [-0.685, +1.077]` (`5/0/6`) |
| `mhc` | `0.690317` | `0.359876` (`0.3766 / 0.2208 / 0.4749 / 0.7489`) | `0.396560` | **`-4.838 mBPB`**, `+0.258 pp [-0.459, +1.026]` (`6/0/5`) |
| `ihc` | `0.690883` | `0.355325` (`0.3747 / 0.2150 / 0.4730 / 0.7273`) | `0.390665` | **`-5.404 mBPB`**, `+0.657 pp [-0.414, +1.825]` (`7/0/4`) |
| `simplehc` | `0.691212` | `0.353261` (`0.3750 / 0.2148 / 0.4690 / 0.7120`) | `0.388439` | **`-5.733 mBPB`**, `+0.963 pp [-0.088, +2.182]` (`6/0/5`) |
| `hc` | `0.693229` | `0.346318` (`0.3656 / 0.2043 / 0.4618 / 0.7462`) | `0.383647` | **`-7.750 mBPB`**, **`+1.447 pp [+0.825, +2.071]`** (`10/0/1`) |
| `baseline` | `0.696674` | `0.344292` (`0.3734 / 0.1988 / 0.4584 / 0.7417`) | `0.380535` | **`-11.195 mBPB`**, **`+1.482 pp [+0.649, +2.287]`** (`8/0/3`) |

## Limitations & Trade-Offs
- On `d768-240tpp`, two non-residual linear-attention token-mixer hybrids (`kda_plus` `0.253836`, `gdn2` `0.252963`) score `+0.08..0.16 pp` higher on `final_core` at `+4.57..+5.17 mBPB` worse `final_bpb`. On `d1024-240tpp`, `clean_clb_v13` leads `more` on `ruler_mk_niah_4k` (`0.7380` vs `0.4660`, `+27.20 pp`) and `fda_doc_f1` (`0.5580` vs `0.5086`, `+4.94 pp`), while trailing `more` on `arc_challenge` (`-2.73 pp`) and the non-CORE `ruler_niah_8k` probe (`0.2740` vs `0.4260`), and its paired 11-task bootstrap CI overlaps `more` and `mhc`.

## Verification
- `python -m moe.checks preflight --config moe/configs/{d768,d1024}-240tpp/clean_clb_v13.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m moe.audit --check` (`21 MoE records are valid`)
- `pytest tests/test_moe_track.py` (`34/34` passed)
