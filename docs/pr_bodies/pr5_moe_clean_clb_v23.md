Archived submission notes for [`clean_clb_v23` (#155)](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). The validation commands and test counts below refer to the original `9037d07` base. [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147) now requires provenance for every evaluation curve. This submission remains a draft pending re-audit.

## Summary

Adds **`clean_clb_v23`** across both official `nextt-moe-v1` tracks (`d768-240tpp` `53,686` updates / `14.07B` tokens and `d1024-240tpp` `64,973` updates / `34.06B` tokens, `--formal`), applying the **exact unified zero-`channel_rc` `Clean-CLB` formulation** (scalar `[R, G, 4]` `R_c_next` readout, `S = 4, D_h = 64`, `full_stream_enc = 1, rank_h = 16`, dual MoE write `W = 2`, `0` core `moe/` edits, full `expert_width` & `shared_expert_width` preserved) used across Dense, Hybrid GDN, and Looped backbones:

- **`d768-240tpp` (`53,686u`, `+0.8581%` FLOPs, `944,924,544` FLOPs/tok)**:
  - **`final val_macro_bpb = 0.759776` (`10,382` full val rows, beats all 13 published `d768-240tpp` methods)**: **`-1.346 mBPB`** vs `#1` published `more` (`0.761122`), **`-2.265 mBPB`** vs `ihc` (`0.762042`), **`-3.097 mBPB`** vs `mhc` (`0.762873`), and **`-11.072 mBPB`** vs `baseline` (`0.770848`).
  - **`final MoE-CORE = 0.251681`** (`+0.046 pp` vs `more` `0.251216`, **`long = 0.656166` `#1`** [`+3.24 pp` vs `more`]) and **`scheduled@53,686 MoE-CORE = 0.313366`** (`+0.303 pp` vs `more` `0.310340`).
  - **Throughput**: **`574,468.2 tok/s`** timed in `--formal` training and **`+15.66%` faster than `more`** in same-node `8x NVIDIA L20X` `moe.throughput` (`577,707.0` vs `499,504.2 tok/s`).
- **`d1024-240tpp` (`64,973u`, `4,709,922,336` total / `349,943,328` active params, `+0.8774%` FLOPs, `1,709,426,880` FLOPs/tok)**:
  - **`final val_macro_bpb = 0.685899` (`10,382` full val rows, beats all 6 published `d1024-240tpp` methods)**: **`-4.296 mBPB`** vs `#1` published `more` (`0.690196`), **`-4.418 mBPB`** vs `mhc` (`0.690317`), **`-4.984 mBPB`** vs `ihc` (`0.690883`), and **`-10.775 mBPB`** vs `baseline` (`0.696674`).
  - **`scheduled@64,973 MoE-CORE = 0.424330`** (`+3.163 pp` vs `more` `0.392698`, `+2.777 pp` vs `mhc` `0.396560`; `0.3773` at 75% `@48,487`), **`final MoE-CORE = 0.359089`** (`general = 0.479854` `#1` overall, `long = 0.762376`, winning `6/11` tasks vs `more`), **`ruler_mk_niah_4k = 0.8440` (`+37.80 pp` vs `more` `0.4660`)**, and **`fda_doc_f1 = 0.5579` (`+4.93 pp` vs `more` `0.5086`)**.
  - **VRAM & Speed (`8x NVIDIA L20X`)**: **`372,839.1 tok/s`** (`MFU = 8.05%`), saving **`-19.78 GiB` peak VRAM vs `more`** in same-node `moe.throughput` (`95.61` vs `115.39 GiB`).

## Official `nextt-moe-v1` Comparisons

### Track A: `d768-240tpp` (`53,686` Updates, `10,382` Full Validation Rows)
| Method | `final_bpb` ↓ | `final_core` (`stem / know / gen / long`) | `sched@53,686` | Same-Node `moe.throughput` (`8x L20X`) | `clean_clb_v23 - Base` Paired 11-Task `95% CI` (`W/T/L`) |
|---|---:|---:|---:|---:|---|
| **`clean_clb_v23` (this PR)** | **`0.759776`** | **`0.251681`** (`0.2914 / 0.1103 / 0.3517 /` **`0.6562`**) | **`0.313366`** | **`577,707 tok/s`** | N/A |
| `more` | `0.761122` | `0.251216` (`0.2963 / 0.1101 / 0.3526 / 0.6238`) | `0.310340` | `499,504 tok/s` | **`-1.346 mBPB`**, `+0.003 pp [-0.650, +0.802]` (`4/0/7`) |
| `ihc` | `0.762042` | `0.247578` (`0.2895 / 0.1094 / 0.3510 / 0.5959`) | `0.291990` | N/A | **`-2.265 mBPB`**, `+0.687 pp [-0.485, +2.123]` (`5/1/5`) |
| `mhc` | `0.762873` | `0.243944` (`0.2882 / 0.1028 / 0.3473 / 0.6085`) | `0.287450` | N/A | **`-3.097 mBPB`**, `+0.835 pp [-0.027, +1.853]` (`10/0/1`) |
| `baseline` | `0.770848` | `0.235064` (`0.2807 / 0.0919 / 0.3387 / 0.6085`) | `0.280938` | `744,541 tok/s` | **`-11.072 mBPB`**, **`+1.651 pp [+0.492, +2.830]`** (`8/0/3`) |

### Track B: `d1024-240tpp` (`64,973` Updates, `10,382` Full Validation Rows)
| Method | `final_bpb` ↓ | `final_core` (`stem / know / gen / long`) | `sched@64,973` | `ruler_mk_niah_4k` / `fda_doc_f1` | `clean_clb_v23 - Base` Paired 11-Task `95% CI` (`W/T/L`) |
|---|---:|---:|---:|---:|---|
| **`clean_clb_v23` (this PR)** | **`0.685899`** | `0.359089` (`0.3763 / 0.2138 /` **`0.4799`** `/ 0.7624`) | **`0.424330`** | **`0.8440` / `0.5579`** | N/A |
| `more` | `0.690196` | **`0.359949`** (`0.3753 / 0.2235 / 0.4705 / 0.7597`) | `0.392698` | `0.4660 / 0.5086` | **`-4.296 mBPB`**, `-0.061 pp [-0.785, +0.653]` (**`6/0/5`**) |
| `mhc` | `0.690317` | `0.359876` (`0.3766 / 0.2208 / 0.4749 / 0.7489`) | `0.396560` | N/A | **`-4.418 mBPB`**, `+0.032 pp [-0.461, +0.536]` (**`6/0/5`**) |
| `ihc` | `0.690883` | `0.355325` (`0.3747 / 0.2150 / 0.4730 / 0.7273`) | `0.390665` | N/A | **`-4.984 mBPB`**, `+0.431 pp [-0.276, +1.255]` (`6/0/5`) |
| `simplehc` | `0.691212` | `0.353261` (`0.3750 / 0.2148 / 0.4690 / 0.7120`) | `0.388439` | N/A | **`-5.313 mBPB`**, `+0.737 pp [-0.094, +1.772]` (`7/0/4`) |
| `hc` | `0.693229` | `0.346318` (`0.3656 / 0.2043 / 0.4618 / 0.7462`) | `0.383647` | N/A | **`-7.330 mBPB`**, **`+1.221 pp [+0.856, +1.570]`** (**`11/0/0`**) |
| `baseline` | `0.696674` | `0.344292` (`0.3734 / 0.1988 / 0.4584 / 0.7417`) | `0.380535` | N/A | **`-10.775 mBPB`**, **`+1.256 pp [+0.662, +1.879]`** (`9/0/2`) |

## Limitations & Trade-Offs
- Both v13 and v23 use scalar group readouts. Compared with `more`, v23 used 19.78 GiB less peak memory on `d1024` and ran 15.66% faster on `d768`. Candidly, on `d1024-240tpp`, while `clean_clb_v23` beats `more` on `final_bpb` (`-4.296 mBPB`), `sched@64,973` (`+3.163 pp`), `6/11` individual tasks (`lambada_openai +1.88 pp, sciq +1.87 pp, hellaswag +0.52 pp, arc_easy +0.51 pp, swde +0.27 pp, mmlu_nonstem_cf +0.21 pp`), `3/4` clusters (`stem`, `general`, `long`), and `ruler_mk_niah_4k` (`+37.80 pp`), its cluster-weighted `final_core` (`0.359089`) is `-0.086 pp` below `more` (`0.359949`) and `-0.079 pp` below `mhc` (`0.359876`) due to the `knowledge` cluster (`0.2138` vs `0.2235`), and non-CORE `ruler_niah_8k` is `0.3700` vs `more` `0.4260`. On `d768-240tpp`, non-residual linear-attention token-mixer hybrids (`kda_plus` `0.253836`, `gdn2` `0.252963`) score `+0.13..0.22 pp` higher on `final_core` at `+3.98..+4.58 mBPB` worse `final_bpb` and `~3x` lower throughput.

## Verification
- `python -m moe.checks preflight --config moe/configs/{d768,d1024}-240tpp/clean_clb_v23.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m moe.audit --check` (`21 MoE records are valid`)
- `pytest tests/test_moe_track.py` (`34/34` passed)
