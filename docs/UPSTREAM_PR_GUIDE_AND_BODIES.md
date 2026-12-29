# NextTransformer submissions and original audit digests

**Comparison scope (December 29, 2026).** Rankings compare the submitted results with [NextTransformer at `3f77301`](https://github.com/Interactive-Active-AI/NextTransformer/tree/3f77301be95c7fd1d82a0de689bf7687fb9225ba). The three 49.152B submissions are [Dense #151](https://github.com/Interactive-Active-AI/NextTransformer/pull/151), [Looped #152](https://github.com/Interactive-Active-AI/NextTransformer/pull/152) and [Hybrid #153](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). Their CI checks passed. The MoE comparisons include both [v13 #154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154) and [v23 #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). Both are drafts. The four MoE exports pass the checker at `9037d07` but lack the `uniform128-mid6-v2` curve provenance required by [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147). Ranks refer to these comparisons and do not imply an upstream merge.

The bundle used `9037d07e1910605867d37bf95844163f87730b0a` as the original experiment base. The archive below preserves its five file inventories, SHA-256 digests and comparative results. Paths under `nexttransformer_prs/` refer to the release bundle. The linked pull requests also include tests and generated documentation on the newer base. Historical pass counts apply to the original checker only.

## 0. Master Index & Zero-Mutation Hash Integrity Rule

| PR # | Target Track (`Protocol`) | Method ID | PR Package Directory (`nexttransformer_prs/...`) | Params / Active | Calibrated FLOPs/tok (Gap vs `<= +1.00%`) | Headline Official `--formal` Result | Contract & Test Gate |
|---|---|---|---|---:|---:|---|---|
| **PR 1** | `49.152B` Residual (`nextt-reference-50b-v1`) | `clean_clb_s4` | `nexttransformer_prs/pr1_clean_clb_s4` | `1,357,764,360` | `4,714,431,121.77` (`+0.8996%`) | **`CORE-22 = 37.49%` (`#1 / 57` Overall)**, `finalBpb = 0.653832` (`-10.63 mBPB` vs `dense_full`, `-1.16 mBPB` vs `1.781B hydra`) | **`READY`** (`export_run --check` `0`, `35/35` `pytest`) |
| **PR 2** | `49.152B` Looped (`nextt-reference-50b-v1`) | `hyperloop_clean_clb` | `nexttransformer_prs/pr2_hyperloop_clean_clb` | `960,357,562` | `4,699,123,804.78` (`+0.5720%`) | **`CORE-22 = 35.25%` (`#1` Looped, `+2.80 pp` vs `fixed_recursive`, `+2.15 pp` vs `1.356B dense_full`)**, `finalBpb = 0.662718` | **`READY`** (`export_run --check` `0`, `35/35` `pytest`) |
| **PR 3** | `49.152B` Hybrid (`nextt-reference-50b-v1`) | `gdn_clean_clb` | `nexttransformer_prs/pr3_gdn_clean_clb` | `1,390,539,194` | `4,697,894,705.79` (`+0.5457%`) | **`CORE-22 = 35.44%` (`#1` Hybrid `6/6` ckpts, `+1.78 pp` vs `gdn_hybrid_swa`, `+2.07 pp` vs `gdn_hybrid`)**, `finalBpb = 0.654304` (`-8.60 mBPB` vs `gdn_hybrid_swa`, `-10.16 mBPB` vs `dense_full`, `-0.69 mBPB` vs `1.781B hydra`) | **`READY`** (`export_run --check` `0`, `35/35` `pytest`) |
| **PR 4** | MoE 2-Track (`nextt-moe-v1`: `d768` & `d1024`) | `clean_clb_v13` | `nexttransformer_prs/pr4_moe_clean_clb_v13` | `d768`: `2.00B / 214M`<br>`d1024`: `4.71B / 350M` | `d768`: `945,694,080` (`+0.9403%`)<br>`d1024`: `1,710,727,872` (`+0.9542%`) | **`d768`: `0.759185` (`#1 / 15`), `core 0.252218`**<br>**`d1024`: `0.685479` (`#1 / 8`), `core 0.360580` (`#1`), `sched 0.424707` (`#1`)** | **`READY`** (`21 MoE records are valid`, `34/34` `pytest`) |
| **PR 5** | MoE 2-Track (`nextt-moe-v1`: `d768` & `d1024`) | `clean_clb_v23` | `nexttransformer_prs/pr5_moe_clean_clb_v23` | `d768`: `2.00B / 214M`<br>`d1024`: `4.71B / 350M` | `d768`: `944,924,544` (`+0.8581%`)<br>`d1024`: `1,709,426,880` (`+0.8774%`) | **`d768`: `0.759776` (`#2 / 15`), `574.5k tok/s` (`+15.66%` vs `MoRE`)**<br>**`d1024`: `0.685899` (`#2 / 8`), `sched 0.424330` (`#2`), `ruler_4k 0.8440` (`#1`)** | **`READY`** (`21 MoE records are valid`, `34/34` `pytest`) |

### Mandatory Pre-Push Invariant (Do NOT Mutate Audited Plugin Files)
- Both `nexttransformer.audit_run` (`method_source_hash`) and `moe.audit` (`source_sha256`) cryptographically bind the exact bytes of `nexttransformer/methods/<method>/*` and `moe/methods/<method>/*` recorded during `--formal` training (`test_published_methods_match_their_audited_source` and `moe.audit --check` enforce this in CI).
- **Never edit `__init__.py`, `kernels_s4.py`, `method.json`, `configs/**`, or `evidence/costs/**` inside `nexttransformer_prs/pr*` prior to committing the PR branch.** Only `results/methods/<method>.json` (for `49.152B` model cards) sits outside the audited method-directory hash.
Both v13 and v23 use scalar `R_c_next` of shape `[R, G, 4]`. The v13 controller includes a learned stream-energy projection. The two methods rank first and second on final BPB at both scales in this comparison. The highest d768 final CORE belongs to `kda_plus`.

## PR 1, `49.152B` Residual Track: `clean_clb_s4` (`#1` Overall `CORE-22 = 37.49%`)

### 1.1 Worktree, Exact File Manifest, & SHA-256 Digests
- **Worktree**: `$NEXTT_ROOT` (recommended branch: `pr/method-clean-clb-s4` from `9037d07e1910605867d37bf95844163f87730b0a`)
- **Exact `git status --short` Manifest (`6` method-owned paths, `0` modified tracked files)**:
  ```text
  ?? configs/residual/clean_clb_s4.json
  ?? evidence/audits/clean_clb_s4.json
  ?? evidence/costs/clean_clb_s4-2026-12-26/
  ?? nexttransformer/methods/clean_clb_s4/
  ?? results/methods/clean_clb_s4.json
  ?? results/runs/clean_clb_s4.json
  ```
- **Verified Frozen & Exported SHA-256 Digests**:
  - `nexttransformer/methods/clean_clb_s4/method.json`: `235f9f4c2b0d84cadde32e95eec720f3408d76e7fa35da629608b292b18dfad4`
  - `nexttransformer/methods/clean_clb_s4/__init__.py`: `34c4a0fc6089f4a9aa3aba5960773a89b0facea3fe4b83240308efeb6ef6b7f8`
  - `nexttransformer/methods/clean_clb_s4/kernels_s4.py`: `1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47`
  - `results/runs/clean_clb_s4.json`: `0542f7c659e267b3dd4b7e10892b87a80c8f382e3695a84b913a83a79eebfb3d`

### 1.2 Verified Pre-Push Contract Commands (All `rc = 0`)
```bash
cd $NEXTT_ROOT
python3 -m nexttransformer.checks.preflight --config configs/residual/clean_clb_s4.json --control-flow --json
python3 -m nexttransformer.audit_run "$RUNS_ROOT/formal_49b_v23/clean_clb_s4" --method clean_clb_s4
python3 -m nexttransformer.export_run --check
python3 -m pytest -v tests/test_dense_cap_policy.py tests/test_export_frozen.py tests/test_fingerprint.py tests/test_plugins.py
python3 -m pytest -v tests/test_compute.py tests/test_configs.py tests/test_reference.py -k clean_clb_s4
# Verified output: PREFLIGHT_RC=0 (relative_diff=0.0) | AUDIT_RUN_RC=0 (matched, budget_anomalies=0) |
#                  EXPORT_CHECK_RC=0 (results/: all records valid) | PYTEST_RC=0 (35/35 passed)
```

### 1.3 Copy-Paste PR Title & Markdown Body

**PR Title**:
`Add Clean-CLB S=4 (clean_clb_s4): scale-free 4-stream Cayley SO(4) closed-loop residual (37.49% CORE-22, 0.653832 finalBpb @ 49.152B)`

````markdown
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

## Verification on the original base
- `python -m nexttransformer.checks.preflight --config configs/residual/clean_clb_s4.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m nexttransformer.audit_run ... --method clean_clb_s4` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[clean_clb_s4]` plugin/compute/reference tests passed)
````

## PR 2, `49.152B` Looped Track: `hyperloop_clean_clb` (`#1` Looped `CORE-22 = 35.25%` at `0.960B` Params)

### 2.1 Worktree, Exact File Manifest, & SHA-256 Digests
- **Worktree**: `$NEXTT_ROOT` (recommended branch: `pr/method-hyperloop-clean-clb` from `9037d07e1910605867d37bf95844163f87730b0a`)
- **Exact `git status --short` Manifest (`6` method-owned paths, `0` modified tracked files)**:
  ```text
  ?? configs/looped/hyperloop_clean_clb.json
  ?? evidence/audits/hyperloop_clean_clb.json
  ?? evidence/costs/hyperloop_clean_clb-2026-12-26/
  ?? nexttransformer/methods/hyperloop_clean_clb/
  ?? results/methods/hyperloop_clean_clb.json
  ?? results/runs/hyperloop_clean_clb.json
  ```
- **Verified Frozen & Exported SHA-256 Digests**:
  - `nexttransformer/methods/hyperloop_clean_clb/method.json`: `693aa8d447800576eb3079e393e0757669c00edbd09478157214405133bb269c`
  - `nexttransformer/methods/hyperloop_clean_clb/__init__.py`: `d3b635177bd7da88e299bfe80099e28907477e81bdd6f11849aed4406bbff59f`
  - `nexttransformer/methods/hyperloop_clean_clb/kernels_s4.py`: `1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47`
  - `results/runs/hyperloop_clean_clb.json`: `b69dac67526a8dcea7536aee5cc59eeef845b735c0db5c640e7a3b2f39141830`

### 2.2 Verified Pre-Push Contract Commands (All `rc = 0`)
```bash
cd $NEXTT_ROOT
python3 -m nexttransformer.checks.preflight --config configs/looped/hyperloop_clean_clb.json --control-flow --json
python3 -m nexttransformer.audit_run "$RUNS_ROOT/formal_49b_v23/hyperloop_clean_clb" --method hyperloop_clean_clb
python3 -m nexttransformer.export_run --check
python3 -m pytest -v tests/test_dense_cap_policy.py tests/test_export_frozen.py tests/test_fingerprint.py tests/test_plugins.py
python3 -m pytest -v tests/test_compute.py tests/test_configs.py tests/test_reference.py -k hyperloop_clean_clb
# Verified output: PREFLIGHT_RC=0 (parameters=960357562, flops=4699123804.78, +0.5720%, relative_diff=0.0, lookup_calls=4) |
#                  AUDIT_RUN_RC=0 (matched, budget_anomalies=0, grad_norm_max_after_500=0.548122) |
#                  EXPORT_CHECK_RC=0 (results/: all records valid) | PYTEST_RC=0 (35/35 passed)
```

### 2.3 Copy-Paste PR Title & Markdown Body

**PR Title**:
`Add Hyperloop Clean-CLB (hyperloop_clean_clb): 16P->24V looped SSSL with untied S=4 Cayley SO(4) residual (35.25% CORE-22, 0.662718 finalBpb @ 49.152B)`

````markdown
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

## Verification on the original base
- `python -m nexttransformer.checks.preflight --config configs/looped/hyperloop_clean_clb.json --control-flow` (`PASS`, `relative_diff = 0.0`, `lookup_calls = 4`)
- `python -m nexttransformer.audit_run ... --method hyperloop_clean_clb` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[hyperloop_clean_clb]` tests passed)
````

## PR 3, `49.152B` Hybrid Track: `gdn_clean_clb` (`#1` Hybrid `CORE-22 = 35.44%`, `finalBpb = 0.654304`)

### 3.1 Worktree, Exact File Manifest, & SHA-256 Digests
- **Worktree**: `$NEXTT_ROOT` (recommended branch: `pr/method-gdn-clean-clb` from `9037d07e1910605867d37bf95844163f87730b0a`)
- **Exact `git status --short` Manifest (`6` method-owned paths, `0` modified tracked files)**:
  ```text
  ?? configs/hybrid/gdn_clean_clb.json
  ?? evidence/audits/gdn_clean_clb.json
  ?? evidence/costs/gdn_clean_clb-2026-12-26/
  ?? nexttransformer/methods/gdn_clean_clb/
  ?? results/methods/gdn_clean_clb.json
  ?? results/runs/gdn_clean_clb.json
  ```
- **Verified Frozen & Exported SHA-256 Digests (`COMPLETE rc = 0`)**:
  - `nexttransformer/methods/gdn_clean_clb/method.json`: `c0f6ee85a52003541fa962e109af21e3c4f102efdd54a94bccb222fe4c1a6bb8`
  - `nexttransformer/methods/gdn_clean_clb/__init__.py`: `f93aa6eaee0f9b7f229b326714d03d99299e53f939195e59ca3df3582ce47688`
  - `nexttransformer/methods/gdn_clean_clb/kernels_s4.py`: `1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47`
  - `evidence/audits/gdn_clean_clb.json`: `1afc93d17e670d03ad18b2773c13482909f4edac8e58afba35ecf73fae62d4c1`
  - `results/runs/gdn_clean_clb.json`: `22a726abf252b1bea22c9c026f5c05a2ab47f98084c21d4dd848c5bd37a0560f`

### 3.2 Verified Pre-Push Contract Commands (All `rc = 0`)
```bash
cd $NEXTT_ROOT
python3 -m nexttransformer.checks.preflight --config configs/hybrid/gdn_clean_clb.json --control-flow --json
python3 -m nexttransformer.audit_run "$RUNS_ROOT/formal_49b_v23/gdn_clean_clb" --method gdn_clean_clb
python3 -m nexttransformer.export_run --check
python3 -m pytest -v tests/test_dense_cap_policy.py tests/test_export_frozen.py tests/test_fingerprint.py tests/test_plugins.py
python3 -m pytest -v tests/test_compute.py tests/test_configs.py tests/test_reference.py -k gdn_clean_clb
# Verified output: PREFLIGHT_RC=0 (parameters=1390539194, flops=4697894705.79, +0.545681%, relative_diff=0.0, lookup_calls=3) |
#                  AUDIT_RUN_RC=0 (matched, budget_anomalies=0, grad_norm_max_after_500=0.685169) |
#                  EXPORT_CHECK_RC=0 (results/: all records valid) | PYTEST_RC=0 (35/35 passed)
```

### 3.3 Copy-Paste PR Title & Markdown Body

**PR Title**:
`Add GDN Clean-CLB (gdn_clean_clb): 3:1 Gated DeltaNet + MHA hybrid with S=4 Cayley SO(4) closed-loop residual (35.44% CORE-22, 0.654304 finalBpb @ 49.152B)`

````markdown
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

## Verification on the original base
- `python -m nexttransformer.checks.preflight --config configs/hybrid/gdn_clean_clb.json --control-flow` (`PASS`, `relative_diff = 0.0`, `lookup_calls = 3`)
- `python -m nexttransformer.audit_run ... --method gdn_clean_clb` (`all checks passed`, `final_status = "matched"`, `budget_anomalies = 0`, `4689` train / `189` validation / `6` CORE events)
- `python -m nexttransformer.export_run --check` (`results/: all records valid`)
- `pytest` (`35/35` contract & `[gdn_clean_clb]` tests passed)
````

## PR 4, `NextTransformer/moe` 2-Track PR (`d768-240tpp` & `d1024-240tpp`): `clean_clb_v13` (`#1` on Both Scales)

### 4.1 Worktree, Exact File Manifest, & SHA-256 Digests
- **Worktree**: `$NEXTT_ROOT` (recommended branch: `pr/moe-clean-clb-v13` from `9037d07e1910605867d37bf95844163f87730b0a`)
- **Exact `git status --short` Manifest (`9` method-owned paths across `d768-240tpp` & `d1024-240tpp`, `0` modified tracked files)**:
  ```text
  ?? moe/configs/d1024-240tpp/clean_clb_v13.json
  ?? moe/configs/d768-240tpp/clean_clb_v13.json
  ?? moe/evidence/audits/d1024-240tpp/clean_clb_v13.json
  ?? moe/evidence/audits/d768-240tpp/clean_clb_v13.json
  ?? moe/evidence/costs/d1024-240tpp/clean_clb_v13.json
  ?? moe/evidence/costs/d768-240tpp/clean_clb_v13.json
  ?? moe/methods/clean_clb_v13/
  ?? moe/results/d1024-240tpp/clean_clb_v13.json
  ?? moe/results/d768-240tpp/clean_clb_v13.json
  ```
- **Verified Frozen & Exported SHA-256 Digests**:
  - `moe/methods/clean_clb_v13/__init__.py`: `acf8ec47...` (`source_sha256 = 2265db00...`)
  - `moe/methods/clean_clb_v13/kernels_s4.py`: `1722c781...`
  - `moe/methods/clean_clb_v13/method.json`: `5974b9e5...`
  - `moe/evidence/audits/d768-240tpp/clean_clb_v13.json`: `af7443bc...` (`segments = 6, updates = 53686, passed = true`)
  - `moe/results/d768-240tpp/clean_clb_v13.json`: `5a6949b8...`
  - `moe/evidence/audits/d1024-240tpp/clean_clb_v13.json`: `b21ac55e...` (`segments = 11, updates = 64973, passed = true`)
  - `moe/results/d1024-240tpp/clean_clb_v13.json`: `84a16fc0...`

### 4.2 Verified Pre-Push Contract Commands (All `rc = 0`)
```bash
cd $NEXTT_ROOT
python3 -m moe.checks preflight --config moe/configs/d768-240tpp/clean_clb_v13.json --control-flow
python3 -m moe.checks preflight --config moe/configs/d1024-240tpp/clean_clb_v13.json --control-flow
python3 -m moe.audit --check
CUDA_VISIBLE_DEVICES= TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 python3 -m pytest tests/test_moe_track.py -q
# Verified output: 21 MoE records are valid | 34 passed in 8.19s
```

### 4.3 Copy-Paste PR Title & Markdown Body

**PR Title**:
`Add MoE Clean-CLB v13 (clean_clb_v13): S=4 Cayley SO(4) dual-write residual on d768-240tpp (0.759185 BPB, 0.252218 CORE) & d1024-240tpp (0.685479 BPB, 0.360580 CORE)`

````markdown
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

## Verification on the original base
- `python -m moe.checks preflight --config moe/configs/{d768,d1024}-240tpp/clean_clb_v13.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m moe.audit --check` (`21 MoE records are valid`)
- `pytest tests/test_moe_track.py` (`34/34` passed)
````

## PR 5, `NextTransformer/moe` 2-Track PR (`d768-240tpp` & `d1024-240tpp`): `clean_clb_v23` *(Unified Zero-`channel_rc` Formulation, `+15.66%` `d768` Speed & `-19.78 GiB` `d1024` VRAM vs `MoRE`)*

### 5.1 Worktree, Exact File Manifest, & SHA-256 Digests
- **Worktree**: `$NEXTT_ROOT` (recommended branch: `pr/moe-clean-clb-v23` from `9037d07e1910605867d37bf95844163f87730b0a`)
- **Exact `git status --short` Manifest (`9` method-owned paths across `d768-240tpp` & `d1024-240tpp`, `0` modified tracked files)**:
  ```text
  ?? moe/configs/d1024-240tpp/clean_clb_v23.json
  ?? moe/configs/d768-240tpp/clean_clb_v23.json
  ?? moe/evidence/audits/d1024-240tpp/clean_clb_v23.json
  ?? moe/evidence/audits/d768-240tpp/clean_clb_v23.json
  ?? moe/evidence/costs/d1024-240tpp/clean_clb_v23.json
  ?? moe/evidence/costs/d768-240tpp/clean_clb_v23.json
  ?? moe/methods/clean_clb_v23/
  ?? moe/results/d1024-240tpp/clean_clb_v23.json
  ?? moe/results/d768-240tpp/clean_clb_v23.json
  ```
- **Verified Frozen & Exported SHA-256 Digests (`COMPLETE rc = 0`)**:
  - `moe/methods/clean_clb_v23/__init__.py`: `f55d4f3afde5233956bbc7596315d16b58c0933731ff10de66b78602924d7936` (`source_sha256 = 318037ff7c804c3dc36e71b1d112b8320f622145ed7a9c899232904b8be69b08`)
  - `moe/methods/clean_clb_v23/kernels_s4.py`: `4321f27e966c8bd7eb7ab7d82f634e3fe955c185b9fb7712680a42bb7a86911c`
  - `moe/methods/clean_clb_v23/method.json`: `54d8d97b3c30549e1d3664d610da7b9d12057d73c38f4decc966da01c3c822dc`
  - `moe/configs/d768-240tpp/clean_clb_v23.json`: `750409b9371e389fb36ae0359e8af80d4c5f5a8a8a76e84e60afbfb61aa25f77`
  - `moe/evidence/costs/d768-240tpp/clean_clb_v23.json`: `d55dc8e3fa0c58faa6e4264043911dbe5f152cb90d1684f68cd6123361a91772`
  - `moe/configs/d1024-240tpp/clean_clb_v23.json`: `a92e81e5b069e35f3f1f77fc17148d2097a7167a078e6385632e1db208707ce7`
  - `moe/evidence/costs/d1024-240tpp/clean_clb_v23.json`: `86ae0580972e593481bc2e108459d67d951bd193ecf084641c4af9a74c3216c8`
  - `moe/evidence/audits/d768-240tpp/clean_clb_v23.json`: `0638087f95e5063917e51ce456d241b1d707ab3f661ecc5baf1e8cf63d73b249` (`segments = 4, updates = 53686, passed = true`)
  - `moe/results/d768-240tpp/clean_clb_v23.json`: `baec69ac8349e83dcb066c135f050b9f8d56b97a8e9a5c2aef191726e793b3e9`
  - `moe/evidence/audits/d1024-240tpp/clean_clb_v23.json`: `ffa1ccfd5cebd21f4c451ffbc328811d8fcb7761d710a6af43d8d2c7e2773fa2` (`segments = 6, updates = 64973, passed = true`)
  - `moe/results/d1024-240tpp/clean_clb_v23.json`: `6f11adc8740e015ceb2d53b610e86c234ab838fb8ebd8475a98c88695db788c1`

### 5.2 Verified Pre-Push Contract Commands (All `rc = 0`)
```bash
cd $NEXTT_ROOT
python3 -m moe.checks preflight --config moe/configs/d768-240tpp/clean_clb_v23.json --control-flow
python3 -m moe.checks preflight --config moe/configs/d1024-240tpp/clean_clb_v23.json --control-flow
python3 -m moe.audit --check
CUDA_VISIBLE_DEVICES= TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 python3 -m pytest tests/test_moe_track.py -q
# Verified output: 21 MoE records are valid | 34 passed in 8.10s
```

### 5.3 Copy-Paste PR Title & Markdown Body

**PR Title**:
`Add MoE Clean-CLB v23 (clean_clb_v23): unified zero-channel_rc S=4 Cayley SO(4) residual on d768-240tpp (0.759776 BPB, +15.7% tok/s vs MoRE) & d1024-240tpp (0.685899 BPB, 0.8440 RULER-4K)`

````markdown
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

## Verification on the original base
- `python -m moe.checks preflight --config moe/configs/{d768,d1024}-240tpp/clean_clb_v23.json --control-flow` (`PASS`, `relative_diff = 0.0`)
- `python -m moe.audit --check` (`21 MoE records are valid`)
- `pytest tests/test_moe_track.py` (`34/34` passed)
````
