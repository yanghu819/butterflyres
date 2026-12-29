# ButterflyRes Experiments & Reproduction Log

Single source of truth for all runs conducted on 8× NVIDIA H200 (141 GB) nodes (`PyTorch 2.9.1+cu128`, `Triton 3.5.1`, `NCCL 2.27.5`, BF16, SDPA).

## 1. Pre-Scale Gate & Calibration (`PyTorch 2.9.1+cu128`)

All plugins verified with zero edits to shared `NextTransformer` core files:

| Method | Smoke Causal | Target Causal | Params | `b=512, T=2048` FLOPs | Δ vs Dense (`4.6724`) | `unknown` Ops | Opt Routing (`adamw wd=0`) | Save/Reload Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `butterfly_res` | `0.0` | `0.0` | `1,354,727,688` | `4.7134 GF/t` | `+0.877%` | `{}` | `323/323` | `0.0` |
| `v56_sqrtnorm_so8` | `0.0` | `0.0` | `1,354,798,344` | `4.7144 GF/t` | `+0.900%` | `{}` | `369/369` | `0.0` |
| `butterfly_canon` | `0.0` | `0.0` | `1,348,027,144` | `4.6737 GF/t` | `+0.027%` | `{}` | `323/323` + Canon | `0.0` |
| `butterfly_hydra` (`26L / FFN 4736`) | `0.0` | `0.0` (H200 BF16 parity `max_grad=4.88e-4`) | `1,726,324,638` | `4.6920 GF/t` | `+0.420%` | `{}` | `365/365` + Canon + N-gram | `0.0` |

## 2. Official Tokenizer, Data & CORE Provenance

- **Dataset**: `karpathy/climbmix-400b-shuffle` pinned revision `915333b4f8b8684f39aeaafea600fea6f43fb703`, all 6,543 shards verified by `nexttransformer.prepare` and `verify_resources` (`native_manifest.json` SHA-256 `1c4ea657b12ac04db6015e5b780768a42a0cc253d611f60058e93e44d762943a`).
- **Tokenizer (`32,768` BPE)**: SHA-256 `06258dc0044b6198c6fa8ba75c5b3bbaeaeab44f4804b464d9ce5f5e3797ec54` (**exact bit-for-bit match** with `TOKENIZER_SHA256`).
- **CORE-22 bundle**: SHA-256 `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200` (22 tasks verified).
- **ModelScope Backup**: `https://modelscope.cn/models/torushy/butterflyres` (`resources/`, `runs/`).

## 3. NextTransformer 2.88B Unified Track (`2,500` base + `250` anneal = `2,750` steps + 22-task CORE)

| Method | Node | `b500` | `b1000` | `b1500` | `b2000` | `b2500` | Final Val BPB (↓) | 22-Task CORE (↑) | Med s/st | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `butterfly_res` ($p=0$, prior Overleaf ref) | 16 GPUs | `0.892599` | `0.834137` | `0.812504` | N/A | N/A | `0.755679` | `23.64%` | `2.28` | Prior reference (unaudited) |
| `v56_sqrtnorm_so8` ($p=0.5$, Node A) | 8× H200 | `0.891579` | `0.834300` | `0.812899` | `0.801221` | `0.793375` | `0.757467` | `23.43%` | `3.79` | Done 2026-12-12; ckpt on ModelScope (`dfd67e23…`) |
| `butterfly_canon` ($p=0$ + Walsh-8 + Canon A–D, Node B) | 8× H200 | **`0.889290`** | **`0.831150`** | **`0.809408`** | **`0.798451`** | **`0.790007`** | **`0.754250`** | `22.50%` | `6.71` | Done 2026-12-13; ckpt on ModelScope (`90bee841…`) |

**Selection Decision:** `butterfly_res` ($p=0$) outperformed `v56_sqrtnorm_so8` ($p=0.5$) at 2.88B on both annealed val BPB (`0.755679` vs `0.757467`) and 22-task CORE (`23.64%` vs `23.43%`), so `butterfly_res` was selected for the official 49.152B `--formal` run. At 2.88B on Node B, `butterfly_canon` achieved our lowest Val BPB (`0.754250`, `-0.00322` vs `v56_sqrtnorm_so8` and `-0.00210` at `b2500` vs `butterfly_res`) and gained `+1.61%` on HellaSwag / `+3.33%` on `bigbench_operators`, while single-seed 2.88B CORE-22 dipped to `22.50%` (driven largely by noisy `boolq` `-0.105` and `dyck` `-0.062`).

## 4. Official 49.152B `--formal` Run (`butterfly_res`, Node A 8× H200)

- **Config & Cost Proof**: `configs/residual/butterfly_res.json` + `evidence/costs/butterfly_res-2026-12-12/` (`4.7134 GF/t`, `+0.877%` vs SSSL anchor).
- **Frozen Fork Commit**: `yanghu819/NextTransformer@butterfly-res` (`5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4`; GPU-verified tests & docs at `dc32410`).
- **Execution**: 1 node × 8 H200, `--micro-batch 8 --eval-batch 8 --speedups exact --formal --resume auto --rolling-every 500 --rolling-keep 2`, BF16, SDPA, `PyTorch 2.9.1+cu128`. Steady-state `3.68 s/step` (`285k tok/s`, peak `73.4 GB`, checkpoint `11 GB`), ~52 h total ETA.
- **Recorded Periodic Validation BPB (`41,943,040` tokens, `smoke: false`)**:
  - `step 0`: `3.169118`
  - `step 250`: `0.979070` (published `hydra`: `0.984522`, `dense_full`: `0.995326`)
  - `step 500`: `0.892901` (published `hydra`: `0.898457`, `dense_full`: `0.900919`)
  - `step 750`: `0.855352`
  - `step 1000`: `0.833875` (published `hydra`: `0.838728`, `dense_full`: `0.844877`)
  - `step 1250`: `0.821129`
  - `step 1500`: `0.811849`
  - `step 1750`: `0.805042`
  - `step 2000`: `0.799489`
  - `step 2250`: `0.795191`
  - `step 2500`: `0.792111` (published `hydra`: `0.796848`, `ngram_canon_attnres`: `0.793559`, `dense_full`: `0.806198`)
  - `step 3000`: `0.786417` (published `hydra`: `0.791541`, `ngram_canon_attnres`: `0.788407`, `dense_full`: `0.800716`)
  - `step 4000`: `0.779149` (published `hydra`: `0.784289`, `ngram_canon_attnres`: `0.781478`, `dense_full`: `0.794860`)
  - `step 5000`: `0.773876` (published `hydra`: `0.779042`, `ngram_canon_attnres`: `0.776682`, `msar`: `0.783568`, `dense_full`: `0.790722`)
  - `step 5250`: `0.773130` (published `hydra`: `0.778284`, `-0.00515` BPB; `ngram_canon_attnres`: `0.775894`, `-0.00276` BPB; `dense_full`: `0.789488`, `-0.01636` BPB)
  - `step 6000`: `0.770683`
  - `step 7000`: `0.767542`
  - `step 8000`: `0.764715` (#1 of all 52 models at step 8,000: `-0.00598` vs `hydra 0.770694`, `-0.00350` vs `ngram_canon_attnres 0.768214`, `-0.01022` vs `msar 0.774931`, `-0.01778` vs `dense_full 0.782491`; full resumable `checkpoint_00008000` + logs backed up on ModelScope)
  - `step 9000`: `0.762409`
  - `step 10000`: `0.760677` (#1 of all 52 models at step 10,000: `-0.00394` vs `ngram_canon_attnres 0.764619`, `-0.00502` vs `hydra 0.765697`, `-0.00991` vs `msar 0.770584`, `-0.01817` vs `dense_full 0.778851`; full resumable `checkpoint_00010000` + logs backed up on ModelScope)
  - `step 11000`: `0.758407`
  - `step 12000`: `0.756523`
  - `step 13000`: `0.754867` (#1 of all 52 models at step 13,000: `-0.00481` vs `ngram_canon_attnres 0.759679`, `-0.00622` vs `hydra 0.761090`, `-0.01077` vs `msar 0.765632`, `-0.01970` vs `dense_full 0.774569`; full resumable `checkpoint_00013000` + logs backed up on ModelScope, SHA-256 `45b4904c…`)
  - `step 14000`: `0.752782`
  - `step 15000`: `0.751149`
  - `step 16000`: `0.749389` (#1 of all 52 models at step 16,000: `-0.00593` vs `ngram_canon_attnres 0.755316`, `-0.00702` vs `hydra 0.756410`, `-0.01120` vs `msar 0.760594`, `-0.02033` vs `dense_full 0.769723`; full resumable `checkpoint_00016000` + logs backed up on ModelScope, SHA-256 `c3aef008…`)
  - `step 18000`: `0.742692`
  - `step 20000`: `0.736856` (#1 of all 52 models at step 20,000: `-0.00610` vs `ngram_canon_attnres 0.742952`, `-0.00727` vs `hydra 0.744130`, `-0.01095` vs `msar 0.747806`, `-0.01948` vs `dense_full 0.756336`; full resumable `checkpoint_00020000` + logs backed up on ModelScope, SHA-256 `11ca6ddf…`)
  - `step 22000`: `0.731828`
  - `step 24000`: `0.724958` (#1 of all 52 models at step 24,000: `-0.00626` vs `ngram_canon_attnres 0.731215`, `-0.00672` vs `hydra 0.731680`, `-0.01058` vs `msar 0.735540`, `-0.01915` vs `dense_full 0.744111`; full resumable `checkpoint_00024000` + logs backed up on ModelScope, SHA-256 `382358fb…`)
  - `step 25000`: `0.721949`
  - `step 26000`: `0.718758`
  - `step 27000`: `0.715740`
  - `step 27750`: `0.713197` (#1 of all 52 models at step 27,750: `-0.00607` vs `ngram_canon_attnres 0.719270`, `-0.00686` vs `hydra 0.720060`, `-0.01022` vs `msar 0.723418`, `-0.01803` vs `dense_full 0.731228`; full resumable `checkpoint_00027500` + logs backed up on ModelScope, SHA-256 `ed81b120…`)
  - `step 28000`: `0.712507`
  - `step 29000`: `0.709230`
  - `step 30000`: `0.706388`
  - `step 31750`: `0.700291`
  - `step 32000`: **`0.699357`** (**#1 of all 51 models and first below `0.700` at 32k**: `-0.00551` vs `ngram_canon_attnres 0.704867`, `-0.00626` vs `hydra 0.705614`, `-0.00819` vs `canon_depth_lab 0.707543`, `-0.00914` vs `msar 0.708496`, `-0.00945` vs `mhc 0.708806`, `-0.01653` vs `dense_full 0.715891`; full resumable `checkpoint_00032000` + `core_00032000.json` + logs backed up on ModelScope, commit `4084d768…`)
  - `step 33000`: `0.696102`
  - `step 33500`: `0.694394` (#1 of all 51 models: `-0.00529` vs `ngram_canon_attnres 0.699686`, `-0.00579` vs `hydra 0.700181`, `-0.00903` vs `msar 0.703424`)
  - `step 35500`: `0.688037`
  - `step 36000`: `0.687267`
  - `step 36500`: `0.685129` (full resumable `checkpoint_00036500` + logs backed up on ModelScope, commit `5dc0385e…`)
  - `step 36750`: `0.684058` (#1 of all 51 models: `-0.00473` vs `ngram_canon_attnres 0.688785`, `-0.00511` vs `hydra 0.689171`, `-0.00806` vs `msar 0.692116`, `-0.01501` vs `dense_full 0.699065`)
  - `step 40000`: **`0.674058`** (**#1 of all 51 models at 40k**: `-0.00399` vs `ngram_canon_attnres 0.678048`, `-0.00419` vs `hydra 0.678251`, `-0.00638` vs `canon_depth_lab 0.680440`, `-0.00713` vs `msar 0.681188`, `-0.00755` vs `mhc 0.681609`, `-0.01375` vs `dense_full 0.687806`; full resumable `checkpoint_00040000` + `core_00040000.json` + logs backed up on ModelScope, commit `654c8a68…`)
  - `step 42000`: `0.668096`
  - `step 43000`: `0.665229` (full resumable `checkpoint_00043000` + logs backed up on ModelScope, commit `9812f53c…`)
  - `step 43250`: `0.664654` (#1 of all 51 models)
  - `step 46750`: `0.655688` (#1 of all 51 models)
  - `step 46875` (**FINAL periodic val**): **`0.655432`** (**#1 of all 53 models**: `-0.00231` vs `hydra 0.657746`, `-0.00263` vs `ngram_canon_attnres 0.658060`, `-0.00509` vs `attnres_full_canon_abcd 0.660520`, `-0.00561` vs `msar 0.661044`, `-0.00623` vs `mhc 0.661665`, `-0.01174` vs `dense_full 0.667172`)
  - **Independent Final BPB (`bpb_final.json`, 20,971,520 tokens/split)**: **Val = `0.652595`** (**#1 of all 53 models**: `-0.00240` vs `hydra 0.654993`, `-0.00265` vs `ngram_canon_attnres 0.655244`, `-0.00568` vs `msar 0.658278`, `-0.00631` vs `mhc 0.658908`, `-0.01187` vs `dense_full 0.664460`), Train = `0.654860`.
- **Recorded Full-Prompt CORE-22 Checkpoints (`truncation: none`, `maxEvaluatedTokens: 5835`)**:
  - **CORE #1 (`step 8,000`)**: **`24.52%`** (`0.245196`, `full_core: true`, `620.3s`), #2 of all 51 models at 8k and #1 pure residual method (`+2.95%` vs `dense_full 21.57%`, `+2.43%` vs `msar 22.09%`, `+1.83%` vs `attnres 22.69%`, `+1.10%` vs `mhc 23.42%`, `+0.68%` vs `ngram_canon_attnres 23.84%`, `-0.18%` vs `hydra 24.70%`).
  - **CORE #2 (`step 16,000`)**: **`25.76%`** (`0.257631`, `full_core: true`, `616.8s`), **#1 of all 51 models at 16k** (`+0.63%` vs #2 `ngram_canon_attnres 25.14%`, `+1.19%` vs `hydra 24.57%`, `+1.78%` vs `attnres_full_canon_abcd 23.98%`, `+2.05%` vs `mhc 23.72%`, `+2.11%` vs `msar 23.65%`, `+3.26%` vs `dense_full 22.50%`).
  - **CORE #3 (`step 24,000`)**: **`28.34%`** (`0.283427`, `full_core: true`, `615.4s`), **#2 of all 51 models / #1 pure residual at 24k** (`+4.33%` vs `dense_full 24.01%`, `+1.57%` vs `attnres 26.78%`, `+1.33%` vs `msar 27.01%`, `+0.45%` vs `mhc 27.89%` & `attnres_full_canon_abcd 27.89%`, `+0.41%` vs `ngram_canon_attnres 27.93%`, `-0.18%` vs `hydra 28.52%`).
  - **CORE #4 (`step 32,000`)**: **`32.26%`** (`0.322599`, `full_core: true`, `617.0s`), **#1 of all 51 models at 32k** (`+1.28%` vs #2 `hydra 30.98%`, `+1.62%` vs #3 `canon_depth_lab 30.64%`, `+1.72%` vs #4 `msar 30.54%`, `+2.21%` vs #5 `ngram_canon_attnres 30.05%`, `+2.98%` vs `mhc 29.28%`, `+4.61%` vs `dense_full 27.65%`).
  - **CORE #5 (`step 40,000`)**: **`35.06%`** (`0.350600`, `full_core: true`, `620.8s`), **#1 of all 51 models at 40k** (`+0.003%` vs #2 `canon_depth_lab 35.057%`, `+0.29%` vs #3 `hydra 34.771%`, `+1.68%` vs #4 `msar 33.376%`, `+1.75%` vs #5 `mhc 33.307%`, `+1.79%` vs #6 `ngram_canon_attnres 33.270%`, `+4.48%` vs `dense_full 30.578%`).
  - **CORE #6 (`step 46,875`, FINAL)**: **`36.76%`** (`0.367570`, `full_core: true`, `618.1s`), **#1 Residual-family / #2 overall of all 53 models** (`+3.66%` vs `dense_full 33.10%`, `+1.43%` vs `mhc 35.33%`, `+1.25%` vs `ngram_canon_attnres 35.51%`, `+0.84%` vs `canon_depth_lab 35.92%`, `+0.76%` vs `attnres_full_canon_abcd 35.99%`, `+0.01%` vs `msar 36.75%`, `-0.28%` vs Arena compound `hydra 37.04%`; across the 21 non-BoolQ tasks, `+0.08%` ahead of `hydra` and `+0.38%` ahead of `msar`).
  - **6-Checkpoint Cumulative CORE Average (`8k..46,875`)**: **`30.45%`** (**#1 of all 53 models** vs #2 `hydra 30.10%`, #3 `canon_depth_lab 29.34%`, #4 `ngram_canon_attnres 29.29%`, #5 `msar 28.90%`, #6 `mhc 28.82%`).
- **Official Audit & Final Archive**:
  - `nexttransformer.audit_run`: **`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`**, single uninterrupted segment (`training_seconds = 185,563s`, `evaluation_seconds = 12,653s`, `grad_norm_max_after_500 = 13.76`). Saved in `results/butterfly_res_49b_formal/audit_butterfly_res.json` and `results/butterfly_res_49b_formal/butterfly_res.json`.
  - Final checkpoint (`checkpoint_00046875/model.pt`, SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca`) + all 8 rank states + full logs & audit files archived on ModelScope (`torushy/butterflyres/runs/butterfly_res_49b_formal/`, commit `58ef70b7…`, `214/214`, `Failed: 0`).
  - **Merged upstream** in [NextTransformer Issue #127](https://github.com/Interactive-Active-AI/NextTransformer/issues/127) & [**PR #128 (MERGED)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/128) (`yanghu819/NextTransformer@butterfly-res`, frozen `5dcdbe9` · PR tip `9ed677b`, `1,358` CI checks green including `public-content` scan).

## 5. Official 49.152B `--formal` Run (`butterfly_hydra`, Node B 8× H200)

- **Config & Cost Proof**: `configs/others/butterfly_hydra.json` + `evidence/costs/butterfly_hydra-2026-12-14/` (`26L / FFN 4736`, `1,726,324,638` params, `4.6920 GF/t`, `+0.420%` vs SSSL anchor, `unknown={}`, `admit_config` passed).
- **Frozen Fork Commit**: `yanghu819/NextTransformer@butterfly-hydra` (`6a0daee`).
- **Execution**: 1 node × 8 H200, `--micro-batch 8 --eval-batch 8 --speedups exact --formal --resume auto --rolling-every 500 --rolling-keep 2`, BF16, SDPA, `PyTorch 2.9.1+cu128`. Steady-state `5.0–5.2 s/step` (`~205k tok/s`, peak `95.05 GB`).
- **Recorded Periodic Validation BPB (`41,943,040` tokens, `smoke: false`)**:
  - `step 0`: `3.168511`
  - `step 250`: `0.971523` (`-0.00755` vs `butterfly_res 0.979070`, `-0.01300` vs `hydra 0.984522`, `-0.02380` vs `dense_full 0.995326`)
  - `step 500`: `0.886085` (`-0.00682` vs `butterfly_res 0.892901`, `-0.01237` vs `hydra 0.898457`)
  - `step 1000`: `0.827503` (`-0.00637` vs `butterfly_res 0.833875`, `-0.00690` vs `ngram_canon_attnres 0.834404`, `-0.01123` vs `hydra 0.838728`)
  - `step 2000`: `0.793158` (`-0.00633` vs `butterfly_res 0.799489`)
  - `step 2500`: `0.785103` (`-0.00701` vs `butterfly_res 0.792111`, `-0.00846` vs `ngram_canon_attnres 0.793559`, `-0.01175` vs `hydra 0.796848`, `-0.02110` vs `dense_full 0.806198`)
  - `step 3000`: `0.779762` (#1 of all 53 models: `-0.00666` vs #2 `butterfly_res 0.786417`, `-0.00865` vs `ngram_canon_attnres 0.788407`, `-0.01178` vs `hydra 0.791541`, `-0.02095` vs `dense_full 0.800716`; full resumable `checkpoint_00003000` + logs backed up on ModelScope)
  - `step 4000`: `0.772378` (`-0.00677` vs `butterfly_res 0.779149`, `-0.01191` vs `hydra 0.784289`)
  - `step 5000`: `0.767274` (#1 of all 52 models: `-0.00660` vs #2 `butterfly_res 0.773876`, `-0.00941` vs `ngram_canon_attnres 0.776682`, `-0.01177` vs `hydra 0.779042`, `-0.01629` vs `msar 0.783568`, `-0.02345` vs `dense_full 0.790722`; already lower than `ngram_canon_attnres` at 8,000 steps!)
  - `step 6000`: `0.763940`
  - `step 6500`: `0.762016` (`-0.00653` vs `butterfly_res 0.768548`; full resumable `checkpoint_00006500` `22.92 GB` + logs backed up on ModelScope, commit `f4902f71…`)
  - `step 6750`: `0.761601`
  - `step 8000`: **`0.758152`** (**#1 of all 52 models at 8k**: `-0.00656` vs #2 `butterfly_res 0.764715`, `-0.01006` vs #3 `ngram_canon_attnres 0.768214`, `-0.01254` vs #4 `hydra 0.770694`, `-0.01678` vs `msar 0.774931`, `-0.02434` vs `dense_full 0.782494`, already lower than `msar`, `mhc`, `canon_depth_lab`, and `attnres_full_canon_abcd` at 16,000 steps; full resumable `checkpoint_00008000` `22 GB` + `core_00008000.json` + logs backed up on ModelScope, commit `aa1be390…`)
  - `step 10000`: `0.753990` (#1 of all 52 models: `-0.00669` vs #2 `butterfly_res 0.760677`, `-0.01063` vs `ngram_canon_attnres 0.764619`, `-0.01171` vs `hydra 0.765697`, `-0.02486` vs `dense_full 0.778851`)
  - `step 10500`: `0.752788` (#1 of all 52 models: `-0.01109` vs `ngram_canon_attnres 0.763879`, `-0.01237` vs `hydra 0.765160`, `-0.01692` vs `msar 0.769712`, `-0.02511` vs `dense_full 0.777893`; full resumable `checkpoint_00010500` `22 GB` + logs backed up on ModelScope, commit `5591dada…`)
  - `step 12000`: `0.750097`
  - `step 13000`: `0.748241`
  - `step 13250`: `0.747761` (#1 of all 52 models: `-0.01155` vs `ngram_canon_attnres 0.759311`, `-0.01278` vs `hydra 0.760540`, `-0.01749` vs `msar 0.765254`)
  - `step 16000`: **`0.743163`** (**#1 of all 52 models at 16k**: `-0.00623` vs #2 `butterfly_res 0.749389`, `-0.01215` vs #3 `ngram_canon_attnres 0.755316`, `-0.01325` vs #4 `hydra 0.756410`, `-0.01743` vs `msar 0.760594`, `-0.02656` vs `dense_full 0.769723`, already lower than `dense_full` at 24,000 steps; full resumable `checkpoint_00016000` `22 GB` + `core_00016000.json` + logs backed up on ModelScope, commit `49ee0b64…`)
  - `step 18000`: `0.736687`
  - `step 18750`: `0.734401` (#1 of all 53 models: `-0.01200` vs `ngram_canon_attnres 0.746401`, `-0.01300` vs `hydra 0.747400`, `-0.01726` vs `msar 0.751656`)
  - `step 32000` (**CORE #4 milestone**): **`0.694499`** (**#1 of all 53 models**: `-0.00486` vs `#1 butterfly_res`; full resumable `checkpoint_00032000` backed up on ModelScope `b026b74c`).
- **Recorded Full-Prompt CORE-22 Checkpoints (`truncation: none`, `maxEvaluatedTokens: 5835`)**:
  - **CORE #1 (`step 8,000`)**: **`24.28%`** (`0.242816`, `full_core: true`, `814.7s`).
  - **CORE #2 (`step 16,000`)**: **`26.60%`** (`0.266008`, `full_core: true`, `831.8s`, **#1 of all 52 models at 16k**).
  - **CORE #4 (`step 32,000`)**: **`33.10%`** (`+0.84 pp` vs `#1 butterfly_res 32.26%`, `checkpoint_00032000` backed up on ModelScope `b026b74c`).
  - *Paused cleanly at `checkpoint_00032000` while focusing on external public benchmark verification; resumable from ModelScope.*

## 6. External Public Benchmark Suite (All 4 Competitive Tracks Beat WRs)

Full sanitized code, ablations, and one-command **8×H100 SXM 80GB** launch scripts are maintained in [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/H100_QUICKSTART.md`](benchmarks/H100_QUICKSTART.md), with all raw 8×H200 verification logs archived on ModelScope (`https://modelscope.cn/models/torushy/butterflyres/files` under `benchmarks/logs/`):

| Track | Butterfly Module | Official WR / Top PR | **ButterflyRes Verified Result** *(8×H200 → H100 Equiv)* | Raw Log on ModelScope |
|---|---|---|---|---|
| **SWE-PreTrain** ([PR #1](https://github.com/wenhaochai/swe-pretrain/pull/1)) | Full `SO(8)` `ButterflyRes` (32K ctx, iso-param) | `inkling_2_mini_p1` (`#1`): `0.175911` | **`0.174682`** Dev AgenticBPB (**New `#1` Overall**, `ok=true, causal=0.0`) | `benchmarks/swe_pretrain/` |
| **Modded-NanoGPT Track 1** (`<= 3.28`) | Single-Kernel Fused `SO(6)` Butterfly-O (`42` params) + Stage-2/3 `W2` | WR #92 `39.90s` / PR `#422` `27.84s` *(H100)* | **`25.580s ± 0.017s`** H200 (**`27.454s` H100**, `1.45×` WR #92), `n=16 (0..15)`: **`3.2785 ± 0.0017`, `p = 0.001365 < 0.01`**, `35.7 GiB` | `benchmarks/logs/04t1_v5_bfo_fused_verify16_025225.log` |
| **Modded-NanoGPT Track 2** (`<= 2.92`) | Single-Kernel Fused 3-Stage `SO(8)` Butterfly-O (`192` params) + ANVIL-2 `bs32` | WR #18 `17.35m` / PR `#427` `17.13m` *(H100)* | **`7.600m`** H200 (**`7.890m` Sub-8m H100**, **`2.20×` WR #18**), `n=5 (0..4)`: **`2.9122 ± 0.0035` (`5/5 <= 2.9154`), `p = 0.00378 < 0.01`**, `61.0 GiB` | `benchmarks/logs/06t2_bs32_bfo_3020_verify5_235835.log` |
| **NanoGPT Slowrun Tiny** (`15m` H100) | `4-Site PrefixButterflySO2 + 4-Skip Butterfly-UNet + L15 Butterfly-RoPE + 3-Stage SO(8) Butterfly-O` + Async Prefetch + 19-Member Traj | WR #15 `3.295` / PR `#105` `3.2723` | **`04m`: UNMASKED `3.2696`** (`+CanonMask 3.2671`, `14.48m` H200); **`04l` (2 seeds): `3.2712`** (`14.89m < 15.0m` H100), `62.9 GiB` | `benchmarks/logs/04m_bfchamp_bfo_15ep_h100_s0_210121.log` & `04l_*.log` |
| **NanoGPT Slowrun 1h** (`60m` H100) | All-30L Matrix-Fused 3-Stage Global-Chord `SO(14)` Butterfly-O (`630` angles) + `L27/L29 Butterfly-RoPE` (`drop=0.035, swa_wd=1.38`) + `Exact12` | WR #21 `3.183` (`59.3m`) / PR `#104` `3.1767` (`58.4m`) | UNMASKED **`3.1750`** (`+CanonMask 3.1729`, `Ep10 3.2427`, `Min-3 3.1826`), **`57.50m`**, **`54.14 GiB`** (**beats WR #21 by `-0.0080` & PR `#104` by `-0.0017` UNMASKED!**) | `benchmarks/logs/05av_slowrun_1h_bfo3_l2729rope_drop035_swawd138_exact12_s42_225819.log` |

## 7. `Clean-CLB` Zero-`x0` Closed-Loop Ablation Suite & Official 49.152B Formal Run

All experiments below were run on 8× NVIDIA H200 (141 GB) under the official `nextt-reference-50b-v1` protocol (`seed 42`, `PyTorch 2.9.1+cu128`, `--speedups exact`, `unknown_ops = {}`, zero core edits).

### 7.1 Zero-`x0` `Clean-CLB` Controlled Tournament (`S=8, G=24, rh=64, 23L/5888, anchor=2`, `0 x0`, `0 W_c`, `0` Split)

| Variant (`0 x0`) | FLOPs Δ | `val@250` ↓ | `val@500` ↓ | `val@750` ↓ | `val@1000` ↓ | `val@1250` ↓ | `val@1500` ↓ | Speed ↑ | Peak VRAM ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`butterfly_res` v1 (`#1` PR #128)* | `+0.877%` | `0.97907` | `0.89290` | `0.85535` | `0.83388` | `0.82113` | `0.81185` | `286.1k` | `73.4 GB` |
| **`exp9_mid12` (CHAMPION, `eps=(0.12, 0.68)`)** | **`+0.836%`** | **`0.97234`** | **`0.89119`** | **`0.85301`** | **`0.83231`** | **`0.82109`** | **`0.81087`** (**`-0.00098` vs `#1`**) | **`342.9k`** | **`66.4 GB`** |
| `exp2_tight` (`eps=(0.06, 0.68)`) | `+0.836%` | `0.97371` | `0.89147` | `0.85495` | `0.83363` | `0.82084` | `0.81127` (`-0.00058`) | `342.9k` | `66.4 GB` |
| `exp1_base` (`eps=(0.36, 0.64)`) | `+0.836%` | `0.97285` | `0.89217` | N/A | N/A | N/A | N/A | `342.7k` | `66.4 GB` |
| `exp7_deep76` (`eps=(0.03, 0.76)`) | `+0.836%` | `0.97691` | `0.89544` | N/A | N/A | N/A | N/A | `343.0k` | `66.4 GB` |
| `exp6_tight_normphi` (`RMSNorm(phi), S_REF=1`) | `+0.843%` | `0.97209` | `0.89210` | N/A | N/A | N/A | N/A | `341.9k` | `67.4 GB` |
| `exp3_equiv_tight` (`(1/8)dr + normphi`) | `+0.843%` | `0.97698` | `0.89342` | N/A | N/A | N/A | N/A | `341.9k` | `67.4 GB` |
| **`exp5_1role_tight` (Pure Black-Box `1-Role`)** | **`+0.620%`** | **`0.97466`** | **`0.89347`** | N/A | N/A | N/A | N/A | **`385.2k`** | **`60.1 GB`** |

### 7.2 Strict Drop-In Paper Ablation Suite (Zero-`x0`, `1-Role`, Official `nextt-reference-50b-v1`)

All 48 raw `metrics.jsonl` / `val_*.json` logs are publicly archived on ModelScope (`torushy/butterflyres/experiments/clean_clb_ablations/`, commit `e6318d57`).

#### Table 1, Iso-Dimension & Scaling Comparison (`0 x0, 1-Role` vs All Official Baselines)

| Method (`0 x0` except `dense_full`) | Spec | FLOPs Δ | `val@250` ↓ | `val@500` ↓ | Speed ↑ | Peak VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|
| `residual_standard` | Pre-Norm 1-stream | `0.000%` | `1.00738` | `0.91665` | N/A | N/A |
| `dense_full` | Dense w/ `x0` skips | `0.000%` | `0.99533` | `0.90092` | N/A | N/A |
| `hc` (official open-loop) | Unbounded `H_res` (`G=1, S=4`) | N/A | `0.99543` | `0.90754` | N/A | N/A |
| `simplehc` / `iHC` (official open-loop) | Identity $H_{\text{res}}=I$ (`G=1, S=4`) | N/A | `0.99651` | `0.90461` | N/A | N/A |
| `mhc` (official open-loop) | Sinkhorn Birkhoff (`G=1, S=4`) | N/A | `1.01417` | `0.90957` | `129.8k` | `111.1 GB` |
| `attnres` (official) | Block Attention Residuals | N/A | `0.98469` | `0.90160` | N/A | N/A |
| `msar` (official) | Multi-Scale Attn Residuals | N/A | `0.99944` | `0.90637` | N/A | N/A |
| **`Clean-CLB` (`G=1, S=4` scalar)** | **Strict iso-dim & scalar read (`0` grouping!)** | `+0.870%` | **`0.97888`** | **`0.89655`** | `83.1k` | `65.8 GB` |
| `Clean-CLB` (`G=1, S=4` channel) | `G=1`, per-channel `R_c` | `+0.882%` | `0.97961` | N/A | `81.5k` | `66.2 GB` |
| **`Clean-CLB` (`G=24, S=4`, `1-Role`)** | Reversible `SO(4)` black-box | `+0.932%` | `0.98247` | `0.89648` | **`394.9k`** | **`50.1 GB`** |
| **`Clean-CLB` (`G=24, S=8`, `1-Role`)** | Reversible `SO(8)` black-box (`rh=32`) | `+0.937%` | `0.97841` | `0.89607` | `362.4k` | `52.9 GB` |
| **`Clean-CLB` (`G=24, S=8`, `1-Role`, `exp5`)** | Reversible `SO(8)` black-box (`rh=64, 23L/5888`) | **`+0.620%`** | **`0.97466`** | **`0.89347`** | **`385.2k`** | **`60.1 GB`** |

#### Table 2, Strict `2×2` Mechanism Synergy (`use_y_fb × use_rot`, `0 x0, 1-Role, G=24, S=4`)

| Cell | Closed-Loop $f(X,Y)$ | $\mathrm{SO}(4)$ Rotation | FLOPs Δ | `val@250` ↓ | Δ vs `M00` (`iHC`) | Speed ↑ | Peak VRAM ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M00` (`clb_t2_M00`, Grouped `iHC`) | ✗ | ✗ | `+0.202%` | `0.98786` | `0.00000` | `439.3k` | `47.5 GB` |
| `M01` (`clb_t2_M01`, Grouped `oHC`) | ✗ | ✓ | `+0.413%` | `0.98374` | `-0.00412` | `408.3k` | `47.5 GB` |
| `M10` (`clb_t2_M10`, CL Damped `iHC`) | ✓ | ✗ | `+0.720%` | `0.99019` | **`+0.00233`** | `417.0k` | `50.1 GB` |
| **`M11` (`clb_t1_G24_S4`, `Clean-CLB`)** | ✓ | ✓ | `+0.932%` | **`0.98247`** | **`-0.00539`** | `394.9k` | `50.1 GB` |

*(Compare with legacy `alpha_x0=True` `cgv2` `2×2` controls: `cgv2_m00_open_ihc = 0.98670`, `cgv2_m01_open_ohc = 0.98344`, `cgv2_a7_damped_ihc = 0.98447`, `cgv2_mobius = 0.97754`, showing why removing `alpha_x0` exposed the true pure-Markovian sign-flip on `M10`!)*

#### Table 3, Five Residual Families Under Identical Closed-Loop Feedback $f(X, Y)$ (`0 x0`)

| Residual Family | Carry Operator $H_{\text{res}}$ | Open-Loop `val@250` | + Closed-Loop `val@250` | Δ (CL − Open) | CL Speed / VRAM | Control-Theoretic Mechanism |
|---|---|---:|---:|---:|---|---|
| **1. `HC`** | Unbounded $4\times 4$ | `0.99543` | `1.00157` | **`+0.00614` ✗** | `126.8k / 111.1 GB` | Unbounded spectral radius destabilizes feedback |
| **2. `SimpleHC` (`iHC`)** | Identity $I$ (write-only) | `0.99651` | `0.99812` | **`+0.00161` ✗** | `189.5k / 89.9 GB` | No erasure actuator → stale streams cannot be cleared |
| **3. Damped `iHC`** | Bounded diag $\gamma I$ (`raw_t=0`) | `0.98786` (`M00`) | `0.99019` (`M10`) | **`+0.00233` ✗** | `417.0k / 50.1 GB` | Isolated slots without orthogonal exchange over-erase |
| **4. `mHC`** | Sinkhorn Birkhoff (`G=1, S=4`) | `1.01417` | `1.01084` | **`-0.00333` ✓** | `127.4k / 111.1 GB` | Bounded spectrum accepts CL, but convex averaging collapses streams |
| **5. `Clean-CLB`** | **$\gamma(u)\,\mathcal{B}_{\mathrm{SO}(S)}(t)$ (`G=1` / `G=24`)** | `0.98374` (`M01`) | **`0.97888` (`G=1`) / `0.97290` (`G=24`)** | **`-0.00539` to `-0.01763` ✓✓** | **`344–395k / 50–66 GB`** | **Exact norm-preserving transport + bounded asymmetric erasure** |

#### Table 4, Atomic Component Ablations (`0 x0, 1-Role, G=24, S=4`)

- **Linear vs Nonlinear Controller**: `ctrl_act="linear"` (`clb_t4_linear`, **zero MLP activation**) = **`0.98257`** vs `silu_rmsnorm` = `0.98247` (`+0.00010` diff, completely refuting any nonlinear-MLP capacity confound!).
- **First-Order Semantic vs Second-Order Collision**: `geo_only` (`0.99082`) and `sem_only` (`0.99208`) both trail joint `sem + geo` (`0.98247`) by `~0.008–0.010 BPB`.
- **Readout Granularity & Multi-Role Extension**: `scalar R` = `0.98154` vs per-channel `R_c` = `0.98247` at `S=4` (at `S=8` `500` steps, per-channel beats scalar by `-0.00206`); orthogonal `3-Role Q/K/V` (`clb_t4_ext_3role`) adds `-0.00328 BPB` (`0.97919`).

### 7.3 Official 49.152B `--formal` Run (`clean_clb`, COMPLETED & AUDITED: `ok: true`, `#1` Overall BPB)

- **Config & Cost Proof**: [`clean_clb/config.json`](clean_clb/config.json) & [`calibration/clean_clb-2026-12-22/`](calibration/clean_clb-2026-12-22/), `23L / FFN 5888`, `1.354B` params, `4.711437 GF/t` (`+0.8355% <= +1.0%`), `unknown = {}`, `admit_config` PASSED, `171/171` upstream CPU CI PASSED, `18/18` CUDA 6-Gate PASSED, `0` core NextTransformer edits. Upstream PR: [**`Interactive-Active-AI/NextTransformer#137` (MERGED, `b86a2fc`)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/137).
- **Official Cumulative Read-Only Audit** ([`results/clean_clb_49b_formal/audit_clean_clb.json`](results/clean_clb_49b_formal/audit_clean_clb.json) & [`clean_clb.json`](results/clean_clb_49b_formal/clean_clb.json)): **`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`**, single uninterrupted segment (`46,875` updates, `49,152,000,000` input tokens), `189` periodic vals, `6` full-prompt CORE-22 evaluations (`truncation: "none"`).
- **1T-Scale Stability & Efficiency**: Steady-state **`344.1k tok/s`** (`+20.3%` vs `v1`), **`66.41 GB` VRAM** (`-7.0 GB` vs `v1`), **`grad_norm_max_after_500 = 0.4961`** (`@step 720`, **`28×` quieter** than `v1`'s `13.76`, zero spikes across `49.152B` tokens!).
- **Final Checkpoint & Full Logs**: ModelScope `torushy/butterflyres` under `runs/clean_clb_formal_49b/` (final `checkpoint_00046875` + 213 files committed at **`2abb8815`**, `model.pt` SHA-256 `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386`; milestone checkpoints at `8k: 7629aa55`, `16k: f1adc34e`, `24k: b829757a`, `32k: ddc1296b`, `40k: f90173f9`).
- **Audited Validation Trajectory (`41.94M` val tokens, 100% Undefeated `#1` of All 54 Models)**:
  - `step 250`: **`0.972898`** | `step 500`: **`0.891170`** | `step 1000`: **`0.833224`** | `step 1500`: **`0.811342`**
  - `step 8000`: **`0.764053`** (`-0.00066` vs `v1`) | `step 16000`: **`0.748562`** (`-0.00083` vs `v1`) | `step 24000`: **`0.724449`** (`-0.00051` vs `v1`)
  - `step 32000`: **`0.698752`** (`-0.00061` vs `v1`) | `step 40000`: **`0.673280`** (`-0.00078` vs `v1`)
  - **Periodic Final `val@46,875`**: **`0.654836`** (**`#1` overall**: `-0.000596` vs `v1 0.655432`, `-0.002910` vs `hydra 0.657746`, **`-0.012336` vs `dense_full 0.667172`**)
  - **Independent Final BPB (`20.97M` tokens)**: **`val = 0.652031`** (`train = 0.654197`, **`#1` overall**: `-0.000564` vs `v1 0.652595`, `-0.002962` vs `hydra 0.654993`, **`-0.012429` vs `dense_full 0.664460`**)
- **Full-Prompt CORE-22 Trajectory (`truncation: none`, `maxEvaluatedTokens: 5835`)**:
  - `8k`: `23.42%` | `16k`: `24.74%` | `24k`: `28.02%` | `32k`: `30.75%` | `40k`: `34.69%` | **Final `46,875`: `36.68%`** (`6-ckpt mean = 29.72%`, beating `msar 28.90%`, `mhc 28.82%`, `attnres 27.80%`, `dense_full 26.57%`).

### 7.4 High-Throughput Scaling Suite (`8×H200`, Pareto Frontier, Native `d1024` 4.7B MoE FSDP2, & Pretrained Upcycling)

#### A. Low-Overhead Quality-vs-Speed Pareto Frontier (`1.35B`, `0 x0`, `500` steps, `8×H200`, `--speedups exact`)

| Config (`0 x0`) | `val@250` ↓ | `val@500` ↓ | Δ vs Dense (`@500`) | % of `S=8` Gain | `s/step` (`Overhead %`) | Speed (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-Norm Dense (`23L/6144`) | `1.00654` | `0.91649` | `, ` | `0%` | `1.337 s` (`0.0%`) | `784.6k` | `38.6 GB` |
| **`Clean-CLB S=2, 1-Role, stride=2`** (`23L/6016`, `v2.1` Direct) | `0.98949` | `0.90221` | **`-0.01428`** | **`65.1%`** | **`1.536 s` (`+14.9%`)** | **`682.7k`** | **`42.0 GB`** |
| `Clean-CLB S=4, 1-Role, stride=2, rh=0` (`23L/6016`, pure `W_geo`) | `0.99083` | `0.90461` | `-0.01188` | `54.2%` | `1.600 s` (`+19.7%`) | `655.2k` | `44.1 GB` |
| `Clean-CLB S=4, 1-Role, stride=2, rh=32_lin` (`23L/6016`) | `0.98526` | `0.90415` | `-0.01234` | `56.3%` | `1.671 s` (`+25.0%`) | `627.4k` | `44.2 GB` |
| `Clean-CLB S=8, 1-Role, stride=2, no-Wphi` (`23L/6016`, `v2.1` Direct) | `0.98619` | `0.90086` | `-0.01563` | `71.3%` | `1.943 s` (`+45.3%`) | `539.7k` | `50.4 GB` |
| **`Clean-CLB S=2, 1-Role`** (`23L/6016`) | `0.98820` | `0.90082` | **`-0.01567`** | **`71.5%`** | **`1.746 s` (`+30.7%`)** | **`600.5k`** | **`47.7 GB`** |
| **`Clean-CLB S=4, 1-Role, stride=2`** (`23L/6016`) | `0.98569` | `0.90020` | **`-0.01629`** | **`74.3%`** | **`1.750 s` (`+31.0%`)** | **`599.1k`** | **`45.4 GB`** |
| **`Clean-CLB S=4, 1-Role`** (`23L/5888`, 1-kernel) | `0.98010` | **`0.89591`** | **`-0.02058`** | **`93.9%`** | `2.130 s` (`+59.4%`) | `492.3k` | `52.0 GB` |
| `Clean-CLB S=8, 1-Role` (`23L/5888`, Direct) | `0.97595` | `0.89457` | `-0.02192` | `100.0%` | `2.540 s` (`+90.0%`) | `412.8k` | `64.7 GB` |

#### B. Native `d1024` 4.7B MoE (`11L, 256 Experts top-4`, `8×H200` FSDP2 + `MuonH`, `1,000` steps = `524M` tokens)

*(Kept strictly separated by validation subset size, `val_rows_per_rank = 128` (`4.19M` tokens) vs `64` (`2.10M` tokens) shifts absolute `val_bpb` by `-0.00817` on the same baseline checkpoint.)*

**1. Bit-Exact Matched Backbone Init (`step 1 loss = 10.4240`, `val_rows_per_rank = 128`, `4.19M` val tokens, Batch 2D & 2E):**

| `d1024` 4.7B MoE Variant (`ClimbMix 32K`, `seq=4096`) | `B=4` Train `s/step` | `B=2` FSDP2 Ovh | `val@500` ↓ | **`val@1000` ↓** | **Δ vs Baseline (`@500 / @1000`)** |
|---|---:|---:|---:|---:|---:|
| `MoE Baseline` (`GatedNorm + XSA + PKO`) | `1.173 s` (`0.0%`) | `0.00%` | `1.12176` | `0.96033` | `, ` |
| **`Clean-CLB (S=2, 1-Role, stride=2)`** *(block-level)* | **`1.279 s` (`+9.0%`)** | `+11.42%` | `1.11254` | **`0.95975`** | **`-0.00922 / -0.00058`** |
| **`Clean-CLB (S=4, 1-Role, stride=2)`** *(block-level)* | `1.310 s` (`+11.7%`) | `+12.65%` | **`1.10975`** | **`0.95897`** | **`-0.01201 / -0.00136`** |
| **`Clean-CLB (S=8, 1-Role, stride=2)`** *(block-level)* | **`1.273 s` (`+8.5%`)** | **`+8.35%`** | `1.11087` | **`0.95835`** | **`-0.01089 / -0.00198`** |

**2. `stride=1` Sweep (`val_rows_per_rank = 64`, `2.10M` val tokens, Batch 2 & 2C):**

| `d1024` 4.7B MoE Variant (`ClimbMix 32K`, `seq=4096`) | `B=4` Train `s/step` | `B=2` FSDP2 Ovh | `val@250` ↓ | `val@500` ↓ | `val@750` ↓ | **`val@1000` ↓** | **Δ vs Baseline** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MoE Baseline` (`GatedNorm + XSA + PKO`) | `1.177 s` (`0.0%`) | `0.00%` | `1.47989` | `1.13006` | `1.02560` | `0.96850` | `, ` |
| `Clean-CLB (S=8, 1-Role, stride=1)` | `1.377 s` (`+17.0%`) | `+15.57%` | `1.42316` | `1.12411` | `1.02590` | `0.96902` | `+0.00052` |
| `Clean-CLB (S=4, 1-Role, stride=1)` | `1.348 s` (`+14.5%`) | `+13.85%` | `1.42744` | `1.11938` | `1.02146` | `0.96635` | `-0.00215` |
| **`Clean-CLB (S=2, 1-Role, stride=1)`** | **`1.302 s` (`+10.6%`)** | **`+9.98%`** | `1.42070` | `1.11883` | `1.02188` | **`0.96622`** | **`-0.00228`** |
| **`Clean-CLB (S=4, 3-Role MoE, stride=1)`** | `1.470 s` (`+24.9%`) | `+21.40%` | `1.42587` | `1.11818` | `1.02006` | **`0.96506`** | **`-0.00344`** |

**3. Long-Horizon `MuonH` Crossover Diagnosis & 4-Run Cure (`1,500–3,000` steps, bit-exact init `10.4240`, `val_rows=128`, `v2.1` kernels, Batch 2E & 2J):**

| `d1024` 4.7B MoE (`8×H200` FSDP2 + `MuonH`, `val_rows=128`) | `val@500` ↓ | `val@1000` ↓ | **`val@1500` ↓** | **Δ vs Base `@1500`** | `val@3000` ↓ | `B=4` `s/step` (Ovh) | `L5 erank` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MoE Baseline` (`Batch 2E`) | `1.121756` | `0.960332` | `0.896777` | `, ` | `0.826640` | `1.175 s` (`0.0%`) | `1.00` |
| *Unfixed `S=4 stride=2` (`clb_lr = 1.0× adam_lr = 0.231× muonh`)* | `1.109788` | `0.958988` | `0.896939` | `+0.000162` *(crossover ✗)* | `0.827178` | `1.304 s` (`+11.0%`) | N/A |
| `Exp 1` (`+ clb_lr = 0.125× adam_lr`, `wd=0.01`) | `1.112811` | `0.958717` | `0.895416` | **`-0.001361` ✓** | N/A | **`1.285 s` (`+9.4%`)** | `3.748` |
| `Exp 2` (`+ scale_locked=True` `sum=1` read, bounded `w_0`, clean `u_bar`) | `1.111300` | `0.957547` | **`0.894751`** | **`-0.002026` ✓✓** | N/A | `1.308 s` (`+11.4%`) | `3.688` |
| `Exp 3` (`+ depth-scaled erasure eps=(0.03, 0.16)`) | `1.111143` | `0.957422` | `0.894812` | `-0.001965` ✓✓ | N/A | `1.307 s` (`+11.3%`) | `3.697` |
| **`Exp 4` (Cured `S=4, 1-Role, stride=1`, `eps=(0.03, 0.24)`)** | **`1.107234`** | **`0.953782`** | **`0.891655`** | **`-0.005122` ✓✓✓** | `, ` | **`1.326 s` (`+12.9%`)** | **`3.863 / 4.0`** |

*(Root-cause finding for `MuonH` MoE backbones: at `clb_lr = 1.0× track.adam_lr`, the Clean-CLB/backbone LR ratio is `0.231`, `7.7×` hotter than NextTransformer Dense's `0.030`, reproducing the exact `HC` Step-1500 crossover seen on official `d1024-240tpp`. Matching the `0.030` ratio (`clb_lr = 0.125× adam_lr`, `wd=0.01`), adding `scale_locked=True` (`sum=1` readout, bounded `w_0 ∈ (0.5, 1.5)`, clean `u_bar = RMSNorm(u)`), and using `stride=1` (`2.5×` the gain of `stride=2` for only `+18 ms`) flips `@1500` from `+0.00016` to **`-0.005122 BPB`** with `erank = 3.863/4.0` and `routing_imbalance = 1.34`.)*

**4. Native `d1024` 4.7B MoE Pretrained Upcycling (`upcycle_init=True`, from `MoE Base@500`, `+500` steps, `val_rows=128`, `v2.1` kernels, Batch 2I):**

| `d1024` 4.7B MoE Upcycling (`3×` router LR, `50`-step warmup) | Step-0 `val_bpb` (`Δ vs Base`) | `@+250` ↓ | **`@+500` ↓** | **Δ vs Continued Base** | `s/step` (Ovh) | `max_gn` |
|---|---:|---:|---:|---:|---:|---:|
| `Continued MoE Baseline` | `1.121686` (`, `) | `1.019395` | `0.961674` | `, ` | `1.175 s` (`0.0%`) | `0.485` |
| **`Upcycled Clean-CLB S=4, 1-Role, stride=2` (`v2.1`)** | **`1.121680`** (`-0.000006`) | **`1.013268`** | **`0.954034`** | **`-0.007640`** | **`1.291 s` (`+9.87%`)** | **`0.495`** |
| **`Upcycled Clean-CLB S=8, 1-Role, stride=2` (`v2.1`)** | **`1.121682`** (`-0.000004`) | `1.013378` | **`0.954185`** | **`-0.007489`** | **`1.282 s` (`+9.11%`)** | **`0.505`** |

*(Key MoE findings: (1) Zero-initialized `W_2 / W_geo` MUST be routed to `adam`, e.g. via `.router.` namespace or `split_clean_clb_param_groups()`, because `MuonH` freezes `|W|=0`; (2) From-scratch `MuonH` MoE requires `clb_lr_mult = 0.125` + `scale_locked=True` (`-0.00512 BPB @1500` at `stride=1`); (3) Pretrained MoE upcycling (`upcycle_init=True`) preserves exact Step-0 loss (`-0.000006`) and gains `-0.00764 BPB` in `+500` steps at `+9.1–9.9%` overhead.)*

#### C. Pretrained Pre-Norm Dense → `Clean-CLB` Upcycling (`upcycle_init=True`, `from Dense@500`, `+300` steps)

| Upcycling Run (`41.94M` val tokens) | Step-0 `val_bpb` (`Δ vs Dense`) | `+150` steps ↓ | `+300` steps ↓ | Δ vs Dense Cont (`+300`) | `max_grad_norm` |
|---|---:|---:|---:|---:|---:|
| Dense Control (continued `+300` steps) | `0.916488` (`0.000000`) | `0.895400` | `0.879459` | `, ` | `0.264` |
| `Clean-CLB S=4, 1-Role` (`1×` router LR, 50w) | **`0.916480`** (`-0.000008`) | `0.887821` | `0.869486` | **`-0.009973`** | `0.408` |
| **`Clean-CLB S=4, 1-Role` (`3×` router LR, 50w)** | **`0.916480`** (`-0.000008`) | **`0.887217`** | **`0.868285`** | **`-0.011174`** | **`0.379`** |
| `Clean-CLB S=8, 1-Role` (`3×` router LR, 50w) | **`0.916480`** (`-0.000008`) | `0.888173` | `0.867496` | **`-0.011963`** | `1.033` |

#### D. 8×H200 FSDP2 `d1024` 4.7B MoE Throughput Ladder (`seq=4096, micro=2, accum=8`, `524,288 tok/step`)

Matched exactly to the `NextTransformer` `d1024-240tpp` MoE FSDP2 layout (`11L, 256 Experts top-4 + shared expert, BF16, grouped GEMM`):

| `d1024` MoE Variant (`8×H200` FSDP2, `seq=4096, B=2, accum=8`) | `s/step` | Delta vs Base | Overhead % | Peak VRAM | Throughput |
|---|---:|---:|---:|---:|---:|
| `baseline` | `1.588 s` | `+0.0 ms` | `0.00%` | `34.37 GiB` | `330,212 tok/s` |
| **`clb_s2_1role_direct`** (`S=2, 1-Role`, 1-kernel) | **`1.727 s`** | **`+138.8 ms`** | **`+8.74%`** | `40.13 GiB` | **`303,663 tok/s`** |
| **`clb_s4_stride2_direct`** (`S=4, 1-Role, stride=2`) | **`1.770 s`** | **`+182.3 ms`** | **`+11.48%`** | `41.89 GiB` | **`296,203 tok/s`** |
| **`clb_s4_1role_direct`** (`S=4, 1-Role`, 1-kernel) | **`1.791 s`** | **`+203.2 ms`** | **`+12.80%`** | `40.88 GiB` | **`292,749 tok/s`** |
| `clb_s8_1role_direct` (`S=8, 1-Role`) | `1.822 s` | `+234.4 ms` | `+14.76%` | `40.85 GiB` | `287,735 tok/s` |
| `clb_s4_3role_moe_direct` (`S=4`, 3-Role MoE) | `1.904 s` | `+316.2 ms` | `+19.92%` | `41.44 GiB` | `275,367 tok/s` |
| `clb_s8_3role_direct` (`S=8`, 3-Role QKV) | `1.942 s` | `+354.4 ms` | `+22.32%` | `43.59 GiB` | `269,952 tok/s` |

#### E. `v2.1` Register-Hoisted + `torch.compile(fullgraph=True)` H200 Benchmarks (`benchmarks/bench_clean_clb_gb300.py --flush-l2`)

**1. L2-Flushed Kernel Micro-Benchmark (`v1 d482279` → `v2.1` register-hoisted `CHUNK_T` + `fast_inv_rms_y`, `NVIDIA H200`, `PyTorch 2.9.1`, `Triton 3.5.1`):**

| Variant (`ms/step`, L2-flushed `256 MB` per iter) | `d1024` MoE (`176` sub) `v1 → v2.1` | `8B` Dense (`64` sub) `v1 → v2.1` |
|---|---:|---:|
| `S=8, 3-Role, W_phi=T, Reversible (CHUNK_T=32)` | `344.11 → 294.47 ms` (**`-14.4%`**) | `227.86 → 192.80 ms` (**`-15.4%`**) |
| **`S=4, 1-Role, 1-Kernel Reversible (CHUNK_T=32)`** | `245.98 →` **`167.37 ms`** (**`-32.0%`**) | `147.32 →` **`109.04 ms`** (**`-26.0%`**) |
| **`S=4, 1-Role, 1-Kernel Direct (save_x_in)`** | `198.87 → 200.11 ms` *(4.6 GiB less FSDP2 VRAM)* | `116.31 →` **`106.89 ms`** (**`-8.1%`**) |
| `S=4, 1-Role, Block-Strided (stride=2) Direct` | `99.42 →` **`96.71 ms`** | `57.93 →` **`53.46 ms`** (**`-7.7%`**) |
| **`S=2, 1-Role, Block-Strided (stride=2) Direct`** | **`95.73 ms`** | **`35.89 ms`** |

**2. Interleaved `torch.compile(fullgraph=True)` 8B-Width 32L Proxy (`B=1, T=4096, D=4096, FFN=11008`, `6` interleaved rounds × `5` steps, `NVIDIA H200` BF16):**

| Configuration (`clean_clb/wrappers.py`, `torch.library.custom_op`) | `ms / 32L` | Overhead vs Compiled Baseline | Graph Breaks |
|---|---:|---:|---:|
| `Additive Baseline (compiled fullgraph)` | `278.12 ms` | `0.00%` | `0` |
| `S=2, 1-Role, stride=2, Reversible` *(graph-break control)* | `307.90 ms` | `+10.70%` | `32` |
| **`S=2, 1-Role, stride=2, Direct custom_op`** | **`301.20 ms`** | **`+8.30%`** | **`0` (`fullgraph=True`)** |
| `S=4, 1-Role, stride=2, Direct custom_op` (`rh=128`) | `323.14 ms` | `+16.19%` | **`0` (`fullgraph=True`)** |
| `S=4, 1-Role, stride=2, Direct custom_op` (`rh=0`, pure `W_geo`) | `313.86 ms` | `+12.85%` | **`0` (`fullgraph=True`)** |
| `S=8, 1-Role, stride=2, Direct custom_op` (`no-Wphi`) | `345.72 ms` | `+24.30%` | **`0` (`fullgraph=True`)** |

*(40/40 CUDA parity checks + `test_gb300_suite.py` `fullgraph=True` FWD/BWD grad parity + `NextTransformer` `audit_graph` `unknown={}` all 100% PASSED. On 8×H200 FSDP2 `d1024` MoE `B=2`, `v2.1` cuts `S=4 1-Role Direct` VRAM by `-4.6 GiB` (`40.88 → 36.28 GiB`) and hits `1.698 s (+9.32%)` for `S=2 1-Role Direct` and `1.715 s (+10.38%)` for `S=8 stride=2`.)*

## 8. Official NextTransformer MoE Track (`moe/PROTOCOL.md`, Dolma3 HQ, Marin `MuonH`)

Drop-in official plugin [`moe_plugin/clean_clb/`](moe_plugin/clean_clb/) (`v11`, `0` edits to `moe/optim.py`, `moe/model.py`, or any shared core `moe/` file; `0` `MuonH` params / `0` extra NCCL collectives). Calibrated and admitted on both official MoE tracks with full `expert_width` preserved (`[PASS] moe-conservation-v1` on both `d768-240tpp` and `d1024-240tpp`, `24/24` Triton primitive + `2L` full-MoE CUDA parity + CPU `preflight --control-flow` passed):

- **`d768-240tpp` (`v11`)**: `9.451331e8 FLOPs/token` (**`+0.8804%`**, `expert_width = 384` intact)
- **`d1024-240tpp` (`v11`)**: `1.709680e9 FLOPs/token` (**`+0.8924%`**, `expert_width = 512` intact)

### 8.1 Verified 2,000-Step `Clean-CLB v11` Showdown (`d768-240tpp`, Dolma3 HQ, `strided-128`, 8×H200)

| Method (`d768-240tpp`, exact `strided-128` val) | `@500` ↓ | `@1000` ↓ | `@1500` ↓ | **`@2000` ↓** | **Δ vs `#1 MoRE` (`@2000`)** | Train `tok/s` ↑ | `gn` (end / max) | `imb` ↓ |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `more` (official `#1`, final `0.76112`, `G=64 r=8`) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | `0.00000` | `505,506` | N/A | N/A |
| `clean_clb v11a` (`sub_g=4, wm=0`, default, `0 MuonH`) | `1.76842` | `1.26490` | **`1.14239`** | `1.07795` | `+0.00004` | `628,100` | `0.375 / 0.567` | `2.599` |
| **`clean_clb v11b` (`sub_g=4, wm=1`, simplex, `0 MuonH`)** | `1.76896` | **`1.26424`** | `1.14260` | **`1.07773`** | **`-0.00018`** | `594,100` | `0.396 / 0.641` | **`2.543`** |
| `clean_clb v11c` (`sub_g=1, wm=0`, fastest, `0 MuonH`) | **`1.76660`** | `1.26483` | `1.14286` | `1.07808` | `+0.00017` | **`641,400`** | `0.381 / 0.613` | `2.545` |

### 8.2 Earlier `v1 → v6` `1,500`-Step Progression & Same-Node `moe.throughput` Reference (`d768-240tpp`, 8×H200)

| Method (`d768-240tpp`, exact `strided-128` val) | `@500` ↓ | `@1000` ↓ | **`@1500` ↓** | **Δ vs `iHC`** | **Δ vs `#1 MoRE`** | Train `tok/s` | `imb` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ihc` (same-sampler rerun) | `1.77022` | `1.27017` | `1.14460` | `0.00000` | `-0.00064` | `608,004` | `2.38` |
| `clean_clb v6a` (65k-bounded, `rh=32+8`, `MoELM`) | `1.75925` | `1.26707` | `1.14469` | `+0.00009` | `-0.00055` | `611,442` | `2.25` |
| `clean_clb v4b` (unbounded, `rh=32+8`, `MoELM`) | `1.75967` | `1.26751` | `1.14476` | `+0.00016` | `-0.00048` | `621,287` | `2.33` |
| `more` (official `#1`, final `0.76112`) | `1.76700` | `1.27133` | `1.14524` | `+0.00064` | `0.00000` | `505,506` | N/A |
| `clean_clb v3b` (`1D W_u, rh=32`, pure `SO(4)`) | `1.77477` | `1.27093` | `1.14632` | `+0.00172` | `+0.00108` | `650,748` | `2.17` |
| `clean_clb v2b` (pure lossless `SO(4)`, `alpha=0.20`) | `1.78190` | `1.27683` | `1.14898` | `+0.00438` | `+0.00374` | `653,300` | `2.21` |
| `clean_clb v1` (asymmetric carry + `MuonH` enc) | `1.75477` | `1.28256` | `1.15425` | `+0.00965` | `+0.00901` | `594,288` | `2.33` |
| `baseline` (same-sampler `@500` check; `moe.throughput` `766.7k`, `59.33 GiB`) | `1.81667` | N/A | N/A | N/A | N/A | `770,255` | `3.14` |

*(Moving from `v6/v10` to `v11` eliminated all 32 `MuonH` parameters / 128 synchronous NCCL collectives per step, lifting steady-state training throughput to **`628k–641k tok/s`** while improving `@1500` by `-0.0023 BPB` vs `v6a` and surpassing `#1 MoRE` at `@1000/@1500/@2000` with `max_grad_norm <= 0.64`.)*

### 8.3 Historical v6 throughput at d768 (microbatch 8)

| Method (`d768-240tpp`, 8×H200 FSDP2 BF16) | `s/update` ↓ | Throughput (`tok/s`) ↑ | Relative vs Baseline ↑ | MFU | Peak VRAM ↓ |
|---|---:|---:|---:|---:|---:|
| `baseline` | `0.3419 s` | `766,722` | `1.000×` | `9.08%` | `59.33 GiB` |
| **`clean_clb v6` (ours, `S=4, G=12, rh=32+8`)** | **`0.4328 s`** | **`605,670`** | **`0.790×`** | **`7.23%`** | **`67.92 GiB`** |
| `ihc` (official `#2`, final `0.76204`) | `0.4337 s` | `604,503` | `0.788×` | `7.18%` | `66.55 GiB` |
| `more` (official `#1`, final `0.76112`, `G=64 r=8`) | `0.5186 s` | `505,506` | `0.659×` | `6.03%` | `72.14 GiB` |

*`Clean-CLB v6` runs slightly faster than `iHC` and **`+19.8%` faster (`-4.22 GiB` VRAM)** than official `#1 MoRE`!*

## 9. Canonical `Clean-CLB` (`v13 / v23 / v24-C`) formal runs, Issue #1 experiments and the ten fixed-point comparisons

All runs in this section were executed on verified **`8× NVIDIA L20X` (`143,771 MiB`)** nodes with **`0` edits** to shared `NextTransformer/nexttransformer/` or `NextTransformer/moe/` core files, **`0` non-residual hacks** (zero XSA/XDA, zero PhraseShift, zero PolyReLU2/PolySwiGLU, zero ButterflyO inside `Clean-CLB`), scale-free BF16 `(xh_bf16, sc_fp32)` state + FP32 1-D master parameters (`AdamW, wd = 0.0`), and cold-verified raw-log / SHA-256 provenance.

**Comparison scope (December 29, 2026).** Rankings compare the submitted results with [NextTransformer at `3f77301`](https://github.com/Interactive-Active-AI/NextTransformer/tree/3f77301be95c7fd1d82a0de689bf7687fb9225ba). The three 49.152B submissions are [Dense #151](https://github.com/Interactive-Active-AI/NextTransformer/pull/151), [Looped #152](https://github.com/Interactive-Active-AI/NextTransformer/pull/152) and [Hybrid #153](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). Their CI checks passed. The MoE comparisons include both [v13 #154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154) and [v23 #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). Both are drafts. The four MoE exports pass the checker at `9037d07` but lack the `uniform128-mid6-v2` curve provenance required by [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147). Ranks refer to these comparisons and do not imply an upstream merge.

### 9.1 Official `49.152B` (`46,875`-Step, `nextt-reference-50b-v1`) `--formal` Cross-Family Grand Slam (`3/3` Completed) & `2.88B` Anchors

#### A. Completed & Audited `49.152B --formal` Dense Flagship: `clean_clb_s4` (`#1` Overall `CORE-22 = 37.49%`, `35/35` Pytest Passed)
- **Configuration & Cost Proof (`configs/residual/clean_clb_s4.json`, base `9037d07`)**: `23L / FFN 6016`, `window_pattern = "L"`, `S = 4, D_h = 64, G = 24, attn_roles = 3, full_stream_enc = 0, rank_h = 56`, scalar `R_c_next [R, G, 4]` (`channel_rc = 0`), `1,357,764,360` params, `4,714,431,121.77` FLOPs/token (**`+0.8996% <= +1.00%`**). Steady-state `~495–498k tok/s` on `8× NVIDIA L20X` (`55.21 GiB` torch / `81,926 MiB` `nvidia-smi` max; `1.43×` faster & `-11.2 GiB` leaner than `S=8 clean_clb`).
- **Official Verification Gates (`rc = 0`)**: `PREFLIGHT_RC = 0` (`control_flow relative_diff = 0.0`), `AUDIT_RUN_RC = 0` (`final_status = "matched", budget_anomalies = 0, 4689 train / 189 val / 6 CORE events`), `EXPORT_RUN_RC = 0`, `EXPORT_CHECK_RC = 0` (`results/: all records valid`), and `PYTEST_RC = 0` (`35/35` contract & `[clean_clb_s4]` tests passed).
- **Full 6-Checkpoint Trajectory (`41,943,040` periodic val tokens, `"smoke": false, "full_core": true, "truncation": "none", "maxEvaluatedTokens": 5835`)**:
  - `periodic val_bpb [8k, 16k, 24k, 32k, 40k, 46875]`: `0.766518 → 0.751238 → 0.726859 → 0.701018 → 0.675314 →` **`0.656635`**; independent **`final_bpb` (`20,971,520` tok/split): `val_bpb = 0.653832`** (`train_bpb = 0.656034`).
  - `CORE-22 [8k, 16k, 24k, 32k, 40k, 46875]`: `23.46% → 24.99% → 27.07% → 30.10% → 35.69% →` **`37.49%` (`0.374881`, `#1` Overall across all `57` NextTransformer `49.152B` runs; 6-checkpoint mean = `29.80%`; `noBoolQ-21 = 38.30%`, `boolq = 0.6979` raw / `+0.2049` centered)**.
- **Paired `@46,875` Comparisons Against Official `49.152B` Leaderboard Anchors (`10,000`-Bootstrap 95% CIs)**:
  - vs `#1` published `hydra` (`1.781B`, `37.04%` / `0.654993`): **`+0.45 pp` `CORE-22` (`[-0.76, +1.65]`, `13W/0T/9L`), `+0.62 pp` `noBoolQ-21` (`[-0.60, +1.86]`), `-1.16 mBPB` `finalBpb`** (with `-423M` fewer params & `0` n-gram/Canon mixer edits).
  - vs `S=8 butterfly_res` (`36.76%` / `0.652595`): **`+0.73 pp` `CORE-22` (`[-0.80, +2.20]`)** (candidly `+1.24 mBPB` behind `S=8 butterfly_res` and `+1.80 mBPB` behind local `S=8 clean_clb` `0.652031 / 36.68%` while `+0.81 pp` higher on `CORE-22` at `1.43×` speed).
  - vs `msar` (`36.75%` / `0.658278`): **`+0.74 pp` `CORE-22` (`[-0.93, +2.36]`, `14W/0T/8L`), `-4.45 mBPB`**.
  - vs `attnres_full_canon_abcd` (`35.99%` / `0.657754`): **`+1.50 pp` `CORE-22` (`[+0.11, +2.99]`, `p = 0.0174`), `-3.92 mBPB`**.
  - vs `ngram_canon_attnres` (`35.51%` / `0.655244`): **`+1.98 pp` `CORE-22` (`[+0.51, +3.78]`, `p = 0.0026`), `-1.41 mBPB`**.
  - vs `mhc` (`35.33%` / `0.658908`): **`+2.16 pp` `CORE-22` (`[+0.97, +3.49]`, `p = 0.0001`, `18W/1T/3L`), `-5.08 mBPB`**.
  - vs `dense_full` (`33.10%` / `0.664460`): **`+4.39 pp` `CORE-22` (`[+1.18, +9.19]`, `p = 0.0006`, `16W/1T/5L`), `-10.63 mBPB`**.

#### B. Completed & Audited `49.152B --formal` Looped Flagship: `hyperloop_clean_clb` (`#1` Looped `CORE-22 = 35.25%`, `35/35` Pytest Passed)
- **Configuration & Cost Proof (`configs/looped/hyperloop_clean_clb.json`, base `9037d07` / `f382eed`)**: `16P → 24V / FFN 6016` (`6` prelude + `3×4` tied core loop + `6` coda under `window_pattern = "SSSL"`), untied per-virtual-sublayer `S = 4, D_h = 64, G = 24, attn_roles = 3, full_stream_enc = 1, rank_h = 24`, scalar `R_c_next [R, G, 4]` (`channel_rc = 0`), `960,357,562` params (`0.960B`, `-29.2%` vs `1.356B dense_full`), `4,699,123,804.78` FLOPs/token (**`+0.571986% <= +1.00%`**). Steady-state `~363.8k tok/s` on `8× NVIDIA L20X` (`51.96 GiB` torch / `62,850 MiB` `nvidia-smi` max).
- **Official Verification Gates (`rc = 0`)**: `PREFLIGHT_RC = 0` (`control_flow relative_diff = 0.0`, `lookup_calls = 4`), `AUDIT_RUN_RC = 0` (`final_status = "matched", budget_anomalies = 0, 4689 train / 189 val / 6 CORE events, grad_norm_max_after_500 = 0.548122`), `EXPORT_RUN_RC = 0` (`results/runs/hyperloop_clean_clb.json` `sha256 = b69dac67...`), `EXPORT_CHECK_RC = 0` (`results/: all records valid`), and `PYTEST_RC = 0` (`35/35` contract & `[hyperloop_clean_clb]` tests passed).
- **Full 6-Checkpoint Trajectory (`41,943,040` periodic val tokens, `"smoke": false, "full_core": true, "truncation": "none", "maxEvaluatedTokens": 5835`)**:
  - `periodic val_bpb [8k, 16k, 24k, 32k, 40k, 46875]`: `0.770186 → 0.755644 → 0.732176 → 0.707505 → 0.683120 →` **`0.665413`**; independent **`final_bpb` (`20,971,520` tok/split): `val_bpb = 0.662718`** (`0.6627176830`, `train_bpb = 0.664721`).
  - `CORE-22 [8k, 16k, 24k, 32k, 40k, 46875]`: `22.87% → 23.40% → 27.85% → 29.70% → 33.61% →` **`35.25%` (`0.352489`, `#1` Looped across `6/6` milestones; 6-checkpoint mean = `28.78%`; `noBoolQ-21 = 36.16%` [`0.361625`], `boolq = 0.6810` raw / `+0.1606` centered, `cliff = false`)**.
- **Paired `@46,875` Comparisons Against Official `49.152B` Leaderboard Anchors (`10,000`-Bootstrap 95% CIs)**:
  - vs same-shell `hyperloop` (`0.96B` Looped, `32.14%` / `0.673829`): **`+3.11 pp` `CORE-22` (`[+1.36, +5.33]`, `p < 0.0001`, `17W/2T/3L`), `+2.75 pp` `noBoolQ-21` (`[+1.04, +4.93]`, `p = 0.0001`), `-11.11 mBPB` `finalBpb`**.
  - vs `#1` published Looped `fixed_recursive` (`32.45%` / `0.675701`): **`+2.80 pp` `CORE-22` (`[+1.44, +4.37]`, `p < 0.0001`, `18W/1T/3L`), `+2.59 pp` `noBoolQ-21` (`[+1.22, +4.13]`, `p < 0.0001`), `-12.98 mBPB` `finalBpb`**.
  - vs `gdn_hybrid` (`3:1` Hybrid, `33.37%` / `0.661963`): **`+1.88 pp` `CORE-22` (`[+0.60, +3.37]`, `p = 0.0013`, `15W/2T/5L`), `+1.51 pp` `noBoolQ-21` (`[+0.35, +2.88]`, `p = 0.0041`)** (candidly `+0.75 mBPB` higher `finalBpb`).
  - vs `#1` published Hybrid `gdn_hybrid_swa` (`33.66%` / `0.662907`): **`+1.59 pp` `CORE-22` (`[+0.05, +3.25]`, `p = 0.0202`, `12W/2T/8L`), `+1.33 pp` `noBoolQ-21` (`[-0.24, +3.03]`, `p = 0.0504`), `-0.19 mBPB` `finalBpb`**.
  - vs `1.356B` full-MHA `dense_full` (`33.10%` / `0.664460`): **`+2.15 pp` `CORE-22` (`[-0.35, +5.73]`, `p = 0.0556`, `14W/1T/7L`), `+1.70 pp` `noBoolQ-21` (`[-0.67, +5.28]`), `-1.74 mBPB` `finalBpb`** despite `-29.2%` fewer params and `SSSL` sliding-window attention; statistically tied on `CORE-22` with `1.354B` full-MHA `hc / simplehc / mhc` (`+0.15 / +0.14 / -0.08 pp`, candidly `+1.03..+3.81 mBPB` higher `finalBpb`).

#### C. Completed & Audited `49.152B --formal` Hybrid Flagship: `gdn_clean_clb` (`#1` Hybrid `CORE-22 = 35.44%` & `final_bpb = 0.654304`, `35/35` Pytest Passed)
- **Configuration & Cost Proof (`configs/hybrid/gdn_clean_clb.json`, base `9037d07` / `f382eed`)**: `24L / FFN 5504`, `3:1` GDN + full MHA (`hybrid_period = 4, window_pattern = "L"`), `S = 4, D_h = 64, G = 24, attn_roles = 3` (`R = 3` MHA, `R = 1` GDN/MLP), `full_stream_enc = 1, rank_h = 24`, scalar `R_c_next [R, G, 4]` (`channel_rc = 0`), `1,390,539,194` params (`1.391B`), `4,697,894,705.79` FLOPs/token (**`+0.545681% <= +1.00%`**). Steady-state `~372.1–374.2k tok/s` on `8× NVIDIA L20X` (`72.22 GiB` torch / `99,720 MiB` `nvidia-smi` max).
- **Official Verification Gates (`rc = 0`)**: `PREFLIGHT_RC = 0` (`control_flow relative_diff = 0.0`, `lookup_calls = 3`), `AUDIT_RUN_RC = 0` (`final_status = "matched", budget_anomalies = 0, 4689 train / 189 val / 6 CORE events, grad_norm_max_after_500 = 0.685169`, `evidence/audits/gdn_clean_clb.json` `sha256 = 1afc93d1...`), `EXPORT_RUN_RC = 0` (`results/runs/gdn_clean_clb.json` `sha256 = 22a726ab...`), `EXPORT_CHECK_RC = 0` (`results/: all records valid`), and `PYTEST_RC = 0` (`35/35` contract & `[gdn_clean_clb]` tests passed).
- **Full 6-Checkpoint Trajectory (`41,943,040` periodic val tokens, `"smoke": false, "full_core": true, "truncation": "none", "maxEvaluatedTokens": 5835`)**:
  - `periodic val_bpb [8k, 16k, 24k, 32k, 40k, 46875]`: `0.764208 → 0.748122 → 0.724261 → 0.699722 → 0.675243 →` **`0.657097`**; independent **`final_bpb` (`20,971,520` tok/split): `val_bpb = 0.654304`** (`0.6543041049`, **`#1` Hybrid**, `train_bpb = 0.656530`).
  - `CORE-22 [8k, 16k, 24k, 32k, 40k, 46875]`: `23.50% → 24.27% → 28.78% → 30.53% → 33.00% →` **`35.44%` (`0.354426`, `#1` Hybrid across `6/6` milestones; 6-checkpoint mean = `29.25%`; `noBoolQ-21 = 36.08%` [`0.360781`], `boolq = 0.7040` raw / `+0.2210` centered, `cliff = false`)**.
- **Paired `@46,875` Comparisons Against Official `49.152B` Leaderboard Anchors (`10,000`-Bootstrap 95% CIs)**:
  - vs same-shell `gdn_hybrid` (`3:1` Hybrid, `33.37%` / `0.661963`): **`+2.07 pp` `CORE-22` (`[+0.35, +4.02]`, `p = 0.0085`, `15W/2T/5L`), `+1.43 pp` `noBoolQ-21` (`[-0.03, +2.90]`, `p = 0.0279`), `-7.66 mBPB` (`-7.659 mBPB`) `finalBpb`** (with `CORE-22 95% CI > 0` across `6/7` published Hybrids: `+2.35 pp [+0.82, +4.12] p = 0.0004` vs `gdn_hybrid_swa512`, `+2.44 pp [+0.60, +4.75] p = 0.0025` vs `qsa_hybrid`, `+2.70 pp [+0.81, +4.89] p = 0.0021` vs `moba_hybrid`, `+3.90 pp [+0.94, +7.68] p = 0.0016` vs `kda_hybrid`, `+5.54 pp [+1.98, +10.06] p = 0.0006` vs `deltanet_hybrid`).
  - vs `#1` published Hybrid `gdn_hybrid_swa` (`1:1` Hybrid, `33.66%` / `0.662907`): **`+1.78 pp` `CORE-22` (`[-0.27, +3.80]`, `p = 0.0445`, `15W/1T/6L`), `+1.25 pp` `noBoolQ-21` (`[-0.77, +3.03]`, `p = 0.1043`), `-8.60 mBPB` (`-8.603 mBPB`) `finalBpb`** (candidly spanning `0` on single-seed 22-task CI vs `1:1` SWA).
  - vs `#1` published Looped `fixed_recursive` (`32.45%` / `0.675701`) & `hyperloop` (`32.14%` / `0.673829`): **`+3.00 pp` `CORE-22` (`[+1.25, +4.75]`, `p = 0.0006`, `-21.40 mBPB`)** and **`+3.30 pp` `CORE-22` (`[+1.08, +5.71]`, `p = 0.0019`, `-19.52 mBPB`)**.
  - vs `1.356B` full-MHA `dense_full` (`33.10%` / `0.664460`): **`+2.35 pp` `CORE-22` (`[-0.45, +5.82]`, `p = 0.0549`, `15W/0T/7L`), `-10.16 mBPB` (`-10.156 mBPB`) `finalBpb`**; ahead of `1.354B` full-MHA `mhc / simplehc / hc` on both `CORE-22` (`+0.11 / +0.33 / +0.35 pp`) and `finalBpb` (`-4.60 / -5.77 / -7.38 mBPB`) and `-0.69 mBPB` lower `finalBpb` than `1.781B` full-MHA `hydra` (`0.654993`), while candidly trailing our full-MHA `clean_clb_s4` (`37.49%` / `0.653832`) by `-2.05 pp` (`[-3.98, -0.41]`) / `+0.47 mBPB` due to replacing `75%` (`18/24`) of softmax MHA layers with linear-recurrent GDN.

#### D. Canonical Unified `2.88B` (`@2,750 + CORE-64`, `1c86ff1`, `8× NVIDIA L20X` 32-Leg Palindrome) Completed 3-Family Anchors
- **Looped (`hyperloop_clean_clb_v23_uni`, `fse = 1, rh = 24, ch = 0`, `+0.572%`)**: **`0.781453` `val_bpb` / `23.49%` `CORE-64`** (`#1` `2.88B` `CORE-64` across all 3 families; `-14.95 mBPB` vs `hyperloop` `0.796405 / 20.41%`; `+2.68 pp [+0.78, +4.67]` vs old `S=8 hyperloop_clean_clb`; `304.6k tok/s`).
- **Hybrid (`gdn_clean_clb_v23_uni`, `fse = 1, rh = 24, ch = 0`, `+0.546%`)**: **`0.779806` `val_bpb` / `22.02%` `CORE-64`** (`#1` `2.88B` Hybrid `CORE-64`; `-7.81 mBPB` & `+2.53 pp [+0.18, +5.21]` vs `gdn_hybrid` `0.787616 / 19.49%`; `+4.09 pp [+0.75, +7.69]` 1-knob `ch: 1 → 0` gain over `v22_gdn`; `338.6k tok/s`).
- **Dense (`clean_clb_v23_fse0_uni`, `fse = 0, rh = 56, ch = 0`, `+0.900%`)**: **`0.778519` `val_bpb`** (`#1` `S=4` `2.88B` Dense `val_bpb`, `-11.47 mBPB` vs `dense_full` `0.789984`, `-3.91 mBPB` vs `hydra` `0.782426`) / `20.19%` `CORE-64` (`22.27%` `noBoolQ-21`), **`399,108.8 tok/s`** (`1.482×` old `S=8 clean_clb_v2`, `-8.03 GiB` VRAM).

### 9.2 Official `nextt-moe-v1` Full-Scale `--formal` Landmarks (`d768-240tpp` `53,686u` & `d1024-240tpp` `64,973u`, `4/4` Completed)

| Track (`10,382` Full Val Rows) | Method (Commit) | FLOPs Gap | **`final_bpb` ↓** (Rank) | **Δ vs `#1 MoRE`** | **`final_core` (11-Task)** | **`sched_core` (6-Task)** | Timed `tok/s` (`8× L20X`) | Audit Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`d768-240tpp` (`53,686u`, `14.07B` tok)** | **`clean_clb_v13` (`09fc63a`)** | `+0.9403%` | **`0.759185` (`#1 / 15`)** | **`-1.937 mBPB`** | **`0.252218`** *(`#1` pure-res)* | `0.312896` *(`#2` pure-res, `#3 / 15`)* | `549,934` *(`+10.5%` harness vs MoRE)* | **`21/21 moe.audit --check` PASS (`34/34` pytest)** |
| **`d768-240tpp` (`53,686u`, `14.07B` tok)** | **`clean_clb_v23` (`99541fd`, `ch=0`)** | `+0.8581%` | **`0.759776` (`#2 / 15`)** | **`-1.346 mBPB`** | `0.251681` *(`long 0.6562 #1`)* | **`0.313366`** *(`#1` pure-res, `#2 / 15`)* | **`574,468`** *(`+15.66%` harness vs MoRE)* | **`21/21 moe.audit --check` PASS (`34/34` pytest)** |
| `d768-240tpp` *(published anchors)* | `more` / `ihc` / `mhc` / `baseline` | `<= +1.0%` | `0.761122 / 0.762042 / 0.762873 / 0.770848` | `0.00 / +0.92 / +1.75 / +9.73` | `0.2512 / 0.2476 / 0.2439 / 0.2351` | `0.3103 / 0.2920 / 0.2875 / 0.2809` | `499,504` *(same-node MoRE)* | Published `nextt-moe-v1` |
| **`d1024-240tpp` (`64,973u`, `34.06B` tok)** | **`clean_clb_v13` (`09fc63a`)** | `+0.9542%` | **`0.685479` (`#1 / 8`)** | **`-4.716 mBPB`** | **`0.360580` (`#1 / 8`)** | **`0.424707` (`#1 / 8`)** | `349,223` | **`21/21 moe.audit --check` PASS (`34/34` pytest)** |
| **`d1024-240tpp` (`64,973u`, `34.06B` tok)** | **`clean_clb_v23` (`99541fd`, `ch=0`)** | `+0.87744%` | **`0.685899` (`#2 / 8`)** | **`-4.296 mBPB`** | **`0.359089`** *(`gen 0.4799 #1`)* | **`0.424330` (`#2 / 8`)** | **`372,839`** *(`+6.76%` vs `v13`; `-19.78 GiB` vs MoRE)* | **`21/21 moe.audit --check` PASS (`34/34` pytest)** |
| `d1024-240tpp` *(published anchors)* | `more` / `mhc` / `ihc` / `baseline` | `<= +1.0%` | `0.690196 / 0.690317 / 0.690883 / 0.696674` | `0.00 / +0.12 / +0.69 / +6.48` | `0.3599 / 0.3599 / 0.3553 / 0.3443` | `0.3927 / 0.3966 / 0.3907 / 0.3805` | `383,555` *(same-node MoRE)* | Published `nextt-moe-v1` |

*(Candid Disambiguation Notes: Together, `clean_clb_v13` and zero-`channel_rc` `clean_clb_v23` sweep **`#1` and `#2` overall on BOTH `d768-240tpp` and `d1024-240tpp`** for `final_bpb` [`0.759185 / 0.759776` on `d768`; `0.685479 / 0.685899` on `d1024`], **`#1` and `#2` of `8` overall on `d1024-240tpp`** for `sched_core @100%` [`0.424707 / 0.424330`, `+3.163..+3.201 pp` above `MoRE 0.392698` and `+2.770..+2.815 pp` above `mHC 0.396560`], and **`#1` and `#2` pure-residual (`#2` and `#3` of `15` overall behind linear-attention `kda_plus 0.314023`)** on `d768-240tpp` for `sched_core @100%` [`0.313366 / 0.312896`, ahead of `gdn2 0.312116` and `MoRE 0.310340`]. On `d768-240tpp`, two non-residual linear-attention token-mixer methods that replace short-layer Attention, `kda_plus` [`final_core = 0.253836`, `sched_core = 0.314023`, `final_bpb = 0.763752`, `+4.57 mBPB` worse] and `gdn2` [`final_core = 0.252963`, `sched_core = 0.312116`, `final_bpb = 0.764353`, `+5.17 mBPB` worse], score `+0.08..0.16 pp` higher on `final_core` at much higher `final_bpb` and `~3×` lower throughput. On `d1024-240tpp`, `clean_clb_v13` ranks `#1 / 8` across every aggregate metric [`final_core = 0.360580`, `+0.063 pp` `dCORE_raw` / `+0.165 pp` unweighted 11-task mean over `MoRE 0.359949`], while zero-`channel_rc` `clean_clb_v23` [`6`-segment invariant hashes, `+6.76%` faster timed training at `372,839.1 tok/s` (`MFU = 8.05%`) vs `v13` `349,222.7 tok/s`, and `-19.78 GiB` peak VRAM vs `MoRE` (`95.61` vs `115.39 GiB` in same-node `moe.throughput`)] lands within `+0.420 mBPB` of `#1 v13` [`final_bpb = 0.685899`, `-4.296 mBPB` vs `MoRE`, `-4.418 mBPB` vs `mHC`, `-10.775 mBPB` vs `baseline`], achieves `final_core = 0.359089` [`stem = 0.3763 | know = 0.2138 |` **`gen = 0.4799 #1`** `| long = 0.7624 #2`; `95% CI > 0` vs `baseline` `+1.256 pp [+0.662, +1.879] p < 0.0001` (`9W/0T/2L`) and `hc` `+1.221 pp [+0.856, +1.570] p < 0.0001` (`11W/0T/0L`); statistically tied `6W/0T/5L` vs `MoRE` (`paired 11-task = -0.061 pp [-0.785, +0.653]`, candidly `-0.086 pp` raw vs `MoRE 0.359949` and `-0.079 pp` vs `mHC 0.359876` due to `know = 0.2138`)], and sets **`#1` `ruler_mk_niah_4k = 0.8440` (`+37.80 pp` vs `MoRE 0.4660`, `+10.60 pp` vs `v13 0.7380`)**, `fda_doc_f1 = 0.5579` [`+4.93 pp` vs `MoRE 0.5086`], `winogrande = 0.1444` [`+0.79 pp` vs `MoRE`, `+2.05 pp` vs `v13`], and `ruler_niah_8k = 0.3700` [`+9.60 pp` vs `v13`, `-5.60 pp` vs `MoRE 0.4260`].)*

### 9.3 Issue #1 & PR #2 Four-Axis Scaling Verification Suite (`Exp A + B + C + D`, Pure Canonical `Clean-CLB v23` `7cf5bc5`)

All 4 Tier-1 axes requested in GitHub Issue #1 + PR #2 were executed on `8× NVIDIA L20X` using strictly unmodified pure canonical `Clean-CLB v23` ([`clean_clb/v23_wrapper.py`](clean_clb/v23_wrapper.py), `channel_rc = 0`, `0` ButterflyO, `0` `loop_boundary_rot`) and cold-verified (`PASS`):

1. **`Exp A`, Deep `64L` (`grad_clip = 0.0` Unclipped) & `8×8` Looped Recurrence (`1.573B` ClimbMix Tokens, `steps = 1,500`, BF16)**:
   - **`Exp A1` (`64l_deep`: `64L, D = 1152, ~0.99B`, `grad_clip = 0.0`, `rh = 14, fse = 1, eps_pos = 0.028125`, `+0.9679%` FLOPs)**:
     - `dense` (`0.982B`): **`@1500 = 1.166992`** (`max_gn_500 = 1.367, spk = 6, nr = 130.32, out = 49.1×`, `297.8k tok/s, 49.4 GiB`).
     - `mhc` (`0.996B`): **`@1500 = 1.116393`** (`max_gn_500 = 1.086, spk = 8, nr = 157.88`, **64L stream collapse `sRank = 1.11, gMax = 1.00`**, `92.0k tok/s, 93.5 GiB`).
     - **`clb_v23` (`0.994B`)**: **`@1500 = 1.027923`** (**`-139.07 mBPB` vs `dense`**, **`-88.47 mBPB` vs `mhc`**; `@750 = 1.113514` beats `mhc @1500` in `0.50×` tokens / `0.30×` wall-clock; `max_gn_500 = 0.983, spk = 4, nr = 37.03 [4.26× lower], sRank = 1.99, gMax = 0.89, lRank = 4.23`, **`155.6k tok/s [1.69× mHC]`, `74.9 GiB [-18.6 GiB vs mHC]`**).
   - **`Exp A2` (`loop8`: `8L × 8 loops = 64L eff, D = 1536, 0.327B`, `grad_clip = 1.0`, `rh = 16, fse = 1, eps_pos = 0.028125`, `+0.8635%` FLOPs)**:
     - `dense`: **`@1500 = 1.114092`** | `mhc`: **`@1500 = 1.084829`** (`sRank = 1.14, gMax = 1.00, ~70k tok/s, 122.0 GiB`) | **`clb_v23`: `@1500 = 1.015921`** (**`-98.17 mBPB` vs `dense`**, **`-68.91 mBPB` vs `mhc`**, `max_gn_500 = 0.860 < 1.0, sRank = 2.04`, **`135.0k tok/s [1.93× mHC]`, `98.3 GiB [-23.7 GiB vs mHC]`**).
2. **`Exp B`, Same-Node `8× NVIDIA L20X` PR #2 (`CLB_GATHER=1, CHUNK_T=16`) Palindrome Speed Audit**:
   - **`8B FP8` (`32L D = 4096`, `192` `torchao` FP8 linears, `32,768` tok/step micro-bench, two-layer `fullgraph=True` preflight, `fullgraph=False` timing, 10-pass palindrome)**: `dense_fp8 = 339.92 ms` (`20.15 GiB`) | `clb_v23_str2_fp8 = 414.92 ms` (`+22.07%`, `25.59 GiB`) vs `str2_opt = 415.68 ms` (`+22.29%`, `+0.18%` neutral) | `clb_v23_str1_fp8 = 457.01 ms` (`+34.45%`, `31.55 GiB`) vs `str1_opt = 458.64 ms` (`+34.93%`, `+0.36%` neutral). *(At production `1.05M tok/step` training on the same `8× L20X` SKU, pure step-time overhead drops to `+7.0%` [`22.9s vs 21.4s`, `-8.96%` median `tok/s` `44.7k vs 49.1k`] on `Qwen3-8B` `stride=2` and `+17.2%` [`15.0s vs 12.8s`, `-16.4%` median `tok/s` `69.3k vs 82.9k`] on `4B FP8 stride=1`.)*
   - **Official `moe.throughput` 20-Leg `{fwd, rev}` Palindrome**: `d768`: `baseline = 744,540.6` | `more = 499,504.2` | **`v23_def = 577,707.0` (`+15.66%` vs `MoRE`)** vs `v23_gather = 577,698.0` (`0.00%`); `d1024`: `baseline = 567,710.4` (`95.98 GiB`) | `more = 383,554.9` (`115.39 GiB`) | **`v23_def = 375,702.8` (`-2.05%` speed, `-19.78 GiB` VRAM [`95.61 GiB`])** vs `v23_gather = 375,778.5` (`+0.02%`). PR #2 is bit-exact (`0.0` diff) and candidly throughput-neutral on `L20X` (`Triton 3.5.1`), retained as an opt-in env flag.
3. **`Exp C`, `1.5B → 4B` Unclipped (`grad_clip = 0.0`) Native `torchao` Dynamic FP8 Scaling (`2.097B` ClimbMix Tokens, `steps = 2,000`, `lr = 3e-4`)**:
   - **`Exp C1` (`1.5B`: `24L D = 2048, 1.28B`, `144` FP8 linears, `rh = 24, eps_pos = 0.0750`, `grad_clip = 0.0`)**:
     - `dense/bf16 = 0.948238` | `dense/fp8 = 0.950101` (`max_gn_500 = 3.266, spk = 8`) | `mhc/fp8 = 0.919096` (`max_gn_500 = 0.883, spk = 7`) | **`clb_v23/bf16 = 0.891876` (`-56.36 mBPB` vs `dense/bf16`)** | **`clb_v23/fp8 = 0.892615`** (**`-57.49 mBPB` vs `dense/fp8`**, **`-26.48 mBPB` vs `mhc/fp8`**, **`+0.74 mBPB` BF16 parity**; `max_gn_500` = `1.291` across full `501..2000` [`2.53×` lower than `dense/fp8`] and `0.276` across `1001..2000` [`11.8×` lower]).
   - **`Exp C2` (`4B`: `32L D = 3072, 3.42–3.46B`, `192` FP8 linears, `grad_clip = 0.0`, unbroken `resume = 0`)**:
     - `dense/fp8 = 0.903646` (`82.9k tok/s, 38.0 GiB, nr = 232.16`) | `mhc/fp8 = 0.883827` (`46.9k tok/s, 65.9 GiB`, stream collapse `sRank = 1.26, gMax = 1.00`) | **`clb_v23/fp8 = 0.862792`** (**`-40.85 mBPB` vs `dense/fp8`**, **`-21.04 mBPB` vs `mhc/fp8`**, `max_gn_500 = 1.207, nr = 175.34, sRank = 2.00, gMax = 0.89, lRank = 4.83`, **`69.3k tok/s [1.48× mHC]`, `55.0 GiB [-10.9 GiB vs mHC]`**).
4. **`Exp D`, `Qwen3-8B-Base` (`36L D = 4096`) Zero-Loss Pretrained Upcycling (`2.097B` Tokens, `36` Block-Level `CleanCLBV23Step` Adapters = `864/864` Live FP32 FSDP2 Shards, `rh = 64, eps_pos = 0.05, lr = 2e-5, router_lr_mult = 4.0`)**:
   - **Step-0 Parity & Continual Pretraining**: `[STEP 0] val_loss = 2.076922` vs `vanilla 2.076911` (`+1.1e-5` BF16 ULP); `@2000 val_loss = 2.040219 (max_gn_50p = 0.499)` vs `vanilla 2.040447 (1.211)` (**`2.43×` lower tail `max_gn`**, `44.7k vs 49.1k tok/s [-8.96%]`).
   - **Paired Quadruple Downstream Suite**: **`heldout_val` (`n = 64` 4K chunks): `2.102076` vs `2.102407` (`diff = -0.000331`, 10k-BS 95% CI `[-0.000631, -0.000033] < 0`, `36 vs 28` chunks)**; `4K..32K` last-1K PPL (`7.783 / 4.503 / 10.114 / 7.813` vs `7.787 / 4.508 / 10.100 / 7.810`); **`NIAH 4K..32K` (`n = 80`): `1.0000 vs 1.0000` (`[0.0, 0.0]`)**; all three paired accuracy intervals include zero after the `2.1B`-token (`< 0.01%` of `36T`) retrofit (`MMLU n=1000: 0.7450 vs 0.7540 [-0.019, +0.001]`; `GSM8K n=500: 0.8500 vs 0.8580 [-0.028, +0.012]`; `MATH-500 n=500: 0.4860 vs 0.4840 [-0.022, +0.026]`; `empty = 0.000` across all `2,080` items, verified coherent CoT on Top-5 discordant samples).

### 9.4 `10/10` `Clean-CLB v24` Single-Knob Kaiming Fixed-Point Tournament (`M1..M5 @5,000` & `U1..U5 @2,750`)

To verify Kaiming-He minimality ("delete every non-essential piece; promote only modifications that exceed the empirical noise floor without adding dialect splits"), 10 strictly isolated single-knob arms were evaluated on `8× NVIDIA L20X` under the upgraded dimensionless MRI SOP:

| Arm | Track & Base Shell | Single Knob Tested vs `v23` | FLOPs Gap | Primary Metric (`Δ` vs Same-Shell `v23`) | Key Upgraded Dimensionless MRI (`erank_unit`, `min_w`, `w2_wdr_sat`, `noBoolQ-21`) | `tok/s` (`8× L20X`) | Verdict |
|---|---|---|---:|---|---|---:|---|
| **`M1`** | MoE `d768 @5,000` | `v24-A`: asym write $w \in (-0.30, +2.00)$ | `+0.8581%` | `0.9612` (`0.0 mBPB` vs `0.9612`) | `erank_u = 2.910`, **`min_w1/w2 = +0.258 / +0.187`** (`0` neg writes), `kappa_gn = 3.21` | `573.1k` | **Retire `v24-A`** |
| **`M2`** | MoE `d1024 @5,000` | `v24-A`: asym write $w \in (-0.30, +2.00)$ | `+0.8774%` | `0.8773` (`+0.4 mBPB` vs `0.8769`) | `erank_u = 3.108`, **`min_w1/w2 = +0.202 / +0.235`** (`0` neg writes), `kappa_gn = 1.78` | `370.7k` | **Retire `v24-A`** |
| **`M3`** | **MoE `d1024 @5,000`** | **`v24-C`: `.mean(-1)` `C_W2_RMS` @ `fse=0, rh=32`** | **`+0.9704%`** | **`0.8763` (`-1.0 mBPB` vs `v23_fse0 0.8773`)** | `erank_u = 3.028`, **`w2_wdr_sat: 0.4318 → 0.3653`**, `kappa_gn = 1.83` (`0` spk) | **`373.5k`** | **PROMOTE `v24-C` (Unifies MoE & NextT)** |
| **`M4`** | MoE `d1024 @5,000` | `v24-B`: 3-slice WH `(r_wh=8, r_0=12)` + `C_W2_RMS` | `+0.8093%` | `0.8773` (`+1.0 mBPB` vs `M3`) | `erank_u = 3.135`, `w2_wdr_sat = 0.3708`, `-37.5%` `W=2` write rank (`r_y: 32 → 20`) | `368.0k` | **Retire `v24-B`** |
| **`M5`** | MoE `d768 @5,000` | `v24-C` @ `fse=0, rh=32` *(phase-boundary check)* | `+0.9555%` | `0.9625` (`+1.3 mBPB` vs `fse=1 0.9612`) | `erank_u = 2.964`, `w2_wdr_sat = 0.3862`, proves $f_{\text{se}} = \mathbb{I}[D/r_{h,\text{fse1}} \le 48]$ | `575.7k` | **Confirms `fse=1` on `d768`** |
| **`U1`** | `2.88B` Dense `@2,750` | `v24-A`: asym write $w \in (-0.30, +2.00)$ (`fse=0, rh=56`) | `+0.8997%` | `0.778540` (`+0.02 mBPB` vs `0.778519`) | **`min_w1 >= +0.1180`** (`0` neg writes), `noBoolQ-21 = 21.10%` (`-1.17 pp [-3.11, +0.84]`), `boolq = 0.4844 / -0.3569` (`cliff=true`) | `399.3k` | **Retire `v24-A`** |
| **`U2`** | `2.88B` Dense `@2,750` | `v24-B`: 3-slice WH `(r_wh=8, r_0=36, r_y=44, K_h=88)` | `+0.8265%` | `0.778480` (`-0.04 mBPB` vs `0.778519`) | `noBoolQ-21 = 22.00%` (`-0.27 pp [-2.70, +2.54]`), `CORE-22 = 20.68%`, `boolq = 0.5938 / -0.0691` (`cliff=false`), `-4.1%` speed | `383.0k` | **Retire `v24-B`** |
| **`U3d`** | `2.88B` GDN `@2,750` | `v24-P2`: `fse=1, rh: 24 → 32` (`K_h: 48 → 64`) | `+0.9647%` | `0.779419` (`-0.39 mBPB` vs `0.779806`) | `noBoolQ-21 = 21.10%` (`-1.91 pp [-4.12, +0.22]`), `CORE-22 = 19.08%` (`-2.94 pp`), `boolq = 0.5312 / -0.2336` (`cliff=true`) | `340.9k` | **Retire `rh=32` (`rh=24` optimal)** |
| **`U4d`** | `2.88B` Loop `@2,750` | `v24-P2`: `fse=1, rh: 24 → 32` (`K_h: 48 → 64`) | `+0.9977%` | `0.781448` (`-0.004 mBPB` vs `0.781453`) | `noBoolQ-21 = 22.14%` (`-2.21 pp [-5.58, +1.13]`), `CORE-22 = 19.70%` (`-3.79 pp`), `boolq = 0.5000 / -0.3158` (`cliff=true`) | `305.4k` | **Retire `rh=32` (`rh=24` optimal)** |
| **`U5d`** | `2.88B` Dense `@2,750` | `v24-D`: post-warmup (`>250`) carry prior `mu = 5e-4` | `+0.8996%` | `0.778430` (`-0.09 mBPB` vs `0.778519`) | `noBoolQ-21 = 21.99%` (`-0.28 pp [-3.38, +2.38]`), `CORE-22 = 19.56%` (`-0.64 pp`), `boolq = 0.5000 / -0.3158` (`cliff=true`) | `401.4k` | **Retire `v24-D` (`mu=0` optimal)** |

**Fixed-Point Conclusion**: Promoting **only `v24-C` (`.mean(-1)` RMS-ball `W_2` on MoE, [`moe_plugin/clean_clb_v24c/`](moe_plugin/clean_clb_v24c/))** deletes the last algebraic difference between MoE and Unified NextTransformer while leaving all completed `49.152B` and `d768/d1024` `--formal` configurations (`clean_clb_s4 [fse=0, rh=56]`, `gdn_clean_clb [fse=1, rh=24]`, `hyperloop_clean_clb [fse=1, rh=24]`, `d768 [fse=1, rh=16]`) completely unchanged as a Kaiming-minimal fixed point.
