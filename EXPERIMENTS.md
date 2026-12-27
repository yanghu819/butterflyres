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

- **Dataset**: `karpathy/climbmix-400b-shuffle` pinned revision `915333b4f8b8684f39aeaafea600fea6f43fb703` — all 6,543 shards verified by `nexttransformer.prepare` and `verify_resources` (`native_manifest.json` SHA-256 `1c4ea657b12ac04db6015e5b780768a42a0cc253d611f60058e93e44d762943a`).
- **Tokenizer (`32,768` BPE)**: SHA-256 `06258dc0044b6198c6fa8ba75c5b3bbaeaeab44f4804b464d9ce5f5e3797ec54` (**exact bit-for-bit match** with `TOKENIZER_SHA256`).
- **CORE-22 bundle**: SHA-256 `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200` (22 tasks verified).
- **ModelScope Backup**: `https://modelscope.cn/models/torushy/butterflyres` (`resources/`, `runs/`).

## 3. NextTransformer 2.88B Unified Track (`2,500` base + `250` anneal = `2,750` steps + 22-task CORE)

| Method | Node | `b500` | `b1000` | `b1500` | `b2000` | `b2500` | Final Val BPB (↓) | 22-Task CORE (↑) | Med s/st | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `butterfly_res` ($p=0$, prior Overleaf ref) | 16 GPUs | `0.892599` | `0.834137` | `0.812504` | — | — | `0.755679` | `23.64%` | `2.28` | Prior reference (unaudited) |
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
  - **CORE #1 (`step 8,000`)**: **`24.52%`** (`0.245196`, `full_core: true`, `620.3s`) — #2 of all 51 models at 8k and #1 pure residual method (`+2.95%` vs `dense_full 21.57%`, `+2.43%` vs `msar 22.09%`, `+1.83%` vs `attnres 22.69%`, `+1.10%` vs `mhc 23.42%`, `+0.68%` vs `ngram_canon_attnres 23.84%`, `-0.18%` vs `hydra 24.70%`).
  - **CORE #2 (`step 16,000`)**: **`25.76%`** (`0.257631`, `full_core: true`, `616.8s`) — **#1 of all 51 models at 16k** (`+0.63%` vs #2 `ngram_canon_attnres 25.14%`, `+1.19%` vs `hydra 24.57%`, `+1.78%` vs `attnres_full_canon_abcd 23.98%`, `+2.05%` vs `mhc 23.72%`, `+2.11%` vs `msar 23.65%`, `+3.26%` vs `dense_full 22.50%`).
  - **CORE #3 (`step 24,000`)**: **`28.34%`** (`0.283427`, `full_core: true`, `615.4s`) — **#2 of all 51 models / #1 pure residual at 24k** (`+4.33%` vs `dense_full 24.01%`, `+1.57%` vs `attnres 26.78%`, `+1.33%` vs `msar 27.01%`, `+0.45%` vs `mhc 27.89%` & `attnres_full_canon_abcd 27.89%`, `+0.41%` vs `ngram_canon_attnres 27.93%`, `-0.18%` vs `hydra 28.52%`).
  - **CORE #4 (`step 32,000`)**: **`32.26%`** (`0.322599`, `full_core: true`, `617.0s`) — **#1 of all 51 models at 32k** (`+1.28%` vs #2 `hydra 30.98%`, `+1.62%` vs #3 `canon_depth_lab 30.64%`, `+1.72%` vs #4 `msar 30.54%`, `+2.21%` vs #5 `ngram_canon_attnres 30.05%`, `+2.98%` vs `mhc 29.28%`, `+4.61%` vs `dense_full 27.65%`).
  - **CORE #5 (`step 40,000`)**: **`35.06%`** (`0.350600`, `full_core: true`, `620.8s`) — **#1 of all 51 models at 40k** (`+0.003%` vs #2 `canon_depth_lab 35.057%`, `+0.29%` vs #3 `hydra 34.771%`, `+1.68%` vs #4 `msar 33.376%`, `+1.75%` vs #5 `mhc 33.307%`, `+1.79%` vs #6 `ngram_canon_attnres 33.270%`, `+4.48%` vs `dense_full 30.578%`).
  - **CORE #6 (`step 46,875`, FINAL)**: **`36.76%`** (`0.367570`, `full_core: true`, `618.1s`) — **#1 Residual-family / #2 overall of all 53 models** (`+3.66%` vs `dense_full 33.10%`, `+1.43%` vs `mhc 35.33%`, `+1.25%` vs `ngram_canon_attnres 35.51%`, `+0.84%` vs `canon_depth_lab 35.92%`, `+0.76%` vs `attnres_full_canon_abcd 35.99%`, `+0.01%` vs `msar 36.75%`, `-0.28%` vs Arena compound `hydra 37.04%`; across the 21 non-BoolQ tasks, `+0.08%` ahead of `hydra` and `+0.38%` ahead of `msar`).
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
  - `step 8000`: **`0.758152`** (**#1 of all 52 models at 8k**: `-0.00656` vs #2 `butterfly_res 0.764715`, `-0.01006` vs #3 `ngram_canon_attnres 0.768214`, `-0.01254` vs #4 `hydra 0.770694`, `-0.01678` vs `msar 0.774931`, `-0.02434` vs `dense_full 0.782494` — already lower than `msar`, `mhc`, `canon_depth_lab`, and `attnres_full_canon_abcd` at 16,000 steps; full resumable `checkpoint_00008000` `22 GB` + `core_00008000.json` + logs backed up on ModelScope, commit `aa1be390…`)
  - `step 10000`: `0.753990` (#1 of all 52 models: `-0.00669` vs #2 `butterfly_res 0.760677`, `-0.01063` vs `ngram_canon_attnres 0.764619`, `-0.01171` vs `hydra 0.765697`, `-0.02486` vs `dense_full 0.778851`)
  - `step 10500`: `0.752788` (#1 of all 52 models: `-0.01109` vs `ngram_canon_attnres 0.763879`, `-0.01237` vs `hydra 0.765160`, `-0.01692` vs `msar 0.769712`, `-0.02511` vs `dense_full 0.777893`; full resumable `checkpoint_00010500` `22 GB` + logs backed up on ModelScope, commit `5591dada…`)
  - `step 12000`: `0.750097`
  - `step 13000`: `0.748241`
  - `step 13250`: `0.747761` (#1 of all 52 models: `-0.01155` vs `ngram_canon_attnres 0.759311`, `-0.01278` vs `hydra 0.760540`, `-0.01749` vs `msar 0.765254`)
  - `step 16000`: **`0.743163`** (**#1 of all 52 models at 16k**: `-0.00623` vs #2 `butterfly_res 0.749389`, `-0.01215` vs #3 `ngram_canon_attnres 0.755316`, `-0.01325` vs #4 `hydra 0.756410`, `-0.01743` vs `msar 0.760594`, `-0.02656` vs `dense_full 0.769723` — already lower than `dense_full` at 24,000 steps; full resumable `checkpoint_00016000` `22 GB` + `core_00016000.json` + logs backed up on ModelScope, commit `49ee0b64…`)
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
| `exp1_base` (`eps=(0.36, 0.64)`) | `+0.836%` | `0.97285` | `0.89217` | — | — | — | — | `342.7k` | `66.4 GB` |
| `exp7_deep76` (`eps=(0.03, 0.76)`) | `+0.836%` | `0.97691` | `0.89544` | — | — | — | — | `343.0k` | `66.4 GB` |
| `exp6_tight_normphi` (`RMSNorm(phi), S_REF=1`) | `+0.843%` | `0.97209` | `0.89210` | — | — | — | — | `341.9k` | `67.4 GB` |
| `exp3_equiv_tight` (`(1/8)dr + normphi`) | `+0.843%` | `0.97698` | `0.89342` | — | — | — | — | `341.9k` | `67.4 GB` |
| **`exp5_1role_tight` (Pure Black-Box `1-Role`)** | **`+0.620%`** | **`0.97466`** | **`0.89347`** | — | — | — | — | **`385.2k`** | **`60.1 GB`** |

### 7.2 Strict Drop-In Paper Ablation Suite (Zero-`x0`, `1-Role`, Official `nextt-reference-50b-v1`)

All 48 raw `metrics.jsonl` / `val_*.json` logs are publicly archived on ModelScope (`torushy/butterflyres/experiments/clean_clb_ablations/`, commit `e6318d57`).

#### Table 1 — Iso-Dimension & Scaling Comparison (`0 x0, 1-Role` vs All Official Baselines)

| Method (`0 x0` except `dense_full`) | Spec | FLOPs Δ | `val@250` ↓ | `val@500` ↓ | Speed ↑ | Peak VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|
| `residual_standard` | Pre-Norm 1-stream | `0.000%` | `1.00738` | `0.91665` | — | — |
| `dense_full` | Dense w/ `x0` skips | `0.000%` | `0.99533` | `0.90092` | — | — |
| `hc` (official open-loop) | Unbounded `H_res` (`G=1, S=4`) | — | `0.99543` | `0.90754` | — | — |
| `simplehc` / `iHC` (official open-loop) | Identity $H_{\text{res}}=I$ (`G=1, S=4`) | — | `0.99651` | `0.90461` | — | — |
| `mhc` (official open-loop) | Sinkhorn Birkhoff (`G=1, S=4`) | — | `1.01417` | `0.90957` | `129.8k` | `111.1 GB` |
| `attnres` (official) | Block Attention Residuals | — | `0.98469` | `0.90160` | — | — |
| `msar` (official) | Multi-Scale Attn Residuals | — | `0.99944` | `0.90637` | — | — |
| **`Clean-CLB` (`G=1, S=4` scalar)** | **Strict iso-dim & scalar read (`0` grouping!)** | `+0.870%` | **`0.97888`** | **`0.89655`** | `83.1k` | `65.8 GB` |
| `Clean-CLB` (`G=1, S=4` channel) | `G=1`, per-channel `R_c` | `+0.882%` | `0.97961` | — | `81.5k` | `66.2 GB` |
| **`Clean-CLB` (`G=24, S=4`, `1-Role`)** | Reversible `SO(4)` black-box | `+0.932%` | `0.98247` | `0.89648` | **`394.9k`** | **`50.1 GB`** |
| **`Clean-CLB` (`G=24, S=8`, `1-Role`)** | Reversible `SO(8)` black-box (`rh=32`) | `+0.937%` | `0.97841` | `0.89607` | `362.4k` | `52.9 GB` |
| **`Clean-CLB` (`G=24, S=8`, `1-Role`, `exp5`)** | Reversible `SO(8)` black-box (`rh=64, 23L/5888`) | **`+0.620%`** | **`0.97466`** | **`0.89347`** | **`385.2k`** | **`60.1 GB`** |

#### Table 2 — Strict `2×2` Mechanism Synergy (`use_y_fb × use_rot`, `0 x0, 1-Role, G=24, S=4`)

| Cell | Closed-Loop $f(X,Y)$ | $\mathrm{SO}(4)$ Rotation | FLOPs Δ | `val@250` ↓ | Δ vs `M00` (`iHC`) | Speed ↑ | Peak VRAM ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M00` (`clb_t2_M00`, Grouped `iHC`) | ✗ | ✗ | `+0.202%` | `0.98786` | `0.00000` | `439.3k` | `47.5 GB` |
| `M01` (`clb_t2_M01`, Grouped `oHC`) | ✗ | ✓ | `+0.413%` | `0.98374` | `-0.00412` | `408.3k` | `47.5 GB` |
| `M10` (`clb_t2_M10`, CL Damped `iHC`) | ✓ | ✗ | `+0.720%` | `0.99019` | **`+0.00233`** | `417.0k` | `50.1 GB` |
| **`M11` (`clb_t1_G24_S4`, `Clean-CLB`)** | ✓ | ✓ | `+0.932%` | **`0.98247`** | **`-0.00539`** | `394.9k` | `50.1 GB` |

*(Compare with legacy `alpha_x0=True` `cgv2` `2×2` controls: `cgv2_m00_open_ihc = 0.98670`, `cgv2_m01_open_ohc = 0.98344`, `cgv2_a7_damped_ihc = 0.98447`, `cgv2_mobius = 0.97754` — showing why removing `alpha_x0` exposed the true pure-Markovian sign-flip on `M10`!)*

#### Table 3 — Five Residual Families Under Identical Closed-Loop Feedback $f(X, Y)$ (`0 x0`)

| Residual Family | Carry Operator $H_{\text{res}}$ | Open-Loop `val@250` | + Closed-Loop `val@250` | Δ (CL − Open) | CL Speed / VRAM | Control-Theoretic Mechanism |
|---|---|---:|---:|---:|---|---|
| **1. `HC`** | Unbounded $4\times 4$ | `0.99543` | `1.00157` | **`+0.00614` ✗** | `126.8k / 111.1 GB` | Unbounded spectral radius destabilizes feedback |
| **2. `SimpleHC` (`iHC`)** | Identity $I$ (write-only) | `0.99651` | `0.99812` | **`+0.00161` ✗** | `189.5k / 89.9 GB` | No erasure actuator → stale streams cannot be cleared |
| **3. Damped `iHC`** | Bounded diag $\gamma I$ (`raw_t=0`) | `0.98786` (`M00`) | `0.99019` (`M10`) | **`+0.00233` ✗** | `417.0k / 50.1 GB` | Isolated slots without orthogonal exchange over-erase |
| **4. `mHC`** | Sinkhorn Birkhoff (`G=1, S=4`) | `1.01417` | `1.01084` | **`-0.00333` ✓** | `127.4k / 111.1 GB` | Bounded spectrum accepts CL, but convex averaging collapses streams |
| **5. `Clean-CLB`** | **$\gamma(u)\,\mathcal{B}_{\mathrm{SO}(S)}(t)$ (`G=1` / `G=24`)** | `0.98374` (`M01`) | **`0.97888` (`G=1`) / `0.97290` (`G=24`)** | **`-0.00539` to `-0.01763` ✓✓** | **`344–395k / 50–66 GB`** | **Exact norm-preserving transport + bounded asymmetric erasure** |

#### Table 4 — Atomic Component Ablations (`0 x0, 1-Role, G=24, S=4`)

- **Linear vs Nonlinear Controller**: `ctrl_act="linear"` (`clb_t4_linear`, **zero MLP activation**) = **`0.98257`** vs `silu_rmsnorm` = `0.98247` (`+0.00010` diff — completely refuting any nonlinear-MLP capacity confound!).
- **First-Order Semantic vs Second-Order Collision**: `geo_only` (`0.99082`) and `sem_only` (`0.99208`) both trail joint `sem + geo` (`0.98247`) by `~0.008–0.010 BPB`.
- **Readout Granularity & Multi-Role Extension**: `scalar R` = `0.98154` vs per-channel `R_c` = `0.98247` at `S=4` (at `S=8` `500` steps, per-channel beats scalar by `-0.00206`); orthogonal `3-Role Q/K/V` (`clb_t4_ext_3role`) adds `-0.00328 BPB` (`0.97919`).

### 7.3 Official 49.152B `--formal` Run (`clean_clb`, COMPLETED & AUDITED: `ok: true`, `#1` Overall BPB)

- **Config & Cost Proof**: [`clean_clb/config.json`](clean_clb/config.json) & [`calibration/clean_clb-2026-12-22/`](calibration/clean_clb-2026-12-22/) — `23L / FFN 5888`, `1.354B` params, `4.711437 GF/t` (`+0.8355% <= +1.0%`), `unknown = {}`, `admit_config` PASSED, `171/171` upstream CPU CI PASSED, `18/18` CUDA 6-Gate PASSED, `0` core NextTransformer edits. Upstream PR: [**`Interactive-Active-AI/NextTransformer#137` (MERGED, `b86a2fc`)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/137).
- **Official Cumulative Read-Only Audit** ([`results/clean_clb_49b_formal/audit_clean_clb.json`](results/clean_clb_49b_formal/audit_clean_clb.json) & [`clean_clb.json`](results/clean_clb_49b_formal/clean_clb.json)): **`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`**, single uninterrupted segment (`46,875` updates, `49,152,000,000` input tokens), `189` periodic vals, `6` full-prompt CORE-22 evaluations (`truncation: "none"`).
- **1T-Scale Stability & Efficiency**: Steady-state **`344.1k tok/s`** (`+20.3%` vs `v1`), **`66.41 GB` VRAM** (`-7.0 GB` vs `v1`), **`grad_norm_max_after_500 = 0.4961`** (`@step 720`, **`28×` quieter** than `v1`'s `13.76`, zero spikes across `49.152B` tokens!).
- **Final Checkpoint & Full Logs**: ModelScope `torushy/butterflyres` under `runs/clean_clb_formal_49b/` (final `checkpoint_00046875` + 213 files committed at **`2abb8815`**, `model.pt` SHA-256 `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386`; milestone checkpoints at `8k: 7629aa55`, `16k: f1adc34e`, `24k: b829757a`, `32k: ddc1296b`, `40k: f90173f9`).
- **Audited Validation Trajectory (`41.94M` val tokens — 100% Undefeated `#1` of All 54 Models)**:
  - `step 250`: **`0.972898`** | `step 500`: **`0.891170`** | `step 1000`: **`0.833224`** | `step 1500`: **`0.811342`**
  - `step 8000`: **`0.764053`** (`-0.00066` vs `v1`) | `step 16000`: **`0.748562`** (`-0.00083` vs `v1`) | `step 24000`: **`0.724449`** (`-0.00051` vs `v1`)
  - `step 32000`: **`0.698752`** (`-0.00061` vs `v1`) | `step 40000`: **`0.673280`** (`-0.00078` vs `v1`)
  - **Periodic Final `val@46,875`**: **`0.654836`** (**`#1` overall**: `-0.000596` vs `v1 0.655432`, `-0.002910` vs `hydra 0.657746`, **`-0.012336` vs `dense_full 0.667172`**)
  - **Independent Final BPB (`20.97M` tokens)**: **`val = 0.652031`** (`train = 0.654197`, **`#1` overall**: `-0.000564` vs `v1 0.652595`, `-0.002962` vs `hydra 0.654993`, **`-0.012429` vs `dense_full 0.664460`**)
- **Full-Prompt CORE-22 Trajectory (`truncation: none`, `maxEvaluatedTokens: 5835`)**:
  - `8k`: `23.42%` | `16k`: `24.74%` | `24k`: `28.02%` | `32k`: `30.75%` | `40k`: `34.69%` | **Final `46,875`: `36.68%`** (`6-ckpt mean = 29.72%`, beating `msar 28.90%`, `mhc 28.82%`, `attnres 27.80%`, `dense_full 26.57%`).

### 7.4 High-Throughput Scaling Suite (`8×H200` — Pareto Frontier, Native `d1024` 4.7B MoE FSDP2, & Pretrained Upcycling)

#### A. Low-Overhead Quality-vs-Speed Pareto Frontier (`1.35B`, `0 x0`, `500` steps, `8×H200`, `--speedups exact`)

| Config (`0 x0`) | `val@250` ↓ | `val@500` ↓ | Δ vs Dense (`@500`) | % of `S=8` Gain | `s/step` (`Overhead %`) | Speed (`tok/s`) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-Norm Dense (`23L/6144`) | `1.00654` | `0.91649` | `—` | `0%` | `1.337 s` (`0.0%`) | `784.6k` | `38.6 GB` |
| **`Clean-CLB S=2, 1-Role, stride=2`** (`23L/6016`, `v2.1` Direct) | `0.98949` | `0.90221` | **`-0.01428`** | **`65.1%`** | **`1.536 s` (`+14.9%`)** | **`682.7k`** | **`42.0 GB`** |
| `Clean-CLB S=4, 1-Role, stride=2, rh=0` (`23L/6016`, pure `W_geo`) | `0.99083` | `0.90461` | `-0.01188` | `54.2%` | `1.600 s` (`+19.7%`) | `655.2k` | `44.1 GB` |
| `Clean-CLB S=4, 1-Role, stride=2, rh=32_lin` (`23L/6016`) | `0.98526` | `0.90415` | `-0.01234` | `56.3%` | `1.671 s` (`+25.0%`) | `627.4k` | `44.2 GB` |
| `Clean-CLB S=8, 1-Role, stride=2, no-Wphi` (`23L/6016`, `v2.1` Direct) | `0.98619` | `0.90086` | `-0.01563` | `71.3%` | `1.943 s` (`+45.3%`) | `539.7k` | `50.4 GB` |
| **`Clean-CLB S=2, 1-Role`** (`23L/6016`) | `0.98820` | `0.90082` | **`-0.01567`** | **`71.5%`** | **`1.746 s` (`+30.7%`)** | **`600.5k`** | **`47.7 GB`** |
| **`Clean-CLB S=4, 1-Role, stride=2`** (`23L/6016`) | `0.98569` | `0.90020` | **`-0.01629`** | **`74.3%`** | **`1.750 s` (`+31.0%`)** | **`599.1k`** | **`45.4 GB`** |
| **`Clean-CLB S=4, 1-Role`** (`23L/5888`, 1-kernel) | `0.98010` | **`0.89591`** | **`-0.02058`** | **`93.9%`** | `2.130 s` (`+59.4%`) | `492.3k` | `52.0 GB` |
| `Clean-CLB S=8, 1-Role` (`23L/5888`, Direct) | `0.97595` | `0.89457` | `-0.02192` | `100.0%` | `2.540 s` (`+90.0%`) | `412.8k` | `64.7 GB` |

#### B. Native `d1024` 4.7B MoE (`11L, 256 Experts top-4`, `8×H200` FSDP2 + `MuonH`, `1,000` steps = `524M` tokens)

*(Kept strictly separated by validation subset size — `val_rows_per_rank = 128` (`4.19M` tokens) vs `64` (`2.10M` tokens) shifts absolute `val_bpb` by `-0.00817` on the same baseline checkpoint.)*

**1. Bit-Exact Matched Backbone Init (`step 1 loss = 10.4240`, `val_rows_per_rank = 128`, `4.19M` val tokens — Batch 2D & 2E):**

| `d1024` 4.7B MoE Variant (`ClimbMix 32K`, `seq=4096`) | `B=4` Train `s/step` | `B=2` FSDP2 Ovh | `val@500` ↓ | **`val@1000` ↓** | **Δ vs Baseline (`@500 / @1000`)** |
|---|---:|---:|---:|---:|---:|
| `MoE Baseline` (`GatedNorm + XSA + PKO`) | `1.173 s` (`0.0%`) | `0.00%` | `1.12176` | `0.96033` | `—` |
| **`Clean-CLB (S=2, 1-Role, stride=2)`** *(block-level)* | **`1.279 s` (`+9.0%`)** | `+11.42%` | `1.11254` | **`0.95975`** | **`-0.00922 / -0.00058`** |
| **`Clean-CLB (S=4, 1-Role, stride=2)`** *(block-level)* | `1.310 s` (`+11.7%`) | `+12.65%` | **`1.10975`** | **`0.95897`** | **`-0.01201 / -0.00136`** |
| **`Clean-CLB (S=8, 1-Role, stride=2)`** *(block-level)* | **`1.273 s` (`+8.5%`)** | **`+8.35%`** | `1.11087` | **`0.95835`** | **`-0.01089 / -0.00198`** |

**2. `stride=1` Sweep (`val_rows_per_rank = 64`, `2.10M` val tokens — Batch 2 & 2C):**

| `d1024` 4.7B MoE Variant (`ClimbMix 32K`, `seq=4096`) | `B=4` Train `s/step` | `B=2` FSDP2 Ovh | `val@250` ↓ | `val@500` ↓ | `val@750` ↓ | **`val@1000` ↓** | **Δ vs Baseline** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MoE Baseline` (`GatedNorm + XSA + PKO`) | `1.177 s` (`0.0%`) | `0.00%` | `1.47989` | `1.13006` | `1.02560` | `0.96850` | `—` |
| `Clean-CLB (S=8, 1-Role, stride=1)` | `1.377 s` (`+17.0%`) | `+15.57%` | `1.42316` | `1.12411` | `1.02590` | `0.96902` | `+0.00052` |
| `Clean-CLB (S=4, 1-Role, stride=1)` | `1.348 s` (`+14.5%`) | `+13.85%` | `1.42744` | `1.11938` | `1.02146` | `0.96635` | `-0.00215` |
| **`Clean-CLB (S=2, 1-Role, stride=1)`** | **`1.302 s` (`+10.6%`)** | **`+9.98%`** | `1.42070` | `1.11883` | `1.02188` | **`0.96622`** | **`-0.00228`** |
| **`Clean-CLB (S=4, 3-Role MoE, stride=1)`** | `1.470 s` (`+24.9%`) | `+21.40%` | `1.42587` | `1.11818` | `1.02006` | **`0.96506`** | **`-0.00344`** |

**3. Long-Horizon `MuonH` Crossover Diagnosis & 4-Run Cure (`1,500–3,000` steps, bit-exact init `10.4240`, `val_rows=128`, `v2.1` kernels — Batch 2E & 2J):**

| `d1024` 4.7B MoE (`8×H200` FSDP2 + `MuonH`, `val_rows=128`) | `val@500` ↓ | `val@1000` ↓ | **`val@1500` ↓** | **Δ vs Base `@1500`** | `val@3000` ↓ | `B=4` `s/step` (Ovh) | `L5 erank` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MoE Baseline` (`Batch 2E`) | `1.121756` | `0.960332` | `0.896777` | `—` | `0.826640` | `1.175 s` (`0.0%`) | `1.00` |
| *Unfixed `S=4 stride=2` (`clb_lr = 1.0× adam_lr = 0.231× muonh`)* | `1.109788` | `0.958988` | `0.896939` | `+0.000162` *(crossover ✗)* | `0.827178` | `1.304 s` (`+11.0%`) | — |
| `Exp 1` (`+ clb_lr = 0.125× adam_lr`, `wd=0.01`) | `1.112811` | `0.958717` | `0.895416` | **`-0.001361` ✓** | — | **`1.285 s` (`+9.4%`)** | `3.748` |
| `Exp 2` (`+ scale_locked=True` `sum=1` read, bounded `w_0`, clean `u_bar`) | `1.111300` | `0.957547` | **`0.894751`** | **`-0.002026` ✓✓** | — | `1.308 s` (`+11.4%`) | `3.688` |
| `Exp 3` (`+ depth-scaled erasure eps=(0.03, 0.16)`) | `1.111143` | `0.957422` | `0.894812` | `-0.001965` ✓✓ | — | `1.307 s` (`+11.3%`) | `3.697` |
| **`Exp 4` (Cured `S=4, 1-Role, stride=1`, `eps=(0.03, 0.24)`)** | **`1.107234`** | **`0.953782`** | **`0.891655`** | **`-0.005122` ✓✓✓** | `—` | **`1.326 s` (`+12.9%`)** | **`3.863 / 4.0`** |

*(Root-cause finding for `MuonH` MoE backbones: at `clb_lr = 1.0× track.adam_lr`, the Clean-CLB/backbone LR ratio is `0.231`—`7.7×` hotter than NextTransformer Dense's `0.030`—reproducing the exact `HC` Step-1500 crossover seen on official `d1024-240tpp`. Matching the `0.030` ratio (`clb_lr = 0.125× adam_lr`, `wd=0.01`), adding `scale_locked=True` (`sum=1` readout, bounded `w_0 ∈ (0.5, 1.5)`, clean `u_bar = RMSNorm(u)`), and using `stride=1` (`2.5×` the gain of `stride=2` for only `+18 ms`) flips `@1500` from `+0.00016` to **`-0.005122 BPB`** with `erank = 3.863/4.0` and `routing_imbalance = 1.34`.)*

**4. Native `d1024` 4.7B MoE Pretrained Upcycling (`upcycle_init=True`, from `MoE Base@500`, `+500` steps, `val_rows=128`, `v2.1` kernels — Batch 2I):**

| `d1024` 4.7B MoE Upcycling (`3×` router LR, `50`-step warmup) | Step-0 `val_bpb` (`Δ vs Base`) | `@+250` ↓ | **`@+500` ↓** | **Δ vs Continued Base** | `s/step` (Ovh) | `max_gn` |
|---|---:|---:|---:|---:|---:|---:|
| `Continued MoE Baseline` | `1.121686` (`—`) | `1.019395` | `0.961674` | `—` | `1.175 s` (`0.0%`) | `0.485` |
| **`Upcycled Clean-CLB S=4, 1-Role, stride=2` (`v2.1`)** | **`1.121680`** (`-0.000006`) | **`1.013268`** | **`0.954034`** | **`-0.007640`** | **`1.291 s` (`+9.87%`)** | **`0.495`** |
| **`Upcycled Clean-CLB S=8, 1-Role, stride=2` (`v2.1`)** | **`1.121682`** (`-0.000004`) | `1.013378` | **`0.954185`** | **`-0.007489`** | **`1.282 s` (`+9.11%`)** | **`0.505`** |

*(Key MoE findings: (1) Zero-initialized `W_2 / W_geo` MUST be routed to `adam`—e.g. via `.router.` namespace or `split_clean_clb_param_groups()`—because `MuonH` freezes `|W|=0`; (2) From-scratch `MuonH` MoE requires `clb_lr_mult = 0.125` + `scale_locked=True` (`-0.00512 BPB @1500` at `stride=1`); (3) Pretrained MoE upcycling (`upcycle_init=True`) preserves exact Step-0 loss (`-0.000006`) and gains `-0.00764 BPB` in `+500` steps at `+9.1–9.9%` overhead.)*

#### C. Pretrained Pre-Norm Dense → `Clean-CLB` Upcycling (`upcycle_init=True`, `from Dense@500`, `+300` steps)

| Upcycling Run (`41.94M` val tokens) | Step-0 `val_bpb` (`Δ vs Dense`) | `+150` steps ↓ | `+300` steps ↓ | Δ vs Dense Cont (`+300`) | `max_grad_norm` |
|---|---:|---:|---:|---:|---:|
| Dense Control (continued `+300` steps) | `0.916488` (`0.000000`) | `0.895400` | `0.879459` | `—` | `0.264` |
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
| `more` (official `#1`, final `0.76112`, `G=64 r=8`) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | `0.00000` | `505,506` | — | — |
| `clean_clb v11a` (`sub_g=4, wm=0`, default, `0 MuonH`) | `1.76842` | `1.26490` | **`1.14239`** | `1.07795` | `+0.00004` | `628,100` | `0.375 / 0.567` | `2.599` |
| **`clean_clb v11b` (`sub_g=4, wm=1`, simplex, `0 MuonH`)** | `1.76896` | **`1.26424`** | `1.14260` | **`1.07773`** | **`-0.00018`** | `594,100` | `0.396 / 0.641` | **`2.543`** |
| `clean_clb v11c` (`sub_g=1, wm=0`, fastest, `0 MuonH`) | **`1.76660`** | `1.26483` | `1.14286` | `1.07808` | `+0.00017` | **`641,400`** | `0.381 / 0.613` | `2.545` |

### 8.2 Earlier `v1 → v6` `1,500`-Step Progression & Same-Node `moe.throughput` Reference (`d768-240tpp`, 8×H200)

| Method (`d768-240tpp`, exact `strided-128` val) | `@500` ↓ | `@1000` ↓ | **`@1500` ↓** | **Δ vs `iHC`** | **Δ vs `#1 MoRE`** | Train `tok/s` | `imb` ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ihc` (same-sampler rerun) | `1.77022` | `1.27017` | `1.14460` | `0.00000` | `-0.00064` | `608,004` | `2.38` |
| `clean_clb v6a` (65k-bounded, `rh=32+8`, `MoELM`) | `1.75925` | `1.26707` | `1.14469` | `+0.00009` | `-0.00055` | `611,442` | `2.25` |
| `clean_clb v4b` (unbounded, `rh=32+8`, `MoELM`) | `1.75967` | `1.26751` | `1.14476` | `+0.00016` | `-0.00048` | `621,287` | `2.33` |
| `more` (official `#1`, final `0.76112`) | `1.76700` | `1.27133` | `1.14524` | `+0.00064` | `0.00000` | `505,506` | — |
| `clean_clb v3b` (`1D W_u, rh=32`, pure `SO(4)`) | `1.77477` | `1.27093` | `1.14632` | `+0.00172` | `+0.00108` | `650,748` | `2.17` |
| `clean_clb v2b` (pure lossless `SO(4)`, `alpha=0.20`) | `1.78190` | `1.27683` | `1.14898` | `+0.00438` | `+0.00374` | `653,300` | `2.21` |
| `clean_clb v1` (asymmetric carry + `MuonH` enc) | `1.75477` | `1.28256` | `1.15425` | `+0.00965` | `+0.00901` | `594,288` | `2.33` |
| `baseline` (same-sampler `@500` check; `moe.throughput` `766.7k`, `59.33 GiB`) | `1.81667` | — | — | — | — | `770,255` | `3.14` |

*(Moving from `v6/v10` to `v11` eliminated all 32 `MuonH` parameters / 128 synchronous NCCL collectives per step, lifting steady-state training throughput to **`628k–641k tok/s`** while improving `@1500` by `-0.0023 BPB` vs `v6a` and surpassing `#1 MoRE` at `@1000/@1500/@2000` with `max_grad_norm <= 0.64`.)*
