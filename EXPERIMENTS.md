# ButterflyRes Experiments & Reproduction Log

Single source of truth for all runs conducted on 8× NVIDIA H200 (141 GB) nodes (`PyTorch 2.9.1+cu128`, `Triton 3.5.1`, `NCCL 2.27.5`, BF16, SDPA).

## 1. Pre-Scale Gate & Calibration (`PyTorch 2.9.1+cu128`)

All plugins verified with zero edits to shared `NextTransformer` core files:

| Method | Smoke Causal | Target Causal | Params | `b=512, T=2048` FLOPs | Δ vs Dense (`4.6724`) | `unknown` Ops | Opt Routing (`adamw wd=0`) | Save/Reload Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `butterfly_res` | `0.0` | `0.0` | `1,354,727,688` | `4.7134 GF/t` | `+0.877%` | `{}` | `323/323` | `0.0` |
| `v56_sqrtnorm_so8` | `0.0` | `0.0` | `1,354,798,344` | `4.7144 GF/t` | `+0.900%` | `{}` | `369/369` | `0.0` |
| `butterfly_canon` | `0.0` | `0.0` | `1,348,027,144` | `4.6737 GF/t` | `+0.027%` | `{}` | `323/323` + Canon | `0.0` |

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
| `butterfly_canon` ($p=0$ + Walsh-8 + Canon A–D, Node B) | 8× H200 | **`0.889290`** | **`0.831150`** | *pending* | *pending* | *pending* | *pending* | *pending* | `6.71` | **Running** (step 1300/2750; `-0.00273` vs `butterfly_res` `0.833875`, `-0.00758` vs `hydra` `0.838728` at `+0.027%` FLOPs) |

**Selection Decision:** `butterfly_res` ($p=0$) outperformed `v56_sqrtnorm_so8` ($p=0.5$) at 2.88B on both annealed val BPB (`0.755679` vs `0.757467`) and 22-task CORE (`23.64%` vs `23.43%`), so `butterfly_res` was selected for the official 49.152B `--formal` run while Node B evaluates `butterfly_canon`.

## 4. Official 49.152B `--formal` Run (`butterfly_res`, Node A 8× H200)

- **Config & Cost Proof**: `configs/residual/butterfly_res.json` + `evidence/costs/butterfly_res-2026-12-12/` (`4.7134 GF/t`, `+0.877%` vs SSSL anchor).
- **Frozen Fork Commit**: `yanghu819/NextTransformer@butterfly-res` (`5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4`; tests & docs at `c17ccde`).
- **Execution**: 1 node × 8 H200, `--micro-batch 8 --eval-batch 8 --speedups exact --formal --resume auto --rolling-every 500 --rolling-keep 2`, BF16, SDPA, `PyTorch 2.9.1+cu128`. Steady-state `3.68 s/step` (`285k tok/s`, peak `73.4 GB`, checkpoint `9.6 GB`), ~52 h total ETA.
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
  - `step 2500`: `0.792111` (published `hydra`: `0.796848`, `attnres_full_canon_abcd`: `0.799487`, `msar`: `0.801847`, `dense_full`: `0.806198`; rolling pruning verified with `checkpoint_00002000` & `checkpoint_00002500`, 61 GB steady free on `/ssd`)
  - *CORE-22 checkpoints (`8k, 16k, 24k, 32k, 40k, 46,875`) and final independent BPB pending completion.*
