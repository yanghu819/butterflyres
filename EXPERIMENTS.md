# ButterflyRes Experiments & Reproduction Log

Single source of truth for all runs on `gpu01` (8× NVIDIA H200 141GB, `PyTorch 2.9.1+cu128`, `Triton 3.5.1`, `NCCL 2.27.5`).

## 1. Pre-Scale Gate Verification (`pre_scale_gate.py`, 2026-12-12)

Both plugins installed natively into `nexttransformer/methods/` (zero edits to shared `NextTransformer` core files) and verified against latest `Interactive-Active-AI/NextTransformer` HEAD:

| Method | Smoke Causal | Target Causal | Params | `b=512, T=2048` FLOPs | Δ vs Dense (`4.6724`) | `unknown` Ops | Opt Routing (`adamw wd=0`) | Save/Reload Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v56_sqrtnorm_so8` | `0.0` | `0.0` | `1,354,798,344` | `4.7144 GF/t` | `+0.900%` | `{}` | `369/369` | `0.0` |
| `butterfly_res` | `0.0` | `0.0` | `1,354,727,688` | `4.7134 GF/t` | `+0.877%` | `{}` | `323/323` | `0.0` |

## 2. Official Tokenizer & CORE Provenance

- **Tokenizer (`32,768` BPE)**: Trained on ClimbMix pinned revision `915333b4f8b8684f39aeaafea600fea6f43fb703` → SHA-256 `06258dc0044b6198c6fa8ba75c5b3bbaeaeab44f4804b464d9ce5f5e3797ec54` (**exact bit-for-bit match** with `TOKENIZER_SHA256`).
- **CORE-22 bundle**: SHA-256 `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200` (22 tasks verified).
- **ModelScope Backup**: `https://modelscope.cn/models/torushy/butterflyres` (`resources/`).

## 3. NextTransformer 2.88B Unified Track (`2,500` base + `250` anneal = `2,750` steps + 22-task CORE)

| Method | Hardware | `b500` | `b1000` | `b1500` | `b2000` | `b2500` | Final Val BPB (↓) | 22-Task CORE (↑) | Med s/st | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `butterfly_res` ($p=0$, Overleaf ref) | 16 GPUs | `0.892599` | `0.834137` | `0.812504` | — | — | `0.755679` | `23.64%` | `2.282` | Reference |
| `v56_sqrtnorm_so8` ($p=0.5$, gpu01) | 8× H200 | `0.891579` | `0.834300` | `0.812899` | `0.801221` | `0.793375` | `0.757467` | `23.43%` | `3.79` | Done 2026-12-12 21:12 CST; ckpt on ModelScope `runs/v56_sqrtnorm_so8_2p88b` |
| `butterfly_canon` ($p=0$ + Walsh-8 + Canon A–D, gpu02) | 8× H200 | *running* | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* | *running* | **Running** (launched 2026-12-13 11:46 CST; `+0.027%` FLOPs, `1.348B` params) |

**Decision:** `butterfly_res` ($p=0$) beats `v56_sqrtnorm_so8` at 2.88B on both final val BPB (`0.755679` vs `0.757467`) and CORE (`23.64%` vs `23.43%`), and it is the variant with the 49B reference result. **`butterfly_res` is the 49.152B formal candidate.** Caveat: the `butterfly_res` 2.88B numbers come from the Overleaf reference (16 GPUs, other platform), not a rerun on gpu01.

## 4. NextTransformer 49.152B Formal Target (Current Upstream SOTA)

| Rank | Method | Final BPB (↓) | Val BPB (↓) | 22-Task CORE (↑) | Notes |
|---:|---|---:|---:|---:|---|
| 1 | `hydra` | `0.65499` | `0.65775` | `37.04%` | 27L AttnRes-Canon + 335M hashed n-gram tables |
| 2 | `msar` | `0.65828` | `0.66104` | `36.75%` | Multi-stream AttnRes + temporal conv |
| 6 | `mhc` | `0.65891` | `0.66167` | `35.33%` | Manifold-Constrained Hyper-Connections |
| 12 | `attnres` | `0.66022` | `0.66296` | `34.00%` | Block AttnRes |
| 20 | `dense_full` | `0.66446` | `0.66717` | `33.10%` | Dense Baseline |
| **Target** | **`butterfly_res` ($p=0$ ref)** | **`0.65258`** | — | **`37.30%`** | Beats #1 `hydra` by `+0.26%` CORE / `-0.00241` BPB |
| **Running** | **`butterfly_res` (`--formal`, 8× H200)** | *running* | *running* | *running* | Step 540/46,875: `v250=0.979070`, `v500=0.892901` (`-0.00556` vs `#1 hydra` `0.898457`), `3.68 s/st`, ckpt `9.6G` OK |

## 5. 49.152B Formal Run (`butterfly_res`, Launched 2026-12-13 11:25 CST)

- Full ClimbMix: all 6,543 shards on gpu01; `prepare.py` passed; `verify_resources` OK (`native_manifest` sha256 `1c4ea657…`).
- Admitted config `configs/residual/butterfly_res.json` + cost proof `evidence/costs/butterfly_res-2026-12-12/` (`4.7134 GF/t`, `+0.877%`).
- Frozen source: `yanghu819/NextTransformer@butterfly-res` (`5dcdbe9`), plugin bytes identical on gpu01.
- 3-step `--formal` smoke verified: `--speedups exact` matches default loss to 1e-7, cuts peak VRAM `79.8 → 73.4 GB`, speeds up `3.98 → 3.69 s/step` (`284.2k tok/s`), checkpoint size `9.3 GB`.
- Output: `/ssd/modelscope-cache/butterflyres_runs/butterfly_res_formal` (`--rolling-every 500 --rolling-keep 2`, 81 GB free on `/ssd`). Estimated ~52 h total on 8× H200 (46,875 updates + 189 val + 6 CORE-22).
