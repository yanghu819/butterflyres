# ButterflyRes (`yanghu819/butterflyres`)

Reproducible research repository and single source of truth for **ButterflyRes** (`butterfly_res`) and follow-up residual working-memory architectures on **NextTransformer** (`Interactive-Active-AI/NextTransformer`).

> **Status & Provenance Note:** An official `--formal` 49.152B run of `butterfly_res` (`nextt-reference-50b-v1`, 46,875 updates, seed 42, pinned ClimbMix revision `915333b4…`, official 32K tokenizer `06258dc0…`, 189 validations, 6 full-prompt CORE-22 evaluations) is currently running. Only completed, audited measurements are claimed as formal results; early validation prefixes and archived prior notes in `overleaf/` are explicitly marked as non-final.

## Links

- **NextTransformer PR branches (fork)**:
  - Pure residual (`butterfly_res`): [`yanghu819/NextTransformer@butterfly-res`](https://github.com/yanghu819/NextTransformer/tree/butterfly-res) (frozen plugin & calibration `5dcdbe9`; GPU-verified tests & docs `dc32410`)
  - Next-gen (`butterfly_hydra`, 26L SO(8) + subspace N-gram + fused Triton Canon A–D): [`yanghu819/NextTransformer@butterfly-hydra`](https://github.com/yanghu819/NextTransformer/tree/butterfly-hydra) (frozen commit `6a0daee`, `+0.420%` FLOPs)
- **Checkpoints & verified resources (ModelScope)**: [`torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres)
- **Upstream proposal draft**: [PROPOSAL_ISSUE_DRAFT.md](PROPOSAL_ISSUE_DRAFT.md)
- **Live experiment log**: [EXPERIMENTS.md](EXPERIMENTS.md)

## Repository Layout

- `calibration/` — Official `nexttransformer.protocol.calibrate` outputs under audited `PyTorch 2.9.1+cu128` (`reference-aten-math-v2`) for `butterfly_res` (`+0.877%` FLOPs), `v56_sqrtnorm_so8` (`+0.900%` FLOPs), and `butterfly_hydra` (`+0.420%` FLOPs)
- `experiments/butterfly_canon/` — Completed 2.88B architecture iteration (`ButterflyRes` SO(8) + Walsh-8 write init + Canon A–D 4-tap causal depthwise convolutions, `+0.027%` FLOPs)
- `experiments/butterfly_v2/` — Next-gen pure-residual Temporal ButterflyRes (`26L / FFN 4736`, `+0.038%` FLOPs, zero N-gram tables, fused Triton `SiLU+RMSNorm` + `triton_canon4`, CPU-verified, pending GPU parity & scaling)
- `overleaf/` — Archived prior technical note & reference code backup (`2026-12-12`; prior internal results are **not** claimed as official audited NextTransformer results and are being independently reproduced under `--formal`)
- `EXPERIMENTS.md` — Verified gate results, 2.88B ablation results, and live 49.152B `--formal` progress

## Verified Checklist (NextTransformer Compliance)

- **Zero edits to shared core files**: pure plugin under `nexttransformer/methods/butterfly_res/`.
- **Cost proof (`PyTorch 2.9.1+cu128`, `reference-aten-math-v2`)**: `23L / D=1536 / FFN=6016`, `1,354,727,688` params, `4.7134 GFLOPs/token` (**`+0.877%`** vs SSSL anchor `4.6724 GFLOPs/token`, `unknown = {}`).
- **Causality & optimizer routing**: `smoke` & `target` `causal_max_abs = 0.0`; all `residual_maps.*` parameters routed to `adamw` (`weight_decay = 0.0`) via upstream `optimizer.py`; `save -> reload -> eval` parity `0.0`.
- **Upstream CI (CPU + H200 CUDA verified)**: `tests/test_butterfly_res.py` 10/10 passed on CPU-only & H200; `tests/test_butterfly_res_cuda.py` 3/3 passed on H200 (Triton vs pure-PyTorch forward & backward parity); full upstream fast CPU suite `1,066 passed, 0 failed`; `protocol.fingerprint`, `checks.changes`, `arena --scope`, and `docs/scripts/generate.py --check` all green.

## Official 49.152B `--formal` Progress (`butterfly_res`, In-Progress Prefix Only)

Periodic validation BPB (`41,943,040` tokens, `smoke: false`) and full-prompt CORE-22 (`truncation: none`, `maxEvaluatedTokens: 5835`) compared against published upstream NextTransformer records at identical steps *(in-progress prefix only; final 46,875-step audited BPB and 6-point CORE-22 pending completion)*:

| Method | `v8000` (↓) | `v16000` (↓) | `v24000` (↓) | `v32000` (↓) | `v40000` (↓) | `CORE@8k` (↑) | `CORE@16k` (↑) | `CORE@24k` (↑) | `CORE@32k` (↑) | `CORE@40k` (↑) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`butterfly_res` (this run, `--formal`)** | `0.764715` | `0.749389` | **`0.724958`** | **`0.699357`** | **`0.674058`** | `24.52%` | `25.76%` | `28.34%` | **`32.26%`** | **`35.06%`** | Running (`step 43,500 / 46,875` = `92.8%`, `v43250=0.664654`, **#1 BPB, #1 CORE@40k & #1 5-ckpt avg `29.19%`** of 51 models) |
| **`butterfly_hydra` (this run, `--formal`)** | **`0.758152`** | **`0.743163`** | *pending* | *pending* | *pending* | `24.28%` | **`26.60%`** | *pending* | *pending* | *pending* | Running (`step 16,050 / 46,875`, **#1 BPB & #1 CORE@16k** of 52 models, `+2.03%` CORE & `-0.01325` BPB vs `hydra`) |
| `hydra` (upstream #1) | `0.770694` | `0.756410` | `0.731680` | `0.705614` | `0.678251` | **`24.70%`** | `24.57%` | **`28.52%`** | `30.98%` | `34.77%` | Published (`37.04%` CORE, `0.65499` BPB) |
| `canon_depth_lab` (upstream) | `0.773124` | `0.758661` | `0.734493` | `0.707543` | `0.680440` | `23.31%` | `24.28%` | `26.85%` | `30.64%` | `35.06%` | Published (`35.92%` CORE, `0.65799` BPB) |
| `msar` (upstream #2) | `0.774931` | `0.760594` | `0.735540` | `0.708496` | `0.681188` | `22.09%` | `23.65%` | `27.01%` | `30.54%` | `33.38%` | Published (`36.75%` CORE, `0.65828` BPB) |
| `ngram_canon_attnres` (upstream) | `0.768214` | `0.755316` | `0.731215` | `0.704867` | `0.678048` | `23.84%` | `25.14%` | `27.93%` | `30.05%` | `33.27%` | Published (`35.51%` CORE, `0.65524` BPB) |
| `mhc` (upstream) | `0.774409` | `0.760442` | `0.735880` | `0.708806` | `0.681609` | `23.42%` | `23.72%` | `27.89%` | `29.28%` | `33.31%` | Published (`35.33%` CORE, `0.65891` BPB) |
| `attnres_full_canon_abcd` (upstream) | `0.772606` | `0.758901` | `0.734323` | `0.707355` | `0.680235` | `23.19%` | `23.98%` | `27.89%` | `29.21%` | `32.42%` | Published (`35.99%` CORE, `0.65775` BPB) |
| `dense_full` (upstream baseline) | `0.782494` | `0.769723` | `0.744111` | `0.715891` | `0.687806` | `21.57%` | `22.50%` | `24.01%` | `27.65%` | `30.58%` | Published (`33.10%` CORE, `0.66446` BPB) |

## Data & Checkpoints

Large datasets and training checkpoints are stored outside git on ModelScope: [`https://modelscope.cn/models/torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres).
