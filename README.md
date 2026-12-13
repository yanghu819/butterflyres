# ButterflyRes (`yanghu819/butterflyres`)

Reproducible research repository and single source of truth for **ButterflyRes** (`butterfly_res`) and follow-up residual working-memory architectures on **NextTransformer** (`Interactive-Active-AI/NextTransformer`).

> **Status & Provenance Note:** An official `--formal` 49.152B run of `butterfly_res` (`nextt-reference-50b-v1`, 46,875 updates, seed 42, pinned ClimbMix revision `915333b4…`, official 32K tokenizer `06258dc0…`, 189 validations, 6 full-prompt CORE-22 evaluations) is currently running. Only completed, audited measurements are claimed as formal results; early validation prefixes and archived prior notes in `overleaf/` are explicitly marked as non-final.

## Links

- **NextTransformer PR branch (fork)**: [`yanghu819/NextTransformer@butterfly-res`](https://github.com/yanghu819/NextTransformer/tree/butterfly-res) (frozen plugin & calibration commit `5dcdbe9`; tests & docs `c17ccde`)
- **Checkpoints & verified resources (ModelScope)**: [`torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres)
- **Upstream proposal draft**: [PROPOSAL_ISSUE_DRAFT.md](PROPOSAL_ISSUE_DRAFT.md)
- **Live experiment log**: [EXPERIMENTS.md](EXPERIMENTS.md)

## Repository Layout

- `calibration/` — Official `nexttransformer.protocol.calibrate` outputs under audited `PyTorch 2.9.1+cu128` (`reference-aten-math-v2`) for `butterfly_res` (`+0.877%` FLOPs) and `v56_sqrtnorm_so8` (`+0.900%` FLOPs)
- `experiments/butterfly_canon/` — Active 2.88B architecture iteration (`ButterflyRes` SO(8) + Walsh-8 write init + Canon A–D 4-tap causal depthwise convolutions, `+0.027%` FLOPs)
- `overleaf/` — Archived prior technical note & reference code backup (`2026-12-12`; prior internal results are **not** claimed as official audited NextTransformer results and are being independently reproduced under `--formal`)
- `EXPERIMENTS.md` — Verified gate results, 2.88B ablation results, and live 49.152B `--formal` progress

## Verified Checklist (NextTransformer Compliance)

- **Zero edits to shared core files**: pure plugin under `nexttransformer/methods/butterfly_res/`.
- **Cost proof (`PyTorch 2.9.1+cu128`, `reference-aten-math-v2`)**: `23L / D=1536 / FFN=6016`, `1,354,727,688` params, `4.7134 GFLOPs/token` (**`+0.877%`** vs SSSL anchor `4.6724 GFLOPs/token`, `unknown = {}`).
- **Causality & optimizer routing**: `smoke` & `target` `causal_max_abs = 0.0`; all `residual_maps.*` parameters routed to `adamw` (`weight_decay = 0.0`) via upstream `optimizer.py`; `save -> reload -> eval` parity `0.0`.
- **Upstream CI (CPU fast suite)**: `tests/test_butterfly_res.py` 10/10 passed; full suite `1,066 passed, 0 failed`; `protocol.fingerprint`, `checks.changes`, and `arena --scope` all green. (CUDA Triton parity test `tests/test_butterfly_res_cuda.py` will also be executed on H200 prior to opening the formal PR.)

## Official 49.152B `--formal` Progress (`butterfly_res`, Early Prefix Only)

Early periodic validation BPB (`41,943,040` tokens, `smoke: false`) compared against published upstream NextTransformer records at identical steps *(early prefix is indicative only; final 46,875-step audited BPB and 6-point full-prompt CORE-22 pending completion)*:

| Method | `v250` (↓) | `v500` (↓) | `v750` (↓) | `v1000` (↓) | Status |
|---|---:|---:|---:|---:|---|
| **`butterfly_res` (this run, `--formal`)** | **`0.979070`** | **`0.892901`** | **`0.855352`** | **`0.833875`** | Running (`step 1,040 / 46,875`) |
| `hydra` (upstream published) | `0.984522` | `0.898457` | — | `0.838728` | Published (`37.04%` final CORE) |
| `attnres_full_canon_abcd` (upstream) | `0.981015` | `0.899395` | — | `0.841256` | Published (`35.99%` final CORE) |
| `attnres` (upstream) | `0.984686` | `0.901601` | — | `0.843815` | Published (`34.00%` final CORE) |
| `dense_full` (upstream baseline) | `0.995326` | `0.900919` | — | `0.844877` | Published (`33.10%` final CORE) |
| `msar` (upstream) | `0.999438` | `0.906368` | — | `0.845157` | Published (`36.75%` final CORE) |
| `mhc` (upstream) | `1.014167` | `0.909574` | — | `0.846212` | Published (`35.33%` final CORE) |

## Data & Checkpoints

Large datasets and training checkpoints are stored outside git on ModelScope: [`https://modelscope.cn/models/torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres).
