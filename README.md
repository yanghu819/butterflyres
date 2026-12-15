# ButterflyRes (`yanghu819/butterflyres`)

Reproducible research repository and single source of truth for **ButterflyRes** (`butterfly_res`) and follow-up residual working-memory architectures on **NextTransformer** (`Interactive-Active-AI/NextTransformer`).

> **Audited 49.152B Formal Result (2026-12-15):** `butterfly_res` has **completed** the official `nextt-reference-50b-v1` `--formal` benchmark (46,875 updates, 49.152B tokens, seed 42, single uninterrupted segment, 189 validations, 6 full-prompt CORE-22 evaluations, independent final BPB) and passed `nexttransformer.audit_run` (`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`). It sets a **new #1 overall Val BPB** (`0.655432` periodic / `0.652595` independent final), **#1 overall 6-checkpoint mean CORE** (`30.45%`), and **#1 Residual-family / #2 overall Final CORE-22** (`36.76%`, behind only Arena auto-research compound model `hydra` `37.04%`). Archived prior notes in `overleaf/` remain separated as non-formal references.

## Links

- **NextTransformer PR branches (fork)**:
  - Pure residual (`butterfly_res`, **audited formal result ready for PR**): [`yanghu819/NextTransformer@butterfly-res`](https://github.com/yanghu819/NextTransformer/tree/butterfly-res) (frozen plugin & calibration `5dcdbe9`; merged with latest upstream `main` & full audited formal result at `c4ac31a`)
  - Next-gen (`butterfly_hydra`, 26L SO(8) + subspace N-gram + fused Triton Canon A–D): [`yanghu819/NextTransformer@butterfly-hydra`](https://github.com/yanghu819/NextTransformer/tree/butterfly-hydra) (frozen commit `6a0daee`, `+0.420%` FLOPs, currently running 49.152B `--formal`)
- **Checkpoints & verified resources (ModelScope)**: [`torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres) (final `checkpoint_00046875` archived at commit `58ef70b7…`, `model.pt` SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca`)
- **Audited run record & audit JSON**: [`results/butterfly_res_49b_formal/`](results/butterfly_res_49b_formal/)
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

## Official 49.152B `--formal` Results (`nextt-reference-50b-v1`, Seed 42)

Audited final results (`butterfly_res`, `ok: true`, `final_status: "matched"`) and in-progress prefix (`butterfly_hydra`) compared against published upstream NextTransformer leaders:

| Method | Family | Periodic `val@46,875` (↓) | Final `val BPB` (↓) | Final `CORE-22` (↑) | 6-Ckpt Mean CORE (↑) | `CORE@16k` (↑) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| **`butterfly_res` (OURS, audited)** | **Residual** | **`0.655432`** (#1) | **`0.652595`** (#1) | **`36.76%`** (#1 Residual / #2 overall) | **`30.45%`** (#1) | `25.76%` | **Completed & Audited** (`ok: true`, `e7f25924…`) |
| **`butterfly_hydra` (OURS, `--formal`)** | Others | *running* | *running* | *running* | *running* | **`26.60%`** (#1) | Running (`step 19,150 / 46,875`, `v18750=0.734401`, `-0.01300` vs `hydra`) |
| `hydra` (upstream Arena #1) | Others | `0.657746` | `0.654993` | **`37.04%`** | `30.10%` | `24.57%` | Published (`1.78B` params incl. 335.5M n-gram + 162 Canon) |
| `msar` (upstream #2) | Residual | `0.661044` | `0.658278` | `36.75%` | `28.90%` | `23.65%` | Published |
| `attnres_full_canon_abcd` (upstream) | Residual | `0.660520` | `0.657754` | `35.99%` | `28.78%` | `23.98%` | Published |
| `canon_depth_lab` (upstream) | Others | `0.660721` | `0.657993` | `35.92%` | `29.34%` | `24.28%` | Published |
| `ngram_canon_attnres` (upstream) | Residual | `0.658060` | `0.655244` | `35.51%` | `29.29%` | `25.14%` | Published |
| `mhc` (upstream) | Residual | `0.661665` | `0.658908` | `35.33%` | `28.82%` | `23.72%` | Published |
| `dense_full` (upstream baseline) | Baseline | `0.667172` | `0.664460` | `33.10%` | `26.57%` | `22.50%` | Published |

## Data & Checkpoints

Large datasets and training checkpoints are stored outside git on ModelScope: [`https://modelscope.cn/models/torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres).
