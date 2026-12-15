# New method proposal: ButterflyRes (`butterfly_res`)

## Summary

We propose adding **ButterflyRes** (`butterfly_res`, display family `residual`), a strictly token-wise 8-stream orthogonal residual working memory that replaces the single residual stream (`x <- x + y`) with an exact 3-stage 12-angle hypercube **Butterfly-Givens $\mathrm{SO}(8)$** rotation per sublayer, without any temporal convolutions, n-gram lookup tables, or edits to shared core files.

## Mechanism

- **8-stream grouped state**: Each token carries $S=8$ streams partitioned into $G=24$ groups of $D_h=64$ channels (`[B, T, 24, 8, 64]`), initialized by broadcasting the token embedding across all 8 streams.
- **Role-specific dynamic read (`ReadRouter`)**: Uses stream-wise RMS energy $e_x$ and shared slot-key alignment $s_r = \langle \hat{X}, K \rangle$ through an uncaged adaLN-Zero bottleneck (`rank=56`, zero-initialized `W_r2`) to produce 3 distinct stream mixes for Attention $Q/K/V$ and 1 mix for MLP.
- **Orthogonal $\mathrm{SO}(8)$ butterfly carry + match-routed write (`WriteRouter`)**: Computes output-to-stream alignment $m = \langle \hat{X}, \hat{y} \rangle$ and key match $s_y$ alongside $[e_x, \bar{\delta r}]$, predicting 12 Givens angles $\theta$, write deltas $\delta w$, and per-stream gates $g$ (`W_p2` zero-initialized for exact Step-0 identity):
  $$X \leftarrow (1 + g) \odot \mathrm{ButterflySO8}(X, \theta) + (W_c + \delta w) \odot y$$
  Even and odd sublayers alternate butterfly stride orders $(1, 2, 4)$ and $(4, 2, 1)$.
- **Fused Triton kernels + pure-PyTorch fallback**: Single-warp Triton kernels fuse read stats, read reduction, write stats, and `ButterflySO8` + write + next-sublayer read stats; a pure-PyTorch path runs on CPU / FakeTensor audits and is parity-tested against Triton.
- **Optimizer ownership**: All `residual_maps.*` parameters are automatically routed to AdamW with `weight_decay=0.0` via upstream `nexttransformer/training/optimizer.py` (zero edits to shared files); unused shell scalars (`resid_lambdas`, `x0_lambdas`, `backout_lambda`) are declared in `frozen`.

## Calibration & Completed Formal Result (`nextt-reference-50b-v1`, Seed 42)

- **Project repository & artifacts**: [`yanghu819/butterflyres`](https://github.com/yanghu819/butterflyres) · Final checkpoint & training logs on ModelScope: [`torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres) (`checkpoint_00046875/model.pt`, SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca`)
- **Fork branch & commits**: [`yanghu819/NextTransformer@butterfly-res`](https://github.com/yanghu819/NextTransformer/tree/butterfly-res) (frozen plugin & calibration `5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4`; merged with upstream `main` and full audited formal result at `c4ac31a`)
- **Calibrated geometry** (`PyTorch 2.9.1+cu128`, `reference-aten-math-v2`):
  - `layers = 23`, `width = 1536`, `heads = 12`, `mlp_width = 6016`, `window_pattern = "L"`, `options = {"streams": 8, "groups": 24, "rank": 56}`
  - Parameters: `1,354,727,688` · Training FLOPs/token: `4.713380 GFLOPs/token` (**`+0.877%`** vs SSSL anchor `4.672398 GFLOPs/token`, `unknown = {}`)
- **Audited 49.152B Formal Result** (single uninterrupted segment, 8× H200, micro-batch 8 × accum 8, BF16, SDPA, `--speedups exact`, `coreContext: truncation="none"`):
  - **Audit**: `nexttransformer.audit_run` passes (`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`, 189 validations, 6 full CORE-22 evaluations, independent final BPB).
  - **Periodic Val BPB (`step 46,875`)**: **`0.655432`** (`-0.01174` vs Dense Baseline `0.667172`, `-0.00231` vs Hydra `0.657746`, `-0.00561` vs MSAR `0.661044`) — lowest of all published runs.
  - **Independent Final Val BPB**: **`0.652595`** (`-0.01187` vs Dense Baseline `0.664460`, `-0.00240` vs Hydra `0.654993`, `-0.00568` vs MSAR `0.658278`) — lowest of all published runs.
  - **Final CORE-22 (`step 46,875`)**: **`36.7570`** (`+3.66` vs Dense Baseline `33.0952`, `+1.43` vs mHC `35.3278`, `+0.76` vs AttnRes-Canon `35.9921`, `+0.01` vs MSAR `36.7452`, `-0.28` vs Hydra `37.0390`) — highest in the Residual family and #2 overall.
  - **6-Checkpoint Mean CORE (`8k..46,875`)**: **`30.45`** (`24.52 → 25.76 → 28.34 → 32.26 → 35.06 → 36.76`), highest of all published runs (`Hydra 30.10`, `MSAR 28.90`, `mHC 28.82`).
- **Verification**: Passed `nexttransformer.checks.validate` (`causal_max_abs = 0.0`), `nexttransformer.protocol.fingerprint`, `nexttransformer.protocol.admission.admit_config`, `nexttransformer.export_run --check`, `docs/scripts/generate.py --check`, `tests/test_butterfly_res.py` (CPU & H200), `tests/test_butterfly_res_cuda.py` (3/3 on H200), and full upstream fast CPU CI.

## Deliverables

One single pull request (`Closes #N`) adding the plugin, calibrated configuration, cost proof, unit/CUDA tests, model card, source notes, cumulative audit (`evidence/audits/butterfly_res.json`), exported run record (`results/runs/butterfly_res.json`), EN/ZH run notes, and regenerated leaderboard/zoo tables.
