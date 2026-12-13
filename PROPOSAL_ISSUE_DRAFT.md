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

## Calibration & Frozen Fork Commit

- **Project repository & artifacts**: [`yanghu819/butterflyres`](https://github.com/yanghu819/butterflyres) · Checkpoints & verified resources on ModelScope: [`torushy/butterflyres`](https://modelscope.cn/models/torushy/butterflyres)
- **Fork branch & commits**: [`yanghu819/NextTransformer@butterfly-res`](https://github.com/yanghu819/NextTransformer/tree/butterfly-res) (frozen plugin & calibration commit `5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4`; tests, model card, source notes & generated tables at `8bdf774`)
- **Calibrated geometry** (`PyTorch 2.9.1+cu128`, `reference-aten-math-v2`):
  - `layers = 23`, `width = 1536`, `heads = 12`, `mlp_width = 6016`, `window_pattern = "L"`
  - `options = {"streams": 8, "groups": 24, "rank": 56}`
  - Parameters: `1,354,727,688`
  - Training FLOPs/token: `4.713380 GFLOPs/token` (**`+0.877%`** vs SSSL anchor `4.672398 GFLOPs/token`, `unknown = {}`)
- **Verification**: Passed `nexttransformer.checks.validate` (`smoke` & `target`, `causal_max_abs = 0.0`), `nexttransformer.protocol.fingerprint`, `nexttransformer.protocol.admission.admit_config`, `docs/scripts/generate.py --check`, `tests/test_butterfly_res.py` (10/10), and full upstream fast CPU CI (`1,066 passed, 0 failed`). CUDA Triton-vs-PyTorch parity tests (`tests/test_butterfly_res_cuda.py`) will also be executed on H200 before opening the formal PR.

## Formal Run Plan

- **Track**: Dense 49.152B (`nextt-reference-50b-v1`, 46,875 updates × 1,048,576 tokens, seed 42, pinned ClimbMix revision `915333b4…`, official 32K tokenizer `06258dc0…`, 189 validations, 6 full-prompt CORE-22 evaluations with `truncation: none`, independent final BPB).
- **Hardware & Execution**: 1 node × 8 NVIDIA H200 (141 GB), `PyTorch 2.9.1+cu128`, BF16, SDPA, `--speedups exact`, `--micro-batch 8 --eval-batch 8 --formal --resume auto` (~52 hours).
- **Deliverables**: Single PR adding plugin, calibrated config, cost proof, unit/CUDA tests, model card, source notes, cumulative audit (`evidence/audits/butterfly_res.json`), exported run record (`results/runs/butterfly_res.json`), run notes, and checkpoint link on completion.
