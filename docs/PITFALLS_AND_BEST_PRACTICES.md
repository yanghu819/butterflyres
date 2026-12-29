# Clean-CLB Engineering Best Practices, Falsified Heuristics & Pitfalls Field Manual

Distilled from `560+` controlled GPU runs across Dense (`1.35B–49.152B`), Sparse MoE (`2.0B d768`, `4.7B d1024`), Hybrid GDN, Looped Hyperloop, `64L` unclipped stacks, `1.5B–4B` unclipped native FP8, and `Qwen3-8B-Base` continual upcycling.

## 1. Seven Falsified Intuitions (Permanently Retired, Do NOT Reuse)

| # | Plausible-Sounding Intuition | Why It Fails (Exact Causal Mechanism & Empirical Evidence) |
|---|---|---|
| **F1** | *"Target raw scale-weighted `L7 erank ≈ 2.95` universally"* | **Confounded by Depth & `sc` Sink Outliers**: `erank` rises naturally with width/depth (`3.04–3.19` on `11L d1024`, `3.86` on `4.7B`) and forms a mid-depth hourglass arch (`3.59` mid -> `2.88` final). Worse, multiplying `xh` by `sc` before SVD lets `1%` high-norm sink tokens dominate `90.1%` of the trace (`1.2–1.5` fake collapse). Always measure **`erank_unit` directly on unit-RMS `xh`**. |
| **F2** | *"Enforce dimensional `gn_max <= 0.45` or select MoE winners at `@500–@2000`"* | **Non-Invariant & Peak-LR Anti-Correlated**: `gn_max` scales with loss regime, depth, and batch tokens (`1.01–1.25` at MoE `@5k`, `r = -0.64` sign-flip on `d1024`). Under unannealed peak LR, `@1000` correlates *negatively* with `@1500->@2000` slope (`rho = -0.769`), and identical-math BF16 MoE runs span **`0.90 mBPB`** (`mean 0.56 mBPB`). Require `@5,000` updates and `|Δ| >= 1.0 mBPB`. |
| **F3** | *"Continuous `rc_min >= +0.05` linearly drives `CORE-22`"* | **Discrete Confounder (`channel_rc`)**: Controlling for `channel_rc` and family reduces partial correlation to `r = -0.07`. Under scalar `channel_rc = 0`, mild negative readout slots are benign; the real culprit was `channel_rc = 1` breaking `O(64)` gauge equivariance. |
| **F4** | *"Halve `eps_pos` (`0.075 -> 0.0375`) whenever `sc_max` looks large"* | **18:1 Asymmetric Jensen Choke**: `GDN` with `sc_max = 12,003` still set BPB records, whereas halving `eps_pos` against `eps_neg = 0.68` created an `18:1` downward drift bias that choked `2.88B` Dense & Loop by **`+21.7 mNats @500`**. Use the universal block-depth law $\varepsilon_{\mathrm{pos}} = \min(0.08, 1.8 / L_{\mathrm{eff}})$. |
| **F5** | *"Initialize streams with a static Parallel-Tempering / FDT thermal erasure ladder"* | **Step-0 Symmetry Lock**: Static Step-0 erasure decays pretrained/initial embeddings by `2.7x` (`+156.7 mNats @250` on Dense) and locks `99.7%` of readout onto Slot 0 (`+6.4..+8.6 mBPB` degradation on MoE). Always start at **isothermal identity `p_0 = 0`** with asymmetric `R_c` (`0.25 ± 0.05`). |
| **F6** | *"Pre-cap tangent `(dt, du_g)` at `0.375` or squash semantic `h` onto an `h`-ball"* | **Double-Compactification Freeze**: `Cayley_SO(4)` and `carry_gamma` are already bounded manifold maps; pre-capping `t` locks rotations `< 21.2 deg` (`+28.2 mNats` on Dense, `2x` controller grad norm). Radial `h`-ball projection erases token confidence once `||z||^2 >> rank_h`, causing `erank` to *decrease* during training (`2.66 -> 1.92`). |
| **F7** | *"Unlock negative writes `w in (-0.30, +2.00)` (`v24-A`) or external carry prior `mu > 0` (`v24-D`)"* | **Redundant Under `SO(4)`**: Because `SO(4)` already rotates conflicting stream components out before erasure, dynamic writes never go negative (`min_w >= +0.118` across `M1`, `M2`, `U1`; `0.0 mBPB` gain). Symmetric $w \in (0, 2)$ and $\mu = 0$ are Kaiming-minimal. |

## 2. Ten Critical Systems & Numerical Pitfalls (With Exact Fixes)

### Pitfall 1: Unscaled FP16 Backward Subnormal Zero-Flush (`+7.6 mBPB` Silent Loss!)
- **Symptom**: Switching `(xh, dxh)` to unscaled FP16 saves `0` memory over BF16 yet silently degrades `val_bpb` by `+6.5 to +7.6 mBPB` at `BT >= 262k–1M` tokens/step without NaNs.
- **Root Cause**: Mean-reduced loss scales per-element `dxh` as $\sim \|\nabla_u \mathcal{L}\| / (BT \sqrt{D}\, s_g) \sim 10^{-8}$, falling below FP16's subnormal cliff ($2^{-24} = 5.96\times 10^{-8}$) and flushing **`99.6%` of `dxh` to exact `0.0`**.
- **Mandatory Fix**: Store `(xh, dxh)` in **`torch.bfloat16`** (`min_normal = 1.18e-38`, `0.999999` FP32 grad cosine) and group scale `sc` in **`torch.float32`**.

### Pitfall 2: `1e-4 * s^2` Relative Scale Denominator Crushing Few-Shot Prompts
- **Symptom**: `val_bpb` improves while `CORE` (`boolq`, few-shot prompts) crashes by `-2.5 to -3.8 pp`.
- **Root Cause**: High-norm prompt/sink tokens (`s = 80..2092`) inflate `1e-4 * s^2` to `0.64..437.6`, crushing Cayley scale-ratio sensitivity by `640x..437,000x`.
- **Mandatory Fix**: Use a pure constant floor `1e-3` in $(a - b)/(a + b + 10^{-3})$.

### Pitfall 3: Per-Channel `R_c_next [R, G, 4, 64]` (`channel_rc = 1`) Pre-RMSNorm Leak
- **Symptom**: `CORE-22` drops `-3.00 to -4.09 pp` on GDN & Hyperloop, `sc_max` inflates `3–10x`, and `4.7B` MoE consumes `+19.8 GiB` extra VRAM.
- **Root Cause**: Coordinate-dependent channel multipliers break intra-group `O(64)` equivariance and pass `99.998%` unhindered through downstream Pre-RMSNorm (`SNR` `8x` lower than scalar group weights).
- **Mandatory Fix**: Lock **`channel_rc = 0`** (`R_c_next` shape `[R, G, 4]`) across all architectures.

### Pitfall 4: `<= 3B` `BoolQ` 64-Shot Majority Cliff (`-56.25%` Centered Swing)
- **Symptom**: Two `2.88B` checkpoints within `0.05 mBPB` differ by `2.5+ pp` on `CORE-22`.
- **Root Cause**: At `<= 3B` scale, 64-shot `BoolQ` sits near a phase boundary where all-"no" decoding scores `-56.25%` centered, accounting for **`27.6%` of total 22-task `CORE-22` variance**.
- **Mandatory Fix**: Always co-report **`noBoolQ-21`** alongside `CORE-22` with paired 10,000-bootstrap 95% CIs and a `boolq_cliff_alert` flag (`boolq_centered < -0.10`).

### Pitfall 5: Routing Zero-Init `W_2 / W_geo` into `Muon / MuonH` or Over-Heating MoE Router LR
- **Symptom**: Either zero-init weights explode on Step 1 via Newton-Schulz orthogonalization (`Muon`), OR MoE `Clean-CLB` leads at `@500` then crosses over behind baseline at `@1500`.
- **Root Cause**: On `MuonH` MoE trunks (`muon_lr ~ 5e-3`, `adam_lr ~ 1.17e-3`), running router params at `1.0x adam_lr` makes the residual controller `7.7x` hotter relative to backbone weights than in Dense training.
- **Mandatory Fix**: Keep all five 1-D control vectors (`W_enc, W_2, W_geo, p_0, R_c_next`) in **`AdamW(weight_decay=0.0)`** (`numel % 8 == 0` 1-D shape naturally excludes them from 2-D `Muon` and 2-D `torchao` FP8 quantization!), with `alpha_ctrl = 0.125` (`router_lr_mult = 0.125`) on `MuonH` MoE trunks and `router_lr_mult = 3.0–4.0` during short low-LR (`2e-5`) pretrained upcycling.

### Pitfall 6: FSDP2 `model.to(bfloat16)` Demoting 1-D Master Parameters (`ULP` Stall)
- **Symptom**: During low-LR (`2e-5`) continual upcycling, zero-init router weights stall because `lr * grad < 0.5 * ULP_bf16(0.25) ≈ 1.2e-4`.
- **Mandatory Fix**: After `model.to(torch.bfloat16)`, call `cast_clb_v23_fp32_(model)`, apply Activation Checkpointing *inside* each decoder layer wrapper, and shard each `CleanCLBV23Step` with `MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False)` before sharding the outer block (`shard_clb_v23_fp32_`).

### Pitfall 7: Triton `num_warps > 1` Shared-Memory Barrier Explosion & Low-`BT` Occupancy
- **Root Cause**: `Clean-CLB` executes `14+` `D_h=64` inner products per token-group. Setting `num_warps > 1` spills every `tl.sum` across shared memory + `bar.sync` (`2.5x–5.6x` slower!). Conversely, using `CHUNK_T = 256` on small micro-batches (`BT = 8192, G = 16`) launches only `512` warps (`~5%` GPU occupancy).
- **Mandatory Fix**: Lock **`num_warps = 1`** (2 elements/thread in registers via `shfl.sync`) and dynamically size backward `CHUNK_T` (`32` default) so total warps `>= 4,096`. Keep `CLB_GATHER=1` opt-in for older Triton/Hopper compilers.

### Pitfall 8: `torch._dynamo` `recompile_limit` in Multi-Variant Palindrome Benchmarks
- **Mandatory Fix**: When benchmarking `>= 4` compiled variants in one process (`bench_p0_8b_fp8.py`), set `torch._dynamo.config.recompile_limit = 64` so variant #5 never silently falls back to eager mode.

### Pitfall 9: `.sum(-1)` `W_2` Gain Drift When Scaling `rank_h` (`K_h = 48 -> 96`)
- **Root Cause**: Because $\mathbb{E}[h_j^2] = 1 / K_h$, normalizing `W_2` with `.sum(-1)` shrinks effective per-row controller gain as $1/\sqrt{K_h}$ and drives `w2_wdr_sat` to `0.4318` at `K_h = 96`.
- **Mandatory Fix**: Use **`.mean(-1)` RMS-ball normalization** (`v24-C`: `C_CTRL = 0.50` on `W=1`, `C_W2_RMS = 0.375 / sqrt(48)` on `W=2` MoE), which is bit-equivalent at `K_h = 48` and cuts `d1024 @5k` BPB by `-1.0 mBPB` (`0.8763`) at `K_h = 96`.

### Pitfall 10: Choosing `full_stream_enc` Arbitrarily Under a Fixed `+1.0%` FLOP Cap
- **Mandatory Fix**: Follow the verified dimensionless phase boundary:
  $$f_{\mathrm{se}} = \mathbb{I}\!\left[\frac{D}{r_{h,\mathrm{fse}=1}} \le 48\right].$$
  Use `fse = 1` when $D / r_{h,\mathrm{fse}=1} \le 48$ (`MoE d768` `rh=16`, `GDN` `rh=24`, `Hyperloop` `rh=24`, and unconstrained upcycling wrappers); switch to `fse = 0` at $2\times r_h$ when $D / r_{h,\mathrm{fse}=1} > 48$ (`49.152B` Dense `rh=56`, `MoE d1024` `rh=32`).

## 3. Canonical Dimensionless MRI Audit Checklist (Traffic-Light SOP)

- **Hard Early-Stop Triggers**:
  1. `erank_unit` regresses with training step (`@500 < @250`) -> feature choke;
  2. Stream occupancy $f_{\mathrm{occ}} = (\mathrm{erank}_{\mathrm{unit}} - 1)/3 < 0.15$ or `rc_sep < 0.05` -> single-stream collapse;
  3. Rolling gradient crest factor $\kappa_{\mathrm{gn}} = \mathrm{gn}_{\max}/\mathrm{gn}_{\mathrm{med}} > 5.0$ sustained post-warmup or `t0_deg < 0.3 deg` with doubled controller grad norm.
- **Promotion Gate**:
  - `channel_rc == 0`, `(xh, dxh)` in `BF16`, `sc` & 5 1-D params in `FP32` (`AdamW, wd=0.0`);
  - $f_{\mathrm{occ}} \in [0.45, 0.95]$, `w2_wdr_sat` mean `< 0.40`, `h4_pair_abs_cos <= 0.05`;
  - Full horizon (`@2,750` on `2.88B` reporting both `CORE-22` & `noBoolQ-21` paired 10k-BS CIs; `@5,000` on MoE exceeding `1.0 mBPB` BF16 noise floor).
