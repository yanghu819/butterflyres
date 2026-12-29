# Clean-CLB v23 results for Issue #1 and PR #2

We tested four questions from Issue #1. How does the residual behave at 64 layers and at eight recurrent passes? What do the two kernel switches from PR #2 change? Does training stay stable in native FP8 with gradient clipping disabled? What happens when we add the residual to Qwen3-8B-Base and evaluate it out to 32K?

**Main findings.** On the 64-layer run, Clean-CLB reached 1.027923 BPB, compared with 1.166992 for the dense baseline. The 4B FP8 run reached 0.862792 BPB with clipping disabled. Both Qwen3 variants retrieved all 80 passkeys across four context lengths. The two PR #2 switches preserved the measured forward and backward outputs, with little change in timing on L20X. Section 4 has the paired measurements.

The numbers below come from the original experiment runs. The reproduction commands in Section 8 use the released scripts.

The reference implementation is `clean_clb/v23_wrapper.py`. The standalone `CleanCLBV23Seed` and `CleanCLBV23Step` matched the frozen `clean_clb_v23_uni` reference with FP64 forward error 0.0 and maximum backward error 1.78e-15.

**Experimental controls**

- The v23 arms disable XSA/XDA, PhraseShift, PolyReLU2, ButterflyO and ButterflyRoPE. Training uses ClimbMix-400B shards. Upcycling starts from Qwen3-8B-Base. The downstream comparisons use held-out examples from MMLU, GSM8K and MATH-500. Only the standalone 8B timing and compilation test uses fixed synthetic token batches.
- Experiments A through D use eight NVIDIA L20X GPUs, PyTorch FSDP2 and Triton 3.5.1. Timing comparisons use the same GPU model. The separate NextTransformer leaderboard comparisons in Section 7 follow their own protocols.

## 1. Executive Summary Across All Issue #1 & PR #2 Axes

| Axis & Question | Scale & Protocol (`8x NVIDIA L20X`) | Baseline (`Dense`) | `mHC` (4-Stream Doubly-Stochastic) | **Pure `Clean-CLB v23`** | Key Delta & Engineering Verdict |
|---|---|---|---|---|---|
| **Exp A1** *(Issue #1 §1.4A: Deep-Thin Unclipped Stability)* | `64L, D=1152` (`128` sublayers, `0.99B`), BF16, **`grad_clip=0.0`**, `1.57B` tok | `1.166992` (`297.8k tok/s`, `49.4 GiB`, `nr=130.3`) | `1.116393` (`92.0k tok/s`, `93.5 GiB`, **`sRank=1.11` collapse**, `nr=157.9`) | **`1.027923`** (`+0.97%` FLOPs, `155.6k tok/s`, `74.9 GiB`, **`sRank=1.99, nr=37.0`**) | **`-139.07 mBPB` vs Dense**, **`-88.47 mBPB` vs `mHC`** (beats `mHC @1500` at `@750`); **`1.69x` faster & `-18.6 GiB` leaner than `mHC`** |
| **Exp A2** *(Issue #1 §1.4B: Recurrent Weight-Tied Depth)* | `loop8` (`8L x 8 loops = 64L` eff, `D=1536`, `0.33B`), BF16, `grad_clip=1.0`, `1.57B` tok | `1.114092` (`max_gn_500=0.973`) | `1.084829` (`~70k tok/s`, `122.0 GiB`, `sRank=1.14, max_gn_500=1.328`) | **`1.015921`** (`+0.86%` FLOPs, `135.0k tok/s`, `98.3 GiB`, `sRank=2.04, max_gn_500=0.860`) | **`-98.17 mBPB` vs Dense**, **`-68.91 mBPB` vs `mHC`** (beats `mHC @1500` at `@750`); **`1.93x` faster & `-23.7 GiB` leaner than `mHC`** |
| **Exp B** (PR #2 kernel timing) | 8B FP8 and MoE, interleaved forward and reverse order | 339.92 ms per 8B step, 744.5k and 567.7k tok/s on MoE | MoRE ran at 499.5k and 383.6k tok/s | Zero observed forward and backward difference. The two switches raised median 8B step time by 0.18% to 0.36%. MoE throughput changed by about 0.00% to 0.02%. | Keep both switches opt-in on L20X. Against MoRE, default v23 ran 15.66% faster at d768 and used 19.78 GiB less peak memory at d1024. |
| **Exp C1** *(Issue #1 §1.5: `1.5B` Unclipped Native FP8 vs BF16)* | `24L, D=2048` (`1.28B`, `144` `torchao` FP8 linears), **`grad_clip=0.0`**, `2.10B` tok | `bf16: 0.948238`; `fp8: 0.950101` (`max_gn=3.266`) | `fp8: 0.919096` (`max_gn_500=0.883`) | `bf16:` **`0.891876`**; `fp8:` **`0.892615`** (`max_gn` `1.291` -> `0.276`) | **`-57.49 mBPB` vs Dense/FP8**, **`-26.48 mBPB` vs `mHC`/FP8**, **`+0.74 mBPB` BF16 parity**; `2.53x–11.8x` lower post-warmup max grad norm |
| **Exp C2** *(Issue #1 §1.1+1.5: `4B` Unclipped Native FP8 Scaling)* | `32L, D=3072` (`3.46B`, `192` `torchao` FP8 linears), **`grad_clip=0.0`**, `lr=3e-4`, `2.10B` tok | `0.903646` (`82.9k tok/s`, `38.0 GiB`, `lRank=3.63`) | `0.883827` (`46.9k tok/s`, `65.9 GiB`, **`sRank=1.26` collapse**, `lRank=3.60`) | **`0.862792`** (`69.3k tok/s`, `55.0 GiB`, **`sRank=2.00, lRank=4.83`**) | **`-40.85 mBPB` vs Dense/FP8** (beats Dense `@2000` by `@1250`), **`-21.04 mBPB` vs `mHC`/FP8** (**`1.48x` faster, `-10.9 GiB` VRAM, `~1.97x` wall-clock gain vs `mHC`**) |
| **Exp D** *(Issue #1 §1.2+1.3: `Qwen3-8B-Base` Upcycling & 32K/Reasoning)* | `36L, D=4096` (`36` block-level `v23` adapters, `+0.63%` FLOPs), `2.10B` tok + 8-GPU eval suite | `@0: 2.076911`; `@2k: 2.040447` (`max_gn=1.211`); `heldout: 2.102407` | N/A | `@0: 2.076922` (`+1.1e-5`); **`@2k: 2.040219`** (`max_gn=0.499`); **`heldout: 2.102076`** | **Held-out LM loss `-0.000331` (`95% CI [-0.000631, -0.000033] < 0`)**, `2.43x` lower tail `max_gn`, **80/80 retrieval across 4K to 32K**. All three reasoning accuracy intervals include zero |

## 2. Pre-Flight Verification Gate (`verify_v23_wrapper_gate0.py`)

The original experiments included the following wrapper, compilation, causality and checkpoint checks.

1. **Exact Mathematical Equivalence**: `max_init_diff = 0.0`, `max_fwd_diff = 0.0`, `max_bwd_diff = 1.776e-15` in FP64 against the canonical NextTransformer `clean_clb_v23_uni` module (`1c86ff1`); strict autoregressive causality verified (`causal_fwd_leak = 0.0`, `causal_bwd_leak = 0.0`).
2. **PR #2 Bit-Identity**: Opt-in `CLB_GATHER=1, CLB_BWD_CHUNK_T=16` matches default `shfl.sync` + `CHUNK_T=32` with **`0.0` forward and `0.0` backward difference** across single-write (`W=1`), dual-write MoE (`W=2`), and multi-role (`R in {1, 3}`) configurations.
3. **Compilation and native FP8.** The full-graph check uses two-layer proxies with the stride-1 and stride-2 variants. The timed 32-layer runs use `fullgraph=False`. The five controller tensors (`W_enc`, `W_2`, `W_geo`, `p_0` and `R_c_next`) are one-dimensional FP32 parameters. They are excluded from backbone FP8 conversion and use AdamW with zero weight decay.
4. **Zero-Loss Upcycling & FSDP2 Checkpoint Exactness**:
   - At Step 0, `W_2 = 0, W_geo = 0, p_0 = 0 => t = 0, gamma = 1, w_s = 1` and $\sum_{s=0}^3 R_{c,s} = 1$, proving $u^{(i+1)} \equiv x_0 + \sum_{k \le i} y^{(k)}$ (`step0_fp64_logit_max = 0.0`; on real 36-layer `Qwen3-8B-Base` in BF16, `abs_diff = 1.1e-5` to `4.6e-5`), while asymmetric $R_c = [0.200, 0.233, 0.267, 0.300]$ splits Step-0 backward gradients asymmetrically across the 4 streams, waking `Cayley SO(4)` rotations (`step2_rot_grad_max = 5.82e-3`) and all `864/864` FSDP2 parameter shards by Step 2 (`dead_params = 0, dead_wenc_slices = 0`).
   - Prime-step `step=7` FSDP2 DCP `save -> reload -> eval` verified **`diff = 0.00e+00`** on both 64L unclipped FP8 (`2.82463858 == 2.82463858`) and `Qwen3-8B-Base` (`2.05156869 == 2.05156869`).

## 3. Axis 1.4 (`Exp A1` & `Exp A2`), Deep-Thin `64L` Unclipped & `8x` Recurrent Depth

### 3.1 `Exp A1`: `64l_deep` (`64L, D=1152, 128` Sublayers, `~0.99B` Params) Unclipped (`grad_clip = 0.0`)

- **Protocol**: `train_scaling_lab.py --scale 64l_deep --precision bf16 --grad-clip 0.0 --seq-len 2048 --micro-batch 8 --accum 8 --steps 1500 --warmup 150 --lr 3e-4 --wd 0.1` (`1,048,576` tok/step = `1.573B` ClimbMix-400B tokens, `8x NVIDIA L20X`).
- **`Clean-CLB v23` Config**: `rank_h = 14` (`K_h = 28`, `full_stream_enc = 1`, `eps_pos = min(0.08, 1.8/64) = 0.028125`, `eps_neg = 0.68`), **`+0.9679%` total FLOPs** (`0.994B` params vs `dense` `0.982B` and `mhc` `0.996B`). All preemptions occurred prior to step 500 (`dense` `resume=400`, `mhc` `resume=63`, `clb_v23` `resume=0`), so `steps 500..1500` `max_gn_500` is 100% unbroken across all three arms.

| Step (`Tokens`) | `64l_deep / dense` | `64l_deep / mhc` | **`64l_deep / clb_v23`** | `clb_v23 - dense` | `clb_v23 - mhc` |
|---|---:|---:|---:|---:|---:|
| `@250` (`0.26B`) | `1.855276` | `1.830995` | **`1.710965`** | `-144.31 mBPB` | `-120.03 mBPB` |
| `@500` (`0.52B`) | `1.487140` | `1.457672` | **`1.289298`** | `-197.84 mBPB` | `-168.37 mBPB` |
| `@750` (`0.79B`) | `1.303674` | `1.254468` | **`1.113514`** | `-190.16 mBPB` | `-140.95 mBPB` *(beats `mHC @1500`)* |
| `@1000` (`1.05B`) | `1.216842` | `1.162951` | **`1.057010`** | `-159.83 mBPB` | `-105.94 mBPB` |
| `@1250` (`1.31B`) | `1.177284` | `1.125622` | **`1.034004`** | `-143.28 mBPB` | `-91.62 mBPB` |
| **`@1500` (`1.57B`)** | **`1.166992`** | **`1.116393`** | **`1.027923`** | **`-139.07 mBPB`** | **`-88.47 mBPB`** |

**Step-1500 Throughput, VRAM, & Stream-Geometry MRI (`8x NVIDIA L20X`)**:
- **`dense`**: `297.8k tok/s` median (`3.52s/step`), `49.4 GiB` torch VRAM, `max_gn_500 = 1.367 (spikes = 6)`, `nr = 130.32, out = 49.1x, lCos = 0.776, lRank = 3.77`.
- **`mhc`**: `92.0k tok/s` median (`11.40s/step`), `93.5 GiB` torch VRAM, `max_gn_500 = 1.086 (spikes = 8)`, `nr = 157.88`, **`sRank = 1.11, gMax = 1.00, mU = 0.20, lCos = 0.821, lRank = 3.52`**, Sinkhorn doubly-stochastic convex averaging collapses all 4 streams onto a single rank-`1.11` consensus mode across 128 unclipped sublayers.
- **`clb_v23`**: **`155.6k tok/s` median (`6.74s/step`, `1.69x` faster than `mHC`)**, **`74.9 GiB` torch VRAM (`-18.6 GiB` leaner than `mHC`)**, `max_gn_500 = 0.983 (spikes = 4)`, **`nr = 37.03` (`4.26x` lower hidden-state norm growth than `mHC`)**, **`sRank = 1.99, gMax = 0.89, mU = 0.70, rcMin = 0.147, scMx = 4.9, lCos = 0.598, lRank = 4.23`**, `Cayley SO(4)` orthogonal transport + zero-mean Walsh-Hadamard encoding keeps the non-anchor residual subspace well-conditioned across all 128 sublayers without gradient clipping.

### 3.2 `Exp A2`: `loop8` (`8L x 8` Weight-Tied Loops = `64L` Virtual Depth, `D=1536`, `0.327B` Params)

- **Protocol**: `train_scaling_lab.py --scale loop8 --precision bf16 --grad-clip 1.0 --seq-len 2048 --micro-batch 8 --accum 8 --steps 1500 --warmup 150 --lr 3e-4 --wd 0.1` (`1.573B` ClimbMix tokens, `8x NVIDIA L20X`, exact CLI match across `dense`/`mhc` controls and `clb_v23`).
- **`Clean-CLB v23` Config**: Untied per-virtual-sublayer `CleanCLBV23Step` (`128` lightweight 1-D router steps over the 8 weight-tied transformer blocks, `rank_h = 16, eps_pos = 0.028125, +0.8635%` FLOPs, `0` `loop_boundary_rot`).
- **Results (`@1500`)**:
  - `loop8 / dense`: `@1000 = 1.143720 -> @1250 = 1.120465 ->` **`@1500 = 1.114092`** (`max_gn_500 = 0.973, spikes = 3`).
  - `loop8 / mhc`: `@1000 = 1.114421 -> @1250 = 1.091211 ->` **`@1500 = 1.084829`** (`max_gn_500 = 1.328, spikes = 4, sRank = 1.14, gMax = 1.00, ~70k tok/s, 122.0 GiB`).
  - **`loop8 / clb_v23`**: `@250 = 1.570196 -> @500 = 1.190990 -> @750 = 1.081944` *(already below `mHC @1500` at 50% tokens)* `-> @1000 = 1.040285 -> @1250 = 1.021265 ->` **`@1500 = 1.015921`** (**`-98.17 mBPB` vs `dense`**, **`-68.91 mBPB` vs `mHC`**) at **`135.0k tok/s` (`1.93x` faster than `mHC`)** and **`98.3 GiB` (`-23.7 GiB` leaner than `mHC`)**. Across steps `500..1500`, `max_gn_500 = 0.860 < 1.0` (the `1.0` gradient clip ceiling never bound), with `@1500` MRI `sRank = 2.04, mU = 0.75, rot = 1.6±3.1°, g10 = 0.94, rcMin = 0.158, scMx = 5.7, out = 11.2x, nr = 94.27`.

## 4. PR #2 kernel timing and production overhead (Exp B)

We ported the two switches from PR #2 to the v23 kernels. The port uses `CLB_GATHER=1` for lane broadcast via `tl.gather` and `CLB_BWD_CHUNK_T=16` for backward tiling. We measured the variants in forward and reverse order on the same eight L20X GPUs.

### 4.1 Compiled 8B FP8 microbenchmark

`bench_p0_8b_fp8.py` measures a 32-layer model of width 4,096, with 192 FP8 linear layers and 32,768 tokens per step. The two-layer preflight uses `fullgraph=True`. Timed FSDP runs use `fullgraph=False`. Five variants run in both orders, with eight rounds per pass.

| Arm (`8x NVIDIA L20X`) | Kernel Path | `p50` Step (`ms`) | `mean` Step (`ms`) | `p90` Step (`ms`) | Throughput (`tok/s`) | Peak VRAM (`GiB`) | Delta vs `dense_fp8` (vs Default `v23`) |
|---|---|---:|---:|---:|---:|---:|---|
| `dense_fp8` | Standard Residual | `339.92` | `340.01` | `340.97` | `96.40k` | `20.15` | `+0.00%` |
| `clb_v23_str2_fp8` (`stride=2, rh=64, +0.72%` FLOPs) | Default (`shfl.sync`, `CHUNK_T=32`) | `414.92` | `414.86` | `415.34` | `78.97k` | `25.59` | `+22.07%` (`baseline v23`) |
| `clb_v23_str2_opt_fp8` (`stride=2, rh=64`) | PR #2 (`CLB_GATHER=1`, `CHUNK_T=16`) | `415.68` | `415.95` | `416.28` | `78.83k` | `25.61` | `+22.29%` (**`+0.18%` step time vs default**) |
| `clb_v23_str1_fp8` (`stride=1, rh=40, +0.91%` FLOPs) | Default (`shfl.sync`, `CHUNK_T=32`) | `457.01` | `458.50` | `463.63` | `71.70k` | `31.55` | `+34.45%` (`baseline v23`) |
| `clb_v23_str1_opt_fp8` (`stride=1, rh=40`) | PR #2 (`CLB_GATHER=1`, `CHUNK_T=16`) | `458.64` | `462.11` | `477.56` | `71.45k` | `31.57` | `+34.93%` (**`+0.36%` step time vs default**) |

### 4.2 Same-Node Official `moe.throughput` 20-Leg `{fwd, rev}` Palindrome (`8x NVIDIA L20X`)

| Track (`mb=8`) | `baseline` (`1.000x`) | `#1` Pub `MoRE` | **`clean_clb_v23` Default** | PR #2 `v23_gather` (`CHUNK_T=16`) | PR #2 `v23_gather_fe` |
|---|---|---|---|---|---|
| **`d768-240tpp`** | `744,540.6 tok/s` (`59.33 GiB`) | `499,504.2 tok/s` (`0.6709x`, `72.14 GiB`) | **`577,707.0 tok/s` (`0.7759x`, `+15.66%` vs `MoRE`, `72.69 GiB`)** | `577,698.0 tok/s` (`0.00%` vs `v23_def`) | `577,030.2 tok/s` (`-0.12%` vs `v23_def`) |
| **`d1024-240tpp`** | `567,710.4 tok/s` (`95.98 GiB`) | `383,554.9 tok/s` (`0.6756x`, `115.39 GiB`) | **`375,702.8 tok/s` (`0.6618x`, `-2.05%` vs `MoRE`, `95.61 GiB` [`-19.78 GiB`])** | `375,778.5 tok/s` (`+0.02%` vs `v23_def`) | `377,017.7 tok/s` (`+0.35%` vs `v23_def`) |

### 4.3 Engineering Verdict on PR #2 & Real `1.05M tok/step` Wall-Clock Overhead
1. **PR #2 switches.** The tested v23 port produced zero observed difference in both forward and backward outputs on L20X with Triton 3.5.1. Median 8B FP8 step time increased by 0.18% at stride 2 and 0.36% at stride 1. With the two switches alone, MoE throughput changed by approximately 0.00% at d768 and +0.02% at d1024. The separate `gather_fe` arm measured changes of −0.12% and +0.35%. The current MoE optimizer already uses fused AdamW. We keep the kernel switches opt-in and retain the original defaults. Other platforms need separate timing runs.
2. **Micro-Batch vs Production `1,048,576 tok/step` Wall-Clock Overhead**: `bench_p0_8b_fp8.py` runs tiny `4,096 tok/GPU` steps without gradient accumulation, maximizing kernel-launch and HBM bandwidth share. Under full **`1,048,576 tok/step` (`accum=16`) production training on the exact same `8x NVIDIA L20X` SKU**:
   - **`Qwen3-8B` (`36L D=4096`, `stride=2`, `36` block adapters)**: uncontended step time rises only **`+7.0%..+8.3%`** (`22.9s vs 21.4s` early steady-state; `p10 = 22.94s vs 21.19s`), and full 2,000-step median throughput is **`44.7k vs 49.1k tok/s` (`0.910x`, `-8.96%`)**.
   - **`4B Native FP8` (`32L D=3072`, `stride=1`, `64` sublayer adapters)**: step time rises **`+17.2%` early (`15.0s vs 12.8s`) / `+19.5%` full-run median (`15.12s vs 12.65s`, `69.3k vs 82.9k tok/s = 0.836x`)**, running **`1.478x` faster than `mHC/fp8` (`22.35s/step`, `46.9k tok/s`)** and crossing `dense/fp8`'s final `@2000` loss by `@1250` (**`~1.34x` net wall-clock speedup to target loss over `dense/fp8`, and `~1.97x` over `mHC/fp8`**).

## 5. Axes 1.1 & 1.5 (`Exp C1` `1.5B` -> `Exp C2` `4B`), Unclipped (`grad_clip = 0.0`) Native FP8 Scaling

All runs in `Exp C1` and `Exp C2` train with **`--grad-clip 0.0` (strictly unclipped gradients)** and `torchao` dynamic tensorwise `float8` quantization on all 2-D backbone `nn.Linear` layers (`144` linears at `1.5B`, `192` linears at `4B`) over `2,000` steps (`2.097B` ClimbMix-400B tokens) at `--lr 3e-4 --wd 0.1` on `8x NVIDIA L20X`.

### 5.1 `Exp C1`: `1.5B` (`24L, D=2048`, `1.28B` Params, `mb=8, accum=8`, `grad_clip = 0.0`)

| Arm (Config) | Precision (`FP8 Linears`) | `@1500` `val_bpb` | `@1750` `val_bpb` | **`@2000` `val_bpb`** | Delta vs `dense/fp8` | Post-Warmup `max_gn_500` (`501..2000` / `1001..2000`)* | Speed & Torch VRAM |
|---|---|---:|---:|---:|---:|---|---|
| `1.5b / dense / bf16` | BF16 (`0`) | `0.963438` | `0.952117` | **`0.948238`** | `-1.86 mBPB` | `1.164` (`spikes=8`) | N/A |
| `1.5b / dense / fp8` | Native FP8 (`144`) | `0.965336` | `0.954016` | **`0.950101`** | `+0.00 mBPB` | **`3.266`** (`spikes=8`) | N/A |
| `1.5b / mhc / fp8` | Native FP8 (`144`) | `0.932956` | `0.922677` | **`0.919096`** | `-31.01 mBPB` | `0.883` (`spikes=7`) | N/A |
| **`1.5b / clb_v23 / bf16`** (`rh=24, +0.96%` FLOPs) | BF16 (`0`) | `0.904862` | `0.895192` | **`0.891876`** | `-58.23 mBPB` *(`-56.36` vs `dense/bf16`)* | `0.733` / **`0.317`** (`spikes=2`) | `~260k tok/s`, `54.0 GiB` |
| **`1.5b / clb_v23 / fp8`** (`rh=24, +0.96%` FLOPs) | Native FP8 (`144`) | `0.905739` | `0.896003` | **`0.892615`** | **`-57.49 mBPB`** *(`-26.48` vs `mHC/fp8`)* | `1.291` / **`0.276`** (`spikes=2`) | `~154k tok/s`, `55.1 GiB` |

*\*Audit precision note on `Exp C1` `max_gn_500`: `train_scaling_lab.py` resets its in-memory `max_gn_500` counter upon preemption `--resume`, so both windows are reported: across full post-warmup `steps 501..2000`, `clb_v23/bf16` reached `0.733` (pre-`resume=1200`) and `clb_v23/fp8` reached `1.291` (pre-`resume=1000`, **`2.53x` lower** than `dense/fp8 = 3.266`; warmup step 75 also exhibited a single transient `gn = 12.972` that self-damped cleanly without clipping); across second-half `steps 1001..2000`, `clb_v23/bf16 = 0.317` and `clb_v23/fp8 = 0.276` (**`11.8x` lower** than `dense/fp8`). Quantizing all 144 backbone linears to FP8 shifts `clb_v23` by only **`+0.74 mBPB`**, matching BF16 within training noise (`@2000` MRI: `sRank = 1.81, gMax = 0.91, mU = 0.49, lCos = 0.675, lRank = 3.88`).*

### 5.2 `Exp C2`: `4B` (`32L, D=3072`, `3.42B–3.46B` Params, `192` FP8 Linears, `mb=4, accum=16`, `lr=3e-4`, `grad_clip = 0.0`)

All three `4B` Native FP8 arms ran **100% unbroken (`resume = 0`, steps `0 -> 2,000`)** on `8x NVIDIA L20X`, so `[VAL step 2000]` `max_gn_500` is the exact unbroken `steps 501..2000` maximum across every step:

| Step (`Tokens`) | `4b / dense / fp8` (`3.423B`) | `4b / mhc / fp8` (`3.442B`) | **`4b / clb_v23 / fp8` (`3.458B`, `rh=32`)** | `clb_v23 - dense` | `clb_v23 - mhc` |
|---|---:|---:|---:|---:|---:|
| `@250` (`0.26B`) | `1.778061` | `1.769059` | **`1.711747`** | `-66.31 mBPB` | `-57.31 mBPB` |
| `@500` (`0.52B`) | `1.282141` | `1.251054` | **`1.132926`** | `-149.22 mBPB` | `-118.13 mBPB` |
| `@750` (`0.79B`) | `1.065243` | `1.035507` | **`0.991802`** | `-73.44 mBPB` | `-43.71 mBPB` |
| `@1000` (`1.05B`) | `0.995117` | `0.969373` | **`0.938769`** | `-56.35 mBPB` | `-30.60 mBPB` |
| `@1250` (`1.31B`) | `0.950450` | `0.927611` | **`0.902759`** | `-47.69 mBPB` *(beats `dense @2000`)* | `-24.85 mBPB` |
| `@1500` (`1.57B`) | `0.922932` | `0.901925` | **`0.879523`** | `-43.41 mBPB` | `-22.40 mBPB` *(beats `mHC @2000`)* |
| `@1750` (`1.84B`) | `0.908698` | `0.888573` | **`0.867222`** | `-41.48 mBPB` | `-21.35 mBPB` |
| **`@2000` (`2.10B`)** | **`0.903646`** | **`0.883827`** | **`0.862792`** | **`-40.85 mBPB`** | **`-21.04 mBPB`** |

**`4B` Unclipped FP8 Systems & MRI Summary (`8x NVIDIA L20X`)**:
- **`4b / dense / fp8`**: `82.9k tok/s` median (`12.65s/step`), `38.0 GiB` torch (`44,798 MiB` `nvidia0` / `42,494 MiB` `nvidia1..7` `nvidia-smi` max), `max_gn_500 = 0.574 (spikes = 7)`, `out = 31.5x, nr = 232.16, lCos = 0.891, lRank = 3.63`.
- **`4b / mhc / fp8`**: `46.9k tok/s` median (`22.35s/step`, `0.566x`), `65.9 GiB` torch (`75,086 MiB` `nvidia0` / `72,782 MiB` `nvidia1..7` `nvidia-smi` max), `max_gn_500 = 1.320 (spikes = 6)`, `out = 29.3x, nr = 211.44`, **`sRank = 1.26, gMax = 1.00, mU = 0.29, lCos = 0.915, lRank = 3.60`** (severe stream consensus collapse at `4B` unclipped FP8).
- **`4b / clb_v23 / fp8`**: **`69.3k tok/s` median (`15.12s/step`, `0.836x`, `1.478x` faster than `mHC`)**, **`55.0 GiB` torch (`63,972 MiB` `nvidia0` / `61,668 MiB` `nvidia1..7` `nvidia-smi` max, `-10.9 GiB` / `-11,114 MiB` leaner than `mHC`)**, `max_gn_500 = 1.207 (spikes = 6)`, logged `gn_501_2000 med/max = 0.0830 / 0.2010`, `out = 27.9x, nr = 175.34`, **`sRank = 2.00, gMax = 0.89, mU = 0.63, rot = 2.5±3.9°, g10 = 0.87, rcMin = 0.131, scMx = 79.2, lCos = 0.673, lRank = 4.83`**.

## 6. Axes 1.2 & 1.3 (`Exp D`), `Qwen3-8B-Base` Zero-Loss Upcycling, 32K Long-Context, & Reasoning Suite

### 6.1 Architecture & Continual-Pretraining Protocol (`vanilla` vs `clb_v23`)
- **Adapter Topology**: On `Qwen3-8B-Base` (`36` layers, `D = 4096`), `tier="clb_v23"` attaches **`36` block-level `CleanCLBV23Step` adapters** (one per `Qwen3DecoderLayer`, corresponding to sublayer-stride `2` relative to the `72` Attention+MLP sublayers; `rank_h = 64, roles_out = 1, dh = 64, full_stream_enc = 1, eps_pos = min(0.08, 1.8/36) = 0.0500, eps_neg = 0.68`, **`+0.63%` total FLOPs**, `0` edits to pretrained Qwen3 attention/MLP weights). All `36` adapters maintain FP32 master weights (`moved_shards_sum = 864/864` at Step 2 = `3` zero-init tensors `W_2, W_geo, p_0` $\times$ `36` adapters $\times$ `8` FSDP2 ranks).
- **Matched Training CLI (`8x NVIDIA L20X`)**: `--seq-len 4096 --micro-batch 2 --accum 16 --steps 2000 --warmup 100 --lr 2e-5 --router-lr-mult 4.0 --wd 0.1 --grad-clip 1.0 --eval-every 200 --val-rows-per-rank 32 --save-every 200 --ac` (`1,048,576` tok/step = **`2.097B` tokens** on tokenized ClimbMix-400B, `< 0.01%` of Qwen3-8B's `36T` pretraining token budget).
- **Speed & VRAM (`8x NVIDIA L20X`)**: `vanilla` runs at `49.1k tok/s` median (`26.8 GiB` train torch / `49,258 MiB` `nvidia-smi` max); `clb_v23` runs at **`44.7k tok/s` median (`0.910x`, `-8.96%` speed cost**, `39.6 GiB` train torch / `59,054 MiB` `nvidia-smi` max).

| Step (`Tokens`) | `vanilla` `val_loss` (`max_gn_50p`) | **`clb_v23` `val_loss` (`max_gn_50p`)** | `clb_v23 - vanilla` (nats/tok) |
|---|---:|---:|---:|
| `@0` (`0.00B`) | `2.076911` | `2.076922` | `+0.000011` *(Step-0 BF16 difference)* |
| `@200` (`0.21B`) | `2.046517` (`0.383`) | **`2.046383`** (`0.417`) | `-0.000134` |
| `@400` (`0.42B`) | **`2.043945`** (`0.451`) | `2.044014` (`0.451`) | `+0.000069` |
| `@600` (`0.63B`) | `2.042682` (`0.451`) | **`2.042503`** (`0.451`) | `-0.000179` |
| `@800` (`0.84B`) | **`2.041624`** (`0.451`) | `2.041627` (`0.485`) | `+0.000003` |
| `@1000` (`1.05B`) | `2.041167` (`0.504`) | **`2.041060`** (`0.499`) | `-0.000107` |
| `@1200` (`1.26B`) | `2.040778` (`0.504`) | **`2.040642`** (`0.499`) | `-0.000136` |
| `@1400` (`1.47B`) | `2.040627` (`0.504`) | **`2.040443`** (`0.499`) | `-0.000184` *(surpasses `vanilla @2000`)* |
| `@1600` (`1.68B`) | `2.040501` (`0.512`) | **`2.040328`** (`0.499`) | `-0.000173` |
| `@1800` (`1.89B`) | `2.040463` (`0.512`) | **`2.040325`** (`0.499`) | `-0.000138` |
| **`@2000` (`2.10B`)** | `2.040447` (`1.211`) | **`2.040219` (`0.499`)** | **`-0.000228`** *(`2.43x` lower tail `max_gn`)* |

### 6.2 Paired Quadruple Downstream Evaluation (`eval_qwen3_suite.py --compare`)

1. **Held-Out Validation Loss (`heldout_val`, `n = 64` 4K chunks)**:
   - `vanilla = 2.102407` vs **`clb_v23 = 2.102076`** -> **`diff = -0.000331` nats/tok**, **paired 10,000-bootstrap 95% CI = `[-0.000631, -0.000033]` (strictly `< 0`)**, winning **`36 / 64` vs `28 / 64`** chunks.
2. **Long-Context Extrapolation Perplexity (`4K -> 32K` Last-1K-Token Loss / PPL, `8x` Training Context)**:
   - `4,096`: `loss 1.985657 -> 1.985354` (`-0.000303`), `PPL 7.787 ->` **`7.783`**
   - `8,192`: `loss 1.427214 -> 1.426515` (`-0.000699`), `PPL 4.508 ->` **`4.503`**
   - `16,384`: `loss 2.274751 -> 2.276182` (`+0.001431`), `PPL` **`10.100`** `-> 10.114`
   - `32,768`: `loss 1.964667 -> 1.964455` (`-0.000213`), `PPL 7.810 -> 7.813`
3. **Downstream Capabilities Paired Quadruple Table (`NIAH`, `MMLU`, `GSM8K`, `MATH-500`)**:

| Benchmark | `n` | `vanilla` (`a`) | `clb_v23` (`b`) | Overall `diff (b - a)` & Paired 10k-BS 95% CI | McNemar (`b_wins / a_wins / chi2`) | `both_valid` (`n`, `diff`) | Tails `a` (`trunc / loop / empty`) | Tails `b` (`trunc / loop / empty`) |
|---|---:|---:|---:|---|---|---|---|---|
| **`NIAH` (`4K, 8K, 16K, 32K`)** | `80` | **`1.0000`** | **`1.0000`** | **`0.0000` `[0.000, 0.000]`** | `0 / 0 / 0.000` | `80`, **`0.0000`** | `0.000 / 0.000 / 0.000` | `0.000 / 0.000 / 0.000` |
| **`MMLU` (5-shot logprob)** | `1000` | `0.7540` | `0.7450` | `-0.0090` `[-0.019, +0.001]` | `8 / 17 / 2.560` | `1000`, `-0.0090` | `0.000 / 0.000 / 0.000` | `0.000 / 0.000 / 0.000` |
| **`GSM8K` (4-shot greedy CoT)** | `500` | `0.8580` | `0.8500` | `-0.0080` `[-0.028, +0.012]` | `11 / 15 / 0.346` | `498`, `-0.0060` | `0.000 / 0.002 / 0.000` | `0.002 / 0.004 / 0.000` |
| **`MATH-500` (4-shot greedy CoT)** | `500` | `0.4840` | **`0.4860`** | **`+0.0020` `[-0.022, +0.026]`** | `21 / 20 / 0.000` | `481`, **`+0.0021`** | `0.028 / 0.014 / 0.000` | `0.034 / 0.014 / 0.000` |

4. **Discordant Top-5 Raw Generation Spot-Check & Candid Upcycling Takeaway**:
   - Across all `2,080` evaluated downstream items, **`empty = 0.000`** on both models, and loop/truncation tail rates match within `<= 0.6%` (`GSM8K loop: 0.2% vs 0.4%`; `MATH-500 loop: 1.4% vs 1.4%`, `trunc: 2.8% vs 3.4%`). Spot-checking the Top-5 discordant items on `GSM8K` (e.g. `clb_v23` win `id=2: gold=70000, a=195000, b=70000` vs `vanilla` win `id=60: gold=17, a=17, b=18`) and `MATH-500` (`clb_v23` win `id=6: gold=27, a=9, b=27` and `id=98: gold=2k+2, a=2(k+1), b=2k+2` vs `vanilla` win `id=0: gold=\left(3,\frac{\pi}{2}\right), a=\left(3,\frac{\pi}{2}\right), b=(3,\frac{\pi}{2})`, mathematically identical polar coordinates differing only by `\left/\right` string normalization) illustrates the sensitivity of exact-match scoring to formatting.
   - **Interpretation.** With 36 adapters and 2.10B continual-pretraining tokens, held-out loss decreased by 0.000331 nats per token. The paired 95% interval over 64 chunks was [−0.000631, −0.000033]. Both models retrieved 80/80 passkeys, including 20/20 at 32K. The 32K mean PPL changed from 7.810 to 7.813. MMLU changed by −0.9 percentage points, GSM8K by −0.8 and MATH-500 by +0.2. All three accuracy intervals include zero, so these comparisons cannot establish a gain or statistical equivalence. These intervals quantify variation across examples in this run. They do not measure variation across training seeds.

## 7. Clean-CLB recipe and formal benchmark comparisons

**Comparison scope (December 29, 2026).** Rankings compare the submitted results with [NextTransformer at `3f77301`](https://github.com/Interactive-Active-AI/NextTransformer/tree/3f77301be95c7fd1d82a0de689bf7687fb9225ba). The three 49.152B submissions are [Dense #151](https://github.com/Interactive-Active-AI/NextTransformer/pull/151), [Looped #152](https://github.com/Interactive-Active-AI/NextTransformer/pull/152) and [Hybrid #153](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). Their CI checks passed. The MoE comparisons include both [v13 #154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154) and [v23 #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). Both are drafts. The four MoE exports pass the checker at `9037d07` but lack the `uniform128-mid6-v2` curve provenance required by [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147). Ranks refer to these comparisons and do not imply an upstream merge.

Following a `10/10` single-knob Kaiming subtraction tournament (`M1..M5` on `NextTransformer-MoE` `@5,000` + `U1..U5` on Unified `2.88B` `@2,750`), all remaining algebraic dialect differences between MoE and Unified Dense/Hybrid/Looped NextTransformer have been eliminated into **one minimal, zero-branch core**:

1. **Unified `.mean(-1)` Dimension-Invariant RMS-Ball `W_2`**: Using `.mean(dim=-1)` (`C_CTRL = 0.50` on `W=1`, `C_W2_RMS = 0.375 / sqrt(48)` on `W=2` MoE `clean_clb_v24c`) keeps controller gain invariant to `K_h` (`< 2.7e-15` FP64 identical to `v23` at `K_h = 48`, while curing `K_h = 96` saturation `0.4318 -> 0.3653` and improving `MoE d1024 @5,000` by `-1.0 mBPB` to `0.8763` at `373.5k tok/s`).
2. **Dimensionless Stream-Sensing Phase Boundary**:
   $$f_{\text{se}} = \mathbb{I}\!\left[\frac{D}{r_{h,\text{fse}=1}} \le 48\right]$$
   Use full 4-stream Walsh-Hadamard sensing (`fse = 1`, `m_x = 4`) when $D / r_{h,\text{fse}=1} \le 48$ (`MoE d768` `rh=16`, `GDN/Hyperloop D=1536` `rh=24`, and `<= +1%` FLOPs scratch/upcycling wrappers); switch to stream-mean sensing (`fse = 0`, `m_x = 1`, doubling `rank_h` at identical FLOPs) when $D / r_{h,\text{fse}=1} > 48$ (`MoE d1024` `rh=32`, `49.152B` Dense `D=1536` `rh=56`).
3. **Locked Minimal Primitives (Retiring Additive Complexity)**:
   - Scalar `O(64)`-equivariant group readout `R_c_next [R, G, 4]` (`channel_rc = 0`);
   - Symmetric write softcap $w \in (0, 2)$ (`C_OUT = P0_CAP = 0.50`; asymmetric negative writes $w \in (-0.30, +2.00)$ never activate under `SO(4)` rotations, `min_w >= +0.118` across all tracks);
   - Minimal 2-slice `[h_x, h_y]` encoder (`W=1`) / 3-slice `[h_x, h_y1, h_y2]` (`W=2` MoE) and zero external carry prior (`mu = 0`);
   - BF16 `(xh, dxh)` stream state + FP32 group scale `sc` + FP32 1-D master parameters (`AdamW(weight_decay=0.0)`) + uniform depth scaling $\varepsilon_{\text{pos}} = \min(0.08, 1.8 / L_{\text{eff}})$.
4. **Cross-Validation at Official NextTransformer Full Horizon**:
   - **Official `49.152B --formal` Dense (`clean_clb_s4`, `23L/6016`, `1.358B`, `+0.90%` FLOPs)**: **`#1` Overall across all `57` NextTransformer `49.152B` runs**, **`CORE-22 = 37.49%`** (`noBoolQ-21 = 38.30%`; **`+4.39 pp` vs `dense_full` `33.10%` `[p = 0.0006]`**, **`+2.16 pp` vs `mHC` `35.33%` `[p = 0.0001]`**, `+0.45 pp` vs `1.781B Hydra` `37.04%`), `finalBpb = 0.653832`, `35/35` official `pytest` + `export_run --check` `PASS`.
   - **Official `49.152B --formal` Looped (`hyperloop_clean_clb`, `16P -> 24V / FFN 6016`, `960.4M` params [`-29%` vs `1.356B` Dense], `SSSL`, `fse=1, rh=24, attn_roles=3`, `+0.5720%` FLOPs)**: **`#1` Looped across `6/6` milestones**, **`CORE-22 = 35.25%`** (`noBoolQ-21 = 36.16%`; **`+3.11 pp` `[+1.36, +5.33]` `[p < 0.0001]`** vs same-shell `hyperloop` `32.14%`, **`+2.80 pp` `[+1.44, +4.37]` `[p < 0.0001]`** vs `#1` pub Looped `fixed_recursive` `32.45%`, `+2.15 pp` `[-0.35, +5.73]` `[p = 0.0556]` vs `1.356B` full-MHA `dense_full` `33.10%`, **`+1.59 pp` `[+0.05, +3.25]` `[p = 0.0202]`** vs `#1` pub Hybrid `gdn_hybrid_swa` `33.66%`), **`finalBpb = 0.662718`** (`-11.11 mBPB` vs `hyperloop` `0.673829`, `-12.98 mBPB` vs `fixed_recursive` `0.675701`, `-1.74 mBPB` vs `dense_full` `0.664460`), `35/35` official `pytest` + `export_run --check` `PASS`.
   - **NextTransformer MoE, 10,382 full validation rows.** Each submission passed the original checker (21/21 records, 34/34 tests on `9037d07`). The current audit rejects all four exports for missing curve provenance. The following values are the original measurements.
     - **`d768-240tpp` (`53,686u`)**: `v13`: **`final_bpb = 0.759185` (`#1 / 15`, `-1.937 mBPB` vs `#1` pub `MoRE` `0.761122`)**, **`final_core = 0.252218`** (`#1` pure-residual, `+0.100 pp` vs `MoRE` `0.251216`; candidly behind `~3x`-slower non-residual linear-attn mixers `kda_plus 0.253836` & `gdn2 0.252963` which are `+4.57..+5.17 mBPB` worse in `final_bpb`), `sched_core = 0.312896` (`#2` pure-res, `#3 / 15` behind linear-attn `kda_plus 0.314023`), `+10.5%` same-node `moe.throughput` vs `MoRE`; `v23`: **`final_bpb = 0.759776` (`#2 / 15`, `-1.346 mBPB` vs `MoRE`)**, `final_core = 0.251681` (`long = 0.6562 #1` ), **`sched_core = 0.313366`** (`#1` pure-res, `#2 / 15` behind `kda_plus 0.314023`), **`+15.66%`** same-node `moe.throughput` vs `MoRE`.
     - **`d1024-240tpp` (`64,973u`, `34.06B` tok, `8` comparison runs)**: `v13` (`+0.9542%` FLOPs): **`final_bpb = 0.685479` (`#1 / 8`, `-4.716 mBPB` vs `MoRE` `0.690196`)**, **`final_core = 0.360580` (`#1 / 8`, `+0.063 pp` `dCORE_raw` / `+0.165 pp` unweighted 11-task mean vs `MoRE` `0.359949` [`0.3599`], `+0.070 pp` vs `mHC` `0.359876` [`0.3599`], `+0.526 pp` vs `iHC` `0.355325` [`0.3553`], `+1.629 pp` vs `baseline` `0.344292` [`0.3443`])**, **`sched_core = 0.424707` (`#1 / 8`, `+3.201 pp` vs `MoRE` `0.392698`)**; `v23` (`+0.87744%` FLOPs, `0` `channel_rc`, `372,839.1 tok/s` timed [`+6.76%` vs `v13` on `8x NVIDIA L20X`, `-19.78 GiB` VRAM vs `MoRE`]): **`final_bpb = 0.685899` (`#2 / 8`, `-4.296 mBPB` vs `MoRE` `0.690196`, `-4.418 mBPB` vs `mHC` `0.690317`, `-10.775 mBPB` vs `baseline` `0.696674`, within `+0.420 mBPB` BF16 noise floor of `#1 v13`)**, **`sched_core = 0.424330` (`#2 / 8`, `+3.163 pp` vs `MoRE`, `-0.038 pp` tie vs `#1 v13`; `#1 / 8` at 75% `@48,487 = 0.3773`)**, `final_core = 0.359089` (`gen = 0.4799 #1`, `long = 0.7624 #2` ; statistically tied `6W/0T/5L` vs `MoRE` `[paired_11t = -0.061 pp, 95% CI [-0.785, +0.653], dCORE_raw = -0.086 pp]`, **`+1.256 pp [+0.662, +1.879] [p < 0.0001]`** vs `baseline`), and **`#1`  `ruler_mk_niah_4k = 0.8440` (`+37.80 pp` vs `MoRE` `0.4660`, `+10.60 pp` vs `v13` `0.7380`)** + `fda_doc_f1 = 0.5579` (`+4.93 pp` vs `MoRE`).
   - **Official `49.152B --formal` Hybrid (`gdn_clean_clb`, `24L / FFN 5504`, `3:1` GDN:MHA, `1.391B` params, `fse=1, rh=24, attn_roles=3`, `+0.5457%` FLOPs)**: **`#1` Hybrid across `6/6` milestones**, **`CORE-22 = 35.44%`** (`noBoolQ-21 = 36.08%`; **`+2.07 pp` `[+0.35, +4.02]` `[p = 0.0085]`** vs same-shell `gdn_hybrid` `33.37%`, **`+2.35 pp` `[+0.82, +4.12]` `[p = 0.0004]`** vs `gdn_hybrid_swa512` `33.09%`, `+1.78 pp` `[-0.27, +3.80]` `[p = 0.0445]` vs `#1` pub `1:1` Hybrid `gdn_hybrid_swa` `33.66%` [paired `CORE-22` 95% CI strictly `> 0` vs `6/7` published Hybrids, `p <= 0.0085`], `+2.35 pp` `[-0.45, +5.82]` `[p = 0.0549]` vs `1.356B` full-MHA `dense_full` `33.10%`, and `+0.11 pp` `[-1.63, +1.84]` vs `1.354B` full-MHA `mHC` `35.33%`; candidly `-2.05 pp` vs full-MHA `clean_clb_s4` `37.49%`), **`finalBpb = 0.654304` (`#1` Hybrid**, `-8.603 mBPB` vs `gdn_hybrid_swa` `0.662907`, `-7.659 mBPB` vs `gdn_hybrid` `0.661963`, `-10.156 mBPB` vs `dense_full` `0.664460`, `-4.604 mBPB` vs `mHC` `0.658908`, `-0.689 mBPB` vs `1.781B Hydra` `0.654993`), `35/35` official `pytest` + `export_run --check` `PASS`.

## 8. Reproduction commands

Run each command from the repository root on a CUDA host. The training and benchmark examples use eight GPUs. Set `PYTHONPATH` to include a NextTransformer checkout with the `clean_clb_v23` MoE plugin and both track configurations from [NextTransformer #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). The suite needs PyTorch with FSDP2, Triton, torchao, PyArrow and Transformers. The performance runs used Triton 3.5.1.

- Point `NEXTT_RESOURCES` to the official tokenization and ClimbMix resources and `MOE_RES` to the prepared MoE resources.
- Set `QWEN3_8B_BASE_DIR` to the Qwen3-8B-Base directory. The pretokenized training data under `QWEN3_CLIMBMIX_DIR` must contain `train_*.bin` and `val_06542.bin`. Set `QWEN3_VAL_BIN` to the same validation file for evaluation.
- For the complete downstream suite, set `MMLU_DIR`, `GSM8K_PATH` and `MATH500_PATH`. The evaluator skips absent downstream datasets.
- Use a distinct output directory per run. The trainers resume from `latest.json`. Omit `--ckpt-dir` only for the initial model. The step-7 save and reload check runs when `--smoke-gate` is added to a training command in a separate output directory.

### 8.1 Wrapper parity, causality, compilation and upcycling

```bash
python3 clean_clb/verify_v23_wrapper_gate0.py
```

### 8.2 Exp A1 (64L Deep-Thin Unclipped BF16) & Exp A2 (8L x 8 Recurrent Loops BF16)

```bash
torchrun --nproc_per_node=8 experiments/scaling_fp8_depth/train_scaling_lab.py --out-dir runs/expA_64l_clb_v23 --scale 64l_deep --arch clb_v23 --precision bf16 --grad-clip 0.0 --seq-len 2048 --micro-batch 8 --accum 8 --steps 1500 --warmup 150 --lr 3e-4 --wd 0.1 --eval-every 250 --val-batches 32 --save-every 200
```

```bash
torchrun --nproc_per_node=8 experiments/scaling_fp8_depth/train_scaling_lab.py --out-dir runs/expA_loop8_clb_v23 --scale loop8 --arch clb_v23 --precision bf16 --grad-clip 1.0 --seq-len 2048 --micro-batch 8 --accum 8 --steps 1500 --warmup 150 --lr 3e-4 --wd 0.1 --eval-every 250 --val-batches 32 --save-every 200
```

### 8.3 Exp B (Same-Node 8B FP8 Compiled Palindrome & Official MoE PR #2 Throughput Palindrome)

```bash
torchrun --nproc_per_node=8 benchmarks/bench_p0_8b_fp8.py --variants dense_fp8,clb_v23_str2_fp8,clb_v23_str2_opt_fp8,clb_v23_str1_fp8,clb_v23_str1_opt_fp8 --warmup 6 --rounds 8 --steps-per-round 5 --out runs/p0_8b_fp8_v23_pr2.json
```

The next two commands measure the gather and backward-tiling arm. Omit `--opt-gather --bwd-chunk-t 16` to measure the default, and add `--opt-foreach-adam` before the separator to test the third arm. Run the same arms in reverse order for the paired timing comparison.

```bash
torchrun --nproc_per_node=8 benchmarks/bench_pr2_moe_throughput.py --opt-gather --bwd-chunk-t 16 -- --track d768-240tpp --methods clean_clb_v23 --resources "$MOE_RES"
```

```bash
torchrun --nproc_per_node=8 benchmarks/bench_pr2_moe_throughput.py --opt-gather --bwd-chunk-t 16 -- --track d1024-240tpp --methods clean_clb_v23 --resources "$MOE_RES"
```

### 8.4 Exp C1 (1.5B) & Exp C2 (4B) Unclipped (grad_clip=0.0) Native FP8 Scaling

```bash
torchrun --nproc_per_node=8 experiments/scaling_fp8_depth/train_scaling_lab.py --out-dir runs/expC_1p5b_clb_v23_fp8 --scale 1.5b --arch clb_v23 --precision fp8 --grad-clip 0.0 --seq-len 2048 --micro-batch 8 --accum 8 --steps 2000 --warmup 150 --lr 3e-4 --wd 0.1 --eval-every 250 --val-batches 32 --save-every 200
```

```bash
torchrun --nproc_per_node=8 experiments/scaling_fp8_depth/train_scaling_lab.py --out-dir runs/expC_4b_clb_v23_fp8 --scale 4b --arch clb_v23 --precision fp8 --grad-clip 0.0 --seq-len 2048 --micro-batch 4 --accum 16 --steps 2000 --warmup 150 --lr 3e-4 --wd 0.1 --eval-every 250 --val-batches 32 --save-every 200
```

### 8.5 Exp D (Qwen3-8B-Base Zero-Loss Upcycling + 8-GPU 32K/Reasoning Suite + Paired 10k-Bootstrap Compare)

```bash
torchrun --nproc_per_node=8 experiments/qwen3_upcycle/train_qwen3_upcycle.py --out-dir runs/expD_qwen3_vanilla --tier vanilla --seq-len 4096 --micro-batch 2 --accum 16 --steps 2000 --warmup 100 --lr 2e-5 --router-lr-mult 4.0 --wd 0.1 --grad-clip 1.0 --eval-every 200 --val-rows-per-rank 32 --save-every 200 --ac
```

```bash
torchrun --nproc_per_node=8 experiments/qwen3_upcycle/train_qwen3_upcycle.py --out-dir runs/expD_qwen3_clb_v23 --tier clb_v23 --seq-len 4096 --micro-batch 2 --accum 16 --steps 2000 --warmup 100 --lr 2e-5 --router-lr-mult 4.0 --wd 0.1 --grad-clip 1.0 --eval-every 200 --val-rows-per-rank 32 --save-every 200 --ac
```

```bash
torchrun --nproc_per_node=8 experiments/qwen3_upcycle/eval_qwen3_suite.py --ckpt-dir runs/expD_qwen3_vanilla --tier vanilla --mmlu-max 1000 --gsm8k-max 500 --math500-max 500 --out runs/expD_qwen3_vanilla/eval_suite.json
```

```bash
torchrun --nproc_per_node=8 experiments/qwen3_upcycle/eval_qwen3_suite.py --ckpt-dir runs/expD_qwen3_clb_v23 --tier clb_v23 --mmlu-max 1000 --gsm8k-max 500 --math500-max 500 --out runs/expD_qwen3_clb_v23/eval_suite.json
```

```bash
python3 experiments/qwen3_upcycle/eval_qwen3_suite.py --compare runs/expD_qwen3_vanilla/eval_suite.json runs/expD_qwen3_clb_v23/eval_suite.json --out runs/expD_qwen3_paired_vanilla_vs_clb_v23.json
```
