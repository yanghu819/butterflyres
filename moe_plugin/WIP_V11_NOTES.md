# WIP: Clean-CLB MoE `v11` (Zero-MuonH-Collective, Singularity-Free Closed-Loop Selective Write)

> **Status**: Audited line-by-line, CPU `float64` gradcheck + Step-0 identity + official `moe.compute calibrate` (`d768: +0.8804%, expert_width=384`; `d1024: +0.8924%, expert_width=512`) + `moe.policy` (`PASS`) verified. **CUDA Gate-0 parity (`verify_cuda_parity.py`) and 2,000-step tournament runs pending GPU execution.**

## Root-Cause Diagnosis of `v9/v10` (from 8×H100 / 8×GB300 Benchmarks & 2,000-Step Trajectory)

| Method | `@500` | `@1000` | `@1500` | `@2000` | `Δ(1500→2000)` | `gn mean / max` | `imb` | GB300 `d768` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `#1 MoRE` (official) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | `-0.06733` | `~0.33` | `~2.1` | — |
| `Clean-CLB v6` | `1.75762` | `1.26719` | `1.14387` | `1.07909` | `-0.06478` | `0.344 / 1.19` | `2.13` | `+12.47%` |
| `Clean-CLB v8a` | `1.74334` | `1.26684` | `1.14492` | `1.07800` | `-0.06692` | `0.397 / 0.532` | `2.58` | — |
| `Clean-CLB v10` | `1.75957` | `1.27162` | `1.14873` | `1.08125` | **`-0.06748`** | `0.365 / 1.651` | `2.66` | `+24.68%` |

1. **Systems (`+12.22 pp` GB300 regression in `v9/v10` vs `v6`)**: Placing `W_x` and `W_y` (32 tiny 2D tensors across 16 sublayers) into `MuonH` triggered `32 × 4 = 128` synchronous NCCL collectives (`full_tensor` + `3× dist.all_reduce` inside `_hyperball`) and `160` tiny FP32 Newton-Schulz launches per optimizer step. In addition, `v10` had `16` full `4×D` FP32→FP16 `dxh` casts in backward, `2,048`-way L2-serialized `DP0` scalar atomics on a dummy `p0_zero` tensor, stride-4 uncoalesced `SUB_G=4` `CTRL/DCTRL` I/O, Python `softmax/rsqrt/cat` post-ops on `ctrl`, and implicit `fp16 → bf16` autocast copies on `x_flat @ W_x`.
2. **Stability (`gn_max = 1.651` in `v10` vs `0.532` in `v8a`)**:
   - `LayerNorm(SiLU(z))` on `r=20` has a negative-orthant flat-valley singularity (`SiLU(z) ∈ [-0.2785, -0.14]` has tiny variance `~1e-5` but nonzero RMS `>= 0.21`), creating `100×` backward spikes when outlier tokens align negatively.
   - Locking `RMS(w) === 1.0` removed the closed-loop controller's ability to attenuate noisy MoE token writes (`||w_l||_2 < 2`), inflating `imb = 2.66` and backward MoE router spikes.
3. **Early Convergence (`+0.01623` lag at `@500`, yet best late slope `Δ(1500→2000) = -0.06748`)**:
   - `v10` simultaneously cut `||h||_2` (`2.0 → 0.65`), `b_2` & `r_c` (`0.25×`), readout Jacobian slope (`0.325 → 0.25`), and omitted a shared macro bias `b_glob` for `K=4`, creating a ~5× early differentiation slowdown before `softmax` gauge-invariance took over after step 1,500.

## Key Changes in `Clean-CLB v11`

- **0 `MuonH` Collectives + Exact Hyperball Stability in Plain Adam**: `W_x` and `W_y` live inside `self.router` (`Adam`), initialized `N(0, 1^2)` with forward per-column RMS normalization (`||W_hat[:, j]||_2^2 === 1/2` forever; `0.525%` smooth angular rotation per Adam step, zero `wd=0` drift).
- **Singularity-Free Soft-Floor `RMSNorm(SiLU)`**: `h = (1.15 / sqrt(r)) * SiLU(z) / sqrt(mean(SiLU(z)^2) + 0.0625)`.
- **Fused Closed-Loop Selective Write + Gauge-Free Scaled Convex Readout**:
  - Default `v11a` (`write_mode=0`): `w = 2 * sig_rat(u_w) ∈ (0, 2)^4` fused directly in Triton registers (zero Python `softmax/rsqrt/cat`, full MoE outlier attenuation).
  - Ablation `v11b` (`write_mode=1`): `w = 2 * sig_rat(u_gamma) * softmax(u_w) / RMS(softmax(u_w))`.
  - Readout: `r = softmax(0.5 * phi_8(r_c - mean_s r_c) + 2.0 * dr)` (exact `sum(r) === 1`, `2.0×` slope, zero `RMSNorm` gauge drift, `u0 === x0` at layer 0 so `s4_seed` skips `RC0`/`U0` I/O).
  - Macro + group-centered `b_glob [14]` + `b_grp [G, P]` and single orthogonal `W_2 [G, P, r]`, `alpha_rot = 0.5`.
- **Kernel Systems Polish**: Deleted `P0/DP0` L2 atomics and dead `feat16` code, direct `fp16` `DXH` backward stores, coalesced stream-major `[t(6), uw_s0(K)..uw_s3(K), dr_s0(K)..dr_s3(K)]` `v4` loads/stores, and `autocast(enabled=False)` on explicitly typed `x_flat @ wx_hat` / `F.linear` GEMMs.

## Planned 3-Arm 2,000-Step Tournament (`d768-240tpp`)

| Arm | Options | `d768` Calibrated FLOPs (`expert_width=384`) | `d1024` (`expert_width=512`) |
|---|---|---:|---:|
| **`v11a`** (default) | `sub_groups=4, rank=20, c_t=2.0, write_mode=0` | **`+0.8804%`** (admitted) | **`+0.8924%`** (admitted) |
| **`v11b`** | `sub_groups=4, rank=20, c_t=2.0, write_mode=1` | `+0.8902%` (est.) | `+0.9024%` (est.) |
| **`v11c`** | `sub_groups=1, rank=20, c_t=2.0, write_mode=0` | `+0.8214%` (est.) | `+0.8326%` (est.) |
