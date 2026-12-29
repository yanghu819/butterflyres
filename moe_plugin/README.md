# `Clean-CLB` Official NextTransformer MoE Track Plugins (`v13`, `v23`, `v24-C` and `v11`)

Drop-in plugins for the official [NextTransformer MoE track](https://github.com/Interactive-Active-AI/NextTransformer) (`nextt-moe-v1`: `d768-240tpp` `53,686` updates / `14.07B` tokens & `d1024-240tpp` `64,973` updates / `34.06B` tokens, Marin `MuonH` optimizer) with **zero edits to `moe/optim.py`, `moe/model.py`, `expert_width`, or `shared_expert_width`**.

## Formal results on 10,382 validation rows

**Comparison scope (December 29, 2026).** Rankings compare the submitted results with [NextTransformer at `3f77301`](https://github.com/Interactive-Active-AI/NextTransformer/tree/3f77301be95c7fd1d82a0de689bf7687fb9225ba). The three 49.152B submissions are [Dense #151](https://github.com/Interactive-Active-AI/NextTransformer/pull/151), [Looped #152](https://github.com/Interactive-Active-AI/NextTransformer/pull/152) and [Hybrid #153](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). Their CI checks passed. The MoE comparisons include both [v13 #154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154) and [v23 #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). Both are drafts. The four MoE exports pass the checker at `9037d07` but lack the `uniform128-mid6-v2` curve provenance required by [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147). Ranks refer to these comparisons and do not imply an upstream merge.

| Plugin Directory | Readout / Controller | `d768-240tpp` `final_bpb` (`CORE` / Speed) | `d1024-240tpp` `final_bpb` (`CORE` / `sched@100%` / Highlights) |
|---|---|---|---|
| **`clean_clb_v13/`** ([#154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154)) | Scalar `R_c_next` with learned stream energy features, dual MoE write `W=2` (`+0.940% / +0.954%` FLOPs) | **`0.759185` (`#1 / 15`)** (`-1.94 mBPB` vs `MoRE`, `CORE 0.252218` `#1` pure-res, `+10.5%` speed vs `MoRE`) | **`0.685479` (`#1 / 8`)** (`-4.72 mBPB` vs `MoRE`, **`CORE 0.360580 #1`**, **`sched 0.424707 #1` [`+3.20 pp`]**) |
| **`clean_clb_v23/`** ([#155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155)) | **Unified zero-`channel_rc` scalar `[R, G, 4]` readout** (`fse=1, rh=16`, `+0.858% / +0.877%` FLOPs) | **`0.759776` (`#2 / 15`)** (`-1.35 mBPB` vs `MoRE`, **`+15.66%` faster than `MoRE`**, `long 0.6562 #1`) | **`0.685899` (`#2 / 8`)** (`-4.30 mBPB` vs `MoRE`, `sched 0.424330 #2`, **`RULER-4K 0.8440 #1` [`+37.8 pp`]**, **`-19.78 GiB` VRAM vs `MoRE`**) |
| **`clean_clb_v24c/`** *(Canonical)* | Unified `.mean(-1)` RMS-ball `W_2` + $f_{\text{se}} = \mathbb{I}[D/r_{h,\text{fse}=1} \le 48]$ | Maximum FP64 difference `< 2.7e-15` to `v23` at `K_h = 48` (`fse=1, rh=16`) | **`0.8763 @5,000`** (`-1.0 mBPB` vs `v23_fse0` at `fse=0, rh=32`, curing `K_h=96` saturation `0.4318 -> 0.3653`) |
| `clean_clb/` (v11) | Historical variant with six controller parameters | 1.07795 BPB for v11a at step 2,000 | See calibration below |

## Verification

The v13 and v23 pull requests include each plugin, its calibrated configurations, cost proofs, result records and audits. Use the corresponding checkout when running the upstream checker. The archived plugins must stay byte-identical to the originals.

For the v24-C parity suite, set `NEXTT_REPO` to a local NextTransformer checkout. The script also needs CUDA and the v23 and v24-C plugins in the checkout.

```bash
python3 moe_plugin/verify_v24_parity.py
```

## Earlier v11 experiments

- **Zero `MuonH` Collectives & Zero `moe/optim.py` Edits**: All 6 controller parameters (`W_x, W_y, W_2, b_glob, b_grp, r_c`) live under `.router.*`, routing automatically to local Marin Adam (eliminating 128 synchronous NCCL collectives and 160 Newton-Schulz launches per step vs `MuonH`-routed encoders), while `W_x` and `W_y` use exact forward per-column RMS hyperball locking so effective norms never drift under `wd = 0`.
- **Unified Pure-Rational 65k-Step Bounded Geometry**:
  1. **Scale-Free Closed-Loop Trunk**: State-relative normalized $\tilde{y}_g = y_g / \sqrt{\|y_g\|_{\text{rms}}^2 + 0.0625\,s_g^2 + 10^{-8}}$, column-spherical `W_x / W_y`, and singularity-free soft-floor `RMSNorm(SiLU)` activation.
  2. **Orthogonal Macro + Zero-Mean Sub-Group Decoder**: Single GEMM with bounded rational weight balls $\phi_3$ and biases $\phi_4$ (`b_glob` + zero-mean `b_grp`) producing stream-major FP32 controls directly for Triton.
  3. **Fused Alternating Cayley $\mathrm{SO}(4)$ + Closed-Loop Selective Write + Gauge-Free Convex Readout**:
     $$X_{l+1,g} = \mathcal{B}_{\text{Cayley}}\!\big(\phi_{c_t}(0.5\,c_{\text{rot}})\big)\,X_{l,g} + 2\,\sigma_{\text{rat}}(u_w)\,y_{l,g}, \qquad u_{l+1,g} = \sum_{s=1}^4 \operatorname{softmax}_s\!\big(0.5\,\phi_8(r_{c,g} - \bar{r}_{c,g}) + 2.0\,dr\big)\,X_{l+1,g,s}$$
     (`write_mode = 0` fuses `2 * sig_rat(u_w)` directly inside Triton; `write_mode = 1` selects the amplitude-unlocked simplex write ablation.)
- **Coalesced Single-Warp Triton `v4` Kernel (`kernels_s4.py`)**: Stream-major `CTRL/DCTRL` layout, zero `P0/DP0` atomics, direct FP16 `DXH` backward stores, and `torch.library.custom_op` registration.
- **Calibrated & Admitted (Full `expert_width` Preserved)**:
  - `d768-240tpp`: `9.451331e8 FLOPs/token` (**`+0.8804%`**, `expert_width = 384` untouched), `[PASS] moe-conservation-v1`
  - `d1024-240tpp`: `1.709680e9 FLOPs/token` (**`+0.8924%`**, `expert_width = 512` untouched), `[PASS] moe-conservation-v1`
- **Verified 8×H200 `d768-240tpp` 2,000-Step Results (`strided-128`, exact same sampler)**:

| Variant (`v11`, `0 MuonH` params) | `@500` ↓ | `@1000` ↓ | `@1500` ↓ | **`@2000` ↓** | `gn` (end / max) | `imb` ↓ | Train `tok/s` ↑ |
|---|---:|---:|---:|---:|---|---:|---:|
| `more` (official `#1`) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | N/A | N/A | `505,506` |
| `v11a` (`sub_g=4, write_mode=0`, default) | `1.76842` | `1.26490` | **`1.14239`** | `1.07795` | `0.375 / 0.567` | `2.599` | `628,100` |
| **`v11b` (`sub_g=4, write_mode=1`, simplex)** | `1.76896` | **`1.26424`** | `1.14260` | **`1.07773`** | `0.396 / 0.641` | **`2.543`** | `594,100` |
| `v11c` (`sub_g=1, write_mode=0`, fastest) | **`1.76660`** | `1.26483` | `1.14286` | `1.07808` | `0.381 / 0.613` | `2.545` | **`641,400`** |
