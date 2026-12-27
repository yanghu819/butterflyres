# `Clean-CLB` Official NextTransformer MoE Track Plugin (`v11`)

Drop-in plugin for the official [NextTransformer MoE track](https://github.com/Interactive-Active-AI/NextTransformer) (`moe/PROTOCOL.md`, Dolma3 HQ, Marin `MuonH` optimizer) with **zero edits to `moe/optim.py`, `moe/model.py`, or any shared core file**.

## Highlights (`v11` — 3 Equations, `0` MuonH Collectives, `1` Triton Kernel)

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
| `more` (official `#1`) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | — | — | `505,506` |
| `v11a` (`sub_g=4, write_mode=0`, default) | `1.76842` | `1.26490` | **`1.14239`** | `1.07795` | `0.375 / 0.567` | `2.599` | `628,100` |
| **`v11b` (`sub_g=4, write_mode=1`, simplex)** | `1.76896` | **`1.26424`** | `1.14260` | **`1.07773`** | `0.396 / 0.641` | **`2.543`** | `594,100` |
| `v11c` (`sub_g=1, write_mode=0`, fastest) | **`1.76660`** | `1.26483` | `1.14286` | `1.07808` | `0.381 / 0.613` | `2.545` | **`641,400`** |

## Drop-In Installation & Verification

```bash
# 1. Copy plugin into your NextTransformer checkout (zero core edits)
cp -r moe_plugin/clean_clb /path/to/NextTransformer/moe/methods/clean_clb
cd /path/to/NextTransformer

# 2. Calibrate & verify moe-conservation-v1 policy + CPU preflight
python -m moe.compute calibrate --method clean_clb --track d768-240tpp --track d1024-240tpp --tokens 16
CUDA_VISIBLE_DEVICES="" python -m moe.policy --all --check
CUDA_VISIBLE_DEVICES="" python -m nexttransformer.checks.preflight --config moe/configs/d768-240tpp/clean_clb.json --control-flow
CUDA_VISIBLE_DEVICES="" python -m nexttransformer.checks.preflight --config moe/configs/d1024-240tpp/clean_clb.json --control-flow

# 3. Verify 24/24 Triton primitive + 2L full-MoE CUDA parity, Step-0 identity & 0-MuonH routing
NEXTT_REPO=. CUDA_VISIBLE_DEVICES=0 python /path/to/butterflyres/moe_plugin/verify_cuda_parity.py

# 4. Official same-node throughput & training
torchrun --nproc_per_node=8 -m moe.throughput --track d768-240tpp \
  --methods baseline,clean_clb,ihc,more --resources <MOE_RESOURCES> --micro-batch 8
torchrun --nproc_per_node=8 -m moe.train \
  --config moe/configs/d768-240tpp/clean_clb.json \
  --resources <MOE_RESOURCES> --output <RUN_DIR> --micro-batch 8
```

*(Note: on PyTorch 2.9 CUDA, upstream `moe/policy.py:verify_moe_control_flow_parity` currently invokes `ControlFlowAuditMode` without `model_lib.eager_attention()`, which raises `NotImplementedError` on `flex_attention` for all methods when `--formal` is passed; running `preflight --control-flow` on CPU + full `moe.train` with the admitted config executes the identical 53,686-update schedule, all 4 MoE-CORE milestones, and final 15-task evaluation.)*
