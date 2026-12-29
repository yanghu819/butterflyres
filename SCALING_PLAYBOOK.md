# Clean-CLB Scaling Playbook (1T–10T Tokens · 7B–70B–MoE)

> End-to-end mathematical, GPU-kernel, and 1000-GPU distributed systems guide for scaling **Clean Closed-Loop Butterfly Residual (`Clean-CLB`, [`clean_clb/`](clean_clb/))** from 1.35B (`nextt-reference-50b-v1`) to multi-trillion-token foundation models (7B–70B Dense & MoE).
>
> See [Section 5](#5-canonical-clean-clb-v23--v24-c-universal-fixed-point-recipe--audit-sop) for the scalar four-stream readout, the v24-C RMS normalization rule and the sensing-rank heuristic. Sections 1, 3.3 and 4.1 retain earlier eight-stream and v2.1 settings. The [experiment ledger](EXPERIMENTS.md) separates the 49.152B results, MoE drafts and shorter v24-C runs. Recommendations for larger scales are extrapolations.

## 1. Unified Zero-`x0` Production Architecture ([`clean_clb/`](clean_clb/))

All exploratory intermediate prototypes were consolidated into a single **strictly Markovian, zero-`x0`, zero-transcendental 4-equation architecture** supporting `S ∈ {2, 4, 8}`, `G ∈ {1, 24, ...}`, both **strict black-box `1-Role`** (zero edits to Attention/MLP) and **`3-Role` Q/K/V** readouts, plus **high-VRAM GB300/MoE stateless direct mode (`save_x_in=True` / `CLB_SAVE_X_IN=1`)**, **block-strided updates (`block_stride=2`)**, and **exact Step-0 checkpoint upcycling (`upcycle_init=True`)**:

| Mode (`0 x0`, `0 W_c`, `0 K`, `0` transcendentals) | State Geometry | Carry Operator | Verified `1.35B` Speed (`8×H200`) | Reversible VRAM (`anchor=2`) | `val@500 / @1500` (`nextt-reference-50b-v1`) | Recommended Deployment |
|---|---|---|---|---|---|---|
| **`Clean-CLB` (`3-Role`, `S=8, G=24, rh=64`)** | 8-stream Cayley $\mathrm{SO}(8)$ (`23L/5888`, `+0.836%`) | Asymmetric rational $\gamma \in (0.32, 1.12)$ | **`344.1k tok/s`** (`+20%` vs `v1`, `2.65×` mHC) | **`66.4 GB`** (`-7.0 GB` vs `v1`, `-45 GB` vs mHC) | **`0.89117 / 0.81134`** (Audited 49B `#1`: `0.652031` final!) | Maximum BPB / foundation flagship |
| **`Clean-CLB` (`1-Role`, Strict Drop-In)** | 8-stream Cayley $\mathrm{SO}(8)$ (`23L/5888`, `+0.620%`) | Asymmetric rational $\gamma \in (0.32, 1.06)$ | **`412.8k` direct / `385.2k` rev** | **`60.1–64.7 GB`** | **`0.89347–0.89457`** (`100%` of 1-Role gain) | **1T–10T / 70B-MoE pure drop-in backbone** |
| **`Clean-CLB` (`1-Role`, `S=4, G=24`, `scale_locked`)** | 4-stream Cayley $\mathrm{SO}(4)$ (1-kernel `custom_op`) | Asymmetric rational carry | **`+12.9%` on `d1024` MoE (`B=4`), `+13.7%` FSDP2 (`-4.6 GiB` vs v1)** | **`36.3–50.1 GB`** | **`0.89591` Dense (`93.9%` of `S=8`); `-0.00512 @1500` MoE!** | **Recommended 8B Dense & sparse MoE sweet spot** |
| **`Clean-CLB` (`1-Role`, `block_stride=2`, `S=2/4/8`)** | Block-level $\mathrm{SO}(S)$ (`y_a + y_f`, `0` compile breaks) | Asymmetric rational carry | **`+8.30%` compiled 8B 32L (`S=2`) / `+9.3–11.8%` MoE** | **`37.5–42.8 GB`** | **`-0.00203 @1500` cured MoE (`S=4`); `-0.00764` MoE upcycle (`+500`)** | **Sub-10% overhead 8B FP8 & MoE upcycling** |

## 2. Multi-Trillion-Token Mathematical Stability Guarantees

### 2.1 Asymmetric Zero-Curvature Rational Carry (100L+ Safe)
Across $M = 2L$ sublayers ($M=160$ at 80L), homogeneous Jacobian propagation $J_{0\to M} = \prod_{s=0}^{M-1} \operatorname{diag}(\gamma_s)\,\mathcal{B}_{\text{Cayley}}(t_s)$ has singular values bounded solely by $\gamma_s$ (since $\mathcal{B}_{\text{Cayley}}(t_s) \in \mathrm{SO}(S)$ is an exact rational isometry with $\sigma_i \equiv 1$).

Unbounded $(1 + g)$ (used in `butterfly_res` v1, `grad_norm_max_500+ = 13.76`) allows zero-crossing and exponential amplification over deep stacks. `Clean-CLB` uses a **pure-rational, zero-curvature asymmetric carry**:
$$\gamma(u) = 1 + c(u)\,\frac{u}{\sqrt{c(u)^2 + u^2}} \in \big(1 - \varepsilon_{\text{neg}},\; 1 + \varepsilon_{\text{pos}}\big), \qquad c(u) = \begin{cases} \varepsilon_{\text{pos}} & u \ge 0, \\ \varepsilon_{\text{neg}} & u < 0, \end{cases}$$
with:
- **Exact Step-0 linear identity**: $\gamma(0) = 1,\; \gamma'(0) = 1,\; \gamma''(0) = 0$ (zero second-order Jensen drift).
- **Depth-capped upper amplification**: $\varepsilon_{\text{pos}} = \min(0.12,\, 9.0 / L)$ caps worst-case depth product $(1 + 9/L)^L \le e^9$ at any depth (100L–200L).
- **Unclamped lower erasure**: $\varepsilon_{\text{neg}} = 0.68$ is **never** shrunk with $1/L$, ensuring single-layer closed-loop erasure of stale slots remains crisp at 80L–120L / 1T+ scale.
- **Verified empirically**: Across all `46,875` steps (`49.152B` tokens) of our official audited `--formal` run (`grad_clip = 0.0`, `audit_run ok: true`), **`max_grad_norm(500+) = 0.4961`** (`28×` quieter than `butterfly_res` v1's `13.76`, zero spikes!).

### 2.2 Pure-Rational Cayley $\mathrm{SO}(S)$ & Unified Cayley Geometry $\phi(X, Y)$
- **Zero transcendentals**: Every $2\times 2$ rotation uses the exact rational Cayley transform $(c, s) = \big(\frac{1 - t^2}{1 + t^2},\; \frac{2t}{1 + t^2}\big)$ ($c^2 + s^2 \equiv 1$ identically, zero `sin/cos`), and every energy/scale feature uses the **single bounded Cayley ratio** $\frac{a - b}{a + b} \in [-1, 1]$ (zero `log/exp/tanh`).
- **Strictly Markovian (`0 x0` global skip)**: Dropping cross-depth $x_0$ skips eliminates cross-pipeline-stage activation forwarding and saves `4.5 GB` VRAM + `61 GB/micro` HBM traffic while improving `val_bpb` (`0.70531` vs `0.70639 @30k`).
- **Why `SO(S)` + Closed-Loop Erasure Are Inseparable**: In strict `0 x0, 1-Role` ablations (`EXPERIMENTS.md` §7.2 Tables 2–3), closed-loop gating on `SimpleHC`/`iHC` (`+0.00161` worse) or isolated Damped `iHC` (`M10`, `+0.00233` worse) degrades without orthogonal transport, whereas coupling closed-loop erasure with $\mathrm{SO}(S)$ rotation delivers superlinear `1 + 1 > 2` gains (`M11`, `-0.00539` vs `M00`, `-0.01763` vs `SimpleHC` even at `G=1` scalar readout!).

## 3. Single-Warp Markovian Scale-Free BF16 Triton Engine

### 3.1 Scale-Free BF16 State `(xh_bf16, sc_fp32)` + FP32 1-D Master Parameters
Packing the running $S=4$ state as unit-RMS group directions plus per-group FP32 scale `(xh_bf16 [BT, G, 4, 64], sc_fp32 [BT, G])` (`2.008 B/elem`), paired with **FP32 master weights** (`AdamW, weight_decay = 0.0`) on all five 1-D control parameters `(W_enc, W_2, W_geo, p_0, R_c_next)`:
- **Zero Large-Batch Backward Subnormal Underflow**: At production batch tokens ($BT \ge 262\text{k}$–$1\text{M}$), mean-reduced backward gradients scale as $\sigma_{d\hat{x}} \sim \|\nabla_u \mathcal{L}\| / (BT\sqrt{D}\, s_g) \sim 10^{-8}$, crossing unscaled FP16's subnormal zero-flush cliff ($2^{-24} = 5.96\times 10^{-8}$, flushing `>99%` of `dxh` to `0.0`, empirically costing `+6.5 to +7.6 mBPB` on identical math), whereas BF16 (`min_normal = 1.18e-38`) preserves `0.999999` gradient cosine across 1M-token batches with zero loss scaling.
- **Zero Low-LR ULP Stall**: Keeping the tiny 1-D control parameters (`< 0.3%` of model params) in FP32 master precision (`MixedPrecisionPolicy(param_dtype=fp32, reduce_dtype=fp32)` under FSDP2) prevents BF16's `9.8e-4` relative ULP grid from stalling `~8e-5` upcycling / late-schedule updates.
- **Strict Single-State Markovian Step**: One fused single-warp (`num_warps=1`, `0` register spills, `0` SMEM) `torch.library.custom_op` transition maps `(xh_in, sc_in) -> (xh_out, sc_out, u_out)` with `0` cross-layer `r_prev` state and `fullgraph=True` `torch.compile` compatibility (superseding legacy FP16 reversible unrolling; `18/18` legacy parity checks in `tests/test_clean_clb.py` + `v23` Gate-0 checks in `clean_clb/verify_v23_wrapper_gate0.py`).

#### Historical FP16 variant

Packing the running $S$-stream state as `(X_hat_fp16, scale_fp32)` (`2.004 B/elem`):
- **Overflow-proof by Cauchy-Schwarz**: $|\hat{X}| < \sqrt{S \cdot D_h} \le 22.6 \ll 65504$ (FP16 max).
- **8× tighter mantissa than BF16**: `u_fp16 = 4.88e-4` vs `u_bf16 = 3.91e-3`.
- **Exact analytical backward unrolling**: $X_l = \mathcal{B}_{\text{Cayley}}(-t_l)\,\operatorname{diag}(\gamma(u_{\gamma,l})^{-1})\,(X_{l+1} - w_l \odot Y_l)$, anchored every `anchor_every = 2` layers so reconstruction drift never compounds with depth.
- **Verified**: `18/18` CUDA 6-Gate parity checks (`tests/test_clean_clb.py`, covering `S=4/8`, `G=1/24`, `1-Role/3-Role`, `linear/silu_rmsnorm`, finite-diff & pure-PyTorch autograd parity, exact `0.0` causality, and `--speedups exact` parity).

### 3.2 Critical Hopper/Blackwell Rule: Single-Warp (`num_warps=1`) + Dynamic `CHUNK_T` Saturation
Because `Clean-CLB` kernels compute `12–26` per-group inner-product reductions (`tl.sum(..., axis=0)`) per token, `num_warps > 1` forces Triton to emit shared-memory round-trips + `bar.sync` on every reduction. Pinning **`num_warps=1`** keeps every reduction inside intra-warp `shfl.sync` registers (`2.5×–5.6×` faster on H200 SXM).

In backward, `_pick_bwd_chunk(BT, G)` dynamically targets `>= 4,096` warps (selecting `CHUNK_T=32` instead of `256` on `d1024 MoE BT=8192, G=16`, lifting GB300 SM occupancy `8×` from `5%` to full saturation).

### 3.3 High-VRAM GB300 / `torch.compile` / MoE Mode (`v2.1`) & Standalone Wrappers ([`clean_clb/wrappers.py`](clean_clb/wrappers.py))
- **Zero-Graph-Break `torch.compile(fullgraph=True)` Direct Ops (`save_x_in=True` / `CLB_SAVE_X_IN=1`)**: All stateless direct Triton kernels (`direct_seed`, `s2_direct_step`, `s4_direct_step`, `s8_direct_feat26`, `s8_direct_step`) are registered via `torch.library.custom_op` + `register_fake` + `register_autograd`. On 288 GB GB300 GPUs, `save_x_in=True` costs only `+0.9–1.8 GiB` at `stride=2` (`S=2/4`) while eliminating all 32 per-block Dynamo graph breaks (`+8.30%` on interleaved compiled 8B-width 32L H200 proxy for `S=2 stride=2`, and `-26%` to `-32%` faster `S=4` reversible kernels via `CHUNK_T` register hoisting & zero-copy `fast_inv_rms_y`).
- **Framework-Agnostic 5-Line Integration ([`clean_clb/wrappers.py`](clean_clb/wrappers.py))**: Import `CleanCLBSeed`, `CleanCLBStep`, and `split_clean_clb_param_groups` directly in any PyTorch / TorchTitan / Megatron / HF repo with zero `NextTransformer` dependency.
- **Critical `MuonH` Hyperball & MoE Stability Recipe (Verified in `Batch 2J`, flips `@1500` from `+0.00016` to `-0.00512 BPB`!)**:
  1. **Never put zero-init `W_2 / W_geo` into `MuonH`**: route all Clean-CLB params to AdamW via `split_clean_clb_param_groups()` (or `.router.` namespace).
  2. **Match the Dense CLB/backbone LR ratio (`~0.030`)**: On `d1024` MoE (`muonh_lr = 0.00506, adam_lr = 0.00117`), raw `1.0× adam_lr` makes Clean-CLB `7.7×` hotter than Dense and reproduces `HC`'s Step-1500 crossover. Setting **`router_lr_mult = 0.125`** (`wd = 0.01` on `W_u/W_y/W_2/W_geo`, `wd = 0.0` on `R_c/p_0`) + **`scale_locked = True`** (exact sum-to-1 scalar readout, bounded rational `w_0 ∈ (0.5, 1.5)`, clean `u_bar = RMSNorm(u)`) + depth-scaled erasure (`eps_pos = 0.03, eps_neg = 0.24` on 11L `stride=1`) achieves **`-0.00512 BPB @1500`** (`erank = 3.863/4.0`, `+12.9%` `B=4` H200 ovh, `2.5×` larger gain than `stride=2`!).
- **Exact Step-0 Pretrained Upcycling (`upcycle_init=True` / `CLB_UPCYCLE_INIT=1`)**: Verified on BOTH `1.35B` Dense (`Step-0 diff = -0.000008`, **`-0.01117` to `-0.01196 BPB`** in `+300` steps) AND native `d1024` 4.7B 256-expert MoE (`Step-0 diff = -0.000006`, **`-0.00764 BPB`** in `+500` steps at `+9.1%–9.9%` overhead with `3×` router LR + `50`-step warmup, zero spikes!).
- **Standalone Tier-2 Activation-Mode `ButterflyO` & `ButterflyRoPE` ([`butterfly_res/butterfly_o.py`](butterfly_res/butterfly_o.py))**: Applies exact 3-stage Global-Chord $\mathrm{SO}(H)$ head rotation directly to activations `(R @ y)` before unmodified FP8/NVFP4 `c_proj` (`+0.00 GiB` weight-copy VRAM under FSDP2, exact `0.000%` inference overhead via offline `fold_into_linear_(c_proj)`). Profile both on your hardware in 5 minutes with [`benchmarks/bench_clean_clb_gb300.py`](benchmarks/bench_clean_clb_gb300.py).

## 4. $\mu$P Transfer & 1000-GPU Distributed Scaling (`7B → 70B → MoE`)

### 4.1 Recommended $\mu$P Scaling Table (Anchored to 1.35B `G_0=24, S_0=8, r_h=64, L_0=23`)

| Scale | $D$ | $L$ ($M$) | $H / H_{kv}$ | `(S, G, Dh, rank_h)` | `eps_pos = min(0.12, 9/L)` | `eps_neg` | Recommended `attn_roles` |
|---|---:|---:|---:|---|---:|---:|---|
| **1.35B (Verified)** | 1536 | 23 (46) | 12 / 12 | `(8, 24, 64, 64)` | `0.120` | `0.68` | `3` (or `1` black-box) |
| **7B Dense** | 4096 | 32 (64) | 32 / 8 | `(8, 64, 64, 128)` | `0.120` | `0.68` | `1` (or `3` w/ RowParallel QKV) |
| **32B Dense** | 5120 | 64 (128) | 40 / 8 | `(8, 80, 64, 160)` | `0.120` | `0.68` | `1` (zero TP comm) |
| **70B Dense** | 8192 | 80 (160) | 64 / 8 | `(8, 128, 64, 256)` | `0.1125` | `0.68` | `1` (zero TP comm) |
| **70B-MoE (10B act)** | 4096 | 48–60 | 32 / 8 | `(8, 64, 64, 128)` | `0.120` | `0.68` | `1` Attn, `2` MoE (`u_gate`, `u_expert`) |

- **Optimizer Routing (`1T–10T`)**: Keep `wd = 0.0` strictly on identity-anchored readouts and priors (`r_c`, `p_0`, `readout_r`), and apply light decoupled decay (`wd = 0.01–0.02`) on 2D router projections (`W_u, W_y, W_phi, W_2, W_geo`) on multi-trillion-token horizons to prevent $\sqrt{t}$ effective-LR drift.
- **Zero-Overhead Parallelism (`TP / SP / FSDP2 / PP / CP`)**:
  1. **`1-Role` (`attn_roles=1`) under Megatron `TP=8 + SP`**: Strictly drop-in around every sublayer, **`0.000%` extra TP communication** on `u` / `Y` (only tiny `[B, T, rank_h]` AllReduce if sharing cross-group semantic projection across TP ranks, `< 0.15%` of Dense TP traffic and latency-hidden).
  2. **Pipeline Parallelism (`PP`)**: Because `Clean-CLB` is strictly Markovian (`0 x0`), ONLY the group-scaled `(X_hat, scale)` tensor crosses stage boundaries, quantizing already-RMS=1 `X_hat` to **FP8 E4M3** on the wire halves PP bandwidth with negligible error.
  3. **FSDP2**: Per-sublayer `autograd.Function` + 2-slot `ReversibleCarryBox` frees each layer's weights immediately during backward.
  4. **Context Parallelism (`CP`, 32K–128K)**: 100% strictly token-wise (`0` temporal convolutions) → **`0.000%` CP communication** (including Ring-CP & Ulysses).

## 5. Canonical `Clean-CLB` (`v23 / v24-C`) Universal Fixed-Point Recipe & Audit SOP

Across `49.152B` Dense/Hybrid/Looped (`nextt-reference-50b-v1`), `14.07B–34.06B` Sparse MoE (`d768-240tpp` & `d1024-240tpp`), `64L` Deep / `8×8` Looped / `1.5B–4B` Unclipped Native FP8 (`grad_clip = 0.0`), `Qwen3-8B-Base` Zero-Loss Upcycling, and the `10/10` single-knob `v24` Kaiming subtraction tournament, **all families converge onto one 5-parameter, single-kernel scale-free BF16 `S=4` core** ([`clean_clb/v23_wrapper.py`](clean_clb/v23_wrapper.py), [`clean_clb/unified/methods_v23/`](clean_clb/unified/methods_v23/), [`moe_plugin/clean_clb_v23/`](moe_plugin/clean_clb_v23/), [`moe_plugin/clean_clb_v24c/`](moe_plugin/clean_clb_v24c/)):

### 5.1 Five Locked Structural Invariants (Zero Non-Residual Hacks)
1. **Pure Residual Only**: Zero XSA/XDA mixer edits, zero PhraseShift, zero PolyReLU2/PolySwiGLU, and zero ButterflyO mixed into `Clean-CLB`. All state transitions act strictly on the running 4-stream working memory `(xh_bf16 [BT, G, 4, 64], sc_fp32 [BT, G])` ($D_h = 64,\; G = D / 64$).
2. **BF16 State/Gradients + FP32 1-D Master Parameters (`AdamW, wd = 0.0`)**:
   - **Retires legacy unscaled FP16 `(X_hat_fp16, scale_fp32)` state advice**: at production token batches ($BT \ge 262\text{k}$–$1\text{M}$), unscaled FP16 flushes `>99%` of backward `dxh` below $2^{-24} = 5.96\times 10^{-8}$ (`+6.5 to +7.6 mBPB` degradation on identical equations), whereas BF16 (`min_normal = 1.18e-38`) preserves `0.999999` gradient cosine with zero loss scaling.
   - All five 1-D control parameters `(W_enc, W_2, W_geo, p_0, R_c_next)` (`numel % 8 == 0`) MUST remain **FP32 master weights** routed to `AdamW (weight_decay = 0.0)` (never `Muon`/`MuonH`; under FSDP2 after `model.to(bfloat16)`, restore FP32 via `cast_clb_v23_fp32_` + `shard_clb_v23_fp32_` with `MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32, cast_forward_inputs=False)` so low-LR `~8e-5` updates never hit BF16 ULP stall).
3. **$\mathrm{O}(64)$-Equivariant Scalar Readout (`channel_rc = 0` Permanently Locked)**:
   - Static readout `R_c_next` is strictly 3-D `[R, G, 4]` (`R = 3` Walsh-Hadamard roles on Softmax Q/K/V or MoE expert/router/shared; `R = 1` on GDN, MLP, or stride-2 upcycling), initialized at `0.25 ± 0.05` (`RC_INIT_SPAN = 0.05`, centered rational cap `RC_CAP = 1.0`), paired with the 1-`rsqrt` $S_4$-isotropic zero-sum readout 4-ball (`C_OUT = 0.50`).
   - **Retires per-channel `[R, G, 4, 64]` `channel_rc = 1`** on general trunks: breaking intra-group $\mathrm{O}(64)$ gauge equivariance cost `-4.09 pp` (`95% CI [+0.75, +7.69]`) on `2.88B` Hybrid GDN and `-3.00 pp` on Looped Hyperloop, whereas zero-`channel_rc` `v23` overtook `v13` to `#1 / 8` `d1024` 75% `MoE-CORE = 0.3773` (`+2.71 pp` vs `#1 MoRE`) at `+7.0%–+8.0%` higher throughput.
4. **Unified Dimension-Invariant `.mean(-1)` RMS-Ball Controller (`v23` + `v24-C`) & Single Compactification**:
   - **Isotropic `1 / K_h` folded disjoint-`cat` linear probe (`0` post-`cat` multiply, `0` `h`-ball choke)**: Each encoder row is independently sphere-normalized to unit RMS across $D$ and scaled by $(16 D K_h)^{-1/2}$ (`fse = 1` folded zero-copy 4-stream Walsh-Hadamard `xh.view(B, T, 4*D)`) or $(D K_h)^{-1/2}$ (`fse = 0` highway `u_hat` and write ports $y_k$), yielding $h = [h_x, h_{y_1} (, h_{y_2})] \in \mathbb{R}^{K_h}$ with $K_h = (1 + W) r_h$ and $\mathbb{E}[h_j^2 \mid \hat{X}] \equiv 1 / K_h$ (`sublayer_idx == 0` always sets `m_x = 1` so `0` rows sit dead on replicated `s4_seed(x0)`).
   - **Unified `.mean(-1)` RMS-ball on `W_2`**:
     $$W_{2,\text{eff}} = (\alpha_{\text{ctrl}} W_2)\,\frac{C_{W_2,\text{rms}}}{\sqrt{C_{W_2,\text{rms}}^2 + \frac{1}{K_h}\sum_{j=1}^{K_h}(\alpha_{\text{ctrl}} W_{2,\cdot,j})^2}}$$
     (`C_CTRL = 0.50, ALPHA_CTRL = 2.0, ALPHA_RC = 1.0` on Unified NextTransformer / `v23_wrapper.py`; `C_W2_RMS = 0.375 / \sqrt{48} \approx 0.05412659`, `W_geo` `.sum(1)` at `0.375`, `alpha_ctrl = 0.125` on Marin `MuonH` MoE). Eliminates the final MoE-vs-Dense dialect split while preserving `< 2.7e-15` FP64 equivalence to `v23` at $K_h = 48$ and curing $K_h = 96$ saturation (`w2_wdr_sat: 0.4318 -> 0.3653`, `-1.0 mBPB` on `d1024 @5,000`).
   - **Single compactification (`w \in (0, 2)` locked)**: `cf[0:10]` (`t[0:6], u_gamma[6:10]`) remain uncapped before rational `Cayley_SO(4)` and `carry_gamma`; static `p_0` and dynamic write deltas use symmetric `P0_CAP = C_OUT = 0.50` (`v24-A` asymmetric negative writes $w \in (-0.30, +2.00)$, `v24-B` 3-slice WH, and `v24-D` external carry priors were all falsified and retired across MoE and Dense).
5. **De-Confounded Sensing-Rank Phase Boundary & Universal Block-Depth Carry Bound**:
   - **Sensing-Rank Phase Boundary** (under a `<= +1.0%` FLOP cap):
     $$f_{\text{se}} = \mathbb{I}\!\left[\frac{D}{r_{h,\text{fse=1}}} \le 48\right]$$
     - When $D / r_{h,\text{fse=1}} \le 48$ (or on recurrent/linear-attention trunks with sparse `R = 3`): use **`full_stream_enc = 1`** (`d768 MoE`: $768/16 = 48 \implies f_{\text{se}}=1, r_h=16$, beating `fse=0` by `-1.3 mBPB` in `M5`; `2.88B/49.152B GDN & Hyperloop`: $f_{\text{se}}=1, r_h=24, K_h=48$, Pareto-optimal over `rh=32` in `U3d/U4d`).
     - When $D / r_{h,\text{fse=1}} > 48$ on all-`R = 3` Dense or dual-write `W = 2` MoE: write-port rank starvation dominates, so use **`full_stream_enc = 0`** at $2\times$ higher $r_h$ (`d1024 MoE`: $1024/16 = 64 > 48 \implies f_{\text{se}}=0, r_h=32$, winning `M3 = 0.8763 @5k`; `2.88B/49.152B Dense`: $1536/26 = 59.1 > 48 \implies f_{\text{se}}=0, r_h=56$, winning `#1` Overall `49.152B CORE-22 = 37.49%`).
   - **Universal Block-Depth Carry Cap**: $\varepsilon_{\text{pos}} = \min\!\big(0.08,\, 1.8 / L_{\text{eff}}\big)$ (`0.0800` on `8L–11L` MoE, `0.07826` on `23L` Dense, `0.0750` on `24L/24V` GDN/Hyperloop/1.5B, `0.05625` on `32L` 4B, `0.0500` on `36L` Qwen3-8B, `0.028125` on `64L` Deep & `8L×8` `loop8`), with unclamped $\varepsilon_{\text{neg}} = 0.68$ (`0.40` on MoE).

### 5.2 Upgraded First-Principles Dimensionless MRI Audit SOP
- **Permanently Retired Legacy Heuristics (Do NOT Use)**:
  1. Raw scale-weighted `Xs` `L7 erank ≈ 2.95` target (confounded by group scale outliers `sc_max`);
  2. Raw dimensional `gn_max <= 0.45` hard cutoff (non-invariant across loss scale, model depth, and batch tokens);
  3. Continuous `rc_min >= +0.05` kill rule under scalar `ch = 0` (mild negative static slots under `ch = 0` are benign);
  4. Sub-`1.0 mBPB` single-seed MoE decisions at `@2,000` updates.
- **Mandatory Dimensionless Audit Observables**:
  1. **Unit-`xh` Effective Rank & Occupancy (`Patch P5`)**: Evaluate stream correlation $\frac{1}{D}\hat{X}_s \hat{X}_s^\top$ directly on unit-RMS `xh` (without `sc`), reporting $\text{erank}_{\text{unit}} \in [1, 4]$ and $f_{\text{occ}} = (\text{erank}_{\text{unit}} - 1) / 3 \in [0, 1]$.
  2. **Rolling Gradient Crest Factor**: $\kappa_{\text{gn}} = \text{gn}_{\max} / \max(\text{gn}_{\text{med}},\, 10^{-8})$ plus `> 3× gn_med` spike count over trailing 500-step windows.
  3. **Dimension-Invariant `W_2` Saturation & Token-Dynamic Write Range**: `w2_wdr_sat` (`mean` & `max`, computed against `C_W2_RMS` / `C_CTRL` on `.mean(-1)`, healthy mean `< 0.40`) and 256-token dynamic `min(w1)` (`& min(w2)` on `W = 2`).
  4. **`<= 3B` `BoolQ` 64-Shot Majority-Cliff Guard**: Report **`noBoolQ-21`** alongside `CORE-22` (with paired 10k-bootstrap 95% CIs on both) plus `boolq_cliff_alert` (flagging 64-shot majority-inversion cliffs where `boolq_centered < -0.10` or `boolq_raw < 0.56`).
  5. **Empirical MoE BF16 Noise Floor**: Across 6 identical-math BF16 pairs, `mean |Δ| = 0.56 mBPB` and **`max span = 0.90 mBPB`**, evaluate MoE ablations strictly at **`@5,000`** updates and require `|Δ| >= 1.0 mBPB` (or cross-regime sign replication) to promote.
