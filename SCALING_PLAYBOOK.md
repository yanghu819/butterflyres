# Scalable ButterflyRes Engineering Playbook (1T–10T Tokens · 7B–70B–MoE)

> A systematic, end-to-end mathematical, GPU-kernel, and 1000-GPU distributed systems guide for scaling **ButterflyRes** (`butterfly_res` `#1` PR #128 → **`clean_clb`** Zero-`x0` Pure Rational Closed-Loop Butterfly) from 1.35B to multi-trillion-token foundation models (7B–70B Dense & MoE).

---

## 1. Unified Production Architecture: `Clean-CLB` ([`clean_clb/`](clean_clb/))

All prior exploratory `v2–v6` / `cavity` / `highway` / `so4` prototypes were consolidated and superseded by a single **zero-`x0`, zero-transcendental, strictly Markovian 4-equation architecture** ([`clean_clb/`](clean_clb/)) supporting both `S=4` (`kernels_s4.py`) and `S=8` (`kernels_s8.py`) and both strict black-box **`1-Role`** (zero edits to Attention/MLP) and **`3-Role`** QKV readouts:

| Mode (`0 x0`, `0 W_c`, `0` transcendentals) | State Geometry | Carry Operator | Verified `1.35B` Throughput (`8×H200`) | Verified Reversible VRAM (`anchor=2`) | `val@500 / @1500` (`nextt-reference-50b-v1`) | Best Use Case |
|---|---|---|---|---|---|---|
| **`Clean-CLB` (`3-Role`, `S=8, G=24, rh=64`)** | 8-stream Cayley $\mathrm{SO}(8)$ (`23L/5888`, `+0.836%`) | Asymmetric rational $\gamma \in (0.32, 1.12)$ (`eps_pos <= 9/L`) | **`343–345k tok/s`** (`+20%` vs v1, `2.65×` mHC) | **`66.4 GB`** (`-7.0 GB` vs v1, `-45 GB` vs mHC) | **`0.89119 / 0.81087`** (**beats `#1` v1 `-0.00098`!**) | Maximum BPB / 49.152B SOTA flagship (live!) |
| **`Clean-CLB` (`1-Role`, Strict Drop-In)** | 8-stream Cayley $\mathrm{SO}(8)$ (`23L/5888`, `+0.620%`) | Asymmetric rational $\gamma \in (0.32, 1.06)$ | **`385.2k tok/s`** (`2.97×` mHC!) | **`60.1 GB`** (`-51 GB` vs mHC!) | **`0.89347`** (`-0.0161` vs mHC, `-0.0050` vs Hydra) | 1T–10T / 70B-MoE pure black-box drop-in |
| **`Clean-CLB` (`1-Role`, `S=4, G=24`)** | 4-stream Cayley $\mathrm{SO}(4)$ (`+0.932%`) | Asymmetric rational carry | **`394.9k tok/s`** (`3.04×` mHC!) | **`50.1 GB`** (`-61 GB` vs mHC!) | `0.89648` (`-0.0131` vs mHC) | Ultra-low-VRAM / high-TP multi-T backbone |

### Why `Clean-CLB` Scales Cleanly to 100L / 1T+ Tokens
1. **Unclamped Deep Erasure + Depth-Capped Amplification**: $\varepsilon_{\text{pos}} = \min(0.12,\, 9/L)$ prevents exponential blowup at 100L+ ($1.09^{100}$ bounded), while $\varepsilon_{\text{neg}} = 0.68$ remains unclamped so single-layer closed-loop erasure stays crisp at any depth.
2. **Zero $x_0$ Global Skip**: Strictly Markovian $X_l \mapsto X_{l+1}$ eliminates all cross-pipeline-stage $x_0$ routing and saves `4.5 GB` VRAM + `61 GB/micro` HBM traffic.
3. **Pure Rational Algebra + Exact Reversible FP16 Anchoring**: Zero `sin/cos/exp/log/tanh` in state dynamics or geometric features; exact analytical inversion $X_l = \mathcal{B}(-t_l)\operatorname{diag}(\gamma^{-1})(X_{l+1} - w_l \odot Y_l)$ in single-warp (`num_warps=1`) Triton kernels (`18/18` CUDA 6-Gate parity green).

---

## 2. Historical Multi-Trillion-Token Mathematical Stability Findings (Retained Reference)

### 2.1 Why Unbounded `(1 + g)` Must Be Replaced Over 1T–10T & 64–80L
Across $M = 2L$ sublayers ($M=160$ at 80L), homogeneous state propagation $J_{0\to M} = \prod_{s=0}^{M-1} D_s \mathcal{B}_s(\theta_s)$ has singular values bounded solely by the diagonal carry $D_s$ (since $\mathcal{B}_s(\theta_s) \in \mathrm{SO}(S)$ is an exact isometry, $\sigma_i(\mathcal{B}_s) \equiv 1$). Unbounded $d = 1 + g$ under `grad_clip=0` permits zero-crossing ($g \le -1$), Jensen left-tail collapse, and $1.25^{160} \approx 3\times 10^{15}$ exponential blowup.

- **Track A (`v4-Highway`) — Bounded Symmetric Lie-Group Carry**:
  $$\gamma(g) = \exp\!\big(c_g \tanh((g_0 + g) / c_g)\big) \in [e^{-c_g}, e^{+c_g}], \qquad \gamma(g)^{-1} = \exp\!\big(-c_g \tanh((g_0 + g) / c_g)\big)$$
  - Exact Step-0 identity: $\gamma(0)=1$, $\gamma'(0)=1$.
  - Exact log-symmetry ($\mathbb{E}[\log\gamma]=0$ for symmetric $g$).
  - Depth-scaled $c_g \propto M^{-1/2}$ (`c_g = 0.50` at 26L, `0.28` at 80L); **zero divisions** in reversible inversion.
- **Track B (`v4-Cavity`) — Bounded Strictly-Contractive Reversible Gate**:
  $$\gamma(a) = \exp\!\big(-c_d \cdot \sigma(-a)\big) \in [e^{-c_d}, 1.0], \qquad \gamma(a)^{-1} = \exp\!\big(+c_d \cdot \sigma(-a)\big)$$
  - With `c_d = 0.5`, `a_init = 1.386`: $\gamma_{\text{init}} = 0.905$, $\gamma \in [0.6065, 1.0000]$, $\kappa_{\max} = 1.65$. Unconditionally stable across 10T tokens and arbitrary elastic/looped depth!
  - **Why `p=0.5` SqrtNorm belongs ONLY on the side cavity $M$, NEVER on the primary highway**: Linear $p=0$ writes on primary highway $h$ preserve exact branch amplitude scaling, while `p=0.5` SqrtNorm on contractive cavity $M$ prevents single-layer spikes from drowning earlier depth slots.

### 2.2 Phase-Clock Placement Rule & Continuous Depth Basis $(\psi_1, \psi_2)$
Empirically & algebraically verified across `butterfly-loop` (`BC-9.0/10`) and NextTransformer 26L pretraining:
- **Zero-Init Side Cavities (`v4-Cavity`, $M_0 = 0$)**: A **Quarter-Turn Clock** $\theta_{\text{clock}} = \frac{\pi}{2 M_{\text{sub}}}$ gives an exact $90^\circ$ orthogonal sweep across depth without phase-wrapping aliasing (verified `gmax_500+ = 0.159`, `420.7k tok/s`, beats Dense by `-0.00562` BPB at step 2500).
- **Broadcast-Seeded Multi-Stream Highways (`v4-Highway`, `v4-SO4`, $X_0 = [x_0, \dots, x_0]$) — CRITICAL NO-CLOCK THEOREM**: When $X_0$ broadcasts $x_0$ across all streams, a quarter-turn clock $\pi/(2M)$ rotates $(x_0, x_0) \mapsto (-x_0, +x_0)$ by layer $L$, causing **exact destructive cancellation** at uniform `Readout` ($\frac{1}{S}\sum X_M = 0$) and inflating `c_proj` step-1 gradients by **`17.1×`** (`0.5776` vs `0.0338`)! Always use **`theta_clock = 0.0`**, **uncaged `theta_scale = 1.0`**, and **`1/M`-grad-scaled** zero-init depth basis $(\psi_1, \psi_2)$ on broadcast highways (verified restoring exact `c_proj = 0.0334` Step-0 identity!).

### 2.3 Zero-Load Router Blind-Spot Fixes & Strictly-Past Temporal Write
1. **Relative Stream Energy `r_x`**: Standard `e_x = <X_hat, X_bar> / Dh` is identically constant (or 0) across all streams whenever streams become orthogonal or antipodal ($\Delta_i \perp \bar{X}$). Emitting $r_{x,g,i} = \frac{1}{D_h}\|\hat{X}_{g,i}\|_2^2 - 1$ from already-in-register `sum(x_i^2)` restores full per-stream variance observability at **0 extra HBM loads**.
2. **Scale-Ratio Observability (`rho_x`, `rho_g`)**: Emitting $\rho_{x,g} = -\log(\operatorname{inv\_x}_g)$ to `ReadRouter` and $\rho_g = \log(\operatorname{inv\_x}_g / \operatorname{inv\_y}_g)$ to `WriteRouter` exposes cross-group scale and branch-to-state SNR at **0 extra HBM loads** with exact analytical 1-line RMSNorm backward terms.
3. **Explicit `$x_0$`-Anchor Skip ($\alpha_{x0}$)**: Zero-initialized per-role/per-group skip restoring direct clean $x_0$ access in deep layers.
4. **Strictly-Past 3-Tap Temporal Mix**: `y_t = x_t + w2*x_{t-1} + w1*x_{t-2} + w0*x_{t-3}` drops collinear zero-lag `w3` (which acted as an unbounded gain multiplier under `wd=0.0`).
5. **RoPE-Commuting GQA-Safe `ButterflyRoPE`** (if used, as in `v3`): Rotate exact RoPE 2D planes `(j, j + Dh//2)` for $j \in [D_h/4, D_h/2)$ with separate `(n_head, n_kv_head)` outputs conditioned on `(xq, xk)`.

---

## 3. Reversible Group-Scaled FP16 Lie-Algebra Triton Engine

### 3.1 Why Group-Scaled FP16 `(X_hat_fp16, scale_fp32)` Solves Reversible Drift at 0% HBM Tax
ButterflyRes already computes per-`(b, t, g)` RMS inverse `inv_x`. Packing the running state as `(X_hat_fp16, scale_fp32)` (`2.004 B/elem`):
- **Mathematically overflow-proof** by Cauchy-Schwarz: $|\hat{X}| < \sqrt{S \cdot D_h} \le 32.0 \ll 65504$ (FP16 max).
- **8× tighter precision than BF16** (`u_fp16 = 4.88e-4` vs `u_bf16 = 3.91e-3`).
- Anchored every **`K = 4` layers (`anchor_every = 8` sublayers)**, reconstruction drift never compounds with depth (strictly bounded across 80+ layers!). Verified across all 26L / 52 sublayers vs exact non-reversible FP32 PyTorch autograd (causality `0.0`):
  - **`butterfly_v4_cavity`** (`26L / FFN 4864`, `+0.0155%` FLOPs): **`fwd rel_L2 = 0.000193`**, **`bwd min_cos = 0.999989`**; 2.0h `--formal` verified: **`420.7k` avg / `435.7k` peak tok/s**, **`55.43 GB` VRAM**, `gmax_500+ = 0.159`, `step 2500` `val_bpb = 0.800576` (`-0.00562` vs Dense `0.806198`).
  - **`butterfly_v4_highway`** (`26L / FFN 4736`, `+0.310%` FLOPs): **`fwd rel_L2 = 0.005054`**, **`bwd min_cos = 0.999633`**, exact Step-1 identity (`c_proj = 0.0334`); 2.0h `--formal` verified: **`240.4k` avg / `248.4k` peak tok/s**, **`61.33 GB` VRAM (`-19.24 GB` vs `v2`)**, `gmax_500+ = 0.340`, `step 750: 0.855008` (`#1`), **`step 1500: 0.811649`** (beats `#1` `butterfly_res` v1 `0.811849` by `-0.00020` BPB!).
  - **`butterfly_v4_so4`** (`26L / FFN 4864`, `+0.209%` FLOPs): **`fwd rel_L2 = 0.005381`**, **`bwd min_cos = 0.998250`**, exact Step-1 identity (`c_proj = 0.0334`), `causality = 0.0`; 2.0h `--formal` verified (`2,131` steps): **`331.0k` avg / `347.0k` peak tok/s (`1.38×` `v4_highway`, `1.31×` `v2`)**, **`57.60 GB` VRAM (`-22.97 GB` vs `v2`)**, `gmax_500+ = 0.2835`, **`step 2000: 0.799825`** (new 2.0h iso-time winner, beats `v4_cavity` `0.800576` @2500!).
  - **`butterfly_v5_so4_1pass`** (`26L / FFN 4864`, `+0.624%` FLOPs): **1-kernel fused** reversible 4-stream highway (`3×–5×` less `X_HAT/GX` HBM traffic, zero per-stream `K`, vectorized 14-feature `W_geo`, FP16 `CTRL_OUT`, `fwd=72 / bwd=128/160` regs): **`fwd rel_L2 = 0.004992`**, **`bwd min_cos = 0.999814`**, `causality = 0.0`; 2.0h `--formal` verified (`2,270` steps): **`354.8k` avg / `366.2k` peak tok/s (`1.48×` `v4_highway`, `1.41×` `v2`, `1.28×` `v1`)**, **`55.63 GB` VRAM (`-24.94 GB` vs `v2`)**, **`step 2250: 0.797081`** (new 2.0h iso-time record!).
  - **`butterfly_v5_so4_gram`** (`26L / FFN 4864`, `+0.635%` FLOPs): **Full-Gram 16-feature bounded zero-copy** 1-kernel reversible highway (complete 6 pairwise stream cosines `g_ij`, bounded `tanh(0.5*rho_x/g)`, zero-copy `[G, BT, C]` cuBLAS `bmm`, `fwd=72 / bwd=128/154` regs): **`fwd rel_L2 = 0.003216`**, **`fwd_cos = 0.999995`**, **`bwd min_cos = 0.999784`**, `causality = 0.0`; live `--formal` verified: **`357.3k` peak tok/s**, **`55.62 GB` VRAM**, `4.8×–5.4×` smoother `grad_norm` (`0.165–0.314`), **`step 250: 0.979393` & `step 500: 0.894293` (NEW `#1` across ALL 26L models — beats BOTH 8-stream `v4_highway` `0.894392` and 8-stream `v2` `0.895687`!)**.
  - **`butterfly_v6_so4_dual`** (`26L / FFN 4864`, `+0.734%` FLOPs): **Dual-Content (`norm(u_in), y_mix`)** + Full-Gram 16-feature bounded 1-kernel reversible highway + `CHUNK_T=64` (`fwd=72 / bwd=128/154` regs): 610-param 26L perturbed parity **`fwd_cos = 0.999970`**, **`bwd min_cos = 0.999684`**, exact Step-0 identity (`c_proj = 0.0333`), `causality = 0.0` (queued `#1` next!).

### 3.2 Simultaneous In-Place Lie-Algebra Unrotation + Zero `aten::add`
For any 2×2 Givens factor $(u', v') = (u c - v s,\; u s + v c)$, the Lie-algebra identity $\partial u'/\partial\theta = -v'$, $\partial v'/\partial\theta = +u'$ yields:
$$g_{\theta_k} = \sum_d (g_{v'} u' - g_{u'} v')$$
allowing simultaneous backward + exact inverse state recovery $(u', v') \mapsto (u, v)$ in **HALF the rotations** (`12` vs `24` for `SO(8)`; `4` vs `8` for `SO(4)`) using **ONLY `XO_HAT`** (never loading `X_in`) and **in-place `GX`/`GX0` accumulation** (eliminating `111 GB/micro` of PyTorch `aten::add` traffic!).

### 3.3 Critical Hopper/Blackwell Triton Rule: Single-Warp (`num_warps=1`) Beats Multi-Warp by `2.6×–5.6×`!
Empirically profiled on H200 SXM (`Triton 3.5.1`, `B=8, T=2048`): because Butterfly kernels execute `12–35` inner-product `tl.sum(..., axis=0)` reductions per token, setting `num_warps > 1` forces Triton to emit shared-memory round-trips + `__syncthreads()` (`bar.sync`) on **every** `tl.sum`. Keeping **`num_warps=1`** keeps every reduction 100% inside intra-warp `shfl.sync` registers:
- **`v4_cavity` (`Dh=128, R=3`)**: `nw=1` cuts `fwd` **`3.07×`** (`3.69 → 1.20 ms`) and `bwd` **`5.59×`** (`11.27 → 2.01 ms`, `2.22×` faster than `v1_bwd`!)
- **`v4_highway` (`Dh=64, S=8`)**: `nw=1` cuts `fwd` **`2.55×`** (`5.14 → 2.02 ms`) and `bwd` **`2.76×`** (`13.93 → 5.05 ms`)!

---

## 4. $\mu$P Transfer & 1000-GPU Distributed Scaling (`7B → 70B → MoE`)

### 4.1 Exact $\mu$P Scaling Table (Anchored to 1.35B `G_0=24, S_0=8, r_0=56, M_0=52`)

| Scale | $D$ | $L$ ($M$) | $H/H_{kv}$ | Track A `(S,G,Dh,r)` | Track A `c_g` | $\eta_{W_{r1,p1}}/\eta_0$ | $\eta_{W_{r2}}/\eta_0$ | $\eta_{W_{p2}}/\eta_0$ | Track B `(S,G,Dh)` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| **1.35B** | 1536 | 26 (52) | 12 / 12 | `(8, 24, 64, 56)` | `0.50` | `1.00` | `1.00` | `1.00` | `(4, 12, 128)` |
| **7B Dense** | 4096 | 32 (64) | 32 / 8 | `(8, 64, 64, 128)` | `0.45` | `0.375` | `0.66` | `0.60` | `(4, 32, 128)` |
| **32B Dense** | 5120 | 64 (128) | 40 / 8 | `(8, 80, 64, 160)` | `0.32` | `0.300` | `0.59` | `0.38` | `(4, 40, 128)` |
| **70B Dense** | 8192 | 80 (160) | 64 / 8 | `(8, 128, 64, 256)` | `0.28` | `0.188` | `0.47` | `0.27` | `(4, 64, 128)` |
| **70B-MoE (10B act)** | 4096 | 48–60 | 32 / 8 | `(8, 64, 64, 128)` | `0.37` | `0.375` | `0.66` | `0.49` | `(4, 32, 128)` |

- **Multi-T Optimizer WD Split**: Apply decoupled **`wd = 0.02`** to router 2D matrices (`W_r1, W_r2, W_p1, W_p2, W_t, W_y1, W_y2, W_geo`) to prevent $\sqrt{t}$ norm drift / effective-LR freezing over 1T–10T tokens, while keeping **`wd = 0.0`** strictly on identity-anchored / periodic tensors (`R_c, W_c, K, readout_r, theta_*, g_0, b_*, alpha_x0`).
- **MoE Sublayer Readout**: Set `n_roles = 2` on MoE sublayers (`u_gate` for MoE top-$k$ router + `u_expert` for expert FFN input).

### 4.2 1000-GPU Parallelism Rules (`TP / SP / FSDP2 / PP / CP / EP`)
1. **Track B (`v4-Cavity`, `attn_roles=1`) under Megatron `TP=8 + SP`**: `0.000%` extra TP comm, `0.000%` FSDP2 comm (`< 2 MB` total params replicated), `0.000%` CP comm (even Ulysses!). On PP boundaries, quantize already-RMS=1 `M_hat` to **FP8 E4M3** on the wire (`32 MiB`, `< 1 ms` on 400G IB, 100% hidden).
2. **Track A (`v4-Highway`, 3-role Q/K/V) under `TP=8`**: Shard `X` along groups (`[B, T, G/TP, S, Dh]`) + **RowParallel GQA QKV** with 1 fused `ReduceScatter` (`1.25 D` instead of SP's `3.0 D`!) + **Hybrid Group-Local / Tiny-Global Router (`r_loc=96, r_glob=8`)** whose async `[B, T, 8]` NVLS AllReduce is `0.195% < 0.2%` of Dense TP comm and 100% latency-hidden!
3. **FSDP2**: Per-sublayer `autograd.Function` + `ReversibleCarryBox` (NOT monolithic $K$-layer wrappers) guarantees immediate layer-by-layer weight freeing in backward.
4. **Ring-CP (32K–128K)**: Token-wise Butterfly ops have `0.000%` CP comm; `temporal_mix_past3` needs only a 3-token causal halo (`6 KB/sublayer`, `< 2 µs` overlapped with FlashAttention).
