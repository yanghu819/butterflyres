# Clean-CLB: Orthogonal `SO(4)` Working Memory, Closed-Loop Erasure, and One Minimal Residual Across Dense, MoE, Looped, and Hybrid Transformers

## 1. The Bottleneck Hiding in Plain Sight: `x <- x + y`

Every modern pre-norm Transformer, whether Dense MHA, Sparse Mixture-of-Experts (MoE), Gated DeltaNet (GDN) linear-attention hybrid, or weight-tied Looped recurrence, funnels its entire cross-depth state through a single $D$-dimensional vector:
$$x_{l+1} = x_l + \mathcal{F}_l(\mathrm{RMSNorm}(x_l)).$$
As depth scales to 64+ layers (or $8\times$ weight-tied recurrent loops) and precision drops to unclipped native FP8, a single additive stream is forced to play two incompatible roles simultaneously:
1. **Low-temperature long-horizon memory** (preserving clean token/semantic anchors across dozens of sublayers), and
2. **High-temperature scratchpad** (absorbing high-frequency local attention/expert writes and erasing stale intermediate hypotheses).

Recent multi-stream hyper-connection methods (`HC`, `iHC`, `mHC`, `MoRE`) expand the highway into $S=4$ parallel streams, but face a fundamental dilemma:
- **Unconstrained `HC`** lacks spectral bounds on cross-stream mixing and suffers late-training gradient spikes.
- **Doubly-stochastic `mHC`** enforces convex Sinkhorn averaging across streams. Over deep stacks, repeated convex averaging is a contraction toward the all-ones consensus subspace: in our 64-layer unclipped (`grad_clip = 0.0`) benchmark (`128` sublayers), `mHC` collapses its 4-stream effective rank to **`sRank = 1.11`** (and **`1.26`** at `4B` unclipped native FP8) while running `1.69x–1.93x` slower than necessary due to multi-iteration Sinkhorn projections.

**Canonical `Clean-CLB` (`v23 / v24-C`)** solves this from first principles: replace doubly-stochastic averaging with **exact pure-rational `SO(4)` orthogonal transport** coupled with **posterior closed-loop asymmetric bounded erasure**, executed inside a **single warp-local BF16 Triton kernel** at **`< 1.0%` FLOP overhead** and **zero modifications** to any Attention, GDN, Looped, or MoE mixer.

## 2. The Four Core Equations (Einstein-Summation Walkthrough)

Partition model width $D = G \cdot D_h$ into $G$ head-aligned channel groups of width $D_h = 64$ across $S = 4$ streams. Rather than storing raw unnormalized activations (which risk FP16/BF16 dynamic-range drift), `Clean-CLB` factors the state at every token $b \in [0, BT)$ and group $g \in [0, G)$ into unit-RMS stream directions plus one FP32 group scale:
- `xh_bgsd` $\in \mathrm{BF16}^{[BT,\; G,\; S=4,\; D_h=64]}$ with $\frac{1}{64}\sum_{d=0}^{63} \mathrm{xh}_{b,g,s,d}^2 = 1$,
- `sc_bg` $\in \mathrm{FP32}^{[BT,\; G]}$ (`2.008` bytes/element total footprint).

### Step 1: `O(64)`-Equivariant Scalar Readout (`channel_rc = 0`)
For $R \in \{1, 3\}$ readout roles ($R=3$ for Softmax `Q/K/V`, $R=1$ for GDN, MLP, or block-strided adapters), static group priors $R_{c,\mathrm{next}} \in \mathrm{FP32}^{[R, G, 4]}$ (initialized asymmetrically around $\frac{1}{4}$, e.g. $[0.200, 0.233, 0.267, 0.300]$, so $\sum_s R_{c,s} = 1$) combine with zero-sum dynamic offsets $\delta r_{b,r,g,s}$:
```python
# Static centered-rational readout + dynamic zero-sum S4-ball perturbation -> u_brgd [BT, R, G, 64]
u_brgd = einsum("bg, brgs, bgsd -> brgd", sc_bg, r_eff_brgs, xh_bgsd)
# Unmodified Pre-Norm Sublayer (MHA / GDN / Tied Loop / Routed+Shared MoE):
y_bwgd = Sublayer(RMSNorm(u_brgd))   # W=1 standard, W=2 for (y_routed, y_shared) in MoE
```
Because $r_{\mathrm{eff}}$ is a **scalar per `(role, group, stream)`** (`channel_rc = 0`) rather than a per-channel `[R, G, 4, 64]` vector, readout commutes with any orthogonal basis rotation $U \in \mathrm{O}(64)$ inside each head group and cannot inject rank-1 channel-wise Pre-RMSNorm distortion.

### Step 2: Closed-Loop Posterior Sensing (`[h_x, h_y]` + `14+W` Gram Geometry)
Unlike open-loop hyper-connections that commit to mixing weights *before* observing what the sublayer produced, `Clean-CLB` observes both the 4-stream state and the newly computed sublayer output $Y$:
1. **Isotropic `1/K_h` Linear Semantic Probe**:
   - Under `full_stream_enc = 1` ($D / r_{h,\mathrm{fse}=1} \le 48$), apply a zero-copy 4-stream Walsh-Hadamard transform (`H_4 xh`) and project with independently $D$-sphere-normalized encoder rows scaled by $(16 D K_h)^{-1/2}$ to obtain $h_x \in \mathbb{R}^{r_h}$. (Under `full_stream_enc = 0`, project $\hat{u}$ at $2\times$ higher $r_h$ for identical FLOPs.)
   - Project unit-RMS $\hat{Y}_1 (, \hat{Y}_2)$ into $h_{y_1} (, h_{y_2}) \in \mathbb{R}^{r_h}$ and concatenate $h = [h_x, h_{y_1}(, h_{y_2})] \in \mathbb{R}^{K_h}$ ($K_h = (1+W)r_h$, $\mathbb{E}[h_j^2 \mid \hat{X}] \equiv 1/K_h$, **strictly linear, zero `h`-ball squash**).
2. **`14+W` Pure-Rational Gram Invariants $\phi_g \in \mathbb{R}^{10+5W}$**:
   - `6` inter-stream cosines $\frac{1}{64}\langle \hat{X}_{g,i}, \hat{X}_{g,j}\rangle$ ($i < j$),
   - `4` centered stream norm indicators,
   - `4W` write-to-stream collision cosines $\frac{1}{64}\langle \hat{X}_{g,s}, \hat{Y}_{k,g}\rangle$,
   - `W` bounded Cayley scale ratios $\frac{\|Y_{k,g}\| - s_g}{\|Y_{k,g}\| + s_g + 10^{-3}} \in [-1, 1]$ (**zero `log/exp/tanh`**).
3. **Unified `.mean(-1)` RMS-Ball Controller (`v23 / v24-C`)**:
   $$c_{b,g} = p_{0,g} + W_{2,\mathrm{eff},g}\, h_b + W_{\mathrm{geo},g}\, \phi_{b,g},$$
   emitting `6` unconstrained $\mathfrak{so}(4)$ rotation generators $t \in \mathbb{R}^6$, `4` unconstrained erasure logits $u_\gamma \in \mathbb{R}^4$, `4W` write logits $u_w$, and `4R` next-read deltas.

### Step 3: Rotate-Before-Erase `SO(4)` Transport + Bounded Write
Pack $t = (t_0,\dots,t_5)$ into $4\times 4$ skew-symmetric $A(t) = -A(t)^\top$ and apply the closed-form $4\times 4$ rational Cayley inversion (`0` `sin/cos`, exact $\det Q = +1$):
$$Q(t) = (I_4 - A(t))(I_4 + A(t))^{-1} \in \mathrm{SO}(4).$$
Rotate the 4 streams **first**, then apply zero-curvature asymmetric rational carry $\gamma(u_\gamma) \in (1 - \varepsilon_{\mathrm{neg}},\, 1 + \varepsilon_{\mathrm{pos}})$ and $(0, 2)$-bounded writes:
```python
x_rot_bgsd = einsum("bgst, bgtd -> bgsd", Q_so4(t_bg), sc_bg[..., None, None] * xh_bgsd)
x_next_bgsd = gamma_bgs[..., None] * x_rot_bgsd + sum_k(w_bkgs[..., None] * y_bkgd)
# Re-factor into (xh_next_bgsd [BF16], sc_next_bg [FP32]) inside the same single warp!
```

## 3. Four-Layer Physical Isomorphism with Parallel Tempering (`REMC`)

Why does coupling `SO(4)` rotation with asymmetric erasure unlock superlinear gains across every Transformer family? The dynamics mirror **Parallel Tempering / Replica Exchange Monte Carlo** (Swendsen & Wang 1986; Hukushima & Nemoto 1996), subject to a **driven-dissipative** boundary:

| Parallel Tempering (`REMC`) Concept | `Clean-CLB` (`S=4`) Residual Mechanism | Empirical Proof in Controlled Ablations |
|---|---|---|
| **1. Multi-Temperature Replicas ($T_1 < \dots < T_S$)** | **4 Orthogonal Working-Memory Streams** naturally differentiate into low-dissipation long-horizon semantic highways and high-turnover local scratchpads | At 64L unclipped (`Exp A1`), `Clean-CLB` maintains `sRank = 1.99` (`nr = 37.0`) while `mHC` collapses to `sRank = 1.11` (`nr = 157.9`) |
| **2. Discrete Replica Swap $\begin{pmatrix}0&1\\1&0\end{pmatrix} \in \mathrm{O}(S)$** | **Continuous Differentiable Cayley $\mathcal{R}_{\mathrm{SO}(4)}(t)$**: smoothly swaps newly crystallized features into protected slots and stale features into erasure slots while preserving $\ell_2$ norm | Rotate-only (`M01`) gives only half the gain (`-1.79 mBPB`) because equal-temperature swaps cannot dissipate stale noise |
| **3. Temperature Gradient / Differentiated Dissipation** | **Asymmetric Bounded Carry $\gamma \in (1-\varepsilon_{\mathrm{neg}}, 1+\varepsilon_{\mathrm{pos}})$**: crisp single-layer erasure ($\varepsilon_{\mathrm{neg}} = 0.68$) paired with $1/L_{\mathrm{eff}}$-bounded amplification | Erase-only *without* `SO(S)` rotation (`M10`) **degrades by `+2.33 mBPB`** vs open-loop (`M00`): without rotation, erasure amputates active memory in place! |
| **4. Metropolis $\Delta E$ Acceptance Criterion** | **Closed-Loop Posterior Collision $\phi(\hat{X}_l, \hat{Y}_l)$**: measures exact cosine collision & Cayley energy ratio *after* seeing $Y_l$ before choosing $(t_l, u_{\gamma,l}, w_l)$ | `SO(4)` $\times$ Closed-Loop (`M11`) yields **`-5.39 mBPB` superadditivity** (`-73.4 to -98.2 mBPB` escape from weight-tied `loop8` fixed points!) |

**Crucial Boundary Condition (Isothermal Step-0 vs Static Thermal Ladders)**: Unlike closed-system MCMC sampling toward a single Boltzmann ground state, a Transformer is a **driven-dissipative system** receiving fresh sublayer injections $w Y_l$ at every layer and reading *all 4 streams* collaboratively into Attention/MoE. Hard-coding a static Step-0 thermal erasure ladder (`PT / FDT-Ladder`) prematurely locks Slot 0 to `>99%` readout weight (`+6.4 to +8.6 mBPB` worse on MoE; `+156.7 mNats @250` on Dense). Starting from **exact isothermal Step-0 identity (`p_0 = 0`)** and letting asymmetric `R_c` + posterior feedback self-organize stream roles wins **3 / 3** times across families.

## 4. Six First-Principles Laws from 560+ Controlled Runs

1. **Law 1, Rotate-Before-Erase (`SO(4)` Sign-Flip Theorem)**: Closed-loop erasure without orthogonal rotation hurts across every family; `SO(4)` orthogonal transport prior to diagonal bounded carry flips closed-loop feedback strongly positive.
2. **Law 2, Single Compactification**: Apply **zero pre-caps** on Lie-algebra entries `(t, u_gamma)` (double-capping `t` at `0.375` freezes swaps `< 21.2 deg` and costs `+28.2 mNats` on Dense), **one rational softcap** on Euclidean writes/reads, and **strictly linear semantic `h`** (radial `h`-ball projection chokes high-confidence tokens by `22x` and causes `erank` regression).
3. **Law 3, Per-Mode Sphere Parseval + Disjoint `cat`**: Independently sphere-normalizing each encoder slice across $D$ prevents Step-0 common-mode starvation of differential Walsh-Hadamard modes; disjoint `cat` `[h_x, h_y]` outperforms additive `h_x + h_y` `5/5` times across Dense, GDN, and Looped trunks (`2.4x` higher controller action rank).
4. **Law 4, `channel_rc = 0` Preserves `O(64)` Gauge Equivariance**: Deleting per-channel `[R, G, 4, 64]` readout boosts non-BoolQ reasoning by **`+3.11 pp` on GDN** and **`+2.36 pp` on Hyperloop**, cuts `sc_max` by `3–10x`, and saves **`-19.78 GiB` VRAM** on `4.7B` `d1024` MoE while lifting `d768` speed to **`+15.66%` faster than `MoRE`**.
5. **Law 5, Numerical Subnormal Physics (`BF16` State + `FP32` 1-D Master Weights)**: At `262k–1M` tokens/step, mean-reduced backward gradients fall below unscaled FP16's $2^{-24} = 5.96\times 10^{-8}$ subnormal cliff, zero-flushing **`99.6%` of `dxh`** (`+6.5 to +7.6 mBPB` silent loss!). Storing `(xh, dxh)` in **BF16** (`min_normal = 1.18e-38`), `sc` in **FP32**, and the five 1-D control vectors in **FP32 master weights** (`AdamW, wd=0.0`) recovers `-7.6 mBPB` on identical mathematics, while `(xh[4,64], sc)` remains structurally isomorphic to **Blackwell MXFP8 Block-64** micro-scaling.
6. **Law 6, Sensing-Rank Phase Boundary ($f_{\mathrm{se}} = \mathbb{I}[D/r_{h,\mathrm{fse}=1} \le 48]$) & Unified `.mean(-1)` RMS-Ball**: Across our 10-arm `v24` Kaiming subtraction tournament, `.mean(-1)` RMS-ball normalization on `W_2` (`v24-C`) eliminated `K_h = 96` controller saturation (`-1.0 mBPB` on `d1024 @5k = 0.8763`) and unified Dense, Hybrid, Looped, and MoE onto **one algebra**, with a single dimensionless sensing switch at $D / r_{h,\mathrm{fse}=1} = 48$.

## 5. Six NextTransformer formal comparisons

**Comparison scope (December 29, 2026).** Rankings compare the submitted results with [NextTransformer at `3f77301`](https://github.com/Interactive-Active-AI/NextTransformer/tree/3f77301be95c7fd1d82a0de689bf7687fb9225ba). The three 49.152B submissions are [Dense #151](https://github.com/Interactive-Active-AI/NextTransformer/pull/151), [Looped #152](https://github.com/Interactive-Active-AI/NextTransformer/pull/152) and [Hybrid #153](https://github.com/Interactive-Active-AI/NextTransformer/pull/153). Their CI checks passed. The MoE comparisons include both [v13 #154](https://github.com/Interactive-Active-AI/NextTransformer/pull/154) and [v23 #155](https://github.com/Interactive-Active-AI/NextTransformer/pull/155). Both are drafts. The four MoE exports pass the checker at `9037d07` but lack the `uniform128-mid6-v2` curve provenance required by [#147](https://github.com/Interactive-Active-AI/NextTransformer/pull/147). Ranks refer to these comparisons and do not imply an upstream merge.

Under strict official protocols (`0` core edits, `<= +1.00%` calibrated FLOPs, `100%` `audit_run` / `moe.audit --check` and `pytest` pass):
- **`49.152B` Dense (`clean_clb_s4` & `clean_clb`)**: **`#1` Overall `CORE-22 = 37.49%`** (`clean_clb_s4`, `+4.39 pp` vs `dense_full` `[p=0.0006]`, `+2.16 pp` vs `mhc` `[p=0.0001]`, `+0.45 pp` & `-1.16 mBPB` vs `1.781B hydra`) and **`#1` Overall `finalBpb = 0.652031`** (`clean_clb` `S=8`, PR #137 merged).
- **`49.152B` Looped (`hyperloop_clean_clb`, `0.960B` `SSSL`, `16P -> 24V`)**: **`#1` Looped `CORE-22 = 35.25%`** across all `6/6` checkpoints (`+2.80 pp [p < 0.0001] / -12.98 mBPB` vs `fixed_recursive`, `+3.11 pp [p < 0.0001] / -11.11 mBPB` vs `hyperloop`), **outperforming `1.356B` full-MHA `dense_full` (`33.10% / 0.664460`) on both `CORE-22` (`+2.15 pp`) and `finalBpb` (`0.662718`, `-1.74 mBPB`) with `-29.2%` fewer parameters**.
- **`49.152B` Hybrid (`gdn_clean_clb`, `3:1` GDN:MHA)**: **`#1` Hybrid `CORE-22 = 35.44%` & `finalBpb = 0.654304`** (`-8.60 mBPB / +1.78 pp` vs `gdn_hybrid_swa`, `-7.66 mBPB / +2.07 pp [p=0.0085]` vs `gdn_hybrid`, `-0.69 mBPB` below `1.781B hydra`).
- **`NextTransformer-MoE` `d768-240tpp` (`53,686u`) & `d1024-240tpp` (`64,973u`)**: `clean_clb_v13` and unified zero-`channel_rc` `clean_clb_v23` sweep **`#1` and `#2` `final_bpb` on both scales** (`d768`: `0.759185` & `0.759776` vs `MoRE 0.761122`, with `v23` running **`+15.66%` faster than `MoRE`**; `d1024`: `0.685479` & `0.685899` vs `MoRE 0.690196`, **`#1/#2` `sched_core = 0.4247 / 0.4243` [`+3.16..+3.20 pp` vs `MoRE`]**, **`#1` `CORE = 0.360580`** [`v13`], **`#1` `RULER-4K = 0.8440` [`+37.80 pp` vs `MoRE`]** and **`-19.78 GiB` VRAM vs `MoRE`** [`v23`]).
- **64L Unclipped Depth, `1.5B–4B` Unclipped Native FP8, & `Qwen3-8B-Base` Zero-Loss Upcycling**: `-139.07 mBPB` vs Dense (`-88.47` vs `mHC` at `1.69x` speed) at 64L `grad_clip=0.0`; `-57.49 mBPB` (`1.5B`) and `-40.85 mBPB` (`4B`) vs Dense in unclipped native FP8 (`+0.74 mBPB` BF16 parity); and statistically significant held-out LM improvement (`95% CI [-0.000631, -0.000033] < 0`, `2.43x` quieter tail `max_gn`, `100%` 32K NIAH) when retrofitted zero-loss (`+1.1e-5` Step-0 diff) onto `Qwen3-8B-Base`.
