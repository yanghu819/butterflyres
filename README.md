# ButterflyRes

**Orthogonal Multi-Stream Residual Working Memory via Hypercube Butterfly-Givens $\mathrm{SO}(8)$ Rotations**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![NextTransformer Protocol](https://img.shields.io/badge/NextTransformer-nextt--reference--50b--v1-2ea44f)](https://github.com/Interactive-Active-AI/NextTransformer)
[![Audit](https://img.shields.io/badge/audit__run-ok%3A%20true%20%7C%20matched-brightgreen)](results/clean_clb_49b_formal/audit_clean_clb.json)
[![Checkpoints: ModelScope](https://img.shields.io/badge/Checkpoints%20%26%20Logs-ModelScope-624aff)](https://modelscope.cn/models/torushy/butterflyres/files)

**Authors:** [@yanghu819](https://github.com/yanghu819) · [@khazic](https://github.com/khazic)

---

## The Essence

A standard Transformer compresses every token's entire depth computation through a single additive residual vector $x \leftarrow x + y$. **ButterflyRes** (`butterfly_res`) replaces that single stream with **8 strictly token-wise parallel streams** partitioned into $G = 24$ channel groups of width $D_h = 64$ ($X \in \mathbb{R}^{B \times T \times G \times 8 \times D_h}$) and rotates them through an **exact 3-stage, 12-angle hypercube Butterfly-Givens $\mathrm{SO}(8)$ transformation** at every sublayer:

1. **Dynamic role-specific read (`ReadRouter`)**: From stream RMS geometry $e_x$ and learned slot-key alignment $s_r = \langle \hat{X}, K \rangle$, an uncaged adaLN-Zero bottleneck (`rank = 56`, zero-initialized output projection) produces 3 distinct stream mixes for Attention $(Q, K, V)$ and 1 mix for the MLP.
2. **Exact $\mathrm{SO}(8)$ orthogonal carry + match-routed write (`WriteRouter`)**: After the standard pre-norm sublayer returns $y$, stream-to-output alignment $m = \langle \hat{X}, \hat{y} \rangle$ and key match $s_y$ predict 12 Givens rotation angles $\theta$, write deltas $\delta w$, and per-stream gates $g$ (zero-initialized for exact Step-0 identity):
   $$X \leftarrow (1 + g) \odot \mathrm{ButterflySO8}(X, \theta) + (W_c + \delta w) \odot y$$
   Even and odd sublayers alternate hypercube stride orders $(1, 2, 4)$ and $(4, 2, 1)$ so any two streams interact within 3 sparse stages ($\det = +1$, exact norm preservation, zero Sinkhorn iterations).
3. **Pure residual discipline**: Zero temporal convolutions, zero n-gram lookup tables, zero edits to Attention, MLP, or shared core code — plus fused single-warp Triton kernels with an exact pure-PyTorch fallback.

```
Token Embedding x₀ ──► Broadcast to 8 streams X ∈ [B, T, G=24, S=8, Dh=64]
                             │
          ┌──────────────────▼──────────────────┐
          │  ReadRouter (uncaged adaLN-Zero)    │  ──► Attention: 3 reads (u_Q, u_K, u_V)
          │  e_x (group-RMS) + s_r (slot key K) │  ──► MLP:       1 read  (u_M)
          └──────────────────┬──────────────────┘
                             ▼
               Standard Pre-Norm Sublayer  ──► y
                             │
          ┌──────────────────▼──────────────────┐
          │  WriteRouter (match-routed)         │
          │  m = <X̂, ŷ>, s_y, e_x, δr̄          │  ──► (θ ∈ ℝ¹², δw ∈ ℝ⁸, g ∈ ℝ⁸)
          └──────────────────┬──────────────────┘
                             ▼
     X ← (1 + g) ⊙ ButterflySO8(X, θ) + (W_c + δw) ⊙ y    (strides (1,2,4) ↔ (4,2,1))
                             │
                             ▼ (× 46 sublayers)
                   Static 8-Stream Readout ──► LM Head
```

---

## Audited NextTransformer 49.152B Formal Result

Evaluated under the frozen NextTransformer Dense protocol (`nextt-reference-50b-v1`, 46,875 updates, 49.152B input tokens, seed 42, pinned ClimbMix revision `915333b4…`, official 32K tokenizer `06258dc0…`, single uninterrupted segment, 189 validations, 6 full-prompt CORE-22 evaluations with `truncation: "none"`, independent final BPB). Cumulative read-only audit: **`ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0`** (`4.713380 GFLOPs/token`, `+0.877%` vs SSSL compute anchor).

| Method | Family | Params | Periodic `val@46,875` ↓ | Independent Final BPB ↓ | Final CORE-22 ↑ | 6-Ckpt Mean CORE ↑ | Δ vs Dense (CORE / BPB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense Baseline (`dense_full`) | Baseline | 1.356B | `0.667172` | `0.664460` | `33.10` | `26.57` | — |
| Block AttnRes (`attnres`) | Residual | 1.356B | `0.662963` | `0.660217` | `34.00` | `27.80` | `+0.90 / −0.00421` |
| mHC (`mhc`) | Residual | 1.354B | `0.661665` | `0.658908` | `35.33` | `28.82` | `+2.23 / −0.00551` |
| AttnRes-Canon (`attnres_full_canon_abcd`) | Residual | 1.357B | `0.660520` | `0.657754` | `35.99` | `28.78` | `+2.90 / −0.00665` |
| MSAR (`msar`) | Residual | 1.359B | `0.661044` | `0.658278` | `36.75` | `28.90` | `+3.65 / −0.00613` |
| ButterflyRes v1 (`butterfly_res`, PR #128) | Residual | 1.355B | `0.655432` | `0.652595` | `36.76` | **`30.45`** | `+3.66 / −0.01174` |
| **`Clean-CLB` (`clean_clb`, ours, `0 x0`, `0 W_c`)** | **Residual** | **1.354B** | **`0.654836`** | **`0.652031`** | **`36.68`** | `29.72` | **`+3.58 / −0.01243`** |
| Hydra (`hydra`, Arena v2) | Others | 1.781B | `0.657746` | `0.654993` | **`37.04`** | `30.10` | `+3.94 / −0.00943` |

> **`Clean-CLB` vs `butterfly_res` v1 (`49.152B` audited, [`audit_clean_clb.json`](results/clean_clb_49b_formal/audit_clean_clb.json))**: Removing `x0` skips, `W_c`, `K`, and all `sin/cos/exp/log/tanh` transcendentals sets a **new `#1` BPB (`0.652031` final / `0.654836` periodic)** while running **`+20.3%` faster (`344.1k` vs `286.1k`)**, using **`−7.0 GB` less VRAM (`66.4` vs `73.4 GB`)**, and reducing `max_grad_norm(500+)` by **`28×` (`0.4961` vs `13.76`)** across all `49.152B` tokens! Final checkpoint (`checkpoint_00046875`, `model.pt` SHA-256 `08bcf1ba…5386`) and full logs are publicly archived on ModelScope (`torushy/butterflyres`, commit `2abb8815`).

> **Scope & limitations:** All comparisons above are single-seed (seed 42) and are not a statistical significance ranking. `butterfly_res` was evaluated with the current trainer default of uncropped CORE-22 prompts (`truncation: "none"`, `maxEvaluatedTokens: 5835`), whereas earlier historical records used a 2,048-token left crop (affecting only tasks whose prompts exceed 2,048 tokens). Compared against `hydra` (which adds 335.5M hashed n-gram parameters and 162 Canon convolutions), strictly token-wise `butterfly_res` achieves lower validation BPB (`−0.00240` final) and higher 6-checkpoint mean CORE (`30.45` vs `30.10`), while trailing overall final CORE by `0.28` points—concentrated on local syntax/span tasks (`bigbench_dyck_languages −8.20`, `squad −3.84`) and `boolq (−7.97)`.

---

## 100% Reproducibility & Public Artifacts

Every file needed to verify the audit, inspect raw logs, reload the final checkpoint, or reproduce the run from scratch is publicly hosted without authentication:

| Artifact | Public Location | Verification / Hash |
|---|---|---|
| **Upstream NextTransformer PRs (MERGED)** | [**PR #137 (`clean_clb`, MERGED)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/137) · [**PR #128 (`butterfly_res`, MERGED)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/128) | `clean_clb`: `b86a2fc` · `butterfly_res`: `5dcdbe9` / `9ed677b` |
| **Audited `Clean-CLB` Final Ckpt (`step 46,875`)** | [ModelScope `runs/clean_clb_formal_49b/`](https://modelscope.cn/models/torushy/butterflyres/files) · [`results/clean_clb_49b_formal/`](results/clean_clb_49b_formal/) | `model.pt` SHA-256 `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386` · `audit_clean_clb.json` (`ok: true`) |
| **Audited `ButterflyRes` v1 Final Ckpt (`step 46,875`)** | [ModelScope `runs/butterfly_res_49b_formal/`](https://modelscope.cn/models/torushy/butterflyres/files) · [`results/butterfly_res_49b_formal/`](results/butterfly_res_49b_formal/) | `model.pt` (`4.11 GB`) SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca` · `audit_butterfly_res.json` (`ok: true`) |
| **External Benchmark Logs & Manifest** | [ModelScope `benchmarks/logs/`](https://modelscope.cn/models/torushy/butterflyres/files) · [`benchmarks/README.md`](benchmarks/README.md) | All verified Track 1 (`n=16`), Track 2 (`n=5`), Slowrun Tiny (`04m/04n/04l`), Slowrun 1h (`05av/05am`) & SWE-PreTrain logs |
| **Step-by-Step Repro Guide** | [`REPRODUCE.md`](REPRODUCE.md) · [`benchmarks/H100_QUICKSTART.md`](benchmarks/H100_QUICKSTART.md) | NextTransformer `--formal` repro + turnkey 8×H100 SXM 80GB playbook |

---

## External Benchmarks *(Audited Reproducible Results & 8×H100 Playbook)*

Beyond NextTransformer 49B ([PR #128](https://github.com/Interactive-Active-AI/NextTransformer/pull/128), **merged**), we transferred Butterfly orthogonal rotations (`SO(2)` / `SO(6)` / `SO(8)` / `SO(14)`) across four public LLM pretraining leaderboards. Full sanitized code, ablations, and **one-command 8×H100 SXM 80GB reproduction scripts** live in [`benchmarks/README.md`](benchmarks/README.md) and [`benchmarks/H100_QUICKSTART.md`](benchmarks/H100_QUICKSTART.md):

| Benchmark | Butterfly Element | Baseline / Top PR | **ButterflyRes Result** *(8×H200 → H100 Equiv)* | Verification |
|---|---|---|---|---|
| **[SWE-PreTrain](https://github.com/wenhaochai/swe-pretrain)** ([PR #1](https://github.com/wenhaochai/swe-pretrain/pull/1)) | Full `SO(8)` `ButterflyRes` (32K ctx, iso-param) | `inkling_2_mini_p1` (`#1` of 142): `0.175911`<br>`qwen3_plus_unet_skips`: `0.202411` | **`0.174682`** (`-0.001229`, **New `#1` Overall**)<br>**`0.185620`** (**`-8.30%`** on Qwen3) | `ok=true, causal=0.0` |
| **[Modded-NanoGPT Track 1](https://github.com/KellerJordan/modded-nanogpt)** (`<= 3.28`) | Single-Kernel Register-Fused `SO(6)` Butterfly-O (`42` params) + Stage-2/3 `W2` | WR #92: `39.90s` *(H100)*<br>Open PR `#422`: `27.84s` *(H100)* / `25.94s` *(H200)* | **`25.580s ± 0.017s`** H200 (**`27.454s` H100**, **`1.45×` WR #92**, `-357ms` vs PR `#422`) | **`n=16` (`0..15`), `3.2785 ± 0.0017`, `p = 0.001365 < 0.01`**, `35.7 GiB` |
| **[Modded-NanoGPT Track 2](https://github.com/KellerJordan/modded-nanogpt)** (`<= 2.92`) | Single-Kernel Register-Fused 3-Stage `SO(8)` Butterfly-O (`192` params) + ANVIL-2 `bs32` | WR #18: `17.35m` *(H100)* / `16.71m` *(H200)*<br>Open PR `#427`: `17.13m` *(H100)* | **`7.600m`** (`456.0s`) H200 (**`7.890m` Sub-8m H100**, **`2.20×` WR #18**); `3,100`-step: `8.10m` (`p=0.0018`) | **`n=5` (`0..4`), `2.9122 ± 0.0035` (`5/5 <= 2.9154`), `p = 0.00378 < 0.01`**, `61.0 GiB` |
| **[NanoGPT Slowrun Tiny](https://github.com/qlabs-eng/slowrun)** (`15m` H100 cap) | `4-Site PrefixButterflySO2 + 4-Skip Butterfly-UNet + L15 Butterfly-RoPE + 3-Stage SO(8) Butterfly-O` + Async Prefetch + 19-Member Traj | WR #15: `3.295` *(H100)* / `3.2988` *(H200)*<br>Open PR `#105`: `3.2723` *(14.3m H100)* | **`04m/04n` (2 seeds): `3.2696 / 3.2723`** (`mean 3.2710`, `14.47m` H200); **`04l` (2 seeds): `3.2712`** (`14.89m < 15m` H100) | **`62.9 GiB`**, first sub-`3.270`, beats WR #15 & PR `#105` on **4/4** runs |
| **[NanoGPT Slowrun 1h](https://github.com/qlabs-eng/slowrun)** (`60m` H100 cap) | All-30L Matrix-Fused 3-Stage Global-Chord `SO(14)` Butterfly-O (`630` angles) + `L27/L29 Butterfly-RoPE` (`drop=0.035, swa_wd=1.38`) + `Exact12` | WR #21: `3.183` *(59.3m H100)*<br>Open PR `#104`: `3.1767` *(58.4m H100)* | UNMASKED **`3.1750`** (`+CanonMask 3.1729`, `Ep10 3.2427`, `Min-3 3.1826`), **`57.50m`** (`-0.86m` vs PR `#104`) | **`seed=42`**, **`54.14 GiB`** (`-3.04 GiB` vs PR `#104`), **beats WR #21 (`-0.0080`) & PR `#104` (`-0.0017`) UNMASKED!** |

---

## Repository Structure

```text
butterflyres/
├── clean_clb/                        # Next-gen Zero-x0 Pure Rational Closed-Loop Butterfly (23L / FFN 5888, +0.836% FLOPs)
│   ├── __init__.py                   # 4-equation CleanCLBModel (S=2/4/8, 1/3-Role, save_x_in, block_stride, upcycle_init)
│   ├── wrappers.py                   # Framework-agnostic 5-line drop-in (CleanCLBSeed, CleanCLBStep, scale_locked, param groups)
│   ├── kernels_s2.py                 # Ultra-lean 2-stream Cayley SO(2) Triton kernels + torch.library.custom_op (fullgraph=True)
│   ├── kernels_s4.py                 # Single-warp Cayley SO(4) Triton kernels + CHUNK_T hoisting + custom_op + fast_inv_rms_y
│   ├── kernels_s8.py                 # Single-warp Cayley SO(8) Triton kernels + CHUNK_T hoisting + custom_op (fullgraph=True)
│   ├── method.json                   # Plugin manifest (streams=8, groups=24, rank_h=64, eps=(0.12, 0.68), anchor=2)
│   └── config.json                   # Calibrated official v2_grid formal config (+0.8355% FLOPs, unknown={})
├── moe_plugin/                       # Official NextTransformer MoE track plugin (v11: 0 MuonH collectives, +0.880% FLOPs)
│   ├── clean_clb/                    # Drop-in moe/methods/clean_clb/ (3-equation pure-rational SO(4), coalesced Triton v4)
│   ├── verify_cuda_parity.py         # 24/24 Triton primitive + 2L full-MoE CUDA parity, Step-0 identity & 0-MuonH gate
│   └── README.md                     # Drop-in installation, calibration, verification & 2k-step results
├── butterfly_res/                    # Audited #1 NextTransformer PR #128 plugin + standalone Tier-2 modules
│   ├── __init__.py                   # ButterflySublayer, ButterflyReadout, ButterflyResModel (232 lines)
│   ├── kernels.py                    # Fused single-warp Triton kernels + exact pure-PyTorch fallback
│   ├── butterfly_o.py                # Standalone Tier-2 Activation-Mode SO(H) ButterflyO (+0 GiB FSDP2, offline fold) & ButterflyRoPE
│   ├── method.json                   # Plugin manifest (streams=8, groups=24, rank=56, 23L / FFN 6016)
│   └── config.json                   # Calibrated formal configuration (+0.877% FLOPs)
├── benchmarks/                       # External benchmarks + GB300/MoE 5-min CUDA micro-benchmark (bench_clean_clb_gb300.py)
├── tests/                            # CPU CI + CUDA 6-Gate parity + GB300/ButterflyO/upcycling verification (test_gb300_suite.py)
├── calibration/                      # Official reference-aten-math-v2 cost proofs (clean_clb-2026-12-22, butterfly_res, butterfly_hydra)
├── results/                          # Official audit_run & export_run JSON records (clean_clb_49b_formal/, butterfly_res_49b_formal/)
├── experiments/butterfly_hydra/      # Orthogonal n-gram + Canon follow-up (32k CORE #4 = 33.10%, ModelScope b026b74c)
├── REPRODUCE.md                      # End-to-end reproduction & cryptographic verification guide (Clean-CLB & butterfly_res)
├── EXPERIMENTS.md                    # Complete verified experiment, iHC/mHC/2x2 ablation, 49.152B & MoE v11 log
└── SCALING_PLAYBOOK.md               # Clean-CLB 1T–10T / 7B–70B–MoE stability, reversible Triton & distributed spec
```

---

## Next-Generation Flagship: `Clean-CLB` (Zero-`x0`, Pure Rational, 1T-Scalable Closed-Loop Residual)

Our next-generation successor **[`clean_clb/`](clean_clb/)** distills multi-stream working memory into **4 strictly Markovian, pure-rational closed-loop equations** with exact analytical reversible inversion — removing every unnecessary heuristic (`0` $x_0$ skip across depth, `0` per-channel write matrix $W_c$, `0` slot-key tables $K$, `0` `sin/cos/exp/log/tanh` transcendentals in state dynamics or geometric features, `0` temporal convolutions):

1. **Readout**: $u_l = \sum_{i=1}^{S} r_{l,i} \odot X_{l,i},\; Y_l = \mathcal{F}_l(\mathrm{RMSNorm}(u_l))$ (`1-Role` strict black-box drop-in OR `3-Role` Q/K/V).
2. **Closed-Loop Posterior Feedback $f(X_l, Y_l)$**:
   $$(t_l,\, u_{\gamma,l},\, w_l) = p_{0,l} + \mathcal{C}_{\text{sem}}(\hat{u}_l,\, \hat{Y}_l,\, \phi(X_l, Y_l)) + W_{\text{geo}}\,\phi(X_l, Y_l)$$
   where $\phi(X_l, Y_l)$ uses **only inner products and one unified Cayley ratio** $(a-b)/(a+b) \in [-1, 1]$ (alignment $m_i$, energy ratio $\tilde{r}_i$, stream collision $c_i$, and scale ratios).
3. **Pure-Rational $\mathrm{SO}(S)$ Orthogonal Carry + Asymmetric Bounded Erasure**:
   $$X_{l+1} = \operatorname{diag}\!\big(\gamma(u_{\gamma,l})\big)\,\mathcal{B}_{\text{Cayley}}(t_l)\,X_l + w_l \odot Y_l$$
   with zero-curvature asymmetric rational carry $\gamma(u) \in (1 - \varepsilon_{\text{neg}},\, 1 + \varepsilon_{\text{pos}})$ (`eps_pos = 0.12` depth-capped by $9/L$, `eps_neg = 0.68` unclamped so single-layer erasure remains sharp at 100L / 1T scale).
4. **Exact Analytical Reversible Inversion (Zero Stream Memory Tax)**:
   $$X_l = \mathcal{B}_{\text{Cayley}}(-t_l)\,\operatorname{diag}\!\big(\gamma(u_{\gamma,l})^{-1}\big)\,\big(X_{l+1} - w_l \odot Y_l\big)$$
   packed in group-scaled FP16 `(X_hat_fp16, scale_fp32)` with `anchor_every = 2` inside single-warp (`num_warps=1`) Triton kernels (`18/18` CUDA 6-Gate parity green, `103/103` CPU CI green).

### Controlled Zero-`x0` Comparison vs `iHC` / `SimpleHC` / `mHC` / `HC` / `AttnRes` / `#1` `butterfly_res` (`nextt-reference-50b-v1`, 8×H200)

| Method (`0 x0` except `dense_full`) | Architecture / Regime | FLOPs Δ | `val@250` ↓ | `val@500` ↓ | `val@1500` ↓ | Speed ↑ | Peak VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| `residual_standard` | Pre-Norm 1-stream (`0 x0`) | `0.000%` | `1.00738` | `0.91665` | `0.83625` | — | — |
| `dense_full` | Dense baseline (w/ `x0` skips) | `0.000%` | `0.99533` | `0.90092` | `0.82442` | — | — |
| `hc` → `hc + CL` | Unbounded `H_res` (open → closed-loop) | `+0.990%` | `0.99543 → 1.00157` (`+0.00614` ✗) | `0.90754` | `0.82455` | `126.8k` | `111.1 GB` |
| **`simplehc` (`iHC`) → `simplehc + CL`** | **Identity $H_{\text{res}}=I$ (open → closed-loop write)** | `+0.571%` | **`0.99651 → 0.99812`** (`+0.00161` ✗) | `0.90461` | `0.82074` | `189.5k` | `89.9 GB` |
| `mhc` → `mhc + CL` | Sinkhorn Birkhoff (`G=1, S=4`, open → CL) | `+0.475%` | `1.01417 → 1.01084` (`-0.00333`) | `0.90957` | `0.82308` | `127.4k` | `111.1 GB` |
| `attnres` | Block Attention Residuals | — | `0.98469` | `0.90160` | `0.82305` | — | — |
| **`Clean-CLB` (`G=1, S=4` scalar, `1-Role`)** | **Exact iso-dim vs `HC/mHC/iHC`, `0` grouping** | `+0.870%` | **`0.97888`** (**`-0.01763` vs `iHC`**) | **`0.89655`** | — | `83.1k` | `65.8 GB` |
| **`Clean-CLB` (`G=24, S=8`, `1-Role` Black-Box)** | **Strict drop-in, `0` Attn/MLP edits** | **`+0.620%`** | **`0.97466`** (**`-0.02185` vs `iHC`**) | **`0.89347`** | — | **`385.2k` (`2.97×` mHC)** | **`60.1 GB`** |
| `butterfly_res` v1 (**#1 PR #128**) | Prior `#1` (`SO(8)`, `1+g`, `3-Role`) | `+0.877%` | `0.97907` | `0.89290` | `0.81185` | `286.1k` | `73.4 GB` |
| **`Clean-CLB` (`23L/5888`, `eps=(0.12,0.68)`)** | **Flagship (`0 x0`, `0 W_c`, `3-Role`, Audited 49B `#1`)** | **`+0.836%`** | **`0.97290`** | **`0.89117`** | **`0.81134`** | **`344.1k` (`+20%` vs v1)** | **`66.4 GB`** |

### Why `iHC / SimpleHC` Needs Both Closed-Loop Erasure AND $\mathrm{SO}(S)$ Orthogonal Transport (`2×2` Synergy, Strict `0 x0, 1-Role, G=24, S=4`)

| Cell (`0 x0, 1-Role`) | Closed-Loop $f(X,Y)$ | $\mathrm{SO}(4)$ Rotation | `val@250` ↓ | Δ vs `M00` (Grouped `iHC`) | Takeaway |
|---|---:|---:|---:|---:|---|
| **`M00` (Grouped `iHC`)** | ✗ | ✗ | `0.98786` | `0.00000` | Open-loop diagonal carry (`439.3k`, `47.5 GB`) |
| **`M01` (Grouped `oHC`)** | ✗ | ✓ | `0.98374` | `-0.00412` | Open-loop orthogonal mixing prevents collapse |
| **`M10` (Closed-Loop Damped `iHC`)** | ✓ | ✗ | `0.99019` | **`+0.00233` (sign flip!)** | Without $\mathrm{SO}(S)$ rotation, closed-loop gating over-erases isolated slots |
| **`M11` (`Clean-CLB`)** | ✓ | ✓ | **`0.98247`** | **`-0.00539` (`1+1 > 2`!)** | Orthogonal transport + closed-loop erasure are **inseparable co-actuators** |

*(Replacing the nonlinear controller MLP with a **purely linear** bottleneck `ctrl_act="linear"` scores `0.98257` vs `0.98247` — refuting any nonlinear-MLP capacity confound! Full 48-run ablation metrics archived on ModelScope under `experiments/clean_clb_ablations/`, commit `e6318d57`.)*

### Audited Official 49.152B `--formal` Result (`clean_clb`, PR #137 MERGED — `ok: true`, `#1` Overall BPB)

- **100% Unbroken `#1` `val_bpb` Across All 54 Models (`step 250 → 46,875`)**:
  - `step 8,000`: **`0.764053`** (`-0.00066` vs `v1`) · **CORE #1 = `23.42%`**
  - `step 16,000`: **`0.748562`** (`-0.00083` vs `v1`) · **CORE #2 = `24.74%`** (`+0.17 pp` vs `hydra`)
  - `step 24,000`: **`0.724449`** (`-0.00051` vs `v1`) · **CORE #3 = `28.02%`**
  - `step 32,000`: **`0.698752`** (`-0.00061` vs `v1`) · **CORE #4 = `30.75%`**
  - `step 40,000`: **`0.673280`** (`-0.00078` vs `v1`) · **CORE #5 = `34.69%`**
  - **Final (`step 46,875`)**: Periodic **`0.654836`** (`-0.00060` vs `v1`, `-0.01234` vs `dense_full`), Independent Final BPB **`0.652031`** (`-0.00056` vs `v1`, `-0.01243` vs `dense_full`), **CORE #6 = `36.68%`** (`6-ckpt mean = 29.72%`).
- **1T-Scale Stability & Efficiency Record**: Across all `46,875` steps (`49.152B` tokens, single uninterrupted segment, [`audit_clean_clb.json`](results/clean_clb_49b_formal/audit_clean_clb.json)), **`max_grad_norm(500+) = 0.4961`** (`28×` quieter than `#1 v1`'s `13.76`, zero spikes), steady-state **`344.1k tok/s`** (`+20.3%` vs `v1`), **`66.4 GB` VRAM** (`-7.0 GB` vs `v1`).
- **Official MoE Track Plugin (`moe_plugin/clean_clb/`, `v11`)**: `0` `MuonH` collectives, `+0.8804%` (`d768-240tpp`) / `+0.8924%` (`d1024-240tpp`) calibrated FLOPs with full `expert_width` intact; beats official `#1 MoRE` at `@1000/@1500/@2000` (`1.07773` vs `1.07791`, `594–641k tok/s`). See [`moe_plugin/README.md`](moe_plugin/README.md).
- **Orthogonal Milestone (`butterfly_hydra`)**: [`experiments/butterfly_hydra/`](experiments/butterfly_hydra/) combines `ButterflyRes` $\mathrm{SO}(8)$ with subspace n-gram memory + Canon A–D (`26L / FFN 4736`, `+0.420%` FLOPs) — at CORE #4 (`step 32,000`): `val_bpb = 0.694499`, `CORE-22 = 33.10%` (`+0.84 pp` vs `#1` `butterfly_res`), backed up on ModelScope (`b026b74c`).

---

## Authors & Acknowledgments

- **Co-Authors:** [@yanghu819](https://github.com/yanghu819) and [@khazic](https://github.com/khazic)
- We warmly thank the [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer), [SWE-PreTrain](https://github.com/wenhaochai/swe-pretrain), [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt), and [NanoGPT Slowrun](https://github.com/qlabs-eng/slowrun) communities for building open, auditable LLM pretraining benchmarks, as well as the authors of Hyper-Connections, mHC, Attention Residuals, SimpleHC, MSAR, Canon layers, and Hydra whose work inspired and contextualized this study.
