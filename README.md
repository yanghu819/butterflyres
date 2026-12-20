# ButterflyRes

**Orthogonal Multi-Stream Residual Working Memory via Hypercube Butterfly-Givens $\mathrm{SO}(8)$ Rotations**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![NextTransformer Protocol](https://img.shields.io/badge/NextTransformer-nextt--reference--50b--v1-2ea44f)](https://github.com/Interactive-Active-AI/NextTransformer)
[![Audit](https://img.shields.io/badge/audit__run-ok%3A%20true%20%7C%20matched-brightgreen)](results/butterfly_res_49b_formal/audit_butterfly_res.json)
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
| **ButterflyRes (`butterfly_res`, ours)** | **Residual** | **1.355B** | **`0.655432`** | **`0.652595`** | **`36.76`** | **`30.45`** | **`+3.66 / −0.01174`** |
| Hydra (`hydra`, Arena v2) | Others | 1.781B | `0.657746` | `0.654993` | **`37.04`** | `30.10` | `+3.94 / −0.00943` |

> **Scope & limitations:** All comparisons above are single-seed (seed 42) and are not a statistical significance ranking. `butterfly_res` was evaluated with the current trainer default of uncropped CORE-22 prompts (`truncation: "none"`, `maxEvaluatedTokens: 5835`), whereas earlier historical records used a 2,048-token left crop (affecting only tasks whose prompts exceed 2,048 tokens). Compared against `hydra` (which adds 335.5M hashed n-gram parameters and 162 Canon convolutions), strictly token-wise `butterfly_res` achieves lower validation BPB (`−0.00240` final) and higher 6-checkpoint mean CORE (`30.45` vs `30.10`), while trailing overall final CORE by `0.28` points—concentrated on local syntax/span tasks (`bigbench_dyck_languages −8.20`, `squad −3.84`) and `boolq (−7.97)`.

---

## 100% Reproducibility & Public Artifacts

Every file needed to verify the audit, inspect raw logs, reload the final checkpoint, or reproduce the run from scratch is publicly hosted without authentication:

| Artifact | Public Location | Verification / Hash |
|---|---|---|
| **Upstream NextTransformer Proposal & PR** | [Issue #127](https://github.com/Interactive-Active-AI/NextTransformer/issues/127) · [**PR #128 (MERGED)**](https://github.com/Interactive-Active-AI/NextTransformer/pull/128) | `yanghu819/NextTransformer@butterfly-res` (frozen `5dcdbe9` · PR tip `9ed677b`) |
| **Final Checkpoint (`step 46,875`)** | [ModelScope `checkpoint_00046875/`](https://modelscope.cn/models/torushy/butterflyres/files) (`runs/butterfly_res_49b_formal/checkpoint_00046875/`) | `model.pt` (`4.11 GB`) SHA-256 `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca` · Commit `58ef70b7…` |
| **Full Logs, 189 Vals & 6 COREs** | [ModelScope `meta/`](https://modelscope.cn/models/torushy/butterflyres/files) (`runs/butterfly_res_49b_formal/meta/`) | Direct [`run_status.json`](https://modelscope.cn/models/torushy/butterflyres/resolve/master/runs/butterfly_res_49b_formal/meta/run_status.json) · [`complete.json`](https://modelscope.cn/models/torushy/butterflyres/resolve/master/runs/butterfly_res_49b_formal/checkpoint_00046875/complete.json) |
| **Cumulative Audit & Run Record** | [`results/butterfly_res_49b_formal/`](results/butterfly_res_49b_formal/) | `audit_butterfly_res.json` (`ok: true`) · `butterfly_res.json` |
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
├── butterfly_res/                    # Audited production NextTransformer plugin (bit-for-bit frozen)
│   ├── __init__.py                   # ButterflySublayer, ButterflyReadout, ButterflyResModel (232 lines)
│   ├── kernels.py                    # Fused single-warp Triton kernels + exact pure-PyTorch fallback
│   ├── method.json                   # Plugin manifest (streams=8, groups=24, rank=56, 23L / FFN 6016)
│   └── config.json                   # Calibrated formal configuration (+0.877% FLOPs)
├── benchmarks/                       # External benchmarks: SWE-PreTrain (PR #1), Slowrun, Modded-NanoGPT
├── tests/                            # CPU unit/oracle/causality/ledger tests & CUDA Triton parity tests
├── calibration/                      # Official reference-aten-math-v2 cost proofs (PyTorch 2.9.1+cu128)
├── results/butterfly_res_49b_formal/ # Official audit_run & export_run JSON records
├── REPRODUCE.md                      # End-to-end reproduction & checkpoint verification guide
├── EXPERIMENTS.md                    # Complete chronological experiment & ablation log
├── SCALING_PLAYBOOK.md               # Multi-T (1T-10T, 7B-70B-MoE) stability, reversible Triton & distributed spec
├── experiments/                      # Next-gen Scalable ButterflyRes R&D (v2, v3, v4_cavity/highway/so4, v5_so4_1pass/gram, v6_so4_dual, hydra)
└── overleaf/                         # Archived prior notes (non-formal, kept strictly separate)
```

---

## Ongoing Follow-Up Research *(In-Progress, Non-Final)*

- **`butterfly_hydra`** ([`experiments/butterfly_hydra/`](experiments/butterfly_hydra/), [`yanghu819/NextTransformer@butterfly-hydra`](https://github.com/yanghu819/NextTransformer/tree/butterfly-hydra)): Combines `ButterflyRes` $\mathrm{SO}(8)$ working memory with subspace n-gram memory and fused Triton Canon A–D (`26L / FFN 4736`, `+0.420%` FLOPs) — at **CORE #4 (`step 32,000 / 46,875`)**: **`val_bpb = 0.694499`** (`-0.00486` vs `#1` `butterfly_res`), **`CORE-22 = 33.10%`** (`+0.84 pp` vs `#1` `butterfly_res`), `checkpoint_00032000` backed up on ModelScope (`b026b74c`).
- **`butterfly_v2` & `butterfly_v3` / `v3_pure`** ([`experiments/butterfly_v2/`](experiments/butterfly_v2/), [`experiments/butterfly_v3/`](experiments/butterfly_v3/), [`experiments/butterfly_v3_pure/`](experiments/butterfly_v3_pure/)): Pure-residual Temporal $\mathrm{SO}(8)$ (`26L / FFN 4736`, `+0.038%` FLOPs) — **2.0h official `--formal` benchmark completed**: overtakes `#1` `butterfly_res` v1 at `step 1,250` (`0.820884` vs `0.821129`) and widens lead at **`step 1,500` (`0.811487` vs `0.811849`, `-0.00036` BPB, `grad_norm_max_500+ = 0.242`, `80.57 GB` VRAM)** with zero N-gram tables; `v3`/`v3_pure` add `theta_0` + All-L $\mathrm{SO}(H)$ Butterfly-O + GQA-safe RoPE-commuting Butterfly-RoPE (`+0.074%` / `+0.913%` FLOPs, queued).
- **Scalable Multi-Trillion-Token `butterfly_v4` Family** ([`SCALING_PLAYBOOK.md`](SCALING_PLAYBOOK.md)): Synthesizing `butterfly_res` (49B `#1`) with `CleanButterflyRes BC-10` ([`yanghu819/butterfly-loop`](https://github.com/yanghu819/butterfly-loop)) across three GPU-verified, iso-FLOP calibrated reversible paradigms (single-warp `num_warps=1` warp-shuffle Triton kernels, `2.6×–5.6×` faster than multi-warp on H200):
  - **`butterfly_v4_cavity`** ([`experiments/butterfly_v4_cavity/`](experiments/butterfly_v4_cavity/), `26L / FFN 4864`, `+0.0155%` FLOPs): 1-kernel fused Group-Scaled FP16 Reversible Contractive Geo-$\mathrm{SO}(4)$ side cavity (`min_cos = 0.999989`, `causality = 0.0`, `0.000%` TP/SP comm at `attn_roles=1`) — **2.0h official `--formal` completed**: **`420.7k` avg / `435.7k` peak tok/s (`1.67×` `v2`, `1.48×` `v1`)**, **`55.43 GB` peak VRAM (`-25.14 GB` vs `v2`)**, **`grad_norm_max_500+ = 0.159`**, **`step 2,500` `val_bpb = 0.800576`** (beats Dense `0.806198` by `-0.00562` BPB; iso-time 2.0h leader!).
  - **`butterfly_v4_highway`** ([`experiments/butterfly_v4_highway/`](experiments/butterfly_v4_highway/), `26L / FFN 4736`, `+0.310%` FLOPs): Group-Scaled FP16 Reversible Lie-Algebra 12-rot $\mathrm{SO}(8)$ highway + bounded Lie-group carry $\exp(c_g\tanh((g_0+g)/c_g))$ ($\kappa_2 \le 2.72$) + zero-load blind-spot fixes (`r_x, rho_x, rho_g`) + $x_0$-anchor + in-place `GX/GX0` (`min_cos = 0.999633`) — **2.0h official `--formal` completed**: **`61.33 GB` peak VRAM (`-19.24 GB` vs `v2`)**, **`grad_norm_max_500+ = 0.340`**, **`#1` at `step 750` (`0.855008`)**, and **beats `#1` `butterfly_res` v1 at `step 1,250` (`0.821073` vs `0.821129`) & `step 1,500` (`0.811649` vs `0.811849`, `-0.00020` BPB)** with full FP16 reversibility!
  - **`butterfly_v4_so4`** ([`experiments/butterfly_v4_so4/`](experiments/butterfly_v4_so4/), `26L / FFN 4864`, `+0.209%` FLOPs): Unified Pareto synthesis combining full per-channel `R_c/W_c` + 3-role QKV + linear `p=0` writes with 2× leaner reversible 4-stream Lie-Algebra $\mathrm{SO}(4)$ (`min_cos = 0.998250`, exact Step-1 identity, `causality = 0.0`) — **2.0h official `--formal` completed (`2,131` steps / `2.23B` tok)**: **`331.0k` avg / `347.0k` peak tok/s (`1.38×` `v4_highway`, `1.31×` `v2`)**, **`57.60 GB` VRAM (`-23.0 GB` vs `v2`)**, `gmax_500+ = 0.2835`, **`step 2,000` `val_bpb = 0.799825` (beats `v4_cavity` `0.800576` @2500 with 500 fewer steps — new 2.0h iso-time leader!)**, logs backed up on ModelScope.
  - **`butterfly_v5_so4_1pass`** ([`experiments/butterfly_v5_so4_1pass/`](experiments/butterfly_v5_so4_1pass/), `26L / FFN 4864`, `+0.624%` FLOPs): **Single-Kernel Fused** Reversible 4-Stream Lie-Algebra $\mathrm{SO}(4)$ Highway (`3×–5×` less HBM traffic, vectorized 14-feature `W_geo` + dual Attn/MLP `W_y1`, zero `K`, FP16 `CTRL_OUT`, `bwd_min_cos = 0.999814`) — **2.0h official `--formal` completed (`2,270` steps / `2.38B` tok)**: **`354.8k` avg / `366.2k` peak tok/s (`1.48×` `v4_highway`, `1.41×` `v2`, `1.28×` `v1`)**, **`55.63 GB` VRAM (`-24.94 GB` vs `v2`)**, **`step 2,250` `val_bpb = 0.797081` (NEW 2.0h iso-time record!)**, logs backed up on ModelScope.
  - **`butterfly_v5_so4_gram`** ([`experiments/butterfly_v5_so4_gram/`](experiments/butterfly_v5_so4_gram/), `26L / FFN 4864`, `+0.635%` FLOPs): **Full-Gram Bounded Zero-Copy** 1-Kernel Reversible $\mathrm{SO}(4)$ Highway (complete 16-feature $4\times 4$ Gram sufficient statistic with all 6 pairwise stream cosines `g_ij` + bounded `tanh(0.5*rho_x/g)` + zero-copy cuBLAS `bmm`, `fwd=72 / bwd=128/154` regs, 26L `bwd_min_cos = 0.999784`) — **live `--formal` on 8×H200**: **`357.3k` peak tok/s**, **`55.62 GB` VRAM**, **`4.8×–5.4×` smoother `grad_norm`** (`0.165–0.314` vs `1.468`), **`step 250` `val_bpb = 0.979393` & `step 500` `val_bpb = 0.894293` — NEW `#1` across ALL 26L models, beating BOTH 8-stream `v4_highway` (`0.894392`) and 8-stream `v2` (`0.895687`) with half the streams, `-25 GB` VRAM, and `1.49×` speed!!**
  - **`butterfly_v6_so4_dual`** ([`experiments/butterfly_v6_so4_dual/`](experiments/butterfly_v6_so4_dual/), `26L / FFN 4864`, `+0.734%` FLOPs): **Dual-Content (`norm(u_in), y_mix`)** + Full-Gram 16-Feature Bounded 1-Kernel Reversible $\mathrm{SO}(4)$ Highway + `CHUNK_T=64` (full $D$-dim nonlinear state $\times$ branch cross-group interaction at 0 extra Triton kernels; 610-param 26L perturbed parity `fwd_cos = 0.999970`, **`bwd_min_cos = 0.999684`**, Step-0 `c_proj = 0.0333`, `causality = 0.0`, `fwd=72 / bwd=128/154` regs, queued `#1` next on 8×H200!).

---

## Authors & Acknowledgments

- **Co-Authors:** [@yanghu819](https://github.com/yanghu819) and [@khazic](https://github.com/khazic)
- We warmly thank the [NextTransformer](https://github.com/Interactive-Active-AI/NextTransformer), [SWE-PreTrain](https://github.com/wenhaochai/swe-pretrain), [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt), and [NanoGPT Slowrun](https://github.com/qlabs-eng/slowrun) communities for building open, auditable LLM pretraining benchmarks, as well as the authors of Hyper-Connections, mHC, Attention Residuals, SimpleHC, MSAR, Canon layers, and Hydra whose work inspired and contextualized this study.
