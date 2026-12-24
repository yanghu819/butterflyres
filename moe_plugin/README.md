# `Clean-CLB` Official NextTransformer MoE Track Plugin (`v6`)

Drop-in plugin for the official [NextTransformer MoE track](https://github.com/Interactive-Active-AI/NextTransformer) (`moe/PROTOCOL.md`, Dolma3 HQ, Marin `MuonH` optimizer) with **zero edits to `moe/optim.py`, `moe/model.py`, or any shared core file**.

## Highlights

- **Zero `moe/optim.py` Edits**: All Clean-CLB parameters live under `.router.*`, routing automatically to Marin pure Adam (`wd = 0`, `eps = 1.23e-15`), while encoders (`W_u, W_y, W_phi, W_x`) use row-RMS sphere projection so their effective norms stay strictly constant forever.
- **Unified Pure-Rational 65k-Step Bounded Geometry** ($\phi_c(x) = \frac{c x}{\sqrt{c^2 + \|x\|^2}}$):
  - Lossless Cayley $\mathrm{SO}(4)$ isometry ($\det = +1$) with adiabatic angle cap $t_k = \frac{1}{2}\phi_1(0.25\,u_{t,k}) \implies \cos\theta_k > 0.60 > 0$ forever;
  - Bounded pure-rational write $w = 1 + \phi_1(u_w) \in (0, 2)$ and coupled multi-scale readout $R = \frac{1}{2}(1 + \phi_1(v_0 + r_c + dr)) \in (0, 1)$;
  - Fisher-orthogonal multi-scale controller (`Global G=1 + zero-mean Group G + zero-mean Channel`) with bounded gain $\phi_{1.5}(g_{\text{sem}})$ and Euclidean rational weight balls $\phi_{3.0}(W_2), \phi_{3.0}(W_{\text{geo}})$ — zero $O(t^2)$ drift under `wd = 0`;
  - Dual-branch closed-loop encoder: `h_sem` (`rank_h = 32` on `u_bar, y_bar, phi_16`) + direct 4-stream `h_x` (`rank_x = 8` on already-unit-RMS `X_hat`, zero extra 4D RMSNorm HBM pass!).
- **Calibrated & Admitted (Full `expert_width` Preserved)**:
  - `d768-240tpp`: `9.454556e8 FLOPs/token` (**`+0.9148%`**, `expert_width = 384` untouched), `[PASS] moe-conservation-v1`
  - `d1024-240tpp`: `1.710271e9 FLOPs/token` (**`+0.9273%`**, `expert_width = 512` untouched), `[PASS] moe-conservation-v1`
- **Official Same-Node 8×H200 `moe.throughput` (`d768-240tpp`, `micro-batch 8`)**:
  - `baseline`: `766,722 tok/s` (`1.000×`, `59.33 GiB`)
  - **`clean_clb v6`**: **`605,670 tok/s` (`0.790×`, `67.92 GiB`)** — **faster than `iHC` (`604,503`, `0.788×`) and `+19.8%` faster / `-4.22 GiB` leaner than `#1 MoRE` (`505,506`, `0.659×`, `72.14 GiB`)**!

## Drop-In Installation & Reproduction

```bash
# 1. Copy plugin into your NextTransformer checkout (zero core edits)
cp -r moe_plugin/clean_clb /path/to/NextTransformer/moe/methods/clean_clb
cd /path/to/NextTransformer

# 2. Calibrate & verify moe-conservation-v1 preflight
python -m moe.compute calibrate --method clean_clb --track d768-240tpp --track d1024-240tpp --tokens 16
python -m nexttransformer.checks.preflight --config moe/configs/d768-240tpp/clean_clb.json --control-flow
python -m nexttransformer.checks.preflight --config moe/configs/d1024-240tpp/clean_clb.json --control-flow

# 3. Verify 16/16 Triton primitive + 2L full-MoE CUDA parity
NEXTT_REPO=. python /path/to/butterflyres/moe_plugin/verify_cuda_parity.py

# 4. Official same-node throughput & training
torchrun --nproc_per_node=8 -m moe.throughput --track d768-240tpp \
  --methods baseline,clean_clb,ihc,more --resources <MOE_RESOURCES> --micro-batch 8
torchrun --nproc_per_node=8 -m moe.train \
  --config moe/configs/d768-240tpp/clean_clb.json \
  --resources <MOE_RESOURCES> --output <RUN_DIR> --micro-batch 8
```

*(Note: on PyTorch 2.9 CUDA, upstream `moe/policy.py:verify_moe_control_flow_parity` currently invokes `ControlFlowAuditMode` without `model_lib.eager_attention()`, which raises `NotImplementedError` on `flex_attention` for all methods when `--formal` is passed; running `preflight --control-flow` on CPU + full `moe.train` with the admitted config executes the identical 53,686-update schedule, all 4 MoE-CORE milestones, and final 15-task evaluation.)*
