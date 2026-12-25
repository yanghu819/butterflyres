# Clean-CLB MoE `v9 / v10 (Dual-Simplex)` WIP Research Notes

> **Status**: Audited by cold-context mathematical review & syntax-checked; **pending GPU Gate 0 CUDA parity + 2k-step `d768-240tpp` benchmarks** before merging into `main`.

## 1. Official `d768-240tpp` Iteration Log (`strided-128`, Marin `MuonH`, Zero Core Edits)

| Method (`d768-240tpp`, `expert_width=384`) | `@500` | `@1000` | `@1500` | `@2000` | `@2500` | `@5000` | `gn` (1.5k–2k) | `imb` | `tok/s` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`#1 MoRE`** (official target, final `0.76112`, CORE `0.3103`) | `1.76700` | `1.27133` | `1.14524` | `1.07791` | `1.05170` | `0.97268` | — | — | `505k` | Open-loop `MuonH` `P` + `G=64` groups |
| `#2 iHC` (final `0.76204`, CORE `0.2920`) | `1.77022` | `1.27017` | `1.14460` | — | — | — | `0.334` | `2.59` | `605k` | Same-sampler smoke |
| `v6` (`b120c64`, 19 opts, `feat16 + W_geo + W_phi`) | `1.75762` | `1.26719` | `1.14387` | `1.07909` | `1.05360` | `0.97677` | `0.432 (mx 1.19)` | `2.98` | `611k` | `CORE@12726=0.1842` (> iHC/mHC/SimpleHC), but `RMSNorm(u)` gauge drift collapsed `dr=-3.07 -> u=0.007 -> w=0.07` |
| `v7c` (`_zero_sum_ball` on write+read, `P_global`) | `1.76541` | `1.27758` | `1.15379` | `1.08641` | — | — | `0.401` | `2.53` | `569k` | Zero-sum on write blocked 1-stream specialization (`er` collapsed `1.10–1.43`) |
| **`v8a`** (3 eqs, 6 opts, ZERO `feat16/W_geo/W_phi/S_REF`, `rank=22`, `+0.906%`) | **`1.74334`** | **`1.26684`** | **`1.14492`** | **`1.07800`** | — | — | `0.397 (mx 0.53)` | `2.58` | `610k` | Tied `#1 MoRE` at `@2000` & beat `v6` by `-0.0011` with 70% less code; weight autopsy revealed `u_gamma` hitting `1.94` ceiling, `19x` Adam jitter (`||h||=2`), `1/||y||` spike, and coarse `G=12` |

## 2. What Changed in `v9 / v10` (3 Equations, 5–6 Hyperparams, 1 Triton Kernel)

1. **Deleted `u_gamma`, `feat16`, `W_geo`, `W_phi`, `W_u`, `_row_sphere`, `g_sem`, `alpha_rw`, `r_c_glob`, `S_REF`**:
   - Pure Unit-RMS Sphere-Simplex write $w_k = \operatorname{softmax}(u_{w,k}) / \operatorname{RMS}(\operatorname{softmax}(u_{w,k})) \in (0, 2)^4$ ($\operatorname{RMS}(w_k) \equiv 1$, exact depthwise variance conservation $\|X_{l+1}\|^2 = \|X_l\|^2 + \|y_l\|^2$).
2. **State-Relative Scale-Free Closed-Loop `MuonH` Trunk** (`W_x [4D, r], W_y [D, r]` outside `.router.` -> `MuonH` hyperball):
   - $\tilde{y}_{l,g} = y_{l,g} / \sqrt{\|y_{l,g}\|_{\text{rms}}^2 + 0.0625\,\text{sc}_{l,g}^2 + \epsilon}$ (homogeneous degree 0 in `(X, y)`, caps `1/||y||` backward spike at `4/sc`).
   - Damped-jitter hidden state $h_l = \frac{0.65}{\sqrt{r}}\operatorname{LayerNorm}(\operatorname{SiLU}(z_l))$ (`10x` less MSE Adam jitter), `0.25x` effective Adam LR on `b_2` & `r_c`, and unit-Jacobian `SO(4)` (`alpha_rot = 1.0`).
3. **Single-Warp Sub-Group Routing (`sub_groups in {1, 4}`)**:
   - `sub_groups = 4` splits each 64-ch warp into 4 contiguous 16-ch sub-groups (`G_rw = 48` on `d768`, `G_rw = 64` on `d1024`) in registers with zero extra `xh` HBM traffic and `+0.880%` FLOPs (`expert_width = 384/512` intact).
4. **Dual-Simplex Readout (`read_softmax in {0, 1}`)**:
   - `read_softmax = 0` (`v9a / v9b`): zero-sum `sig_rat` readout.
   - `read_softmax = 1` (`v10` Dual-Simplex): pure `softmax(r_c + dr)` (`5.3x` sharper off-stream rejection, `sum(R) === 1` natively, zero `r_c0` at `seed`, 1-line Triton backward `gv_s = du * r_s * (o_s - u)`).
5. **GB300 Systems Alignment**:
   - `max_c = 16` tile cap, `fp32 ctrl / dctrl` (eliminating BF16 controller grad quantization), module-level `USE_TRITON` for `torch.compile(fullgraph=True)`.

## 3. Next 3-Way `2,000-Step` Tournament (`d768-240tpp`)
1. Run Gate 0 CUDA parity: `NEXTT_REPO=. python moe_plugin/verify_cuda_parity.py`
2. Calibrate `d768-240tpp` (`--tokens 16`, verify `expert_width = 384`)
3. Compare at `2,000` steps (`~12 min` each) vs `#1 MoRE (@2000 = 1.07791)`:
   - **`v9a`**: `sub_groups=1, rank=22, read_softmax=0` (`+0.9035% FLOPs`)
   - **`v9b`**: `sub_groups=4, rank=20, read_softmax=0` (`+0.8804% FLOPs`)
   - **`v10` (Dual-Simplex)**: `sub_groups=4, rank=20, read_softmax=1` (`+0.8804% FLOPs`)
4. Confirm winner at `5,000` steps (`@5000 < 0.97268`, widening lead, healthy `gn/imb`) before merging to `main` and launching 53,686-step formal runs.
