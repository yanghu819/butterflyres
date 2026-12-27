# 100% Reproduction & Verification Guide (`clean_clb` & `butterfly_res`)

This document gives every command, cryptographic fingerprint, and public download path required to independently verify or reproduce both:
- **`Clean-CLB` (`clean_clb/`)** — our next-generation Zero-`x0`, Pure Rational Closed-Loop Butterfly Residual (`23L / FFN 5888`, `+0.8355%` FLOPs, **audited `#1` 49.152B formal run**: `0.652031` final BPB, `0.654836` periodic val@46,875, `36.68%` CORE-22, `max_grad_norm(500+) = 0.4961`, `344k tok/s`, `66.4 GB` VRAM), and
- **`ButterflyRes` (`butterfly_res/`)** — our frozen, audited `#1` NextTransformer PR #128 49.152B formal run (`0.652595` final BPB, `36.76%` CORE-22).

---

## 0. Quick Reproduction of `Clean-CLB` (Next-Gen Flagship)

### Cryptographic Fingerprints (`nextt-reference-50b-v1`, `PyTorch 2.9.1+cu128`, `Triton 3.5.1`)

**A. Frozen Audited 49.152B Formal Snapshot (Merged Upstream in [`Interactive-Active-AI/NextTransformer#137`](https://github.com/Interactive-Active-AI/NextTransformer/pull/137), commit `b86a2fc`):**

| Field | Exact Value |
|---|---|
| `protocol_hash` | `f8cd1b56fe75a6cf1fcc76aaa9ddd15c0ed054268071b67739a677476fd291dc` |
| `model_hash` | `ddc7f90ac183099d8bb8c053e16424afc25620db29ef6a9d59bf553c66cc249e` |
| `method_source_hash` | `f632a58fe08e11586ea1c9b2382e5d335c672103ce3e615a36033ef9f84dcf91` |
| `science_hash` | `526665f29884790a864af16385b25ede583334737f923c96a66a270a12920eff` |
| Frozen PR #137 `clean_clb/__init__.py` SHA-256 | `c2c48ae3973a91f2a6a92fe8f59c03a6e8b42c0b9ccb4db5979d426e5ce6d451` |
| Frozen PR #137 `clean_clb/kernels_s4.py` SHA-256 | `b6ec3279d8d275928c2e5d34e2e7bbb396aad4bc5287233881901ead7f24713c` |
| Frozen PR #137 `clean_clb/kernels_s8.py` SHA-256 | `d0502f745eb4d5c8133d3f17be5555e03dc83debfe6ac9eaf5a5813af7db8cbe` |
| `clean_clb/method.json` SHA-256 | `6ea803cf58190ee25057d342b6ecfc9aa302b96548f4c146cdd4c1869b92dd79` |
| `clean_clb/config.json` SHA-256 | `42d41eea62eae1420a707c980c097586ace7931d0866fbd1aa406946efe4d39e` |
| Official Cost Audit | `4.711437 GFLOPs/tok` (`+0.8355% <= +1.0%`), `unknown = {}`, `admit_config` PASSED |
| Official Cumulative Audit (`audit_run`) | `ok: true`, `problems: []`, `final_status: "matched"`, `budget_anomalies: 0` ([`audit_clean_clb.json`](results/clean_clb_49b_formal/audit_clean_clb.json)) |
| Final `checkpoint_00046875/model.pt` SHA-256 | `08bcf1ba9f468cc2741fd34ba70dd30e65e7e78ea0940abff0319fa5245d5386` (ModelScope commit `2abb8815`) |

**B. Current `clean_clb/` (`v2.1`, adds `S=2`, `save_x_in`, `block_stride`, `upcycle_init`, `wrappers.py` & `torch.compile(fullgraph=True)` `custom_op`s):**

| File in `butterflyres/clean_clb/` | Exact SHA-256 |
|---|---|
| `clean_clb/__init__.py` | `5e41f799db19fffcb03167420e5022bc49b4b6048974839c97f100541e41c584` |
| `clean_clb/wrappers.py` | `28c303ad24e50041f4b8f4ef1b545185c9f3da7f597a43935a870fbbfa2c01c4` |
| `clean_clb/kernels_s2.py` | `f9a57d830c344dedf5786cd30ca304613bb6d5308727563f6a766e453fe988a1` |
| `clean_clb/kernels_s4.py` | `f13f319f068820b2b637a788798e463786320b081fbb795151f53196c30c418b` |
| `clean_clb/kernels_s8.py` | `436a898097eeb8d3ae22779df16f4ea91f4c21f4573a27d55474ba908440a2bf` |
| `clean_clb/method.json` | `6ea803cf58190ee25057d342b6ecfc9aa302b96548f4c146cdd4c1869b92dd79` |
| `clean_clb/config.json` | `42d41eea62eae1420a707c980c097586ace7931d0866fbd1aa406946efe4d39e` |

*(To verify the exact bit-for-bit frozen `method_source_hash` `f632a58f…` of the audited 49.152B run, check out upstream `Interactive-Active-AI/NextTransformer@main` (`>= b86a2fc`), which already contains the merged PR #137 snapshot. If overlaying the newer `v2.1` `clean_clb/` files onto `NextTransformer` for a new `--formal` run, re-run `python -m nexttransformer.protocol.calibrate --method clean_clb` so the cost record matches the updated `method_source_hash` — `v2.1` audits cleanly with `unknown = {}` at `4.711166 GFLOPs/tok`, `+0.8297%`.)*

### Install, Calibrate, Test & Train `Clean-CLB` on Official NextTransformer (`main @ a0fceef`)

```bash
# 1. Drop clean_clb into upstream NextTransformer (zero core edits!)
cp -R clean_clb /path/to/NextTransformer/nexttransformer/methods/clean_clb
cp tests/test_clean_clb.py /path/to/NextTransformer/tests/test_clean_clb.py
cp clean_clb/config.json /path/to/NextTransformer/configs/residual/clean_clb.json
cp -R calibration/clean_clb-2026-12-22 /path/to/NextTransformer/evidence/costs/clean_clb-2026-12-22

# 2. Run CPU CI (103 passed, 18 skipped) + 18-case CUDA 6-Gate Triton parity
cd /path/to/NextTransformer
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_clean_clb.py tests/test_configs.py tests/test_plugins.py
CUDA_VISIBLE_DEVICES=0 python tests/test_clean_clb.py   # -> ALL_18_CLEAN_CLB_FINAL_6GATE_CHECKS_PASSED

# 3. Launch official 49.152B --formal run (8x H200: ~344k tok/s, 66.4 GB VRAM, ~42h)
CLB_TRITON=1 BF_DIAG=0 torchrun --standalone --nproc_per_node=8 \
  -m nexttransformer.train \
  --config configs/residual/clean_clb.json \
  --site-config site.local.json \
  --micro-batch 8 --eval-batch 8 --speedups exact \
  --log-every 10 --rolling-every 1000 --rolling-keep 2 \
  --output /path/to/output/clean_clb_formal_49b \
  --formal --resume auto
```

### Public ModelScope Checkpoints & 48-Run Ablation Suite (`torushy/butterflyres`)

```bash
# Download 48-run Paper Tables 1–4 & Zero-x0 ablation raw metrics (commit e6318d57)
modelscope download --model torushy/butterflyres \
  --include "experiments/clean_clb_ablations/*" --local_dir ./clean_clb_artifacts

# Download final audited 49.152B checkpoint_00046875 + full meta (commit 2abb8815; milestones: 8k/16k/24k/32k/40k)
modelscope download --model torushy/butterflyres \
  --include "runs/clean_clb_formal_49b/meta/*" \
  --include "runs/clean_clb_formal_49b/checkpoint_00046875/model.pt" \
  --include "runs/clean_clb_formal_49b/checkpoint_00046875/complete.json" \
  --local_dir ./clean_clb_artifacts
```

---

## 1. Frozen `#1` PR #128 (`butterfly_res`) Software Stack & Cryptographic Fingerprints

- **Framework & Hardware Software**: `PyTorch 2.9.1+cu128`, `CUDA 12.8`, `NCCL 2.27.5`, `Triton 3.5.1`, BF16, SDPA attention, `--speedups exact`.
- **Protocol & Artifact Fingerprints**:

| Field | Exact Value |
|---|---|
| `protocol` | `nextt-reference-50b-v1` |
| `protocol_hash` | `f8cd1b56fe75a6cf1fcc76aaa9ddd15c0ed054268071b67739a677476fd291dc` |
| `tokenizer_sha256` | `06258dc0044b6198c6fa8ba75c5b3bbaeaeab44f4804b464d9ce5f5e3797ec54` |
| `data_manifest_sha256` | `1c4ea657b12ac04db6015e5b780768a42a0cc253d611f60058e93e44d762943a` |
| `model_hash` | `c94adb9500722409efae3259844ab177a4ab9cc2062479969f246165fcefad21` |
| `science_hash` | `526665f29884790a864af16385b25ede583334737f923c96a66a270a12920eff` |
| `code_snapshot` (frozen fork commit) | `5dcdbe9823cb50d06324a9fcb923aa2f7686f1d4` |
| `butterfly_res/__init__.py` SHA-256 | `3d11e248625184dfb7a0b925071ffaf5464f967c192f8d85840c92653bd9059b` |
| `butterfly_res/kernels.py` SHA-256 | `935e03d6b2500ec8500fd2904fc535270e50ffd384c6a771e89019bf465a3c0c` |
| `butterfly_res/method.json` SHA-256 | `03e30993206979f46a6ed184cb1c73fbb4f52e6e1b92f59ef7c2c1d4b0ae8d72` |
| `configs/residual/butterfly_res.json` SHA-256 | `6bee23415bfdb364494391974a6c546365a73226d0f347ab1e5105c3cb35368b` |
| `checkpoint_00046875/model.pt` SHA-256 | `e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca` |

---

## 2. Public Checkpoint & Full Log Downloads (ModelScope, No Login Required)

All formal checkpoints (12 full resumable snapshots at steps `8k, 10k, 13k, 16k, 20k, 24k, 27.5k, 32k, 36.5k, 40k, 43k, 46875`) and complete run metadata (`metrics.jsonl`, `provenance.json`, `run_status.json`, `bpb_final.json`, `core_final.json`, all 189 `val_*.json`, all 6 `core_*.json`, and raw `butterfly_res_formal.log`) are publicly hosted on ModelScope:

- **Repository**: `https://modelscope.cn/models/torushy/butterflyres` (`Visibility: public`, commit `58ef70b756504d3e89a7d03480bb54926c5663a8`)
- **Final checkpoint directory**: `runs/butterfly_res_49b_formal/checkpoint_00046875/` (`model.pt`, `rank_0000.pt`..`rank_0007.pt`, `complete.json`)
- **Run logs & audit metadata**: `runs/butterfly_res_49b_formal/meta/`

### Download via ModelScope CLI

```bash
pip install modelscope

# Download run metadata + logs (~6 MB)
modelscope download --model torushy/butterflyres \
  --include "runs/butterfly_res_49b_formal/meta/*" \
  --local_dir ./butterfly_res_artifacts

# Download final checkpoint weights only (~4.1 GB) or full 8-rank resumable state (~12 GB)
modelscope download --model torushy/butterflyres \
  --include "runs/butterfly_res_49b_formal/checkpoint_00046875/model.pt" \
  --include "runs/butterfly_res_49b_formal/checkpoint_00046875/complete.json" \
  --local_dir ./butterfly_res_artifacts

# Verify SHA-256 of final weights
sha256sum ./butterfly_res_artifacts/runs/butterfly_res_49b_formal/checkpoint_00046875/model.pt
# Expected: e7f2592418d5f9524d95b51a944cf4ca3e01821242ab997c98f38547f92a06ca
```

### Direct HTTP Download Examples (No SDK Required)

```bash
BASE="https://modelscope.cn/models/torushy/butterflyres/resolve/master/runs/butterfly_res_49b_formal"
curl -LO "$BASE/checkpoint_00046875/complete.json"
curl -LO "$BASE/checkpoint_00046875/model.pt"
curl -LO "$BASE/meta/run_status.json"
curl -LO "$BASE/meta/provenance.json"
curl -LO "$BASE/meta/metrics.jsonl"
curl -LO "$BASE/meta/bpb_final.json"
curl -LO "$BASE/meta/core_final.json"
curl -LO "$BASE/meta/butterfly_res_formal.log"
```

---

## 3. Independently Re-Run the Official Audit (`audit_run` & `export_run`)

```bash
git clone -b butterfly-res https://github.com/yanghu819/NextTransformer.git
cd NextTransformer
uv sync --frozen --extra cpu

# Reconstruct the flat run directory layout expected by audit_run
mkdir -p ./repro_run_dir/checkpoint_00046875
cp ../butterfly_res_artifacts/runs/butterfly_res_49b_formal/meta/* ./repro_run_dir/
cp ../butterfly_res_artifacts/runs/butterfly_res_49b_formal/checkpoint_00046875/* ./repro_run_dir/checkpoint_00046875/

# Run official read-only cumulative audit (must report ok: true, problems: [])
CUDA_VISIBLE_DEVICES="" uv run python -m nexttransformer.audit_run \
  ./repro_run_dir --method butterfly_res --out /tmp/repro_audit.json

# Verify export & generated tables
CUDA_VISIBLE_DEVICES="" uv run python -m nexttransformer.export_run --check
CUDA_VISIBLE_DEVICES="" uv run python docs/scripts/generate.py --check
CUDA_VISIBLE_DEVICES="" uv run python -m nexttransformer.protocol.fingerprint
```

---

## 4. Run All Unit, Causality, Cost-Ledger, and CUDA Triton Parity Tests

```bash
# Full upstream fast CPU suite (includes SO(8) orthogonality, independent scalar-loop oracle,
# causality, optimizer routing, checkpoint roundtrip, cost-ledger coverage, public-content scan)
CUDA_VISIBLE_DEVICES="" NANOCHAT_DTYPE=float32 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  uv run python -m pytest -q -n auto

# CUDA Triton-vs-PyTorch forward & backward gradient parity (requires 1 CUDA GPU with Triton)
uv run python -m pytest -q tests/test_butterfly_res.py tests/test_butterfly_res_cuda.py
```

---

## 5. Reproduce the 49.152B `--formal` Run From Scratch

1. Prepare the pinned ClimbMix dataset (`karpathy/climbmix-400b-shuffle`, revision `915333b4f8b8684f39aeaafea600fea6f43fb703`, 6,543 shards), official 32K tokenizer, and CORE-22 evaluation bundle following NextTransformer's `docs/getting-started/data/`.
2. Launch on 1 node × 8 GPUs (registered layout: `world=8, micro=8, accumulation=8` → `1,048,576` tokens/update):

```bash
torchrun --standalone --nnodes 1 --nproc-per-node 8 \
  -m nexttransformer.train \
  --config configs/residual/butterfly_res.json \
  --site-config site.local.json \
  --output /path/to/output/butterfly_res_formal \
  --micro-batch 8 \
  --eval-batch 8 \
  --speedups exact \
  --formal \
  --resume auto \
  --rolling-every 500 \
  --rolling-keep 2 \
  --log-every 10
```

Expected steady-state throughput on 8× 141 GB Hopper GPUs: `~3.68 s/step` (`~285k tok/s`, peak `~73.4 GB` VRAM, ~51.5 h training + ~3.5 h evaluations).
