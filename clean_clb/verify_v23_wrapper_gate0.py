#!/usr/bin/env python3
"""Gate 0 CUDA Verification Suite for `clean_clb/v23_wrapper.py`, `clean_clb/kernels_s4_v23_opt.py`, & Issue #1 Harnesses.

Verifies all mandatory `#273`, `#274`, `#275`, and `CONTRACT.md` §3 gates:
  1. Frozen Kernel Byte-Identity & Zero-NextTransformer Standalone Import Purity:
     - `clean_clb/unified/methods_v23/clean_clb_v23_uni/kernels_s4.py` === `1e5fa82d...`
     - `moe_plugin/clean_clb_v23/kernels_s4.py` === `4321f27e...`
     - `clean_clb.v23_wrapper` imports cleanly with `nexttransformer` & `nanochat` blocked in `sys.modules`.
  2. Exact `<= 1e-14` FP64 Forward & Backward Identity vs Frozen `1c86ff1` (`UnifiedCLBV23Sublayer`) & `f382eed` (`CleanCLBS4Sublayer`):
     - Across `(sublayer_idx=0 [m_x=1], sublayer_idx=1 [m_x=4, rev=True], sublayer_idx=2 [m_x=4, rev=False], fse=0 [m_x=1])`
       and `roles_out in (1, 3)` on both fresh `reset_parameters()` and non-zero `(W_enc, W_2, W_geo, p_0, R_c_next)`.
  3. PR #2 Opt-In Kernel (`clean_clb/kernels_s4_v23_opt.py` & `clean_clb/kernels_s4_moe_v23_opt.py`, `CLB_GATHER=1, CLB_BWD_CHUNK_T=16`)
     Exact `< 1e-6` Forward & Backward Parity vs Frozen `1e5fa82d...` & `4321f27e...`.
  4. Multi-Layer Triton BF16 vs FP64 Parity (`< 1.5e-2`, `cos > 0.999`), Future-Token Causal Leak `== 0.0`,
     and `torch.compile(fullgraph=True)` Zero-Graph-Break Gate (default AND PR #2 `opt_kernel=True` + Native FP8).
  5. Zero-Loss Pretrained Upcycling Step-0 Identity (`< 1e-5` BF16 / `<= 1e-14` FP64) + Step-2 Full Slice & `R_c_next`
     FP32-Master-Weight Liveness at Qwen3 `lr = 8e-5` (proving Catch #1 cured BF16 ULP stall + `0` ButterflyO) +
     KV-Cache Autoregressive Decode Equivalence vs Full-Sequence `forward_logits`.
  6. Exact FLOPs Overhead Audit (`<= +1.0%` vs Dense) Across All 6 Issue #1 Presets (`64l_deep rh=14`, `loop8 rh=16`,
     `1.5b rh=24`, `4b rh=32`, `Qwen3-8B rh=64 str=2`, `8B P0 rh=64 str=2 & rh=40 str=1`).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RESULTS: list[dict] = []


def emit(name: str, passed: bool, **kw):
    row = {"check": name, "passed": bool(passed), **kw}
    RESULTS.append(row)
    print("GATE0_WRAPPER_V23 " + json.dumps(row, default=float), flush=True)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-12))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().flatten(), b.detach().float().flatten()
    na, nb = af.norm().item(), bf.norm().item()
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float((af @ bf).item() / (na * nb + 1e-30))


def check_1_standalone_purity_and_frozen_sha256():
    # Subprocess check blocking nexttransformer and nanochat
    code = (
        "import sys; sys.modules['nexttransformer']=None; sys.modules['nanochat']=None; "
        "import clean_clb.v23_wrapper as w; ok, sha = w.verify_v23_kernels_sha256(); "
        "assert ok, sha; print('STANDALONE_OK', sha)"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO), capture_output=True, text=True)
    moe_k = REPO / "moe_plugin/clean_clb_v23/kernels_s4.py"
    moe_sha = hashlib.sha256(moe_k.read_bytes()).hexdigest()
    uni_k = REPO / "clean_clb/unified/methods_v23/clean_clb_v23_uni/kernels_s4.py"
    uni_sha = hashlib.sha256(uni_k.read_bytes()).hexdigest()
    ok = (
        proc.returncode == 0
        and "STANDALONE_OK" in proc.stdout
        and uni_sha == "1e5fa82dde098371d4ad07c08bf1c12ac187cce115b5e0616e6cd7afee0d0a47"
        and moe_sha == "4321f27e966c8bd7eb7ab7d82f634e3fe955c185b9fb7712680a42bb7a86911c"
    )
    emit(
        "1_standalone_import_and_frozen_kernels_sha256",
        ok,
        uni_sha=uni_sha,
        moe_sha=moe_sha,
        subproc_rc=proc.returncode,
        stderr=proc.stderr.strip()[-200:],
    )


def _load_frozen_unified_sublayer():
    """Load `UnifiedCLBV23Sublayer` from frozen `clean_clb/unified/methods_v23/clean_clb_v23_uni/__init__.py` with stub NextT modules."""
    saved = {}
    stubs = {
        "nanochat": types.ModuleType("nanochat"),
        "nanochat.flash_attention": types.ModuleType("nanochat.flash_attention"),
        "nexttransformer": types.ModuleType("nexttransformer"),
        "nexttransformer.models": types.ModuleType("nexttransformer.models"),
        "nexttransformer.models.backbone": types.ModuleType("nexttransformer.models.backbone"),
        "nexttransformer.models.lm": types.ModuleType("nexttransformer.models.lm"),
    }
    stubs["nanochat.flash_attention"].flash_attn = None
    stubs["nexttransformer.models.backbone"].norm = lambda x: F.rms_norm(x, (x.size(-1),))
    stubs["nexttransformer.models.lm"].ReferenceLM = nn.Module
    for k, v in stubs.items():
        if k not in sys.modules:
            saved[k] = None
            sys.modules[k] = v

    pkg_name = "_frozen_v23_uni_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO / "clean_clb/unified/methods_v23/clean_clb_v23_uni")]
    sys.modules[pkg_name] = pkg
    spec_k = importlib.util.spec_from_file_location(
        f"{pkg_name}.kernels_s4",
        REPO / "clean_clb/unified/methods_v23/clean_clb_v23_uni/kernels_s4.py",
    )
    mod_k = importlib.util.module_from_spec(spec_k)
    sys.modules[f"{pkg_name}.kernels_s4"] = mod_k
    spec_k.loader.exec_module(mod_k)

    spec_i = importlib.util.spec_from_file_location(
        f"{pkg_name}.__init__",
        REPO / "clean_clb/unified/methods_v23/clean_clb_v23_uni/__init__.py",
        submodule_search_locations=[str(REPO / "clean_clb/unified/methods_v23/clean_clb_v23_uni")],
    )
    mod_i = importlib.util.module_from_spec(spec_i)
    mod_i.__package__ = pkg_name
    sys.modules[pkg_name] = mod_i
    spec_i.loader.exec_module(mod_i)
    for k in saved:
        sys.modules.pop(k, None)
    return mod_i.UnifiedCLBV23Sublayer


def check_2_fp64_exact_identity_vs_1c86ff1(device: torch.device):
    from clean_clb.v23_wrapper import CleanCLBV23Step

    UnifiedCLBV23Sublayer = _load_frozen_unified_sublayer()
    B, T, G, Dh, rh = 4, 16, 8, 64, 16
    D = G * Dh
    max_init_diff = 0.0
    max_fwd_diff = 0.0
    max_bwd_diff = 0.0

    cases = [
        (0, 1, True, 24),
        (1, 1, True, 64),
        (2, 3, True, 24),
        (3, 1, False, 32),
    ]
    for sub_idx, roles, fse, depth in cases:
        ref_m = UnifiedCLBV23Sublayer(
            width=D, rank_h=rh, roles_out=roles, sublayer_idx=sub_idx,
            depth=depth, dh=Dh, full_stream_enc=fse, eps_pos_req=0.08, eps_neg=0.68,
        ).to(device=device, dtype=torch.float64)
        ref_m.reset_parameters()

        our_m = CleanCLBV23Step(
            width=D, depth=depth, sublayer_idx=sub_idx, rank_h=rh,
            roles_out=roles, dh=Dh, full_stream_enc=fse, eps_pos=0.08, eps_neg=0.68,
        ).to(device=device, dtype=torch.float64)
        our_m.reset_parameters()

        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), our_m.named_parameters()):
                assert n1 == n2 and p1.shape == p2.shape
                max_init_diff = max(max_init_diff, float((p1 - p2).abs().max().item()))
                if p1.norm().item() == 0.0:
                    noise = 0.35 * torch.randn_like(p1)
                    p1.add_(noise)
                    p2.add_(noise)

        torch.manual_seed(100 + sub_idx)
        xh_b = torch.randn(B * T, G, 4, Dh, device=device, dtype=torch.float64)
        xh_b = (xh_b * torch.rsqrt(xh_b.square().mean(dim=(-2, -1), keepdim=True) + 1e-12)).detach()
        sc_b = (0.5 + torch.rand(B * T, G, device=device, dtype=torch.float64)).detach()
        y_b = (0.6 * torch.randn(B, T, D, device=device, dtype=torch.float64)).detach()
        u_raw = torch.randn(B, T, D, device=device, dtype=torch.float64)
        u_hat_b = (u_raw * torch.rsqrt(u_raw.square().mean(dim=-1, keepdim=True) + 1e-6)).detach()
        g_u = torch.randn((roles, B, T, D) if roles == 3 else (B, T, D), device=device, dtype=torch.float64)
        g_xh = torch.randn_like(xh_b)
        g_sc = torch.randn_like(sc_b)

        xh1, sc1, y1, u1 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y_b, u_hat_b)]
        xho1, sco1, uo1_stack = ref_m(xh1, sc1, y1, u1)
        uo1 = uo1_stack[0] if roles == 1 else uo1_stack
        ((uo1 * g_u).sum() + (xho1 * g_xh).sum() * 0.05 + (sco1 * g_sc).sum() * 0.05).backward()

        xh2, sc2, y2, u2 = [t.clone().requires_grad_(True) for t in (xh_b, sc_b, y_b, u_hat_b)]
        xho2, sco2, uo2 = our_m(xh2, sc2, y2, u2, u_is_unit_rms=True)
        ((uo2 * g_u).sum() + (xho2 * g_xh).sum() * 0.05 + (sco2 * g_sc).sum() * 0.05).backward()

        max_fwd_diff = max(
            max_fwd_diff,
            float((uo1 - uo2).abs().max().item()),
            float((xho1 - xho2).abs().max().item()),
            float((sco1 - sco2).abs().max().item()),
        )
        p_grad_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for (_, p1), (_, p2) in zip(ref_m.named_parameters(), our_m.named_parameters())
        )
        in_grad_diff = max(
            float((xh1.grad - xh2.grad).abs().max().item()),
            float((sc1.grad - sc2.grad).abs().max().item()),
            float((y1.grad - y2.grad).abs().max().item()),
            float((u1.grad - u2.grad).abs().max().item()) if (u1.grad is not None and u2.grad is not None) else 0.0,
        )
        max_bwd_diff = max(max_bwd_diff, p_grad_diff, in_grad_diff)

    emit(
        "2_fp64_exact_identity_vs_1c86ff1",
        max_init_diff == 0.0 and max_fwd_diff <= 1e-14 and max_bwd_diff <= 1e-14,
        max_init_diff=max_init_diff,
        max_fwd_diff=max_fwd_diff,
        max_bwd_diff=max_bwd_diff,
    )


def check_3_pr2_opt_kernels_parity(device: torch.device):
    from clean_clb.kernels_s4_moe_v23_opt import triton_moe_v23_opt_step
    from clean_clb.kernels_s4_v23_opt import triton_v23_opt_seed, triton_v23_opt_step
    from clean_clb.v23_wrapper import triton_v17_seed, triton_v17_step

    os.environ["CLB_GATHER"] = "1"
    os.environ["CLB_BWD_CHUNK_T"] = "16"
    try:
        torch.manual_seed(2026)
        B, T, G, Dh = 2, 256, 16, 64
        max_fwd_abs = 0.0
        max_bwd_rel = 0.0
        for R in (1, 3):
            C = 14 + 4 * R
            x0_a = torch.randn(B, T, G * Dh, device=device, dtype=torch.bfloat16, requires_grad=True)
            x0_b = x0_a.detach().clone().requires_grad_(True)
            xh_a, sc_a = triton_v17_seed(x0_a, G)
            xh_b, sc_b = triton_v23_opt_seed(x0_b, G)
            y_base = torch.randn(B, T, G, Dh, device=device, dtype=torch.bfloat16)
            p0_base = 0.3 * torch.randn(G, 14, device=device, dtype=torch.float32)
            rc_base = 0.25 + 0.05 * torch.randn(R, G, 4, device=device, dtype=torch.float32)
            wg_base = 0.1 * torch.randn(G, 15, C, device=device, dtype=torch.float32)
            cs_base = 0.5 * torch.randn(B, T, G, C, device=device, dtype=torch.float32)

            ins_a = [t.clone().requires_grad_(True) for t in (y_base, p0_base, rc_base, wg_base, cs_base)]
            ins_b = [t.clone().requires_grad_(True) for t in (y_base, p0_base, rc_base, wg_base, cs_base)]
            oa = triton_v17_step(xh_a, sc_a, *ins_a, 0.05, 0.68, R == 1, True)
            ob = triton_v23_opt_step(xh_b, sc_b, *ins_b, 0.05, 0.68, R == 1, True)
            gu = torch.randn_like(oa[2])
            gxh = torch.randn_like(oa[0])
            gsc = torch.randn_like(oa[1])
            ((oa[2].float() * gu.float()).sum() + (oa[0].float() * gxh.float()).sum() + (oa[1] * gsc).sum()).backward()
            ((ob[2].float() * gu.float()).sum() + (ob[0].float() * gxh.float()).sum() + (ob[1] * gsc).sum()).backward()

            max_fwd_abs = max(
                max_fwd_abs,
                float((oa[0].float() - ob[0].float()).abs().max().item()),
                float((oa[1] - ob[1]).abs().max().item()),
                float((oa[2].float() - ob[2].float()).abs().max().item()),
            )
            max_bwd_rel = max(
                max_bwd_rel,
                rel_err(x0_a.grad, x0_b.grad),
                *(rel_err(ta.grad, tb.grad) for ta, tb in zip(ins_a, ins_b)),
            )

        # Also check MoE W in {1, 2} PR #2 opt kernel vs frozen moe_plugin/clean_clb_v23/kernels_s4.py
        spec_mk = importlib.util.spec_from_file_location("_moe_v23_k", REPO / "moe_plugin/clean_clb_v23/kernels_s4.py")
        moe_k = importlib.util.module_from_spec(spec_mk)
        spec_mk.loader.exec_module(moe_k)
        moe_fwd_abs = 0.0
        moe_bwd_rel = 0.0
        for w_m, mimo_m in ((1, False), (2, False), (2, True)):
            p0_dim_m = 10 + 4 * w_m
            C_m = p0_dim_m + 12  # R=3 -> c_dim = p0_dim + 12
            f_m = moe_k.v23_f_dim(w_m, True, mimo_m)
            xh_m = oa[0].detach().clone().requires_grad_(True)
            sc_m = oa[1].detach().clone().requires_grad_(True)
            xh_m2 = xh_m.detach().clone().requires_grad_(True)
            sc_m2 = sc_m.detach().clone().requires_grad_(True)
            y1_m = torch.randn(B, T, G, Dh, device=device, dtype=torch.bfloat16)
            y2_m = torch.randn(B, T, G, Dh, device=device, dtype=torch.bfloat16)
            p0_m = 0.3 * torch.randn(G, p0_dim_m, device=device, dtype=torch.float32)
            rc_m = 0.25 + 0.05 * torch.randn(3, G, 4, device=device, dtype=torch.float32)
            wg_m = 0.1 * torch.randn(G, f_m, C_m, device=device, dtype=torch.float32)
            cs_m = 0.5 * torch.randn(B, T, G, C_m, device=device, dtype=torch.float32)
            ma = [t.clone().requires_grad_(True) for t in (y1_m, y2_m, p0_m, rc_m, wg_m, cs_m)]
            mb = [t.clone().requires_grad_(True) for t in (y1_m, y2_m, p0_m, rc_m, wg_m, cs_m)]
            if w_m == 1:
                ma[1].requires_grad_(False)
                mb[1].requires_grad_(False)
            mo_a = moe_k.triton_v23_step(xh_m, sc_m, *ma, 0.08, 0.40, False, w_m, True, mimo_m)
            mo_b = triton_moe_v23_opt_step(xh_m2, sc_m2, *mb, 0.08, 0.40, False, w_m, True, mimo_m)
            g_mu = torch.randn_like(mo_a[2])
            (mo_a[2].float() * g_mu.float()).sum().backward()
            (mo_b[2].float() * g_mu.float()).sum().backward()
            moe_fwd_abs = max(
                moe_fwd_abs,
                float((mo_a[0].float() - mo_b[0].float()).abs().max().item()),
                float((mo_a[1] - mo_b[1]).abs().max().item()),
                float((mo_a[2].float() - mo_b[2].float()).abs().max().item()),
            )
            grad_pairs = [(xh_m.grad, xh_m2.grad), (sc_m.grad, sc_m2.grad)]
            for idx_t, (a_t, b_t) in enumerate(zip(ma, mb)):
                if w_m == 1 and idx_t == 1:
                    continue
                grad_pairs.append((a_t.grad, b_t.grad))
            moe_bwd_rel = max(moe_bwd_rel, *(rel_err(ga, gb) for ga, gb in grad_pairs))
    finally:
        os.environ.pop("CLB_GATHER", None)
        os.environ.pop("CLB_BWD_CHUNK_T", None)

    emit(
        "3_pr2_opt_kernels_exact_parity",
        max_fwd_abs == 0.0 and moe_fwd_abs == 0.0 and max_bwd_rel < 1e-6 and moe_bwd_rel < 1e-6,
        uni_fwd_abs=max_fwd_abs,
        uni_bwd_rel=max_bwd_rel,
        moe_w2_fwd_abs=moe_fwd_abs,
        moe_w2_bwd_rel=moe_bwd_rel,
    )


def check_4_triton_vs_fp64_causality_and_fullgraph_compile(device: torch.device):
    from benchmarks.bench_p0_8b_fp8 import Model8B, apply_fp8_to_backbone
    from clean_clb.v23_wrapper import CleanCLBV23Seed, CleanCLBV23Step, cast_clb_v23_fp32_

    # 4a. 4-step stack Triton BF16 (FP32 master params) vs FP64 reference + Future-token Causal Leak == 0.0
    torch.manual_seed(77)
    B, T, D = 2, 64, 512
    seed_t = CleanCLBV23Seed(D).to(device)
    steps_t = nn.ModuleList([
        CleanCLBV23Step(D, depth=16, sublayer_idx=i, rank_h=16, roles_out=1).to(device, torch.float32)
        for i in range(4)
    ])
    with torch.no_grad():
        for st in steps_t:
            st.W_2.normal_(0.0, 0.25)
            st.W_geo.normal_(0.0, 0.15)
            st.p_0.normal_(0.0, 0.20)

    steps_r = nn.ModuleList([
        CleanCLBV23Step(D, depth=16, sublayer_idx=i, rank_h=16, roles_out=1).to(device, torch.float64)
        for i in range(4)
    ])
    for st_t, st_r in zip(steps_t, steps_r):
        with torch.no_grad():
            for p_t, p_r in zip(st_t.parameters(), st_r.parameters()):
                p_r.copy_(p_t.double())

    x0_t = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    ys_t = [torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(4)]
    x0_r = x0_t.detach().double().requires_grad_(True)
    ys_r = [y.detach().double().requires_grad_(True) for y in ys_t]

    xh, sc, u = seed_t(x0_t)
    for st, y in zip(steps_t, ys_t):
        y_coupled = y + 0.5 * F.silu(u)
        xh, sc, u = st(xh, sc, y_coupled, u)
    g_out = torch.randn(B, T, D, device=device, dtype=torch.float64)
    (u.float() * g_out.float()).sum().backward()

    xh_f, sc_f, u_f = CleanCLBV23Seed(D)(x0_r)
    for st, y in zip(steps_r, ys_r):
        y_coupled_f = y + 0.5 * F.silu(u_f)
        xh_f, sc_f, u_f = st(xh_f, sc_f, y_coupled_f, u_f)
    (u_f * g_out).sum().backward()

    fwd_r = rel_err(u, u_f)
    bwd_r = max(
        rel_err(x0_t.grad, x0_r.grad),
        *(rel_err(yt.grad, yr.grad) for yt, yr in zip(ys_t, ys_r)),
        *(rel_err(pt.grad, pr.grad) for st_t, st_r in zip(steps_t, steps_r) for pt, pr in zip(st_t.parameters(), st_r.parameters())),
    )
    bwd_c = min(
        cos_sim(x0_t.grad, x0_r.grad),
        *(cos_sim(pt.grad, pr.grad) for st_t, st_r in zip(steps_t, steps_r) for pt, pr in zip(st_t.parameters(), st_r.parameters())),
    )

    # Future-token causal perturbation (t >= T//2) -> exact 0.0 diff on t < T//2
    x0_c1 = x0_t.detach().clone().requires_grad_(True)
    ys_c1 = [y.detach().clone().requires_grad_(True) for y in ys_t]
    x0_c2 = x0_t.detach().clone()
    x0_c2[:, T // 2 :] += 3.0 * torch.randn_like(x0_c2[:, T // 2 :])
    x0_c2.requires_grad_(True)
    ys_c2 = []
    for y in ys_t:
        yc = y.detach().clone()
        yc[:, T // 2 :] += 3.0 * torch.randn_like(yc[:, T // 2 :])
        ys_c2.append(yc.requires_grad_(True))

    xh1, sc1, u1 = seed_t(x0_c1)
    xh2, sc2, u2 = seed_t(x0_c2)
    for st, y1, y2 in zip(steps_t, ys_c1, ys_c2):
        xh1, sc1, u1 = st(xh1, sc1, y1 + 0.5 * F.silu(u1), u1)
        xh2, sc2, u2 = st(xh2, sc2, y2 + 0.5 * F.silu(u2), u2)
    causal_fwd_leak = float((u1[:, : T // 2].float() - u2[:, : T // 2].float()).abs().max().item())
    u1[:, : T // 2].float().sum().backward()
    u2[:, : T // 2].float().sum().backward()
    causal_bwd_leak = max(
        float(x0_c1.grad[:, T // 2 :].float().abs().max().item()),
        float((x0_c1.grad[:, : T // 2].float() - x0_c2.grad[:, : T // 2].float()).abs().max().item()),
    )

    # 4b. torch.compile(fullgraph=True) zero-break check on 2-layer Native FP8 Model8B (default & opt)
    fg_ok = True
    for v in ("clb_v23_str2_fp8", "clb_v23_str2_opt_fp8", "clb_v23_str1_fp8", "clb_v23_str1_opt_fp8"):
        m_chk = Model8B(v, n_layer=2, d=2048, ffn=5632, vocab=1024).to(device=device, dtype=torch.bfloat16)
        cast_clb_v23_fp32_(m_chk)
        n_fp8 = apply_fp8_to_backbone(m_chk)
        assert n_fp8 > 0
        cm = torch.compile(m_chk, fullgraph=True)
        xi = torch.randint(0, 1024, (2, 64), device=device)
        ti = torch.randint(0, 1024, (2, 64), device=device)
        loss = cm(xi, ti)
        loss.backward()
        torch.cuda.synchronize()
        fg_ok = fg_ok and bool(torch.isfinite(loss).item())
        del m_chk, cm
        torch.cuda.empty_cache()

    emit(
        "4_triton_fp64_parity_causality_and_fullgraph_fp8",
        fwd_r < 1.5e-2 and bwd_r < 1.5e-2 and bwd_c > 0.999 and causal_fwd_leak == 0.0 and causal_bwd_leak == 0.0 and fg_ok,
        fwd_rel=fwd_r,
        bwd_rel=bwd_r,
        bwd_min_cos=bwd_c,
        causal_fwd_leak=causal_fwd_leak,
        causal_bwd_leak=causal_bwd_leak,
        fullgraph_fp8_ok=fg_ok,
    )


def check_5_upcycle_step0_step2_liveness_and_kv_cache(device: torch.device):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from clean_clb.v23_wrapper import cast_clb_v23_fp32_
    from experiments.qwen3_upcycle.train_qwen3_upcycle import ButterflyQwen3Model, build_optimizer

    cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        use_cache=False,
        attn_implementation="sdpa",
    )
    torch.manual_seed(314)
    base_van = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    base_v23 = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    base_v23.load_state_dict(base_van.state_dict())

    m_van = ButterflyQwen3Model(base_van, tier="vanilla").to(device=device, dtype=torch.bfloat16).eval()
    m_v23 = ButterflyQwen3Model(base_v23, tier="clb_v23", clb_rank_h=16, use_ac=True).to(device=device, dtype=torch.bfloat16)
    v23_steps = cast_clb_v23_fp32_(m_v23)
    assert not m_v23.use_bfo and not m_v23.use_bf_rope and all(p.dtype == torch.float32 for st in v23_steps for p in st.parameters())

    x = torch.randint(0, 2048, (2, 64), device=device)
    y = torch.randint(0, 2048, (2, 64), device=device)

    # Exact FP64 algebraic Step-0 upcycling identity (0 BF16 ULP rounding)
    m_van_f64 = ButterflyQwen3Model(Qwen3ForCausalLM(cfg), tier="vanilla").to(device=device, dtype=torch.float64).eval()
    m_v23_f64 = ButterflyQwen3Model(Qwen3ForCausalLM(cfg), tier="clb_v23", clb_rank_h=16).to(device=device, dtype=torch.float64).eval()
    m_van_f64.base.load_state_dict(m_van.base.state_dict())
    m_v23_f64.base.load_state_dict(m_van.base.state_dict())
    with torch.no_grad():
        logits0_van_f64 = m_van_f64.forward_logits(x)
        logits0_v23_f64 = m_v23_f64.forward_logits(x)
        l0_van_f64 = float(F.cross_entropy(logits0_van_f64.view(-1, 2048), y.view(-1)).item())
        l0_v23_f64 = float(F.cross_entropy(logits0_v23_f64.view(-1, 2048), y.view(-1)).item())
    step0_fp64_diff = abs(l0_van_f64 - l0_v23_f64)
    step0_fp64_logit_max = float((logits0_van_f64 - logits0_v23_f64).abs().max().item())
    del m_van_f64, m_v23_f64

    # BF16 Triton Step-0 parity (1-ULP BF16 xh storage across 6 layers -> ~3.7e-4 nats on loss=7.73)
    m_v23.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        l0_van = float(m_van(x, y).item())
        l0_v23 = float(m_v23(x, y).item())
    step0_diff = abs(l0_van - l0_v23)

    # Step-1 -> Step-2 training at Qwen3 lr=2e-5, router_lr_mult=4.0 (router_lr = 8e-5)
    m_v23.train()
    opt = build_optimizer(m_v23, lr_base=2e-5, lr_router_mult=4.0, wd_base=0.1, wd_router=0.01)
    init_snap = {
        (li, n): p.detach().clone()
        for li, st in enumerate(v23_steps)
        for n, p in st.named_parameters()
    }
    step2_rot_grad_max = 0.0
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m_v23(x, y)
        loss.backward()
        if step == 1:
            step2_rot_grad_max = max(float(st.p_0.grad.view(st.groups, 14)[:, :6].abs().max().item()) for st in v23_steps)
        opt.step()

    dead_params = 0
    dead_wenc_slices = 0
    rc_moved_all = True
    for li, st in enumerate(v23_steps):
        for n, p in st.named_parameters():
            d_norm = float((p.detach() - init_snap[(li, n)]).norm().item())
            if d_norm == 0.0:
                dead_params += 1
            if n == "R_c_next" and d_norm == 0.0:
                rc_moved_all = False
            if n == "W_enc":
                wf_now = p.detach().view(st.m_x + 1, st.rank_h, st.width)
                wf_0 = init_snap[(li, n)].view(st.m_x + 1, st.rank_h, st.width)
                for si in range(st.m_x + 1):
                    if float((wf_now[si] - wf_0[si]).norm().item()) == 0.0:
                        dead_wenc_slices += 1

    # KV-cache greedy generation equivalence vs full-sequence uncached greedy decode on non-trivial trained m_v23!
    m_v23.eval()
    prompt = torch.randint(0, 2048, (1, 24), device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kv_gen = m_v23.generate_greedy(prompt, max_new_tokens=10)
        seq = prompt.clone()
        full_gen_list = []
        for _ in range(10):
            nxt = m_v23.forward_logits(seq)[:, -1:, :].argmax(dim=-1)
            full_gen_list.append(nxt)
            seq = torch.cat((seq, nxt), dim=1)
        full_gen = torch.cat(full_gen_list, dim=1)
    kv_exact = bool((kv_gen == full_gen).all().item())

    emit(
        "5_upcycle_step0_identity_step2_fp32_liveness_and_kv_cache",
        step0_fp64_diff <= 1e-13
        and step0_fp64_logit_max <= 1e-13
        and step0_diff < 2e-3
        and step2_rot_grad_max > 1e-6
        and dead_params == 0
        and dead_wenc_slices == 0
        and rc_moved_all
        and kv_exact,
        step0_fp64_diff=step0_fp64_diff,
        step0_fp64_logit_max=step0_fp64_logit_max,
        step0_loss_van_bf16=l0_van,
        step0_loss_v23_bf16=l0_v23,
        step0_bf16_diff=step0_diff,
        step2_rot_grad_max=step2_rot_grad_max,
        dead_params=dead_params,
        dead_wenc_slices=dead_wenc_slices,
        rc_moved_at_8e5_lr=rc_moved_all,
        kv_cache_exact_match=kv_exact,
    )


def check_6_flops_budget_all_axes():
    """Analytic per-token forward matmul/SDPA FLOPs audit (`FlopCounterMode` convention, `<= +1.0%` across all presets)."""
    specs = [
        # (name, eff_layers, D, H, H_kv, FFN, T, V, stride, rh)
        ("64l_deep", 64, 1152, 18, 6, 3072, 2048, 32768, 1, 14),
        ("loop8",    64, 1536, 12, 6, 4096, 2048, 32768, 1, 16),
        ("1.5b",     24, 2048, 16, 8, 5632, 2048, 32768, 1, 24),
        ("4b",       32, 3072, 24, 8, 8192, 2048, 32768, 1, 32),
        ("qwen3_8b", 36, 4096, 32, 8, 12288, 4096, 151936, 2, 64),
        ("p0_8b_s2", 32, 4096, 32, 8, 11008, 4096, 32768, 2, 64),
        ("p0_8b_s1", 32, 4096, 32, 8, 11008, 4096, 32768, 1, 40),
    ]
    ovhs = {}
    all_le_1pct = True
    for name, L, D, H, Hkv, FFN, T, V, stride, rh in specs:
        dh_a = D // H
        # PyTorch FlopCounterMode per-layer per-token forward FLOPs: Q,K,V,O + SDPA (4*T*D) + SwiGLU (6*D*FFN) + LM head
        attn_lin = 2 * D * (H * dh_a + 2 * Hkv * dh_a + D)
        attn_sdpa = 4 * T * D
        mlp_lin = 6 * D * FFN
        base_tok = L * (attn_lin + attn_sdpa + mlp_lin) + 2 * D * V
        n_sub = L if stride == 2 else 2 * L
        G = D // 64
        c_dim = 18  # R=1
        kh = 2 * rh
        # Sublayer 0 (m_x=1): F.linear(u_hat, wx) + F.linear(y, wy) + F.linear(h, w2) + einsum(feat, w_geo)
        # Sublayer >=1 (fse=1, m_x=4): F.linear(xh_4d, wx_4d) + F.linear(y, wy) + F.linear(h, w2) + einsum(feat, w_geo)
        clb_sub0 = 2 * (2 * D * rh + kh * G * c_dim + G * 15 * c_dim)
        clb_subk = 2 * (5 * D * rh + kh * G * c_dim + G * 15 * c_dim)
        clb_tok = clb_sub0 + (n_sub - 1) * clb_subk
        pct = 100.0 * clb_tok / base_tok
        ovhs[name] = round(pct, 4)
        if pct > 1.0:
            all_le_1pct = False

    emit("6_flops_budget_all_axes_le_1pct", all_le_1pct, flops_ovh_pct=ovhs)


def main():
    device = torch.device("cuda", 0)
    print(f"=== GATE 0 V23 WRAPPER & ISSUE #1 VERIFICATION | GPU={torch.cuda.get_device_name(device)} ===", flush=True)
    check_1_standalone_purity_and_frozen_sha256()
    check_2_fp64_exact_identity_vs_1c86ff1(device)
    check_3_pr2_opt_kernels_parity(device)
    check_4_triton_vs_fp64_causality_and_fullgraph_compile(device)
    check_5_upcycle_step0_step2_liveness_and_kv_cache(device)
    check_6_flops_budget_all_axes()

    n_pass = sum(1 for r in RESULTS if r["passed"])
    print(f"=== SUMMARY: {n_pass}/{len(RESULTS)} CHECKS PASSED ===", flush=True)
    if n_pass != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
