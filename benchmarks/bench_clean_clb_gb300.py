#!/usr/bin/env python3
"""Self-contained 5-minute 1-GPU CUDA-event micro-benchmark for Clean-CLB & ButterflyO (Issue #1).

Profiles exact shapes from GitHub Issue #1:
  1. 4.7B d1024 MoE  (BT=8192 [B=2, T=4096], D=1024, G=16, Dh=64, rank_h=64, 176 sublayers/step)
  2. 8B FP8 Dense    (BT=4096 [B=1, T=4096], D=4096, G=64, Dh=64, rank_h=128, 64 sublayers/step)

Compares:
  - S=8 Reversible CHUNK_T=256 (original) vs CHUNK_T=32 (8x occupancy fix)
  - S=8 Direct Non-Reversible (save_x_in=True, zero FP32 X_HAT_REC writes/reloads)
  - S=8 1-Role & S=8 1-Role no-Wphi
  - S=4 1-Role (1-kernel fused) & S=4 Direct Non-Reversible
  - S=2 1-Role (ultra-lean 4x less HBM) & Block-Strided (stride=2 -> 50% ops)
  - Tier-2 ButterflyO activation-mode (+0.00 GiB weight copy) vs legacy weight einsum (+1.00 GiB @ 8B)

Zero external dependencies beyond PyTorch + Triton. Run directly:
  CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_clean_clb_gb300.py
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton


def load_standalone_modules(repo_root: Path):
    pkg = types.ModuleType("clb_bench_pkg")
    pkg.__path__ = [str(repo_root / "clean_clb")]
    sys.modules["clb_bench_pkg"] = pkg
    mods = {}
    for name in ("kernels_s4", "kernels_s8", "kernels_s2"):
        spec = importlib.util.spec_from_file_location(
            f"clb_bench_pkg.{name}", repo_root / "clean_clb" / f"{name}.py"
        )
        m = importlib.util.module_from_spec(spec)
        sys.modules[f"clb_bench_pkg.{name}"] = m
        spec.loader.exec_module(m)
        mods[name] = m
    spec_o = importlib.util.spec_from_file_location(
        "butterfly_o_standalone", repo_root / "butterfly_res" / "butterfly_o.py"
    )
    mo = importlib.util.module_from_spec(spec_o)
    sys.modules["butterfly_o_standalone"] = mo
    spec_o.loader.exec_module(mo)
    mods["butterfly_o"] = mo
    return mods


def cuda_time_ms(fn, warmup=12, rep=30, l2_buf=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        if l2_buf is not None:
            l2_buf.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    return times[len(times) // 2]


def bench_shape(name: str, B: int, T: int, D: int, G: int, rank_h: int, n_sub_step: int, mods: dict, l2_buf):
    ks4, ks8, ks2 = mods["kernels_s4"], mods["kernels_s8"], mods["kernels_s2"]
    device, dt = "cuda", torch.bfloat16
    Dh = D // G
    BT = B * T
    print(f"\n{'='*92}\n[{name}] B={B}, T={T} (BT={BT}), D={D}, G={G}, Dh={Dh}, rank_h={rank_h}, sublayers/step={n_sub_step}\n{'='*92}")

    x0 = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
    y = torch.randn(B, T, D, device=device, dtype=dt, requires_grad=True)
    yg = y.view(B, T, G, Dh)
    x_hat_bf = F.normalize(torch.randn(B, T, G, 8, Dh, device=device, dtype=torch.float32), dim=-1).to(dt)
    x_hat_32 = x_hat_bf.float()
    scale = torch.ones(B, T, G, device=device, dtype=torch.float32)
    gx_buf = torch.randn(B, T, G, 8, Dh, device=device, dtype=dt)

    R = 3
    C = 28 + 8 * R
    p_0 = torch.zeros(G, 28, device=device, dtype=dt, requires_grad=True)
    rc_next = torch.full((R, G, 8, Dh), 1.0 / 8, device=device, dtype=dt, requires_grad=True)
    ctrl_sem = torch.zeros(B, T, G, C, device=device, dtype=dt)
    ctrl_geo_g = torch.zeros(G, BT, C, device=device, dtype=dt)
    du = torch.randn(R, B, T, G, Dh, device=device, dtype=dt)

    def rep_line(label: str, ms: float, mult: float = 1.0):
        print(f"  {label:<58s}: {ms:7.3f} ms/call | {ms * n_sub_step * mult:7.2f} ms/step")

    # 1. RevStep BWD occupancy & non-reversible comparison (CHUNK_T=256 vs 32, WRITE_REC=True vs False)
    for chunk_t, x_in_t, write_rec, tag in [
        (256, x_hat_32, True,  "OLD  CHUNK_T=256 FP32->FP32 WRITE_REC=True"),
        (32,  x_hat_32, True,  "FIX1 CHUNK_T=32  FP32->FP32 WRITE_REC=True"),
        (32,  x_hat_bf, False, "FIX2 CHUNK_T=32  BF16 direct WRITE_REC=False (GB300)"),
    ]:
        n_chunks = (BT + chunk_t - 1) // chunk_t
        x_rec = torch.empty_like(x_hat_32) if write_rec else x_hat_bf
        s_rec = torch.empty_like(scale)
        gx_in = torch.empty_like(gx_buf)
        gy_s = torch.empty_like(yg)
        d_sem_o = torch.empty_like(ctrl_sem)
        d_geo_o = torch.empty_like(ctrl_geo_g)
        gp0_p = torch.empty((n_chunks, G, 28), device=device, dtype=torch.float32)
        grc_p = torch.empty((n_chunks, R, G, 8, Dh), device=device, dtype=torch.float32)

        def _bwd():
            ks8._clb_s8_rev_step_bwd_kernel[(n_chunks * G,)](
                x_in_t, scale, yg, p_0, rc_next, ctrl_sem, ctrl_geo_g, du, gx_buf,
                x_rec, s_rec, gx_in, gy_s, d_sem_o, d_geo_o, gp0_p, grc_p,
                BT, BT * G * Dh, G=G, DH=Dh, R=R, C_DIM=C, CHUNK_T=chunk_t, INV_8DH=1.0 / (8 * Dh),
                EPS_POS=0.12, EPS_NEG=0.68, REVERSE_BF=False, HAS_GX_OUT=True,
                HAS_SEM=True, HAS_GEO_C=True, USE_ROT=True, USE_DAMP=True,
                WRITE_REC=write_rec, num_warps=1,
            )
            gp0_p.sum(0); grc_p.sum(0)

        rep_line(f"1. S=8 BWD ({n_chunks*G:4d} warps) {tag}", cuda_time_ms(_bwd, l2_buf=l2_buf))

    # 2. End-to-End 2-Sublayer Block (Attn + FFN) Ladder
    W_u = (torch.randn(rank_h, D, device=device, dtype=dt) * (D ** -0.5)).requires_grad_(True)
    W_y = (torch.randn(rank_h, D, device=device, dtype=dt) * (D ** -0.5)).requires_grad_(True)
    W_phi = (torch.randn(rank_h, G * 26, device=device, dtype=dt) * ((G * 26) ** -0.5)).requires_grad_(True)

    for label, S_mode, roles, use_wphi, save_x_in, stride_mult in [
        ("2a. S=8, 3-Role, W_phi=T, Reversible  (CHUNK_T=32)", 8, 3, True,  False, 1.0),
        ("2b. S=8, 3-Role, W_phi=T, Direct FP16 (save_x_in)",  8, 3, True,  True,  1.0),
        ("2c. S=8, 1-Role, W_phi=T, Direct FP16 (save_x_in)",  8, 1, True,  True,  1.0),
        ("2d. S=8, 1-Role, W_phi=F, Direct FP16 (save_x_in)",  8, 1, False, True,  1.0),
        ("2e. S=4, 1-Role, 1-Kernel Reversible  (CHUNK_T=32)", 4, 1, False, False, 1.0),
        ("2f. S=4, 1-Role, 1-Kernel Direct FP16 (save_x_in)",  4, 1, False, True,  1.0),
        ("2g. S=2, 1-Role, 1-Kernel Direct FP16 (save_x_in)",  2, 1, False, True,  1.0),
        ("2h. Block-Strided (stride=2) S=8 1-Role no-Wphi",    8, 1, False, True,  0.5),
        ("2i. Block-Strided (stride=2) S=4 1-Role Direct",     4, 1, False, True,  0.5),
        ("2j. Block-Strided (stride=2) S=2 1-Role Direct",     2, 1, False, True,  0.5),
    ]:
        p0_d = 5 if S_mode == 2 else (14 if S_mode == 4 else 28)
        f_d = 7 if S_mode == 2 else (16 if S_mode == 4 else 26)
        c0, c1 = p0_d + S_mode * 1, p0_d + S_mode * roles
        rc0 = torch.full((roles, G, S_mode, Dh), 1.0 / S_mode, device=device, dtype=dt, requires_grad=True)
        p0_a = torch.zeros(G, p0_d, device=device, dtype=dt, requires_grad=True)
        p0_b = torch.zeros_like(p0_a, requires_grad=True)
        rc_a = torch.full((1, G, S_mode, Dh), 1.0 / S_mode, device=device, dtype=dt, requires_grad=True)
        rc_b = torch.full((roles, G, S_mode, Dh), 1.0 / S_mode, device=device, dtype=dt, requires_grad=True)
        wg_a = torch.zeros(G, f_d, c0, device=device, dtype=dt, requires_grad=True)
        wg_b = torch.zeros(G, f_d, c1, device=device, dtype=dt, requires_grad=True)
        w2_a = torch.zeros(G * c0, rank_h, device=device, dtype=dt, requires_grad=True)
        w2_b = torch.zeros(G * c1, rank_h, device=device, dtype=dt, requires_grad=True)

        def run_2sub():
            yg = y.view(B, T, G, Dh)
            for t_p in (x0, y, W_u, W_y, W_phi, rc0, p0_a, p0_b, rc_a, rc_b, wg_a, wg_b, w2_a, w2_b):
                t_p.grad = None
            if S_mode == 8 and not save_x_in:
                box = ks8.ReversibleCLBS8Box()
                u, tok = ks8.triton_clb_s8_seed(x0, rc0, G, box)
                for i_s, (p_i, rc_i, wg_i, w2_i, anc) in enumerate([(p0_a, rc_a, wg_a, w2_a, False), (p0_b, rc_b, wg_b, w2_b, True)]):
                    ub = (u.mean(0) if u.shape[0] == 3 else u[0]).reshape(B, T, D)
                    f26, pf, tok_m = ks8.triton_clb_s8_feat26(tok, yg, box, True, True, use_wphi)
                    cg = torch.bmm(f26, wg_i)
                    z = F.linear(ub, W_u) + F.linear(y, W_y) * ks4.fast_inv_rms_y(y, 1e-6).to(dt)
                    if use_wphi:
                        z = z + F.linear(pf.view(B, T, -1), W_phi)
                    cs = F.linear(ks4.silu_rmsnorm(z, 1e-6, rank_h ** -0.5), w2_i).view(B, T, G, -1)
                    u, tok = ks8.triton_clb_s8_rev_step(tok_m, yg, p_i, rc_i, cs, cg, box, anc, 0.12, 0.68, i_s == 1, True)
                (u.sum() + tok * 0).backward()
            elif S_mode == 8 and save_x_in:
                xh, sc, u = ks8.triton_clb_s8_direct_seed(x0, rc0, G)
                for i_s, (p_i, rc_i, wg_i, w2_i) in enumerate([(p0_a, rc_a, wg_a, w2_a), (p0_b, rc_b, wg_b, w2_b)]):
                    ub = (u.mean(0) if u.shape[0] == 3 else u[0]).reshape(B, T, D)
                    f26, pf = ks8.triton_clb_s8_direct_feat26(xh, sc, yg, True, True, use_wphi)
                    cg = torch.bmm(f26, wg_i)
                    z = F.linear(ub, W_u) + F.linear(y, W_y) * ks4.fast_inv_rms_y(y, 1e-6).to(dt)
                    if use_wphi:
                        z = z + F.linear(pf.view(B, T, -1), W_phi)
                    cs = F.linear(ks4.silu_rmsnorm(z, 1e-6, rank_h ** -0.5), w2_i).view(B, T, G, -1)
                    xh, sc, u = ks8.triton_clb_s8_direct_step(xh, sc, yg, p_i, rc_i, cs, cg, 0.12, 0.68, i_s == 1, True)
                u.sum().backward()
            elif S_mode == 4 and not save_x_in:
                box = ks4.ReversibleCLBS4Box()
                u, tok = ks4.triton_clb_s4_seed(x0, rc0, G, box)
                for i_s, (p_i, rc_i, wg_i, w2_i, anc) in enumerate([(p0_a, rc_a, wg_a, w2_a, False), (p0_b, rc_b, wg_b, w2_b, True)]):
                    ub = (u.mean(0) if u.shape[0] == 3 else u[0]).reshape(B, T, D)
                    z = F.linear(ub, W_u) + F.linear(y, W_y) * ks4.fast_inv_rms_y(y, 1e-6).to(dt)
                    cs = F.linear(ks4.silu_rmsnorm(z, 1e-6, rank_h ** -0.5), w2_i).view(B, T, G, -1)
                    u, tok = ks4.triton_clb_s4_step(tok, yg, p_i, rc_i, wg_i, cs, box, anc, 0.12, 0.68, i_s == 1, True, True)
                (u.sum() + tok * 0).backward()
            elif S_mode == 4 and save_x_in:
                xh, sc, u = ks4.triton_clb_s4_direct_seed(x0, rc0, G)
                for i_s, (p_i, rc_i, wg_i, w2_i) in enumerate([(p0_a, rc_a, wg_a, w2_a), (p0_b, rc_b, wg_b, w2_b)]):
                    ub = (u.mean(0) if u.shape[0] == 3 else u[0]).reshape(B, T, D)
                    z = F.linear(ub, W_u) + F.linear(y, W_y) * ks4.fast_inv_rms_y(y, 1e-6).to(dt)
                    cs = F.linear(ks4.silu_rmsnorm(z, 1e-6, rank_h ** -0.5), w2_i).view(B, T, G, -1)
                    xh, sc, u = ks4.triton_clb_s4_direct_step(xh, sc, yg, p_i, rc_i, wg_i, cs, 0.12, 0.68, i_s == 1, True, True)
                u.sum().backward()
            else:  # S=2 direct
                xh, sc, u = ks4.triton_clb_direct_seed_generic(x0, rc0, G, 2)
                for p_i, rc_i, wg_i, w2_i in [(p0_a, rc_a, wg_a, w2_a), (p0_b, rc_b, wg_b, w2_b)]:
                    ub = (u.mean(0) if u.shape[0] == 3 else u[0]).reshape(B, T, D)
                    z = F.linear(ub, W_u) + F.linear(y, W_y) * ks4.fast_inv_rms_y(y, 1e-6).to(dt)
                    cs = F.linear(ks4.silu_rmsnorm(z, 1e-6, rank_h ** -0.5), w2_i).view(B, T, G, -1)
                    xh, sc, u = ks2.triton_clb_s2_direct_step(xh, sc, yg, p_i, rc_i, wg_i, cs, 0.12, 0.68, True, True)
                u.sum().backward()

        ms_2 = cuda_time_ms(run_2sub, warmup=8, rep=20, l2_buf=l2_buf)
        rep_line(label, ms_2 / 2.0, mult=stride_mult)


def bench_butterfly_o(mods: dict, l2_buf):
    ButterflyO = mods["butterfly_o"].ButterflyO
    print(f"\n{'='*92}\n[Tier-2 ButterflyO: Activation Mode (+0 GiB) vs Legacy Weight Mode (+1.00 GiB @ 8B)]\n{'='*92}")
    for name, B, T, H, Dh, n_layers in [("8B Dense (32L, H=32, Dh=128)", 1, 4096, 32, 128, 32), ("d1024 MoE (11Lx8, H=16, Dh=64)", 2, 4096, 16, 64, 88)]:
        D = H * Dh
        y = torch.randn(B, T, H, Dh, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(D, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        bfo = ButterflyO(H, Dh).cuda()
        dy = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16)

        def base_fn():
            y.grad = w.grad = None
            F.linear(y.reshape(B, T, D), w).backward(dy)

        def act_fn():
            y.grad = w.grad = bfo.theta.grad = None
            F.linear(bfo(y).reshape(B, T, D), w).backward(dy)

        def wt_fn():
            y.grad = w.grad = bfo.theta.grad = None
            F.linear(y.reshape(B, T, D), bfo.forward_weight(w)).backward(dy)

        t_base = cuda_time_ms(base_fn, warmup=10, rep=25, l2_buf=l2_buf)
        t_act = cuda_time_ms(act_fn, warmup=10, rep=25, l2_buf=l2_buf)
        t_wt = cuda_time_ms(wt_fn, warmup=10, rep=25, l2_buf=l2_buf)
        print(f"  {name}: base={t_base*n_layers:6.2f}ms | act_mode delta={(t_act-t_base)*n_layers:+6.2f}ms | wt_mode delta={(t_wt-t_base)*n_layers:+6.2f}ms")


def bench_compiled_8b_interleaved(repo_root: Path):
    """Interleaved 8B-width (D=4096, G=64, Dh=64, 32L proxy) torch.compile(fullgraph=True) benchmark.

    Directly tests @yaoyu-33's Issue #1 8B Dense hypothesis: compares compiled Additive Baseline vs
    compiled Clean-CLB Direct (0 graph breaks via torch.library.custom_op) vs Reversible (graph breaks)
    and controller-lightness sweep (rank_h=128 vs 32 linear vs 0 pure W_geo) using interleaved rounds.
    """
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep
    from clean_clb.kernels_s2 import ReversibleCLBS2Box, triton_clb_s2_seed, triton_clb_s2_step

    device, dt = "cuda", torch.bfloat16
    B, T, D, H, H_kv, FFN = 1, 4096, 4096, 32, 8, 11008
    n_blk = 4  # 4-layer stack scaled x8 -> exact 32L 8B proxy
    scale_32l = 32.0 / n_blk
    print(f"\n{'='*92}\n[Interleaved torch.compile 8B-Width Proxy: B={B}, T={T}, D={D}, FFN={FFN}, {n_blk}L -> x{scale_32l:.0f} (32L)]\n{'='*92}")

    class _Mini8BBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(D, (H + 2 * H_kv) * (D // H), bias=False)
            self.o = nn.Linear(D, D, bias=False)
            self.w13 = nn.Linear(D, 2 * FFN, bias=False)
            self.w2 = nn.Linear(FFN, D, bias=False)

        def attn_mlp(self, u):
            un = F.rms_norm(u, (D,), eps=1e-6)
            qkv = self.qkv(un)
            q, k, v = qkv.split((D, H_kv * (D // H), H_kv * (D // H)), dim=-1)
            q = q.view(B, T, H, D // H).transpose(1, 2)
            k = k.view(B, T, H_kv, D // H).transpose(1, 2)
            v = v.view(B, T, H_kv, D // H).transpose(1, 2)
            ya = self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).transpose(1, 2).reshape(B, T, D))
            hm = F.rms_norm(u + ya, (D,), eps=1e-6)
            g, up = self.w13(hm).chunk(2, dim=-1)
            ym = self.w2(F.silu(g) * up)
            return ya + ym, un

    class _Stack(nn.Module):
        def __init__(self, mode: str, streams: int = 4, rank_h: int = 128, ctrl_act: str = "silu_rmsnorm"):
            super().__init__()
            self.mode = mode
            self.blocks = nn.ModuleList([_Mini8BBlock() for _ in range(n_blk)])
            if mode == "direct":
                self.seed = CleanCLBSeed(D, streams=streams, dh=64, attn_roles=1)
                self.steps = nn.ModuleList([
                    CleanCLBStep(D, n_layer=32, layer_idx=i, streams=streams, dh=64,
                                 n_roles_out=1, rank_h=rank_h, ctrl_act=ctrl_act, use_wphi=False)
                    for i in range(n_blk)
                ])
            elif mode == "rev_s2":
                self.seed = CleanCLBSeed(D, streams=2, dh=64, attn_roles=1)
                self.steps = nn.ModuleList([
                    CleanCLBStep(D, n_layer=32, layer_idx=i, streams=2, dh=64,
                                 n_roles_out=1, rank_h=rank_h, ctrl_act=ctrl_act, use_wphi=False)
                    for i in range(n_blk)
                ])

        def forward(self, x):
            if self.mode == "base":
                for blk in self.blocks:
                    yb, _ = blk.attn_mlp(x)
                    x = x + yb
                return x
            if self.mode == "direct":
                xh, sc, u = self.seed(x)
                for blk, st in zip(self.blocks, self.steps):
                    yb, un = blk.attn_mlp(u)
                    xh, sc, u = st(xh, sc, yb, un)
                return u
            # rev_s2 (graph-breaking @torch.compiler.disable control)
            box = ReversibleCLBS2Box()
            u_t, tok = triton_clb_s2_seed(x, self.seed.router.rc_full(), 64, box)
            u = u_t[0].reshape(B, T, D)
            for i, (blk, st) in enumerate(zip(self.blocks, self.steps)):
                yb, un = blk.attn_mlp(u)
                rm = st.router
                cs = rm.build_ctrl_sem(un, yb)
                u_t, tok = triton_clb_s2_step(
                    tok, yb.view(B, T, 64, 64), rm.p_0, rm.rc_full(), rm.W_geo, cs,
                    box, (i == n_blk - 1) or ((i + 1) % 2 == 0), st.eps_pos, st.eps_neg, True, True,
                )
                u = u_t[0].reshape(B, T, D)
            return u + tok * 0.0

    configs = [
        ("Additive Baseline (compiled fullgraph)",             "base",   0, 0,   "silu_rmsnorm", True),
        ("S=2 1-Role stride=2 Reversible (graph-break ctrl)",  "rev_s2", 2, 128, "silu_rmsnorm", False),
        ("S=2 1-Role stride=2 Direct custom_op (fullgraph)",   "direct", 2, 128, "silu_rmsnorm", True),
        ("S=4 1-Role stride=2 Direct custom_op (fullgraph)",   "direct", 4, 128, "silu_rmsnorm", True),
        ("S=8 1-Role stride=2 Direct custom_op (fullgraph)",   "direct", 8, 128, "silu_rmsnorm", True),
        ("S=4 1-Role stride=2 Direct rh=32 linear (fullgraph)","direct", 4, 32,  "linear",       True),
        ("S=4 1-Role stride=2 Direct rh=0 geo-only (fullgraph)","direct",4, 0,   "linear",       True),
    ]
    x_in = torch.randn(B, T, D, device=device, dtype=dt)
    dy = torch.randn(B, T, D, device=device, dtype=dt)
    models = []
    for label, mode, S, rh, act, fg in configs:
        m = _Stack(mode, streams=S, rank_h=rh, ctrl_act=act).to(device=device, dtype=dt)
        cm = torch.compile(m, fullgraph=fg)
        # Warmup compile + verify zero graph breaks when fg=True
        for _ in range(3):
            m.zero_grad(set_to_none=True)
            out = cm(x_in)
            out.backward(dy)
        torch.cuda.synchronize()
        models.append((label, m, cm))

    # Interleaved rotation (6 rounds x 5 steps/variant -> drift-proof!)
    samples = {label: [] for label, _, _ in models}
    for _ in range(6):
        for label, m, cm in models:
            st = torch.cuda.Event(enable_timing=True)
            en = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            st.record()
            for _ in range(5):
                m.zero_grad(set_to_none=True)
                out = cm(x_in)
                out.backward(dy)
            en.record()
            torch.cuda.synchronize()
            samples[label].append(st.elapsed_time(en) / 5.0 * scale_32l)

    base_ms = sorted(samples[configs[0][0]])[len(samples[configs[0][0]]) // 2]
    for label, _, _ in models:
        med = sorted(samples[label])[len(samples[label]) // 2]
        ovh = (med / base_ms - 1.0) * 100.0
        print(f"  {label:<58s}: {med:7.2f} ms/32L ({ovh:+6.2f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--skip-compiled-8b", action="store_true")
    args = ap.parse_args()
    mods = load_standalone_modules(args.repo)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | Triton: {triton.__version__}")
    l2_buf = torch.empty(256 * 1024 * 1024, dtype=torch.int8, device="cuda") if args.flush_l2 else None

    bench_shape("4.7B d1024 MoE (11L x 8 accum)", B=2, T=4096, D=1024, G=16, rank_h=64, n_sub_step=176, mods=mods, l2_buf=l2_buf)
    bench_shape("8B FP8 Dense (32L x 1 accum)", B=1, T=4096, D=4096, G=64, rank_h=128, n_sub_step=64, mods=mods, l2_buf=l2_buf)
    bench_butterfly_o(mods, l2_buf)
    if not args.skip_compiled_8b:
        bench_compiled_8b_interleaved(args.repo)


if __name__ == "__main__":
    main()
