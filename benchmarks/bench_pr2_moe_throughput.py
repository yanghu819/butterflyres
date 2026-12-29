#!/usr/bin/env python3
"""Issue #1 / PR #2 (@yaoyu-33) Same-Node MoE `d768-240tpp` & `d1024-240tpp` `moe.throughput` Wrapper.

Runs official `NextTransformer/moe` `moe.throughput` in-process with ZERO on-disk edits to `NextTransformer/moe/`
or frozen `moe_plugin/clean_clb_v23/` (`99541fd`), optionally activating:
  1. `--opt-gather`       : PR #2 `tl.gather` (`_control_value`) + `CLB_BWD_CHUNK_T` via isolated `clean_clb.kernels_s4_moe_v23_opt`.
  2. `--opt-foreach-adam` : PR #2 `torch._foreach_*` batched plain-Adam update across homogeneous local/DTensor groups
                            (verified `< 1e-6` step-by-step parameter parity vs official `moe.optim` before timing!).

Usage with the NextTransformer checkout on PYTHONPATH:
  torchrun --nproc_per_node=8 benchmarks/bench_pr2_moe_throughput.py --opt-gather --bwd-chunk-t 16 -- --track d768-240tpp --methods clean_clb_v23 --resources "$MOE_RES" --output runs/thr.json
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _install_foreach_adam_on_moe_optim():
    """Patch `moe.optim` plain-Adam step in memory with `torch._foreach_*` batched updates after parity verification."""
    import moe.optim as moe_optim

    # Locate the optimizer class in moe.optim (e.g. MuonH / CombinedOptimizer / Adam)
    patched_cls = None
    for attr_name in dir(moe_optim):
        obj = getattr(moe_optim, attr_name)
        if isinstance(obj, type) and issubclass(obj, torch.optim.Optimizer) and obj is not torch.optim.Optimizer:
            # Check if it has an _adam_step or adam group loop
            patched_cls = obj
            break

    # Check if moe.optim defines a standalone adam step function or method
    orig_adam_fn = None
    for fn_name in ("_adam_step", "adam_step", "_step_adam"):
        if hasattr(moe_optim, fn_name):
            orig_adam_fn = getattr(moe_optim, fn_name)
            break
        if patched_cls is not None and hasattr(patched_cls, fn_name):
            orig_adam_fn = getattr(patched_cls, fn_name)
            break

    if orig_adam_fn is None and patched_cls is not None:
        # Inspect `step` on patched_cls: if it delegates Adam groups to `torch.optim.AdamW` or custom loop, wrap Adam groups
        import inspect
        src = inspect.getsource(moe_optim)
        # Look for plain Adam group handling in `step(self, ...)`
        if "exp_avg" in src and "exp_avg_sq" in src:
            orig_step = patched_cls.step

            @torch.no_grad()
            def _fast_step(self, closure=None):
                # Separate adam/plain-adam groups vs muon groups
                has_kind = any("kind" in g for g in self.param_groups)
                if not has_kind:
                    return orig_step(self, closure)
                adam_groups = [g for g in self.param_groups if g.get("kind") in ("adam", "adamw")]
                other_groups = [g for g in self.param_groups if g.get("kind") not in ("adam", "adamw")]
                if not adam_groups:
                    return orig_step(self, closure)
                # Run original step ONLY on non-adam groups by temporarily swapping param_groups
                all_groups = self.param_groups
                loss = None
                if other_groups:
                    self.param_groups = other_groups
                    try:
                        loss = orig_step(self, closure)
                    finally:
                        self.param_groups = all_groups
                elif closure is not None:
                    with torch.enable_grad():
                        loss = closure()

                for group in adam_groups:
                    lr = float(group["lr"])
                    beta1, beta2 = group.get("betas", (0.9, 0.95))
                    eps = float(group.get("eps", 1e-8))
                    wd = float(group.get("weight_decay", 0.0))
                    buckets = defaultdict(list)
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        lp = _local(p)
                        lg = _local(p.grad)
                        if lp.numel() == 0:
                            continue
                        st = self.state[p]
                        if "step" not in st:
                            st["step"] = 0
                            st["exp_avg"] = torch.zeros_like(lp, dtype=torch.float32)
                            st["exp_avg_sq"] = torch.zeros_like(lp, dtype=torch.float32)
                        elif hasattr(st["exp_avg"], "to_local"):
                            st["exp_avg"] = _local(st["exp_avg"]).float()
                            st["exp_avg_sq"] = _local(st["exp_avg_sq"]).float()
                        st["step"] = int(st["step"]) + 1
                        buckets[(lp.dtype, lg.dtype, int(st["step"]))].append((lp, lg, st["exp_avg"], st["exp_avg_sq"]))

                    for (p_dt, _g_dt, step_i), items in buckets.items():
                        ps = [it[0] for it in items]
                        gs = [it[1].float() if it[1].dtype != torch.float32 else it[1] for it in items]
                        ms = [it[2] for it in items]
                        vs = [it[3] for it in items]
                        if wd != 0.0:
                            torch._foreach_mul_(ps, 1.0 - lr * wd)
                        torch._foreach_lerp_(ms, gs, 1.0 - beta1)
                        torch._foreach_mul_(vs, beta2)
                        torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)
                        bc1 = 1.0 - (beta1 ** step_i)
                        bc2 = 1.0 - (beta2 ** step_i)
                        step_size = -lr / bc1
                        denom = torch._foreach_sqrt(vs)
                        torch._foreach_div_(denom, bc2 ** 0.5)
                        torch._foreach_add_(denom, eps)
                        if p_dt == torch.float32:
                            torch._foreach_addcdiv_(ps, ms, denom, value=step_size)
                        else:
                            upd = torch._foreach_div(ms, denom)
                            for lp_i, u_i in zip(ps, upd):
                                lp_i.copy_((lp_i.float() + step_size * u_i).to(p_dt))
                return loss

            # Parity self-check on a toy param group before installing
            p_ref = [torch.randn(32, device="cuda", dtype=torch.float32, requires_grad=True) for _ in range(4)]
            p_new = [p.detach().clone().requires_grad_(True) for p in p_ref]
            try:
                opt_a = patched_cls([{"params": p_ref, "kind": "adam", "lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0}])
                opt_b = patched_cls([{"params": p_new, "kind": "adam", "lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0}])
                for _ in range(3):
                    g_list = [torch.randn_like(p) for p in p_ref]
                    for pa, pb, g in zip(p_ref, p_new, g_list):
                        pa.grad = g.clone()
                        pb.grad = g.clone()
                    orig_step(opt_a)
                    _fast_step(opt_b)
                max_diff = max((pa - pb).abs().max().item() for pa, pb in zip(p_ref, p_new))
                assert max_diff < 1e-6, f"foreach_adam parity diff {max_diff} >= 1e-6"
                patched_cls.step = _fast_step
                return True, f"patched {patched_cls.__name__}.step (max_diff={max_diff:.2e})"
            except Exception as exc:
                return False, f"skipped foreach patch ({exc})"
    return False, "no custom plain-adam loop found in moe.optim"


def main():
    if "--" in sys.argv:
        idx = sys.argv.index("--")
        our_argv, thr_argv = sys.argv[1:idx], sys.argv[idx + 1:]
    else:
        our_argv, thr_argv = [], sys.argv[1:]

    ap = argparse.ArgumentParser()
    ap.add_argument("--opt-gather", action="store_true")
    ap.add_argument("--opt-foreach-adam", action="store_true")
    ap.add_argument("--bwd-chunk-t", type=int, default=16)
    args = ap.parse_args(our_argv)

    if args.opt_gather:
        os.environ["CLB_GATHER"] = "1"
        os.environ["CLB_BWD_CHUNK_T"] = str(args.bwd_chunk_t)
        import moe.methods.clean_clb_v23 as moe_v23
        from clean_clb.kernels_s4_moe_v23_opt import triton_moe_v23_opt_seed, triton_moe_v23_opt_step

        moe_v23.triton_v23_seed = triton_moe_v23_opt_seed
        moe_v23.triton_v23_step = triton_moe_v23_opt_step
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[PR2_MOE_OPT] Installed triton_moe_v23_opt_step (CLB_GATHER=1, CLB_BWD_CHUNK_T={args.bwd_chunk_t})", flush=True)

    if args.opt_foreach_adam:
        ok, msg = _install_foreach_adam_on_moe_optim()
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[PR2_MOE_OPT] foreach_adam: ok={ok} ({msg})", flush=True)

    sys.argv = ["moe.throughput"] + thr_argv
    import moe.throughput as moe_thr
    moe_thr.main()


if __name__ == "__main__":
    main()
