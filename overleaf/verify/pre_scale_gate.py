"""Portable Machine-Enforced Pre-Scale Smoke Gate for ButterflyRes (NextTransformer & SWE-PreTrain).

Checks on EXACT target topology before any multi-node / long-horizon run:
  1. NextTransformer: validate --mode smoke & --mode target (causal_max_abs == 0.0)
  2. NextTransformer: official batch=512, T=2048 audit_graph (FLOPs <= +1.0% vs Dense, unknown == {})
  3. NextTransformer: optimizer routing (all residual_maps params in adamw wd=0.0, zero Muon leaks)
  4. NextTransformer: 1 real train step + save -> reload -> eval numerical parity (max_abs_diff == 0.0)
  5. SWE-PreTrain: active_non_embed <= 21,972,320, causal train/eval == 0.0, save -> reload -> eval == 0.0
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import torch


def check_nextt(method: str, nextt_repo: str, methods_dir: str):
    env = os.environ.copy()
    env["NEXTTRANSFORMER_METHOD_PATHS"] = os.path.abspath(methods_dir)
    env["PYTHONPATH"] = os.path.abspath(nextt_repo)
    env["NANOCHAT_DTYPE"] = "bfloat16"

    with tempfile.TemporaryDirectory(prefix=f"gate_{method}_") as td:
        for mode in ("smoke", "target"):
            out_p = os.path.join(td, f"{mode}.json")
            cmd = [
                sys.executable, "-m", "nexttransformer.checks.validate",
                "--mode", mode, "--methods", method, "--device", "cuda", "--output", out_p,
            ]
            subprocess.run(cmd, env=env, check=True)
            res = json.load(open(out_p))["results"][0]
            assert res["status"] == "passed", f"{mode} failed: {res}"
            assert res["causal_max_abs"] == 0.0, f"{mode} causal leak: {res['causal_max_abs']}"
            print(f"[GATE NextT {mode}] PASS causal=0.0 params={res['parameters']:,}")

        sys.path.insert(0, os.path.abspath(nextt_repo))
        os.environ["NEXTTRANSFORMER_METHOD_PATHS"] = env["NEXTTRANSFORMER_METHOD_PATHS"]
        os.environ["NANOCHAT_DTYPE"] = "bfloat16"

        from nexttransformer.models.config import candidate_config
        from nexttransformer.models.lm import build_model
        from nexttransformer.models.native.config import NativeTrainConfig
        from nexttransformer.protocol.compute import audit_graph
        from nexttransformer.training.optimizer import build_optimizer

        cfg = candidate_config(method)
        dense_cfg = candidate_config("dense")
        rep = audit_graph(cfg, sequence_len=2048, batch=512, optimizer=True)
        drep = audit_graph(dense_cfg, sequence_len=2048, batch=512, optimizer=True)
        gf = rep["total"] / (rep["batch"] * rep["sequence_len"]) / 1e9
        dgf = drep["total"] / (drep["batch"] * drep["sequence_len"]) / 1e9
        delta = (gf / dgf - 1.0) * 100.0
        assert not rep["unknown"], f"Unknown ops in audit_graph: {rep['unknown']}"
        assert delta <= 1.0, f"FLOPs budget exceeded: {gf:.4f} vs Dense {dgf:.4f} ({delta:+.3f}% > +1.0%)"
        print(f"[GATE NextT FLOPs b512] PASS gflops={gf:.4f} ({delta:+.3f}% vs Dense {dgf:.4f}) unknown={{}}")

        dev = torch.device("cuda")
        m1 = build_model(cfg, dev, seed=42)
        opt = build_optimizer(m1, NativeTrainConfig())
        p2n = {id(p): n for n, p in m1.named_parameters()}
        n_res = 0
        for g in opt.param_groups:
            rn = [p2n[id(p)] for p in g["params"] if "residual_maps" in p2n[id(p)]]
            if rn:
                assert g["kind"] == "adamw" and g["weight_decay"] == 0.0, (
                    f"Residual param leak into {g['kind']} wd={g['weight_decay']}: {rn[:5]}"
                )
                n_res += len(rn)
        print(f"[GATE NextT Opt] PASS {n_res} residual_maps params in adamw wd=0.0")

        m1.set_training_stage(0)
        m1.train()
        x = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
        y = torch.randint(0, cfg.vocab_size, (2, 128), device=dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = m1(x, y)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        loss.backward()
        opt.step()

        m1.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_out = m1(x).detach()
        ckpt = os.path.join(td, "ckpt.pt")
        torch.save(m1.state_dict(), ckpt)
        del m1, opt
        torch.cuda.empty_cache()

        m2 = build_model(cfg, dev, seed=99)
        m2.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True), strict=True)
        m2.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rel_out = m2(x).detach()
        rdiff = (ref_out.float() - rel_out.float()).abs().max().item()
        assert rdiff == 0.0, f"Save/reload eval mismatch: {rdiff}"
        print(f"[GATE NextT Save/Reload/Eval] PASS max_abs_diff={rdiff:.1e} loss={loss.item():.4f}")


def check_swe(sub_dir: str):
    LIMIT = 21_972_320
    sub_dir = os.path.abspath(sub_dir)
    sys.path.insert(0, sub_dir)
    spec = importlib.util.spec_from_file_location("swe_gate_mod", os.path.join(sub_dir, "model.py"))
    smod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smod)

    dev = torch.device("cuda")
    m1 = smod.Inkling2Mini(smod.CONFIG).to(dev)
    act = m1.param_counts()["active_non_embed_params"]
    assert act <= LIMIT, f"SWE active params exceeded: {act:,} > {LIMIT:,}"
    print(f"[GATE SWE Params] PASS active={act:,} (slack={LIMIT - act:+,})")

    x1 = torch.randint(0, smod.CONFIG["vocab"], (256,), device=dev)
    x2 = x1.clone()
    x2[128:] = torch.randint(0, smod.CONFIG["vocab"], (128,), device=dev)
    cu = torch.tensor([0, 256], dtype=torch.int32, device=dev)
    for mode in ("train", "eval"):
        m1.train(mode == "train")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1, o2 = m1.hidden(x1, cu, 256), m1.hidden(x2, cu, 256)
        diff = (o1[:128].float() - o2[:128].float()).abs().max().item()
        assert diff == 0.0, f"SWE causal leak in {mode}: {diff}"
    print("[GATE SWE Causal] PASS train=0.0 eval=0.0")

    with tempfile.TemporaryDirectory(prefix="gate_swe_") as td:
        m1.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_h = m1.hidden(x1, cu, 256).detach()
        ckpt = os.path.join(td, "model.pt")
        torch.save(m1.state_dict(), ckpt)
        m2 = smod.Inkling2Mini(smod.CONFIG).to(dev).eval()
        m2.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True), strict=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rel_h = m2.hidden(x1, cu, 256).detach()
        rdiff = (ref_h.float() - rel_h.float()).abs().max().item()
        assert rdiff == 0.0, f"SWE save/reload mismatch: {rdiff}"
        print(f"[GATE SWE Save/Reload/Eval] PASS max_abs_diff={rdiff:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nextt-repo", type=str, default=os.environ.get("PYTHONPATH", "."))
    ap.add_argument("--nextt-methods", type=str, default=os.environ.get("NEXTTRANSFORMER_METHOD_PATHS", "./nexttransformer/methods"))
    ap.add_argument("--nextt-method", type=str, default="")
    ap.add_argument("--swe-dir", type=str, default="")
    args = ap.parse_args()
    if args.nextt_method:
        check_nextt(args.nextt_method, args.nextt_repo, args.nextt_methods)
    if args.swe_dir:
        check_swe(args.swe_dir)
    print("=== PRE-SCALE SMOKE GATE: ALL CHECKS PASSED ===")


if __name__ == "__main__":
    main()
