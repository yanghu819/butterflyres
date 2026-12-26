"""Strict CUDA Triton vs Pure-PyTorch Autograd Parity + Step-0 Identity + Zero-MuonH Verification for Clean-CLB v11."""
import os
import sys
from dataclasses import replace
import torch

_repo = os.environ.get("NEXTT_REPO")
if _repo:
    sys.path.insert(0, _repo)
from moe.plugins import config_for
from moe.model import build_model
from moe.optim import group_of
from moe.methods.clean_clb import kernels_s4
from moe.methods.clean_clb.kernels_s4 import (
    ref_clb_step,
    triton_s4_seed,
    triton_s4_step,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)


def test_primitives():
    device = torch.device("cuda")
    torch.manual_seed(123)
    for direct_w in (False, True):
        for sub_g in (1, 4):
            cdim = 6 + 8 * sub_g
            for (B, T, G) in [(1, 1, 12), (2, 17, 16), (2, 64, 16)]:
                for rev in (False, True):
                    D = G * 64
                    x0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.7
                    y = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.6
                    rc1 = (0.4 * torch.randn(G, 4, 64, device=device)).float()
                    ctrl = 1.5 * torch.randn(B, T, G, cdim, device=device, dtype=torch.float32)
                    if direct_w:
                        ctrl[..., 6:6 + 4 * sub_g] = 0.1 + 1.8 * torch.rand(B, T, G, 4 * sub_g, device=device, dtype=torch.float32)

                    x0_t = x0.clone().requires_grad_(True)
                    y_t = y.clone().requires_grad_(True)
                    rc1_t = rc1.clone().requires_grad_(True)
                    ctrl_t = ctrl.clone().requires_grad_(True)

                    xh, sc = triton_s4_seed(x0_t, G)
                    xho, sco, u1 = triton_s4_step(xh, sc, y_t.view(B, T, G, 64), rc1_t, ctrl_t, 2.0, rev, direct_w=direct_w, sub_groups=sub_g)
                    xho2, sco2, u2 = triton_s4_step(xho, sco, y_t.view(B, T, G, 64), rc1_t, ctrl_t, 2.0, not rev, direct_w=direct_w, sub_groups=sub_g)
                    w_loss = torch.randn_like(u2)
                    loss_t = (x0_t * w_loss).sum() + (u1 * w_loss).sum() + (u2 * w_loss).sum()
                    loss_t.backward()

                    x0_r = x0.clone().requires_grad_(True)
                    y_r = y.clone().requires_grad_(True)
                    rc1_r = rc1.clone().requires_grad_(True)
                    ctrl_r = ctrl.clone().requires_grad_(True)

                    x0g = x0_r.view(B, T, G, 64).float()
                    Xr = x0g.unsqueeze(3).expand(B, T, G, 4, 64)
                    Xr1, u1_r = ref_clb_step(Xr, y_r.view(B, T, G, 64), rc1_r, ctrl_r, 2.0, rev, direct_w=direct_w, sub_groups=sub_g)
                    Xr2, u2_r = ref_clb_step(Xr1, y_r.view(B, T, G, 64), rc1_r, ctrl_r, 2.0, not rev, direct_w=direct_w, sub_groups=sub_g)
                    loss_r = (x0_r * w_loss).sum() + (u1_r.reshape(B, T, D) * w_loss).sum() + (u2_r.reshape(B, T, D) * w_loss).sum()
                    loss_r.backward()

                    errs = {
                        "u2": rel_err(u2, u2_r.reshape(B, T, D)),
                        "dx0": rel_err(x0_t.grad, x0_r.grad),
                        "dy": rel_err(y_t.grad, y_r.grad),
                        "drc1": rel_err(rc1_t.grad, rc1_r.grad),
                        "dctrl": rel_err(ctrl_t.grad, ctrl_r.grad),
                    }
                    worst_k = max(errs, key=errs.get)
                    worst_v = errs[worst_k]
                    print(f"  [dw={int(direct_w)} sub_g={sub_g} B={B} T={T:2d} G={G} rev={int(rev)}] max_rel={worst_v:.4e} ({worst_k})")
                    assert worst_v < 2.0e-2, f"PARITY FAIL: {errs}"
    print("MOE_CLEAN_CLB_V11_CUDA_PRIMITIVE_PARITY_ALL_PASSED")


def test_full_model_parity_and_step0(cpu_only: bool = False):
    device = torch.device("cpu" if cpu_only else "cuda")
    cfg_base = replace(
        config_for("baseline", "d768-240tpp"),
        layers=2, routed_experts=8, top_k=4, sequence_len=64, vocab_size=512, qb_group_rows=2,
    )
    torch.manual_seed(42)
    m_base = build_model(cfg_base, device)
    m_base = m_base.float().eval() if cpu_only else m_base.to(torch.bfloat16).eval()
    idx = torch.randint(0, 512, (2, 32), device=device)
    tgt = torch.randint(0, 512, (2, 32), device=device)
    with torch.no_grad():
        if cpu_only:
            loss_base = m_base(idx, tgt).item()
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss_base = m_base(idx, tgt).item()

    for tag, sg, r, wm in [("v11a", 4, 20, 0), ("v11b", 4, 20, 1), ("v11c", 1, 20, 0)]:
        cfg = config_for("clean_clb", "d768-240tpp")
        opts = dict(cfg.options)
        opts["sub_groups"] = sg
        opts["rank"] = r
        opts["write_mode"] = wm
        cfg = replace(cfg, options=tuple(sorted(opts.items())), layers=2, routed_experts=8, top_k=4, sequence_len=64, vocab_size=512, qb_group_rows=2)

        torch.manual_seed(42)
        m_seed = build_model(cfg, device)
        m_seed = m_seed.float().eval() if cpu_only else m_seed.to(torch.bfloat16).eval()

        # Verify ZERO Clean-CLB parameters route to MuonH (zero NCCL collectives!)
        clb_groups = {n: group_of(n, p) for n, p in m_seed.named_parameters() if "_clb." in n or ".seed." in n}
        assert clb_groups and all(v == "adam" for v in clb_groups.values()), f"CLB leaked to MuonH: {clb_groups}"

        base_sd = m_base.state_dict()
        clb_sd = m_seed.state_dict()
        for k, v in base_sd.items():
            parts = k.split(".")
            mapped = f"blocks.{parts[1]}.block." + ".".join(parts[2:]) if parts[0] == "blocks" else k
            if mapped in clb_sd and clb_sd[mapped].shape == v.shape:
                clb_sd[mapped] = v.clone()
        m_seed.load_state_dict(clb_sd)
        with torch.no_grad():
            if cpu_only:
                loss_step0 = m_seed(idx, tgt).item()
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss_step0 = m_seed(idx, tgt).item()
        step0_diff = abs(loss_step0 - loss_base)
        print(f"STEP0_IDENTITY ({tag}, sub_g={sg}, r={r}, wm={wm}): loss_clb={loss_step0:.5f} loss_base={loss_base:.5f} diff={step0_diff:.2e} clb_params={len(clb_groups)} (all adam)")
        assert step0_diff < (1e-5 if cpu_only else 5e-3), f"STEP0 IDENTITY FAIL: {step0_diff}"

        torch.manual_seed(7)
        m_tri = build_model(cfg, device).train()
        if cpu_only:
            m_tri = m_tri.float()
        with torch.no_grad():
            for n1, p1 in m_tri.named_parameters():
                if "_clb.router." in n1 and p1.abs().max() == 0:
                    p1.copy_(0.12 * torch.randn_like(p1))
        if cpu_only:
            kernels_s4.USE_TRITON = False
            lt = m_tri(idx, tgt)
            lt.backward()
            bad = [n for n, p in m_tri.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            zero = [n for n, p in m_tri.named_parameters() if "_clb." in n and (p.grad is None or p.grad.abs().max().item() == 0)]
            print(f"CPU_FULL_2L ({tag}): loss={lt.item():.5f} bad={bad} zero={zero}")
            assert not bad and not zero, f"CPU grad fail: bad={bad} zero={zero}"
            continue

        m_ref = build_model(cfg, device).train()
        m_ref.load_state_dict(m_tri.state_dict())
        with torch.no_grad():
            for r1, r2 in zip(m_tri.routers(), m_ref.routers()):
                sep = torch.linspace(-4.0, 4.0, cfg.routed_experts, device=device)
                r1.bias.copy_(sep); r2.bias.copy_(sep)

        kernels_s4.USE_TRITON = True
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lt = m_tri(idx, tgt)
        lt.backward()

        kernels_s4.USE_TRITON = False
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr = m_ref(idx, tgt)
        lr.backward()
        kernels_s4.USE_TRITON = True

        ldiff = abs(lt.item() - lr.item())
        worst = (0.0, "", 0.0)
        for (n1, p1), (n2, p2) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            r_err = rel_err(p1.grad, p2.grad)
            gn = p2.grad.float().norm().item()
            if r_err > worst[0]:
                worst = (r_err, n1, gn)
        print(
            f"FULL_MODEL_2L ({tag}, sub_g={sg}, r={r}, wm={wm}): loss_tri={lt.item():.5f} loss_ref={lr.item():.5f} "
            f"ldiff={ldiff:.2e} worst_all={worst[0]:.4e} ({worst[1]}, ||g||={worst[2]:.2e})"
        )
        assert ldiff < 2e-3 and worst[0] < 4e-2, f"FULL MODEL PARITY FAIL: ldiff={ldiff}, worst={worst}"
    print("MOE_CLEAN_CLB_V11_VERIFICATION_PASSED")


if __name__ == "__main__":
    cpu_mode = ("--cpu" in sys.argv) or (not torch.cuda.is_available())
    if not cpu_mode:
        test_primitives()
    test_full_model_parity_and_step0(cpu_only=cpu_mode)
