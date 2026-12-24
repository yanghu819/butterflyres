"""Strict CUDA Triton vs Pure-PyTorch Autograd Parity + Step-0 Identity Verification for Clean-CLB MoE v6."""
import os
import sys
from dataclasses import replace
import torch

_repo = os.environ.get("NEXTT_REPO")
if _repo:
    sys.path.insert(0, _repo)
from moe.plugins import config_for
from moe.model import build_model
from moe.methods.clean_clb.kernels_s4 import (
    ref_clb_feat,
    ref_clb_step,
    sig_rat_ref,
    triton_s4_feat16,
    triton_s4_seed,
    triton_s4_step,
    v0_for_streams,
)


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)


def test_primitives():
    device = torch.device("cuda")
    torch.manual_seed(123)
    v0 = v0_for_streams(4)
    for (B, T, G) in [(1, 1, 12), (1, 7, 12), (2, 17, 16), (2, 64, 16)]:
        for rev in (False, True):
            for need_flat in (False, True):
                D = G * 64
                x0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.7
                y = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.6
                rc0 = (0.4 * torch.randn(G, 4, 64, device=device)).float()
                rc1 = (0.4 * torch.randn(G, 4, 64, device=device)).float()
                # Exercise large raw_t values so phi_rat c_t=1.0 curvature is strongly tested!
                p0 = (2.0 * torch.randn(G, 10, device=device)).float()
                ctrl = (1.5 * torch.randn(B, T, G, 14, device=device, dtype=torch.bfloat16))
                wg = (0.1 * torch.randn(G, 16, 14, device=device, dtype=torch.bfloat16))

                x0_t = x0.clone().requires_grad_(True)
                y_t = y.clone().requires_grad_(True)
                rc0_t = rc0.clone().requires_grad_(True)
                rc1_t = rc1.clone().requires_grad_(True)
                p0_t = p0.clone().requires_grad_(True)
                ctrl_t = ctrl.clone().requires_grad_(True)
                wg_t = wg.clone().requires_grad_(True)

                xh, sc, u0 = triton_s4_seed(x0_t, rc0_t, G)
                f16g, pf = triton_s4_feat16(xh, sc, y_t.view(B, T, G, 64), need_flat)
                cgeo = torch.bmm(f16g, wg_t).transpose(0, 1).reshape(B, T, G, 14)
                ctot = ctrl_t + cgeo + (0.01 * pf.view(B, T, G, 16).mean(dim=-1, keepdim=True) if need_flat else 0.0)
                ctot = ctot + 0.02 * xh.to(y.dtype).view(B, T, G, 4, 64).mean(dim=(-2, -1), keepdim=False).unsqueeze(-1)
                xho, sco, u1 = triton_s4_step(xh, sc, y_t.view(B, T, G, 64), p0_t, rc1_t, ctot, 0.20, 1.0, rev)
                xho2, sco2, u2 = triton_s4_step(xho, sco, y_t.view(B, T, G, 64), p0_t, rc1_t, ctot, 0.20, 1.0, not rev)
                w_loss = torch.randn_like(u2)
                loss_t = (u0 * w_loss).sum() + (u1 * w_loss).sum() + (u2 * w_loss).sum()
                loss_t.backward()

                x0_r = x0.clone().requires_grad_(True)
                y_r = y.clone().requires_grad_(True)
                rc0_r = rc0.clone().requires_grad_(True)
                rc1_r = rc1.clone().requires_grad_(True)
                p0_r = p0.clone().requires_grad_(True)
                ctrl_r = ctrl.clone().requires_grad_(True)
                wg_r = wg.clone().requires_grad_(True)

                x0g = x0_r.view(B, T, G, 64).float()
                Xr = x0g.unsqueeze(3).expand(B, T, G, 4, 64)
                u0_r = (sig_rat_ref(v0 + rc0_r).sum(dim=-2)[None, None, :, :] * x0g).to(x0.dtype).reshape(B, T, D)
                fr_f, xh_r = ref_clb_feat(Xr, y_r.view(B, T, G, 64))
                fr = fr_f.to(y.dtype)
                cgeo_r = torch.bmm(fr.reshape(B * T, G, 16).transpose(0, 1), wg_r).transpose(0, 1).reshape(B, T, G, 14)
                ctot_r = ctrl_r + cgeo_r + (0.01 * fr.mean(dim=-1, keepdim=True) if need_flat else 0.0)
                ctot_r = ctot_r + 0.02 * xh_r.to(y.dtype).mean(dim=(-2, -1), keepdim=False).unsqueeze(-1)
                Xr1, u1_r = ref_clb_step(Xr, y_r.view(B, T, G, 64), p0_r, rc1_r, ctot_r, 0.20, 1.0, rev)
                Xr2, u2_r = ref_clb_step(Xr1, y_r.view(B, T, G, 64), p0_r, rc1_r, ctot_r, 0.20, 1.0, not rev)
                loss_r = (u0_r * w_loss).sum() + (u1_r.reshape(B, T, D) * w_loss).sum() + (u2_r.reshape(B, T, D) * w_loss).sum()
                loss_r.backward()

                errs = {
                    "u2": rel_err(u2, u2_r.reshape(B, T, D)),
                    "dx0": rel_err(x0_t.grad, x0_r.grad),
                    "dy": rel_err(y_t.grad, y_r.grad),
                    "drc0": rel_err(rc0_t.grad, rc0_r.grad),
                    "drc1": rel_err(rc1_t.grad, rc1_r.grad),
                    "dp0": rel_err(p0_t.grad, p0_r.grad),
                    "dctrl": rel_err(ctrl_t.grad, ctrl_r.grad),
                    "dwg": rel_err(wg_t.grad, wg_r.grad),
                }
                worst_k = max(errs, key=errs.get)
                worst_v = errs[worst_k]
                print(f"  [B={B} T={T:2d} G={G} rev={int(rev)} flat={int(need_flat)}] max_rel={worst_v:.4e} ({worst_k})")
                assert worst_v < 2.0e-2, f"PARITY FAIL: {errs}"
    print("MOE_CLEAN_CLB_V5_CUDA_PRIMITIVE_PARITY_ALL_PASSED")


def test_full_model_parity_and_step0():
    device = torch.device("cuda")
    cfg_base = replace(
        config_for("baseline", "d768-240tpp"),
        layers=2, routed_experts=8, top_k=4, sequence_len=64, vocab_size=512, qb_group_rows=2,
    )
    torch.manual_seed(42)
    m_base = build_model(cfg_base, device).to(torch.bfloat16).eval()
    idx = torch.randint(0, 512, (2, 32), device=device)
    tgt = torch.randint(0, 512, (2, 32), device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss_base = m_base(idx, tgt).item()

    for rh, rx in [(32, 8), (24, 12)]:
        cfg = config_for("clean_clb", "d768-240tpp")
        opts = dict(cfg.options)
        opts["rank_h"] = rh
        opts["rank_x"] = rx
        cfg = replace(cfg, options=tuple(opts.items()), layers=2, routed_experts=8, top_k=4, sequence_len=64, vocab_size=512, qb_group_rows=2)

        # 1) Step-0 exact identity vs baseline (copy shared backbone weights from m_base)
        torch.manual_seed(42)
        m_seed = build_model(cfg, device).to(torch.bfloat16).eval()
        base_sd = m_base.state_dict()
        clb_sd = m_seed.state_dict()
        for k, v in base_sd.items():
            parts = k.split(".")
            mapped = f"blocks.{parts[1]}.block." + ".".join(parts[2:]) if parts[0] == "blocks" else k
            if mapped in clb_sd and clb_sd[mapped].shape == v.shape:
                clb_sd[mapped] = v.clone()
        m_seed.load_state_dict(clb_sd)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            loss_step0 = m_seed(idx, tgt).item()
        step0_diff = abs(loss_step0 - loss_base)
        print(f"STEP0_IDENTITY_V6 (rh={rh}, rx={rx}): loss_clb={loss_step0:.5f} loss_base={loss_base:.5f} diff={step0_diff:.2e}")
        assert step0_diff < 5e-3, f"STEP0 IDENTITY FAIL: {step0_diff}"

        # 2) Full Triton vs pure-PyTorch forward + backward parity with all router params active
        torch.manual_seed(7)
        m_tri = build_model(cfg, device).train()
        m_ref = build_model(cfg, device).train()
        m_ref.load_state_dict(m_tri.state_dict())
        with torch.no_grad():
            for r1, r2 in zip(m_tri.routers(), m_ref.routers()):
                sep = torch.linspace(-2.0, 2.0, cfg.routed_experts, device=device)
                r1.bias.copy_(sep); r2.bias.copy_(sep)
            for (n1, p1), (n2, p2) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
                if ("_clb.router." in n1 or ".seed.router." in n1) and p1.abs().max() == 0:
                    noise = 0.05 * torch.randn_like(p1)
                    p1.copy_(noise); p2.copy_(noise)

        os.environ["CLB_TRITON"] = "1"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lt = m_tri(idx, tgt)
        lt.backward()

        os.environ["CLB_TRITON"] = "0"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr = m_ref(idx, tgt)
        lr.backward()
        os.environ["CLB_TRITON"] = "1"

        ldiff = abs(lt.item() - lr.item())
        worst = (0.0, "", 0.0)
        worst_main = (0.0, "")
        for (n1, p1), (n2, p2) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
            if p1.grad is None and p2.grad is None:
                continue
            r = rel_err(p1.grad, p2.grad)
            gn = p2.grad.float().norm().item()
            if r > worst[0]:
                worst = (r, n1, gn)
            if p1.numel() > 16 and r > worst_main[0]:
                worst_main = (r, n1)
        print(
            f"FULL_MODEL_2L_V5 (rh={rh}, rx={rx}): loss_tri={lt.item():.5f} loss_ref={lr.item():.5f} "
            f"ldiff={ldiff:.2e} worst_main={worst_main[0]:.4e} ({worst_main[1]}) "
            f"worst_all={worst[0]:.4e} ({worst[1]}, ||g||={worst[2]:.2e})"
        )
        assert ldiff < 2e-3 and worst_main[0] < 3e-2 and worst[0] < 8e-2, f"FULL MODEL PARITY FAIL: ldiff={ldiff}, worst={worst}"
    print("MOE_CLEAN_CLB_V5_FULL_MODEL_CUDA_PARITY_PASSED")


if __name__ == "__main__":
    test_primitives()
    test_full_model_parity_and_step0()
