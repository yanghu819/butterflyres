"""Strict CUDA Triton vs Pure-PyTorch Autograd Parity + Step-0 Identity + MuonH Verification for Clean-CLB v9/v10."""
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
    sig_rat_ref,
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
    for read_sm in (False, True):
        for sub_g in (1, 4):
            cdim = 6 + 8 * sub_g
            for (B, T, G) in [(1, 1, 12), (2, 17, 16), (2, 64, 16)]:
                for rev in (False, True):
                    D = G * 64
                    x0 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.7
                    y = torch.randn(B, T, D, device=device, dtype=torch.bfloat16) * 0.6
                    rc0 = (0.4 * torch.randn(G, 4, 64, device=device)).float()
                    rc1 = (0.4 * torch.randn(G, 4, 64, device=device)).float()
                    p0 = torch.zeros(G, 10, device=device, dtype=torch.float32)
                    ctrl = (1.5 * torch.randn(B, T, G, cdim, device=device, dtype=torch.float32))
                    ctrl[..., 6:6 + 4 * sub_g] = (0.1 + 1.8 * torch.rand(B, T, G, 4 * sub_g, device=device, dtype=torch.float32))

                    x0_t = x0.clone().requires_grad_(True)
                    y_t = y.clone().requires_grad_(True)
                    rc0_t = rc0.clone().requires_grad_(True)
                    rc1_t = rc1.clone().requires_grad_(True)
                    ctrl_t = ctrl.clone().requires_grad_(True)

                    xh, sc, u0 = triton_s4_seed(x0_t, rc0_t, G)
                    xho, sco, u1 = triton_s4_step(xh, sc, y_t.view(B, T, G, 64), p0, rc1_t, ctrl_t, 1.0, 1.6, rev, direct_w=True, sub_groups=sub_g, read_softmax=read_sm)
                    xho2, sco2, u2 = triton_s4_step(xho, sco, y_t.view(B, T, G, 64), p0, rc1_t, ctrl_t, 1.0, 1.6, not rev, direct_w=True, sub_groups=sub_g, read_softmax=read_sm)
                    w_loss = torch.randn_like(u2)
                    loss_t = (u0 * w_loss).sum() + (u1 * w_loss).sum() + (u2 * w_loss).sum()
                    loss_t.backward()

                    x0_r = x0.clone().requires_grad_(True)
                    y_r = y.clone().requires_grad_(True)
                    rc0_r = rc0.clone().requires_grad_(True)
                    rc1_r = rc1.clone().requires_grad_(True)
                    ctrl_r = ctrl.clone().requires_grad_(True)

                    x0g = x0_r.view(B, T, G, 64).float()
                    Xr = x0g.unsqueeze(3).expand(B, T, G, 4, 64)
                    u0_r = (sig_rat_ref(v0 + rc0_r).sum(dim=-2)[None, None, :, :] * x0g).to(x0.dtype).reshape(B, T, D)
                    Xr1, u1_r = ref_clb_step(Xr, y_r.view(B, T, G, 64), p0, rc1_r, ctrl_r, 1.0, 1.6, rev, direct_w=True, sub_groups=sub_g, read_softmax=read_sm)
                    Xr2, u2_r = ref_clb_step(Xr1, y_r.view(B, T, G, 64), p0, rc1_r, ctrl_r, 1.0, 1.6, not rev, direct_w=True, sub_groups=sub_g, read_softmax=read_sm)
                    loss_r = (u0_r * w_loss).sum() + (u1_r.reshape(B, T, D) * w_loss).sum() + (u2_r.reshape(B, T, D) * w_loss).sum()
                    loss_r.backward()

                    errs = {
                        "u2": rel_err(u2, u2_r.reshape(B, T, D)),
                        "dx0": rel_err(x0_t.grad, x0_r.grad),
                        "dy": rel_err(y_t.grad, y_r.grad),
                        "drc0": rel_err(rc0_t.grad, rc0_r.grad),
                        "drc1": rel_err(rc1_t.grad, rc1_r.grad),
                        "dctrl": rel_err(ctrl_t.grad, ctrl_r.grad),
                    }
                    worst_k = max(errs, key=errs.get)
                    worst_v = errs[worst_k]
                    print(f"  [sm={int(read_sm)} sub_g={sub_g} B={B} T={T:2d} G={G} rev={int(rev)}] max_rel={worst_v:.4e} ({worst_k})")
                    assert worst_v < 2.0e-2, f"PARITY FAIL: {errs}"
    print("MOE_CLEAN_CLB_V10_CUDA_PRIMITIVE_PARITY_ALL_PASSED")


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

    for tag, sg, r, rsm in [("v9a", 1, 22, 0), ("v9b", 4, 20, 0), ("v10_dual_simplex", 4, 20, 1)]:
        cfg = config_for("clean_clb", "d768-240tpp")
        opts = dict(cfg.options)
        opts["sub_groups"] = sg
        opts["rank"] = r
        opts["read_softmax"] = rsm
        cfg = replace(cfg, options=tuple(opts.items()), layers=2, routed_experts=8, top_k=4, sequence_len=64, vocab_size=512, qb_group_rows=2)

        torch.manual_seed(42)
        m_seed = build_model(cfg, device).to(torch.bfloat16).eval()
        muon_enc = {n: group_of(n, p) for n, p in m_seed.named_parameters() if n.endswith((".W_x", ".W_y"))}
        assert muon_enc and all(v == "muonh" for v in muon_enc.values()), f"W_x/W_y not in muonh: {muon_enc}"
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
        print(f"STEP0_IDENTITY ({tag}, sub_g={sg}, r={r}, sm={rsm}): loss_clb={loss_step0:.5f} loss_base={loss_base:.5f} diff={step0_diff:.2e}")
        assert step0_diff < 5e-3, f"STEP0 IDENTITY FAIL: {step0_diff}"

        torch.manual_seed(7)
        m_tri = build_model(cfg, device).train()
        m_ref = build_model(cfg, device).train()
        m_ref.load_state_dict(m_tri.state_dict())
        with torch.no_grad():
            for r1, r2 in zip(m_tri.routers(), m_ref.routers()):
                sep = torch.linspace(-4.0, 4.0, cfg.routed_experts, device=device)
                r1.bias.copy_(sep); r2.bias.copy_(sep)
            for (n1, p1), (n2, p2) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
                if ("_clb.router." in n1 or ".seed.router." in n1) and p1.abs().max() == 0:
                    noise = 0.12 * torch.randn_like(p1)
                    p1.copy_(noise); p2.copy_(noise)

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
            f"FULL_MODEL_2L ({tag}, sub_g={sg}, r={r}, sm={rsm}): loss_tri={lt.item():.5f} loss_ref={lr.item():.5f} "
            f"ldiff={ldiff:.2e} worst_all={worst[0]:.4e} ({worst[1]}, ||g||={worst[2]:.2e})"
        )
        assert ldiff < 2e-3 and worst[0] < 4e-2, f"FULL MODEL PARITY FAIL: ldiff={ldiff}, worst={worst}"
    print("MOE_CLEAN_CLB_V10_FULL_MODEL_CUDA_PARITY_PASSED")


if __name__ == "__main__":
    test_primitives()
    test_full_model_parity_and_step0()
