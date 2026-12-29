"""Upgraded First-Principles MRI Extractor for Clean-CLB v24 MoE (`v24a`, `v24c`, `v24b`, and `v23`).

Implements all `#295` Red Line #4 and `#297` §5 requirements with 0 hot-path kernel cost:
  1. `erank_unit_xh` & `f_occ = (erank_unit_xh - 1) / 3` (Patch P5 unit-RMS `xh` Gram, plus secondary `erank_weighted_Xs`).
  2. Exact dynamic `min_w1` (& `min_w2` on `W=2`), `p01_w1`, `max_w1`, `frac_neg_w1`, `frac_neg_w2`, and dynamic Cayley
     rotation angles across ALL sublayers (`attn_clb` & `ffn_clb`) on 256 subsampled probe tokens.
  3. Exact `w2_wdr_sat` (`mean` & `max`) using `(w2_rms, C_W2_RMS)` on `.mean(-1)` RMS-ball methods (`v24c`, `v24b`)
     and `(w2_l2, C_CTRL=0.375)` on `.sum(-1)` L2-ball methods (`v24a`, `v23`).
  4. Safe `W_enc` WH cosine diagnostic supporting both uniform `m_in * rank_h` (`v23/v24a/v24c`) and spectral
     `4 * r_wh_eff + r_0_eff + W * r_y` (`v24b`).
  5. Rolling gradient crest factor `kappa_gn = gn_max / max(gn_med, 1e-8)` and `spikes_3x_med` over trailing 500 steps.
"""
from __future__ import annotations

import glob
import importlib
import json
import math
import os
import statistics
from typing import Any

import torch
import torch.nn.functional as F


def _compute_geo_feat(xh: torch.Tensor, sc: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor | None, write_ports: int) -> torch.Tensor:
    """Exact FP32 14-D (W=1) / 15-D (W=2) scale-free geometric invariants matching kernels_s4.py."""
    N, G, _, Dh = xh.shape
    xh_f = xh.float()
    sc_f = sc.float()
    y1_f = y1.float().view(N, G, Dh)
    y2_f = y2.float().view(N, G, Dh) if (write_ports == 2 and y2 is not None) else y1_f

    s2 = sc_f * sc_f
    ey1 = y1_f.square().mean(dim=-1)
    y_tot = (y1_f + y2_f) if write_ports == 2 else y1_f
    inv_y = torch.rsqrt(y_tot.square().mean(dim=-1, keepdim=True) + 1e-3)
    y_hat = y_tot * inv_y
    m = (xh_f * y_hat.unsqueeze(-2)).mean(dim=-1)

    e_x = xh_f.square().mean(dim=-1)
    r_cay = (e_x - 1.0) / (e_x + 1.0)

    xh0, xh1, xh2, xh3 = xh_f.unbind(dim=-2)
    gram = torch.stack(
        (
            (xh0 * xh1).mean(dim=-1),
            (xh0 * xh2).mean(dim=-1),
            (xh0 * xh3).mean(dim=-1),
            (xh1 * xh2).mean(dim=-1),
            (xh1 * xh3).mean(dim=-1),
            (xh2 * xh3).mean(dim=-1),
        ),
        dim=-1,
    )
    parts = [m, r_cay, gram, ((ey1 - s2) / (ey1 + s2 + 1e-6)).unsqueeze(-1)]
    if write_ports == 2:
        ey2 = y2_f.square().mean(dim=-1)
        parts.append(((ey2 - s2) / (ey2 + s2 + 1e-6)).unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def parse_metrics_dir(out_dir: str) -> dict[str, Any]:
    metrics_info: dict[str, Any] = {}
    for mf in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        gn_15_20, gn_45_50, gn_tail500, all_gns, tok_s_list = [], [], [], [], []
        vals: dict[int, float] = {}
        max_mem = 0.0
        with open(mf) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                st = r.get("step", r.get("update"))
                for vk in ("val_macro_bpb", "macro_bpb", "val_bpb"):
                    if vk in r and st is not None:
                        vals[int(st)] = round(float(r[vk]), 6)
                gn = r.get("grad_norm", r.get("gn"))
                if gn is not None and st is not None:
                    gval = float(gn)
                    ist = int(st)
                    all_gns.append((ist, gval))
                    if 1500 <= ist <= 2000:
                        gn_15_20.append(gval)
                    if 4500 <= ist <= 5000:
                        gn_45_50.append(gval)
                tps = r.get("tokens_per_second", r.get("tok_s"))
                if tps is not None and st is not None and int(st) >= 100:
                    tok_s_list.append(float(tps))
                mem = r.get("peak_memory_gib", r.get("mem_gib", 0.0))
                if mem and float(mem) > max_mem:
                    max_mem = float(mem)

        if all_gns:
            max_st = max(s for s, _ in all_gns)
            gn_tail500 = [g for s, g in all_gns if s > max(50, max_st - 500)]

        def _window_stats(glist: list[float]) -> dict[str, Any]:
            if not glist:
                return {"med": None, "mean": None, "max": None, "kappa_gn": None, "spikes_3x_med": None}
            g_med = float(statistics.median(glist))
            g_max = float(max(glist))
            g_mean = float(sum(glist) / len(glist))
            kappa = g_max / max(g_med, 1e-8)
            spk = sum(1 for g in glist if g > 3.0 * max(g_med, 1e-8))
            return {
                "med": round(g_med, 4),
                "mean": round(g_mean, 4),
                "max": round(g_max, 4),
                "kappa_gn": round(kappa, 4),
                "spikes_3x_med": int(spk),
            }

        w15 = _window_stats(gn_15_20)
        w45 = _window_stats(gn_45_50)
        wtail = _window_stats(gn_tail500)
        metrics_info[os.path.basename(mf)] = {
            "vals": vals,
            "gn_1500_2000": w15,
            "gn_4500_5000": w45,
            "gn_tail_500": wtail,
            "tok_s_median": round(float(statistics.median(tok_s_list)), 1) if tok_s_list else None,
            "peak_memory_gib": round(max_mem, 2) if max_mem else None,
        }
    return metrics_info


@torch.no_grad()
def extract_model_mri(model: torch.nn.Module, idx_tok: torch.Tensor, arm: str = "v24") -> dict[str, Any]:
    """Extract parameter + 256-token dynamic activation MRI on an evaluated MoE Clean-CLB model."""
    from moe import model as moe_model

    sublayers = [
        (n, mod)
        for n, mod in model.named_modules()
        if hasattr(mod, "router") and hasattr(getattr(mod, "router", None), "W_2") and hasattr(mod, "write_ports")
    ]
    assert sublayers, "No CleanCLB sublayers found on model!"

    P0_CAP, RC_CAP, C_CTRL = 0.50, 1.0, 0.375

    def _carry_gam(u: torch.Tensor, ep: float, en: float) -> torch.Tensor:
        c = torch.where(u >= 0.0, torch.full_like(u, ep), torch.full_like(u, en))
        return 1.0 + (c * u) * torch.rsqrt(c * c + u * u + 1e-12)

    param_stats = []
    gam_slots_all, w0_slots_all, rc_roles_all = [], [], []
    deg_adj_all, deg_jump_all = [], []
    w2_hx_shares, w2_hx_shares_w2, h4_cos_all = [], [], []

    for name, sub in sublayers:
        mod_pkg = importlib.import_module(sub.__class__.__module__)
        uses_rms_w2 = hasattr(mod_pkg, "C_W2_RMS")
        c_w2_cap = float(getattr(mod_pkg, "C_W2_RMS", C_CTRL))
        is_asym_w = hasattr(mod_pkg, "CW_NEG")
        cw_pos = float(getattr(mod_pkg, "CW_POS", 0.50))
        cw_neg = float(getattr(mod_pkg, "CW_NEG", 0.50))

        G, p0d, cd, fd, kh, R = (
            sub.groups, sub.p0_dim, sub.c_dim, sub.f_dim, sub.k_h, sub.roles_out
        )
        r_state = int(getattr(sub, "r_y", sub.rank_h))
        ac = float(sub.alpha_ctrl)

        p0_av = sub.router.p_0.detach().view(G, p0d).float() * ac
        p0_tu = p0_av[:, :10] * (P0_CAP * torch.rsqrt(P0_CAP * P0_CAP + p0_av[:, :10].square()))
        p0_w_raw = p0_av[:, 10:]
        cw_p0 = torch.where(p0_w_raw >= 0.0, torch.full_like(p0_w_raw, cw_pos), torch.full_like(p0_w_raw, cw_neg))
        p0_w = p0_w_raw * (cw_p0 * torch.rsqrt(cw_p0 * cw_p0 + p0_w_raw.square()))
        p0_eff = torch.cat((p0_tu, p0_w), dim=-1)

        degs = 2.0 * torch.atan(0.5 * p0_eff[:, :6]) * (180.0 / math.pi)
        deg_adj = degs[:, [0, 5, 1]].square().mean().sqrt().item()
        deg_jump = degs[:, [2, 3, 4]].square().mean().sqrt().item()
        deg_adj_all.append(deg_adj)
        deg_jump_all.append(deg_jump)

        gam0 = _carry_gam(p0_eff[:, 6:10], float(sub.eps_pos), float(sub.eps_neg))
        gam_slots_all.append(gam0.mean(dim=0))
        w0_1 = 1.0 + p0_eff[:, 10:14]
        w0_slots_all.append(w0_1.mean(dim=0))

        w2_3d = sub.router.W_2.detach().view(G, cd, kh).float() * ac
        if uses_rms_w2:
            w2_mag = w2_3d.square().mean(dim=-1).sqrt()
        else:
            w2_mag = w2_3d.norm(dim=-1)
        w2_sat = w2_mag / torch.sqrt(c_w2_cap * c_w2_cap + w2_mag * w2_mag)
        w2_tu_sat_mean = w2_sat[:, :10].mean().item()
        w2_wdr_sat_mean = w2_sat[:, 10:].mean().item()
        w2_wdr_sat_max = w2_sat[:, 10:].max().item()

        hx_sq = w2_3d[:, :, :r_state].square().sum().item()
        tot_sq = max(w2_3d.square().sum().item(), 1e-12)
        hx_share = hx_sq / tot_sq
        w2_hx_shares.append(hx_share)
        if sub.write_ports == 2:
            w2_hx_shares_w2.append(hx_share)

        # Safe W_enc WH slice orthogonality across both uniform (v23/v24a/v24c) and spectral (v24b) layouts
        h4_slice_rms = []
        h4_pair_cos = None
        wenc_2d = sub.router.W_enc.detach().float().view(-1, sub.width)
        r_wh_eff = int(getattr(sub, "r_wh_eff", sub.rank_h if getattr(sub, "m_x", 1) == 4 else 0))
        if r_wh_eff > 0:
            wenc_wh = wenc_2d[: 4 * r_wh_eff].view(4, r_wh_eff, sub.width)
            h4_slice_rms = [round(x, 4) for x in wenc_wh.square().mean(dim=(1, 2)).sqrt().tolist()]
            wu4 = F.normalize(wenc_wh, dim=-1)
            c_pairs = []
            for i in range(4):
                for j in range(i + 1, 4):
                    c_pairs.append((wu4[i] * wu4[j]).sum(dim=-1).abs().mean().item())
            h4_pair_cos = round(sum(c_pairs) / len(c_pairs), 4)
            h4_cos_all.append(h4_pair_cos)

        wg_av = sub.router.W_geo.detach().view(G, fd, cd).float() * ac
        wg_n = wg_av.norm(dim=1)
        wg_sat_tu = (wg_n[:, :10] / torch.sqrt(C_CTRL * C_CTRL + wg_n[:, :10].square())).mean().item()
        wg_sat_wdr = (wg_n[:, 10:] / torch.sqrt(C_CTRL * C_CTRL + wg_n[:, 10:].square())).mean().item()

        rc_v = sub.router.R_c_next.detach().view(R, G, 4).float()
        rc_c = rc_v - rc_v.mean(dim=-1, keepdim=True)
        rca = rc_c * ac
        bd = (RC_CAP * rca) * torch.rsqrt(RC_CAP * RC_CAP + rca * rca)
        rc_eff = 0.25 + (bd - bd.mean(dim=-1, keepdim=True))
        rc_min_val = rc_eff.min().item()
        rc_mean_r = [[round(v, 4) for v in row] for row in rc_eff.mean(dim=1).tolist()]
        sep = 0.0
        if R == 3:
            rc_roles_all.append(rc_eff.mean(dim=1))
            sep = (
                (rc_eff[0] - rc_eff[1]).norm(dim=-1).mean().item()
                + (rc_eff[0] - rc_eff[2]).norm(dim=-1).mean().item()
                + (rc_eff[1] - rc_eff[2]).norm(dim=-1).mean().item()
            ) / 3.0

        param_stats.append(
            {
                "sub": name,
                "w2_ball": "rms_mean" if uses_rms_w2 else "l2_sum",
                "write_cap": "asym_0.50_0.65" if is_asym_w else "sym_0.50",
                "r_wh_eff": r_wh_eff,
                "k_h": kh,
                "deg_adj": round(deg_adj, 3),
                "deg_jump": round(deg_jump, 3),
                "t0_max_deg": round(degs.abs().max().item(), 2),
                "gam_slot": [round(x, 4) for x in gam0.mean(dim=0).tolist()],
                "w0_slot": [round(x, 4) for x in w0_1.mean(dim=0).tolist()],
                "gam0_min": round(gam0.min().item(), 4),
                "min_p0_w": round(p0_eff[:, 10:].min().item(), 4),
                "max_abs_p0_w": round(p0_eff[:, 10:].abs().max().item(), 4),
                "w2_tu_sat": round(w2_tu_sat_mean, 4),
                "w2_wdr_sat": round(w2_wdr_sat_mean, 4),
                "w2_wdr_sat_max": round(w2_wdr_sat_max, 4),
                "w2_hx_share": round(hx_share, 4),
                "h4_slice_rms": h4_slice_rms,
                "h4_pair_abs_cos": h4_pair_cos,
                "wg_tu_sat": round(wg_sat_tu, 4),
                "wg_wdr_sat": round(wg_sat_wdr, 4),
                "rc_role_sep": round(sep, 4),
                "rc_min": round(rc_min_val, 4),
                "rc_eff_mean": rc_mean_r,
            }
        )

    # Dynamic 256-token activation & actuator MRI across ALL sublayers (attn_clb + ffn_clb)
    act_stats: dict[str, Any] = {}
    hooks = []
    B_p, T_p = idx_tok.shape
    BT_p = B_p * T_p
    stride_p = max(1, BT_p // 256)

    for name, sub in sublayers:
        def _mk_hk(nm: str):
            def _hk(mod, inp, out):
                with torch.amp.autocast("cuda", enabled=False):
                    xh_in, sc_in, y_in, u_ref = inp
                    xh_o, sc_o, _ = out
                    G, Dh, W = mod.groups, mod.dh, mod.write_ports
                    D = G * Dh

                    # 1. Patch P5: unit-RMS xh erank & f_occ (WITHOUT sc_o)
                    xh_sub = xh_o[::stride_p].detach().float()
                    sc_sub = sc_o[::stride_p].detach().float()
                    Xhs = xh_sub.permute(0, 2, 1, 3).reshape(-1, 4, D)
                    gram_u = torch.matmul(Xhs, Xhs.transpose(-1, -2)) / float(D)
                    eig_u = torch.linalg.eigvalsh(gram_u).clamp_min(1e-12)
                    pe_u = eig_u / eig_u.sum(dim=-1, keepdim=True)
                    erank_unit = (-(pe_u * pe_u.log()).sum(dim=-1)).exp().mean().item()
                    f_occ = (erank_unit - 1.0) / 3.0
                    g_max_unit = (eig_u[:, -1] / eig_u.sum(dim=-1).clamp_min(1e-12)).mean().item()

                    # Secondary weighted Xs erank for legacy comparison
                    xf = xh_sub * sc_sub.unsqueeze(-1).unsqueeze(-1)
                    xs = xf.permute(0, 2, 1, 3).reshape(xf.shape[0], 4, D)
                    gram_w = torch.matmul(xs, xs.transpose(-1, -2))
                    eig_w = torch.linalg.eigvalsh(gram_w).clamp_min(1e-12)
                    pe_w = eig_w / eig_w.sum(dim=-1, keepdim=True)
                    erank_weighted = (-(pe_w * pe_w.log()).sum(dim=-1)).exp().mean().item()

                    xn = F.normalize(Xhs, dim=-1)
                    sim = torch.matmul(xn, xn.transpose(-1, -2))
                    mask = ~torch.eye(4, dtype=torch.bool, device=sim.device)
                    cos_ij_unit = sim[:, mask].mean().item()

                    # 2. Exact dynamic w1 (, w2) & dynamic Cayley angles on subsampled tokens
                    mod_pkg = importlib.import_module(mod.__class__.__module__)
                    cw_pos = float(getattr(mod_pkg, "CW_POS", 0.50))
                    cw_neg = float(getattr(mod_pkg, "CW_NEG", 0.50))

                    if W == 2:
                        y1_all, y2_all = y_in
                    else:
                        y1_all, y2_all = y_in, None
                    xh_i_s = xh_in.reshape(BT_p, G, 4, Dh)[::stride_p].detach()
                    sc_i_s = sc_in.reshape(BT_p, G)[::stride_p].detach()
                    u_s = u_ref.reshape(BT_p, D)[::stride_p].detach().unsqueeze(0)
                    y1_s = y1_all.reshape(BT_p, D)[::stride_p].detach().unsqueeze(0)
                    y2_s = y2_all.reshape(BT_p, D)[::stride_p].detach().unsqueeze(0) if y2_all is not None else None

                    if hasattr(mod_pkg, "_pure_ctrl_and_params_v24b"):
                        p0_e, _, wg_e, cs_s = mod_pkg._pure_ctrl_and_params_v24b(
                            xh_i_s, u_s, y1_s, y2_s,
                            mod.router.W_enc, mod.router.W_2, mod.router.W_geo, mod.router.p_0, mod.router.R_c_next,
                            mod.r_wh_eff, mod.r_0_eff, mod.r_y, W, mod.roles_out, G, Dh, mod.f_dim, mod.norm_eps, mod.alpha_ctrl,
                        )
                    else:
                        p0_e, _, wg_e, cs_s = mod_pkg._pure_ctrl_and_params(
                            xh_i_s, u_s, y1_s, y2_s,
                            mod.router.W_enc, mod.router.W_2, mod.router.W_geo, mod.router.p_0, mod.router.R_c_next,
                            mod.m_x, W, mod.roles_out, G, Dh, mod.rank_h, mod.f_dim, mod.norm_eps, mod.alpha_ctrl,
                        )
                    feat_s = _compute_geo_feat(
                        xh_i_s, sc_i_s, y1_s.squeeze(0), y2_s.squeeze(0) if y2_s is not None else None, W
                    )
                    ctrl_s = cs_s.squeeze(0).float() + torch.einsum("ngf,gfc->ngc", feat_s, wg_e.float())
                    p0_f = p0_e.float().unsqueeze(0)

                    raw_t = p0_f[..., 0:6] + ctrl_s[..., 0:6]
                    dyn_deg = (2.0 * torch.atan(0.5 * raw_t) * (180.0 / math.pi)).abs()

                    uw1 = ctrl_s[..., 10:14]
                    cw1 = torch.where(uw1 >= 0.0, torch.full_like(uw1, cw_pos), torch.full_like(uw1, cw_neg))
                    dw1 = (cw1 * uw1) * torch.rsqrt(cw1 * cw1 + uw1 * uw1)
                    w1_dyn = 1.0 + p0_f[..., 10:14] + dw1

                    rec: dict[str, Any] = {
                        "erank_unit_xh": round(erank_unit, 4),
                        "f_occ": round(f_occ, 4),
                        "g_max_unit": round(g_max_unit, 4),
                        "erank_weighted_Xs": round(erank_weighted, 4),
                        "cos_ij_unit": round(cos_ij_unit, 4),
                        "dyn_rot_deg_mean": round(dyn_deg.mean().item(), 3),
                        "dyn_rot_deg_max": round(dyn_deg.max().item(), 2),
                        "min_w1": round(w1_dyn.min().item(), 4),
                        "p01_w1": round(torch.quantile(w1_dyn.reshape(-1), 0.01).item(), 4),
                        "p50_w1": round(w1_dyn.median().item(), 4),
                        "max_w1": round(w1_dyn.max().item(), 4),
                        "frac_neg_w1": round((w1_dyn < 0.0).float().mean().item(), 5),
                        "sc_p50": round(sc_o.detach().float().median().item(), 4),
                        "sc_max": round(sc_o.detach().float().max().item(), 4),
                    }
                    if W == 2:
                        uw2 = ctrl_s[..., 14:18]
                        cw2 = torch.where(uw2 >= 0.0, torch.full_like(uw2, cw_pos), torch.full_like(uw2, cw_neg))
                        dw2 = (cw2 * uw2) * torch.rsqrt(cw2 * cw2 + uw2 * uw2)
                        w2_dyn = 1.0 + p0_f[..., 14:18] + dw2
                        rec.update(
                            {
                                "min_w2": round(w2_dyn.min().item(), 4),
                                "p01_w2": round(torch.quantile(w2_dyn.reshape(-1), 0.01).item(), 4),
                                "p50_w2": round(w2_dyn.median().item(), 4),
                                "max_w2": round(w2_dyn.max().item(), 4),
                                "frac_neg_w2": round((w2_dyn < 0.0).float().mean().item(), 5),
                            }
                        )
                    act_stats[nm] = rec
            return _hk

        hooks.append(sub.register_forward_hook(_mk_hk(name)))

    was_train = model.training
    model.eval()
    try:
        with moe_model.eager_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(idx_tok, idx_tok)
    finally:
        for h in hooks:
            h.remove()
        if was_train:
            model.train()

    r3_seps = [x["rc_role_sep"] for x in param_stats if x["rc_role_sep"] > 0]
    mean_gam_slot = [round(x, 4) for x in torch.stack(gam_slots_all, dim=0).mean(dim=0).tolist()]
    mean_w0_slot = [round(x, 4) for x in torch.stack(w0_slots_all, dim=0).mean(dim=0).tolist()]
    mean_rc_r3 = (
        [[round(v, 4) for v in row] for row in torch.stack(rc_roles_all, dim=0).mean(dim=0).tolist()]
        if rc_roles_all
        else []
    )
    ffn_acts = [v for k, v in act_stats.items() if k.endswith(".ffn_clb")]
    all_w1_mins = [v["min_w1"] for v in act_stats.values()]
    all_w2_mins = [v["min_w2"] for v in act_stats.values() if "min_w2" in v]

    summary = {
        "arm": arm,
        "n_sublayers": len(param_stats),
        "w2_ball": param_stats[0]["w2_ball"],
        "write_cap": param_stats[0]["write_cap"],
        "global_min_w1": min(all_w1_mins) if all_w1_mins else None,
        "global_min_w2": min(all_w2_mins) if all_w2_mins else None,
        "global_max_w1": max(v["max_w1"] for v in act_stats.values()) if act_stats else None,
        "global_max_w2": max((v["max_w2"] for v in act_stats.values() if "max_w2" in v), default=None),
        "deepest_erank_unit_xh": ffn_acts[-1]["erank_unit_xh"] if ffn_acts else None,
        "deepest_f_occ": ffn_acts[-1]["f_occ"] if ffn_acts else None,
        "peak_erank_unit_xh": max(v["erank_unit_xh"] for v in act_stats.values()) if act_stats else None,
        "peak_f_occ": max(v["f_occ"] for v in act_stats.values()) if act_stats else None,
        "global_sc_max": max(v["sc_max"] for v in act_stats.values()) if act_stats else None,
        "global_min_p0_w": min(x["min_p0_w"] for x in param_stats),
        "global_max_abs_p0_w": max(x["max_abs_p0_w"] for x in param_stats),
        "global_min_rc_eff": min(x["rc_min"] for x in param_stats),
        "mean_gam_slot": mean_gam_slot,
        "mean_w0_slot": mean_w0_slot,
        "min_gam0": min(x["gam0_min"] for x in param_stats),
        "mean_deg_adj": round(sum(deg_adj_all) / len(deg_adj_all), 3),
        "mean_deg_jump": round(sum(deg_jump_all) / len(deg_jump_all), 3),
        "max_t0_deg": max(x["t0_max_deg"] for x in param_stats),
        "mean_dyn_rot_deg": round(sum(v["dyn_rot_deg_mean"] for v in act_stats.values()) / max(1, len(act_stats)), 3),
        "mean_w2_tu_sat": round(sum(x["w2_tu_sat"] for x in param_stats) / len(param_stats), 4),
        "mean_w2_wdr_sat": round(sum(x["w2_wdr_sat"] for x in param_stats) / len(param_stats), 4),
        "max_w2_wdr_sat": max(x["w2_wdr_sat_max"] for x in param_stats),
        "mean_w2_hx_share": round(sum(w2_hx_shares) / len(w2_hx_shares), 4),
        "mean_w2_hx_share_dual_moe": round(sum(w2_hx_shares_w2) / max(1, len(w2_hx_shares_w2)), 4),
        "mean_h4_pair_abs_cos": round(sum(h4_cos_all) / len(h4_cos_all), 4) if h4_cos_all else None,
        "mean_wg_tu_sat": round(sum(x["wg_tu_sat"] for x in param_stats) / len(param_stats), 4),
        "mean_wg_wdr_sat": round(sum(x["wg_wdr_sat"] for x in param_stats) / len(param_stats), 4),
        "mean_rc_role_sep": round(sum(r3_seps) / max(1, len(r3_seps)), 4),
        "mean_rc_eff_r3": mean_rc_r3,
    }
    return {"summary": summary, "all_sublayers": param_stats, "probes_act": act_stats}


def run_v24_checkpoint_mri(arm: str, cfg_path: str, out_dir: str) -> dict[str, Any]:
    import torch.distributed.checkpoint as dcp
    from moe.model import build_model
    from moe.spec import load_config

    metrics_info = parse_metrics_dir(out_dir)
    ckpts = sorted(glob.glob(os.path.join(out_dir, "checkpoint_*")))
    if not ckpts:
        out = {"summary": {"arm": arm, "ckpt_loaded": False, "metrics": metrics_info}}
        print(f"V24_MRI_NO_CKPT ({arm}): {json.dumps(out['summary'])}", flush=True)
        return out

    ckpt_dir = ckpts[-1]
    device = torch.device("cuda:0")
    cfg, _ = load_config(cfg_path)
    m = build_model(cfg, device).eval()
    loaded = False
    for wrapper in (lambda s: {"model": s}, lambda s: {"app": {"model": s}}, lambda s: s):
        try:
            target = wrapper(m.state_dict())
            dcp.load(target, checkpoint_id=ckpt_dir)
            sd_out = (
                target["model"]
                if "model" in target and isinstance(target["model"], dict)
                else (target["app"]["model"] if "app" in target else target)
            )
            m.load_state_dict(sd_out, strict=True)
            loaded = True
            break
        except Exception:
            continue

    m = m.to(torch.bfloat16).eval()
    torch.manual_seed(2026)
    t_probe = min(1024, int(cfg.sequence_len))
    idx_tok = torch.randint(10, cfg.vocab_size - 10, (2, t_probe), device=device)
    idx_tok[:, 0] = cfg.document_token

    res = extract_model_mri(m, idx_tok, arm=arm)
    res["summary"]["ckpt"] = os.path.basename(ckpt_dir)
    res["summary"]["ckpt_loaded"] = loaded
    res["summary"]["metrics"] = metrics_info

    with open(os.path.join(out_dir, "mri_v24_summary.json"), "w") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    print(f"V24_MRI_SUMMARY_JSON ({arm}): {json.dumps(res['summary'])}", flush=True)
    return res
