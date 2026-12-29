"""Internal diagnostics for MoE, hybrid, looped and dense models.

Zero-overhead during normal training steps; invoked `@torch.no_grad()` on 1 validation microbatch
every 100–250 steps, emitting compact JSON telemetry:
  1. Stream Effective Rank & Max Coherence (`erank`, `g_max`)
  2. Scratch-to-Highway Energy Ratio (`rho_m_u`, `stream_energy_cv`)
  3. Dynamic Rotation Velocity in degrees (`rot_deg_mean`, `rot_deg_std`), Cayley & Double-Householder
  4. Erasure Actuator Spectrum (`gam_p10`, `gam_p50`, `gam_p90`, `erase_frac`, `amp_frac`, `cum_gam`)
  5. Pre-`o_proj` / FP8 Outlier Crest Factor (`fp8_crest_o`)
  6. Loop Attractor & Expert Jaccard (`loop_cos_mean`, `loop_cos_last`, `loop_rel_delta`, `loop_state_eff_rank`, `moe_loop_expert_jaccard`)
  7. Hybrid Branch Balance & Anchor Survival (`hyb_lin_attn_ratio`, `anchor_cos_x0`, `xsa_self_frac`)
  8. Induction Shift Split & Relative Update Velocity (`shift_qk_gap`, `moe_imb`, `vel_ratio`)
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F


@torch.no_grad()
def _gram_eff_rank(gram: torch.Tensor) -> float:
    g = 0.5 * (gram.float() + gram.float().transpose(-1, -2))
    evals = torch.linalg.eigvalsh(g).clamp_min(0.0)
    probs = evals / (evals.sum(dim=-1, keepdim=True) + 1e-12)
    ent = -(probs * (probs + 1e-12).log()).sum(dim=-1)
    return float(ent.exp().mean().item())


@torch.no_grad()
def compute_stream_mri(
    x_streams: Optional[torch.Tensor] = None,
    *,
    u_fg: Optional[torch.Tensor] = None,
    m_mem: Optional[torch.Tensor] = None,
    x0_anchor: Optional[torch.Tensor] = None,
    sample_tokens: int = 256,
) -> Dict[str, float]:
    """Metrics #1, #2, and #7b (anchor survival): Stream effective rank, coherence, scratch energy & x0 survival."""
    if x_streams is None:
        assert u_fg is not None and m_mem is not None
        u_f = u_fg.detach().float()
        m_f = m_mem.detach().float()
        u_rms = u_f.square().mean().sqrt().item() + 1e-8
        m_rms = m_f.square().mean().sqrt().item()
        rho_m_u = float(m_rms / u_rms)
        x = torch.cat((u_f.unsqueeze(-2), m_f), dim=-2)  # [B, T, G, S, Dh]
    else:
        x = x_streams.detach().float()
        if x.ndim == 4:
            x = x.unsqueeze(2)  # [B, T, 1, S, D]
        x_mean = x.mean(dim=-2, keepdim=True)
        fg_rms = x_mean.square().mean().sqrt().item() + 1e-8
        diff_rms = (x - x_mean).square().mean().sqrt().item()
        rho_m_u = float(diff_rms / fg_rms)

    B, T, G, S, Dh = x.shape
    N = B * T
    xf = x.reshape(N, G, S, Dh)
    if N > sample_tokens:
        stride = max(1, N // sample_tokens)
        xf = xf[::stride][:sample_tokens]

    rms = xf.square().mean(dim=(0, 3)).sqrt()
    energy_cv = float((rms.std(dim=-1) / (rms.mean(dim=-1) + 1e-8)).mean().item())

    norms = xf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    xn = xf / norms
    gram = torch.einsum("ngsd,ngtd->gst", xn, xn) / float(xn.size(0))

    eye = torch.eye(S, device=gram.device, dtype=gram.dtype).unsqueeze(0)
    off = (gram * (1.0 - eye)).abs()
    g_max = float(off.amax(dim=(-2, -1)).mean().item())

    out = {
        "erank": round(_gram_eff_rank(gram), 4),
        "g_max": round(g_max, 4),
        "rho_m_u": round(rho_m_u, 4),
        "stream_energy_cv": round(energy_cv, 4),
    }
    if x0_anchor is not None:
        # Max cosine across streams with original embedding x0 -> measures verbatim anchor survival!
        x0f = x0_anchor.detach().float().reshape(N, G, 1, Dh)
        if N > sample_tokens:
            x0f = x0f[::stride][:sample_tokens]
        x0n = x0f / x0f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cos_x0 = (xn * x0n).sum(dim=-1).abs().amax(dim=-1).mean().item()
        out["anchor_cos_x0"] = round(float(cos_x0), 4)
    return out


def _safe_quantile(t: torch.Tensor, q: float, max_elems: int = 65536) -> float:
    flat = t.detach().float().reshape(-1)
    if flat.numel() > max_elems:
        step = max(1, flat.numel() // max_elems)
        flat = flat[::step][:max_elems]
    return float(torch.quantile(flat, q).item())


@torch.no_grad()
def compute_ctrl_mri(
    rot: Optional[torch.Tensor] = None,
    gamma: Optional[torch.Tensor] = None,
    write: Optional[torch.Tensor] = None,
    rc: Optional[torch.Tensor] = None,
    rot_kind: str = "cayley",
) -> Dict[str, float]:
    """Metrics #3 & #4: Rotation velocity in degrees (mean & token-std) + Erasure actuator spectrum."""
    out: Dict[str, float] = {}
    if rot is not None:
        rf = rot.detach().float()
        if rot_kind == "haar_dh" and rf.size(-1) == 6:
            a, b = rf[..., :3], rf[..., 3:6]
            num = (a - b).norm(dim=-1)
            den = torch.sqrt((1.0 + a.square().sum(dim=-1)) * (1.0 + b.square().sum(dim=-1))).clamp_min(1e-8)
            deg = (2.0 * torch.asin((num / den).clamp(0.0, 1.0))) * (180.0 / math.pi)
        else:
            deg = (2.0 * torch.atan(0.5 * rf.abs())) * (180.0 / math.pi)
        out["rot_deg_mean"] = round(float(deg.mean().item()), 3)
        out["rot_deg_std"] = round(float(deg.std().item()), 3)
        out["rot_deg_p90"] = round(_safe_quantile(deg, 0.90), 3)
    if gamma is not None:
        gf = gamma.detach().float()
        flat = gf.reshape(-1)
        out["gam_p10"] = round(_safe_quantile(flat, 0.10), 4)
        out["gam_p50"] = round(_safe_quantile(flat, 0.50), 4)
        out["gam_p90"] = round(_safe_quantile(flat, 0.90), 4)
        out["erase_frac"] = round(float((flat < 0.95).float().mean().item()), 4)
        out["amp_frac"] = round(float((flat > 1.02).float().mean().item()), 4)
        if gf.ndim >= 2:
            # Subsample per layer for fast median across layers
            L = gf.size(0)
            g2 = gf.reshape(L, -1)
            if g2.size(1) > 4096:
                g2 = g2[:, :: max(1, g2.size(1) // 4096)]
            med_per_l = g2.median(dim=-1).values
            out["cum_gam"] = round(float(med_per_l.prod().item()), 4)
    if write is not None:
        wf = write.detach().float().reshape(-1)
        out["write_rms"] = round(float(wf.square().mean().sqrt().item()), 4)
    if rc is not None:
        rcf = rc.detach().float().abs()
        if rcf.ndim >= 2 and rcf.size(-1) > 8:
            rcf = rcf.mean(dim=-1)
        p = rcf / (rcf.sum(dim=-1, keepdim=True) + 1e-8)
        S = p.size(-1)
        ent = -(p * (p + 1e-12).log()).sum(dim=-1) / max(math.log(max(S, 2)), 1e-8)
        out["read_entropy_norm"] = round(float(ent.mean().item()), 4)
    return out


@torch.no_grad()
def compute_loop_mri(h_seq: Sequence[torch.Tensor], sample_tokens: int = 256) -> Dict[str, float]:
    """Metric #6a: Fixed-point collapse & trajectory effective rank across depth/loop checkpoints."""
    R = len(h_seq)
    if R < 2:
        return {}
    hs = []
    for h in h_seq:
        hf = h.detach().float().reshape(-1, h.size(-1))
        if hf.size(0) > sample_tokens:
            stride = max(1, hf.size(0) // sample_tokens)
            hf = hf[::stride][:sample_tokens]
        hs.append(hf)
    H = torch.stack(hs, dim=0)  # [R, N, D]
    norms = H.norm(dim=-1).clamp_min(1e-8)
    Hn = H / norms.unsqueeze(-1)

    cos_list, rel_delta_list = [], []
    for r in range(1, R):
        cos_list.append(float((Hn[r] * Hn[r - 1]).sum(dim=-1).mean().item()))
        rel_delta_list.append(float(((H[r] - H[r - 1]).norm(dim=-1) / norms[r - 1]).mean().item()))

    gram_r = torch.einsum("rnd,snd->rs", Hn, Hn) / float(Hn.size(1))
    return {
        "loop_cos_mean": round(sum(cos_list) / len(cos_list), 4),
        "loop_cos_last": round(cos_list[-1], 4),
        "loop_cos_max": round(max(cos_list), 4),
        "loop_rel_delta_mean": round(sum(rel_delta_list) / len(rel_delta_list), 4),
        "loop_rel_delta_last": round(rel_delta_list[-1], 4),
        "loop_state_eff_rank": round(_gram_eff_rank(gram_r), 4),
        "norm_growth": round(float((norms[-1].mean() / norms[0].mean()).item()), 4),
    }


@torch.no_grad()
def compute_moe_routing_mri(
    topk_ids_per_step: Sequence[torch.Tensor],
    n_experts: int,
) -> Dict[str, float]:
    """Metrics #6b & #8b: MoE max/mean load imbalance (`moe_imb`) and cross-loop expert Jaccard (`loop_exp_jaccard`)."""
    if not topk_ids_per_step:
        return {}
    imbs, cvs = [], []
    for ids in topk_ids_per_step:
        flat = ids.detach().reshape(-1).long()
        counts = torch.bincount(flat, minlength=n_experts).float()
        mean_c = counts.mean().item() + 1e-8
        imbs.append(float(counts.max().item() / mean_c))
        cvs.append(float(counts.std().item() / mean_c))
    out = {
        "moe_imb": round(sum(imbs) / len(imbs), 4),
        "moe_expert_cv": round(sum(cvs) / len(cvs), 4),
    }
    if len(topk_ids_per_step) >= 2:
        jaccards = []
        for r in range(1, len(topk_ids_per_step)):
            a = topk_ids_per_step[r - 1].detach().reshape(-1, topk_ids_per_step[r - 1].size(-1))
            b = topk_ids_per_step[r].detach().reshape(-1, topk_ids_per_step[r].size(-1))
            eq = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
            k = float(a.size(-1))
            jac = eq / (2.0 * k - eq).clamp_min(1.0)
            jaccards.append(float(jac.mean().item()))
        out["loop_exp_jaccard"] = round(sum(jaccards) / len(jaccards), 4)
    return out


@torch.no_grad()
def compute_hybrid_mri(
    y_linear: torch.Tensor,
    y_softmax: torch.Tensor,
    sample_tokens: int = 256,
) -> Dict[str, float]:
    """Metric #7a: Hybrid branch balance (GDN/KDA vs Softmax Attention RMS ratio & abs cosine)."""
    yl = y_linear.detach().float().reshape(-1, y_linear.size(-1))
    ys = y_softmax.detach().float().reshape(-1, y_softmax.size(-1))
    if yl.size(0) > sample_tokens:
        s = max(1, yl.size(0) // sample_tokens)
        yl, ys = yl[::s][:sample_tokens], ys[::s][:sample_tokens]
    l_rms = yl.square().mean().sqrt().item() + 1e-8
    s_rms = ys.square().mean().sqrt().item() + 1e-8
    cos_ls = float((F.normalize(yl, dim=-1) * F.normalize(ys, dim=-1)).sum(dim=-1).abs().mean().item())
    return {
        "hyb_lin_attn_ratio": round(float(l_rms / s_rms), 4),
        "hyb_lin_attn_abs_cos": round(cos_ls, 4),
    }


@torch.no_grad()
def compute_shift_qk_gap(beta_q: torch.Tensor, beta_k: torch.Tensor, cap: float = 0.5) -> float:
    """Metric #8a: Asymmetric Induction-Head Q/K shift divergence ||phi(beta_K) - phi(beta_Q)||_rms."""
    c = float(cap)
    gq = c * beta_q.detach().float() * torch.rsqrt(c * c + beta_q.detach().float().square())
    gk = c * beta_k.detach().float() * torch.rsqrt(c * c + beta_k.detach().float().square())
    return round(float((gk - gq).square().mean().sqrt().item()), 5)
