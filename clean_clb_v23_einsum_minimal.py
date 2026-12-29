"""Canonical Clean-CLB v23 for a single token, expressed with einsum.

The FP64 self-test compares this implementation with moe_plugin/clean_clb_v23.
Batch and time axes are omitted. The remaining indices have these meanings.
  g = group index, G = D // 64
  d = channel within a group of 64
  s = one of four memory streams
  m = Walsh-Hadamard mode (++++, ++--, +-+-, +--+)
  r = probe rank, k = concatenated width K_h = (1 + W) * rank_h
  f = geometry feature, 14 + W in total for W write ports
  c = control action, 10 + 4*W + 4*R in total, p = readout role (R = 1 or 3)
"""
from __future__ import annotations

import torch
from torch import einsum, rsqrt, sqrt, where

# Walsh-Hadamard signs, indexed by mode and stream.
H4_m_s = torch.tensor(
    [
        [+1.0, +1.0, +1.0, +1.0],  # Common mode
        [+1.0, +1.0, -1.0, -1.0],  # Contrast 0,1 against 2,3
        [+1.0, -1.0, +1.0, -1.0],  # Contrast 0,2 against 1,3
        [+1.0, -1.0, -1.0, +1.0],  # Contrast 0,3 against 1,2
    ],
    dtype=torch.float64,
)


def softcap(val: torch.Tensor, radius: torch.Tensor | float) -> torch.Tensor:
    """Smoothly bound a value to ±radius with unit slope at the origin."""
    return val * radius * rsqrt(radius * radius + val * val)


def seed_4streams(token_embed_g_d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Initialize four identical normalized streams and a shared scale per group."""
    e0_g = einsum("gd,gd->g", token_embed_g_d, token_embed_g_d) / 64.0
    group_rms_g = sqrt(e0_g + 1e-6)
    ones_s = torch.ones(4, dtype=token_embed_g_d.dtype, device=token_embed_g_d.device)
    slots_unit_g_s_d = einsum("gd,g,s->gsd", token_embed_g_d, 1.0 / group_rms_g, ones_s)
    return slots_unit_g_s_d, group_rms_g


def clean_clb_v23_step(
    slots_unit_g_s_d: torch.Tensor,      # Normalized streams [G, 4, 64]
    group_rms_g: torch.Tensor,           # Shared group scale [G]
    sublayer_out_g_d: torch.Tensor,      # First write port [G, 64]
    # The controller has five trainable tensors. The encoder is split into probes here.
    wh_modes_m_r_g_d: torch.Tensor,      # Walsh-Hadamard probes [4, r, G, 64]
    out_enc_r_g_d: torch.Tensor,         # Sublayer output probes [r, G, 64]
    sem_to_act_g_c_k: torch.Tensor,      # Semantic projection [G, C, K_h], initialized to zero
    geo_to_act_g_f_c: torch.Tensor,      # Geometry projection [G, F, C], initialized to zero
    static_bias_g_p0: torch.Tensor,      # Static bias [G, 10+4W], initialized to zero
    static_read_p_g_s: torch.Tensor,     # Scalar readout prior [R, G, 4]
    # Optional shared expert write port and controller settings.
    shared_out_g_d: torch.Tensor | None = None,
    shared_enc_r_g_d: torch.Tensor | None = None,
    alpha_ctrl: float = 0.125,
    alpha_rc: float = 0.125,
    c_ctrl: float = 0.375,
    eps_pos: float = 0.08,
    eps_neg: float = 0.40,
    reverse_order: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one v23 step with one or two write ports and full stream sensing."""
    G, _, Dh = slots_unit_g_s_d.shape
    D = G * Dh
    W = 2 if shared_out_g_d is not None else 1
    R = static_read_p_g_s.shape[0]
    rank_h = out_enc_r_g_d.shape[0]
    K_h = (1 + W) * rank_h
    H4 = H4_m_s.to(dtype=slots_unit_g_s_d.dtype, device=slots_unit_g_s_d.device)

    # 2. Sense all four streams and concatenate the probe outputs.
    # Normalize each mode independently so the common mode cannot dominate the contrasts.
    wh_msq_m_r = einsum("mrgd,mrgd->mr", wh_modes_m_r_g_d, wh_modes_m_r_g_d) / D
    wh_unit_m_r_g_d = einsum("mrgd,mr->mrgd", wh_modes_m_r_g_d, rsqrt(wh_msq_m_r + 1e-8))
    # Fold the transform and the scale into the probe weights before projecting.
    folded_wx_r_g_s_d = einsum("ms,mrgd->rgsd", H4, wh_unit_m_r_g_d) * ((16.0 * D * K_h) ** -0.5)
    state_code_r = einsum("gsd,rgsd->r", slots_unit_g_s_d, folded_wx_r_g_s_d)

    # Apply the same target variance of 1/K_h to the output probes.
    wy1_msq_r = einsum("rgd,rgd->r", out_enc_r_g_d, out_enc_r_g_d) / D
    wy1_unit_r_g_d = einsum("rgd,r->rgd", out_enc_r_g_d, rsqrt(wy1_msq_r + 1e-8)) * ((D * K_h) ** -0.5)
    inv_rms_out1 = rsqrt(einsum("gd,gd->", sublayer_out_g_d, sublayer_out_g_d) / D + 1e-4)
    out1_code_r = einsum("gd,rgd->r", sublayer_out_g_d, wy1_unit_r_g_d) * inv_rms_out1

    if W == 2:
        wy2_msq_r = einsum("rgd,rgd->r", shared_enc_r_g_d, shared_enc_r_g_d) / D
        wy2_unit_r_g_d = einsum("rgd,r->rgd", shared_enc_r_g_d, rsqrt(wy2_msq_r + 1e-8)) * ((D * K_h) ** -0.5)
        inv_rms_out2 = rsqrt(einsum("gd,gd->", shared_out_g_d, shared_out_g_d) / D + 1e-4)
        out2_code_r = einsum("gd,rgd->r", shared_out_g_d, wy2_unit_r_g_d) * inv_rms_out2
        sem_hidden_k = torch.cat([state_code_r, out1_code_r, out2_code_r], dim=0)
    else:
        sem_hidden_k = torch.cat([state_code_r, out1_code_r], dim=0)

    # Bound the L2 norm of each semantic projection row.
    w2_scaled_g_c_k = sem_to_act_g_c_k * alpha_ctrl
    w2_sq_g_c = einsum("gck,gck->gc", w2_scaled_g_c_k, w2_scaled_g_c_k)
    w2_ball_g_c_k = einsum("gck,gc->gck", w2_scaled_g_c_k, c_ctrl * rsqrt(c_ctrl * c_ctrl + w2_sq_g_c))
    sem_actions_g_c = einsum("k,gck->gc", sem_hidden_k, w2_ball_g_c_k)

    # 3. Compute the 14 + W scale-free geometry features.
    total_out_g_d = (sublayer_out_g_d + shared_out_g_d) if W == 2 else sublayer_out_g_d
    inv_y_g = rsqrt(einsum("gd,gd->g", total_out_g_d, total_out_g_d) / Dh + 1e-3)
    out_unit_g_d = einsum("gd,g->gd", total_out_g_d, inv_y_g)

    collide_g_s = einsum("gsd,gd->gs", slots_unit_g_s_d, out_unit_g_d) / Dh       # Alignment with the output
    e_slot_g_s = einsum("gsd,gsd->gs", slots_unit_g_s_d, slots_unit_g_s_d) / Dh
    fill_g_s = (e_slot_g_s - 1.0) / (e_slot_g_s + 1.0)                            # Relative stream energy
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    gram_g_6 = torch.stack(
        [einsum("gd,gd->g", slots_unit_g_s_d[:, a], slots_unit_g_s_d[:, b]) / Dh for a, b in pairs],
        dim=-1,
    )                                                                             # Six pairwise similarities
    rms_sq_g = group_rms_g * group_rms_g
    e_out1_g = einsum("gd,gd->g", sublayer_out_g_d, sublayer_out_g_d) / Dh
    ratio1_g_1 = ((e_out1_g - rms_sq_g) / (e_out1_g + rms_sq_g + 1e-6)).unsqueeze(-1)
    if W == 2:
        e_out2_g = einsum("gd,gd->g", shared_out_g_d, shared_out_g_d) / Dh
        ratio2_g_1 = ((e_out2_g - rms_sq_g) / (e_out2_g + rms_sq_g + 1e-6)).unsqueeze(-1)
        telemetry_g_f = torch.cat([collide_g_s, fill_g_s, gram_g_6, ratio1_g_1, ratio2_g_1], dim=-1)
    else:
        telemetry_g_f = torch.cat([collide_g_s, fill_g_s, gram_g_6, ratio1_g_1], dim=-1)

    wg_scaled_g_f_c = geo_to_act_g_f_c * alpha_ctrl
    wg_sq_g_c = einsum("gfc,gfc->gc", wg_scaled_g_f_c, wg_scaled_g_f_c)
    wg_ball_g_f_c = einsum("gfc,gc->gfc", wg_scaled_g_f_c, c_ctrl * rsqrt(c_ctrl * c_ctrl + wg_sq_g_c))
    dyn_actions_g_c = sem_actions_g_c + einsum("gf,gfc->gc", telemetry_g_f, wg_ball_g_f_c)

    # 4. Combine biases and dynamic actions for rotation, carry, write and readout.
    bias_eff_g_p0 = softcap(static_bias_g_p0 * alpha_ctrl, 0.50)                  # Bound the static bias.
    rot_raw_g_6 = bias_eff_g_p0[:, 0:6] + dyn_actions_g_c[:, 0:6]                 # Apply the Cayley transform directly.
    erase_u_g_s = bias_eff_g_p0[:, 6:10] + dyn_actions_g_c[:, 6:10]               # Defer the cap until the carry update.
    write1_g_s = 1.0 + bias_eff_g_p0[:, 10:14] + softcap(dyn_actions_g_c[:, 10:14], 0.50)  # Bound each dynamic write adjustment.
    if W == 2:
        write2_g_s = 1.0 + bias_eff_g_p0[:, 14:18] + softcap(dyn_actions_g_c[:, 14:18], 0.50)

    # Center the readout offsets so their sum across streams is zero.
    dr_raw_g_p_s = dyn_actions_g_c[:, 10 + 4 * W :].view(G, R, 4)
    dr_centered_g_p_s = dr_raw_g_p_s - dr_raw_g_p_s.mean(dim=-1, keepdim=True)
    dr_sq_g_p = einsum("gps,gps->gp", dr_centered_g_p_s, dr_centered_g_p_s)
    read_dr_p_g_s = einsum("gps,gp->pgs", dr_centered_g_p_s, 0.5 * rsqrt(0.25 + 0.25 * dr_sq_g_p))

    # The scalar prior sums to one across streams.
    rc_centered_p_g_s = static_read_p_g_s - static_read_p_g_s.mean(dim=-1, keepdim=True)
    rc_bounded_p_g_s = softcap(rc_centered_p_g_s * alpha_rc, 1.0)
    read_prior_p_g_s = 0.25 + (rc_bounded_p_g_s - rc_bounded_p_g_s.mean(dim=-1, keepdim=True))

    # 5. Rotate all six stream pairs using norm-preserving Cayley transforms.
    raw_slots_g_s_d = einsum("gsd,g->gsd", slots_unit_g_s_d, group_rms_g)
    s0, s1, s2, s3 = [raw_slots_g_s_d[:, i] for i in range(4)]

    def cayley_wing(raw_g, slot_a_g_d, slot_b_g_d):
        tan_g = 0.5 * raw_g
        inv_g = 1.0 / (1.0 + tan_g * tan_g)
        cos_g = (1.0 - tan_g * tan_g) * inv_g
        sin_g = (2.0 * tan_g) * inv_g
        new_a = einsum("g,gd->gd", cos_g, slot_a_g_d) - einsum("g,gd->gd", sin_g, slot_b_g_d)
        new_b = einsum("g,gd->gd", sin_g, slot_a_g_d) + einsum("g,gd->gd", cos_g, slot_b_g_d)
        return new_a, new_b

    if not reverse_order:
        s0, s1 = cayley_wing(rot_raw_g_6[:, 0], s0, s1)
        s2, s3 = cayley_wing(rot_raw_g_6[:, 1], s2, s3)
        s0, s2 = cayley_wing(rot_raw_g_6[:, 2], s0, s2)
        s1, s3 = cayley_wing(rot_raw_g_6[:, 3], s1, s3)
        s0, s3 = cayley_wing(rot_raw_g_6[:, 4], s0, s3)
        s1, s2 = cayley_wing(rot_raw_g_6[:, 5], s1, s2)
    else:
        s0, s3 = cayley_wing(rot_raw_g_6[:, 4], s0, s3)
        s1, s2 = cayley_wing(rot_raw_g_6[:, 5], s1, s2)
        s0, s2 = cayley_wing(rot_raw_g_6[:, 2], s0, s2)
        s1, s3 = cayley_wing(rot_raw_g_6[:, 3], s1, s3)
        s0, s1 = cayley_wing(rot_raw_g_6[:, 0], s0, s1)
        s2, s3 = cayley_wing(rot_raw_g_6[:, 1], s2, s3)
    rotated_g_s_d = torch.stack([s0, s1, s2, s3], dim=1)

    # 6. Apply asymmetric carry, write the outputs, read the state and repack it.
    asym_cap_g_s = where(
        erase_u_g_s >= 0.0, erase_u_g_s.new_tensor(eps_pos), erase_u_g_s.new_tensor(eps_neg)
    )
    # A zero cap disables this side of the update, including at the origin.
    safe_cap = where(asym_cap_g_s > 0, asym_cap_g_s, 1.0)
    keep_valve_g_s = 1.0 + where(asym_cap_g_s > 0, softcap(erase_u_g_s, safe_cap), 0.0)
    updated_g_s_d = (
        einsum("gs,gsd->gsd", keep_valve_g_s, rotated_g_s_d)
        + einsum("gs,gd->gsd", write1_g_s, sublayer_out_g_d)
    )
    if W == 2:
        updated_g_s_d = updated_g_s_d + einsum("gs,gd->gsd", write2_g_s, shared_out_g_d)

    read_weight_p_g_s = read_prior_p_g_s + read_dr_p_g_s                          # Weights sum to one per group and role.
    next_reads_p_g_d = einsum("pgs,gsd->pgd", read_weight_p_g_s, updated_g_s_d)

    next_rms_g = sqrt(einsum("gsd,gsd->g", updated_g_s_d, updated_g_s_d) / (4.0 * Dh) + 1e-6)
    next_slots_unit_g_s_d = einsum("gsd,g->gsd", updated_g_s_d, 1.0 / next_rms_g)
    return next_slots_unit_g_s_d, next_rms_g, next_reads_p_g_d


if __name__ == "__main__":
    # Compare each FP64 result with the v23 MoE reference.
    from moe_plugin.clean_clb_v23 import _pure_ctrl_and_params
    from moe_plugin.clean_clb_v23.kernels_s4 import ref_v23_seed, ref_v23_step

    torch.manual_seed(42)
    G, Dh, R, rank_h = 16, 64, 3, 16
    D = G * Dh
    for W in (1, 2):
        K_h = (1 + W) * rank_h
        F_dim = 14 + W
        P0_dim = 10 + 4 * W
        C_dim = P0_dim + 4 * R

        x0 = torch.randn(1, 1, D, dtype=torch.float64)
        xh_ref, sc_ref = ref_v23_seed(x0, G)
        xh_ein, sc_ein = seed_4streams(x0.view(G, Dh))
        assert (xh_ref.view(G, 4, Dh) - xh_ein).abs().max().item() < 1e-14

        # Perturb 4 slots differently so non-trivial 4-stream state is tested
        slots = torch.randn(G, 4, Dh, dtype=torch.float64)
        rms = torch.rand(G, dtype=torch.float64) + 0.5
        y1 = torch.randn(G, Dh, dtype=torch.float64)
        y2 = torch.randn(G, Dh, dtype=torch.float64) if W == 2 else None

        w_enc = torch.randn((4 + W) * rank_h * D, dtype=torch.float64)
        w2_p = torch.randn(G * C_dim * K_h, dtype=torch.float64) * 0.2
        wg_p = torch.randn(G * F_dim * C_dim, dtype=torch.float64) * 0.2
        p0_p = torch.randn(G * P0_dim, dtype=torch.float64) * 0.2
        rc_p = torch.randn(R * G * 4, dtype=torch.float64) * 0.2

        p0_eff, rc_eff, wg_eff, ctrl_sem = _pure_ctrl_and_params(
            slots.view(1, G, 4, Dh), x0, y1.view(1, 1, D),
            y2.view(1, 1, D) if y2 is not None else None,
            w_enc, w2_p, wg_p, p0_p, rc_p,
            4, W, R, G, Dh, rank_h, F_dim, 1e-6, 0.125,
        )
        xh_o_ref, sc_o_ref, u_o_ref = ref_v23_step(
            slots.view(1, G, 4, Dh), rms.view(1, G),
            y1.view(1, 1, G, Dh), y2.view(1, 1, G, Dh) if y2 is not None else y1.new_empty((0,)),
            p0_eff, rc_eff, wg_eff, ctrl_sem, 0.08, 0.40, False, W, True, False,
        )

        w_enc_v = w_enc.view(4 + W, rank_h, G, Dh)
        xh_o_ein, sc_o_ein, u_o_ein = clean_clb_v23_step(
            slots, rms, y1,
            w_enc_v[:4], w_enc_v[4],
            w2_p.view(G, C_dim, K_h), wg_p.view(G, F_dim, C_dim),
            p0_p.view(G, P0_dim), rc_p.view(R, G, 4),
            shared_out_g_d=y2, shared_enc_r_g_d=(w_enc_v[5] if W == 2 else None),
        )
        e_xh = (xh_o_ref.view(G, 4, Dh) - xh_o_ein).abs().max().item()
        e_sc = (sc_o_ref.view(G) - sc_o_ein).abs().max().item()
        e_u = (u_o_ref.view(R, G, Dh) - u_o_ein).abs().max().item()
        print(f"W={W} FP64 Parity vs official Clean-CLB v23: max_err xh={e_xh:.2e}, sc={e_sc:.2e}, reads={e_u:.2e}")
        assert max(e_xh, e_sc, e_u) < 1e-13
    print("ALL FP64 PARITY CHECKS PASSED (< 1e-13)!")
