"""CPU checks for the canonical v23 wrapper, einsum reference and diagnostics."""

import math
import runpy
from pathlib import Path

import pytest
import torch

import clean_clb.v23_wrapper as wrapper
from clean_clb import diagnostics
from clean_clb.v23_wrapper import (
    CleanCLBV23Seed,
    CleanCLBV23Step,
    cast_clb_v23_fp32_,
    collect_v23_steps_mri,
    is_clean_clb_v23_param,
    verify_v23_kernels_sha256,
)
from clean_clb_v23_einsum_minimal import clean_clb_v23_step, seed_4streams


@pytest.mark.parametrize("roles", [1, 3])
@pytest.mark.parametrize("layer,full", [(0, True), (1, True), (2, False)])
def test_residual_identity_and_causality(roles, layer, full):
    step = CleanCLBV23Step(
        width=128, depth=64, sublayer_idx=layer, rank_h=4, roles_out=roles, full_stream_enc=full
    ).double()
    assert step.eps_pos == pytest.approx(1.8 / 64)
    assert step.m_x == (4 if full and layer else 1)
    assert step.reverse_bf == bool(layer % 2)
    rng = torch.Generator().manual_seed(23)
    x = torch.randn(2, 4, 128, dtype=torch.float64, generator=rng, requires_grad=True)
    y = torch.randn(2, 4, 128, dtype=torch.float64, generator=rng, requires_grad=True)
    slots, scales, u = CleanCLBV23Seed(128)(x)
    assert u is x
    if step.m_x == 1:
        with pytest.raises(ValueError, match="requires"):
            step(slots, scales, y)
    assert collect_v23_steps_mri([step]) == {}
    _, _, readout = step(slots, scales, y, u, record_ctrl=True)
    expected = x + y
    if roles > 1:
        expected = expected.unsqueeze(0).expand(roles, -1, -1, -1)
    torch.testing.assert_close(readout, expected, rtol=1e-12, atol=1e-12)
    readout[..., :2, :].sum().backward()
    for value in (x, y):
        assert torch.count_nonzero(value.grad[:, 2:]) == 0
        torch.testing.assert_close(value.grad[:, :2], torch.full_like(value[:, :2], roles))
    for name, param in step.named_parameters():
        assert is_clean_clb_v23_param(name)
        assert is_clean_clb_v23_param(f"blocks.0.step.{name}")
        assert param.ndim == 1 and torch.isfinite(param.grad).all()
    assert step.W_2.grad.abs().sum() > 0
    mri = collect_v23_steps_mri([step])
    assert mri["gam_p50"] == mri["write_rms"] == 1.0
    assert mri["rot_deg_mean"] == 0.0
    assert mri["rc_min_global"] == mri["rc_min_deep"]
    assert collect_v23_steps_mri([step]) == {}


def test_master_dtype_and_frozen_kernel():
    assert verify_v23_kernels_sha256()[0]
    layer = torch.nn.Linear(128, 128)
    router = CleanCLBV23Step(128, 4, 1, 4, eps_pos=0)
    assert router.eps_pos == 0.0
    model = torch.nn.ModuleList([layer, router]).bfloat16()
    assert cast_clb_v23_fp32_(model) == [router]
    assert all(p.dtype == torch.float32 for p in router.parameters())
    assert layer.weight.dtype == torch.bfloat16
    assert not is_clean_clb_v23_param("net.W_20")
    assert not is_clean_clb_v23_param("not_W_enc")


def test_bad_group_width_and_controller_shape():
    for width, dh in ((129, 64), (128, 32)):
        with pytest.raises(ValueError, match="width"):
            CleanCLBV23Seed(width, dh=dh)
        with pytest.raises(ValueError, match="width"):
            CleanCLBV23Step(width, 1, 1, 4, dh=dh)
    with pytest.raises(ValueError, match="roles_out"):
        CleanCLBV23Step(128, 1, 1, 4, roles_out=2)
    with pytest.raises(ValueError, match="rank_h"):
        CleanCLBV23Step(128, 1, 1, 0)


@pytest.mark.parametrize("ports,roles", [(1, 1), (2, 3)])
@pytest.mark.parametrize("bias,cap", [(1.0, 0.08), (-2.0, 0.40), (0.0, 0.0), (1.0, 0.0)])
def test_einsum_asymmetric_carry_preserves_double_precision(ports, roles, bias, cap):
    x = torch.linspace(-1, 1, 64, dtype=torch.float64).view(1, 64)
    y = x.square()
    slots, scale = seed_4streams(x)
    channels = 10 + 4 * ports + 4 * roles
    static = x.new_zeros(1, 10 + 4 * ports)
    static[:, 6:10] = bias
    shared = -0.25 * y if ports == 2 else None
    new_slots, new_scale, readout = clean_clb_v23_step(
        slots,
        scale,
        y,
        x.new_zeros(4, 2, 1, 64),
        x.new_zeros(2, 1, 64),
        x.new_zeros(1, channels, 2 * (1 + ports)),
        x.new_zeros(1, 14 + ports, channels),
        static,
        x.new_zeros(roles, 1, 4),
        shared_out_g_d=shared,
        shared_enc_r_g_d=x.new_zeros(2, 1, 64) if shared is not None else None,
        eps_pos=cap if bias >= 0 else 0.08,
        eps_neg=cap if bias < 0 else 0.40,
        reverse_order=ports == 2,
    )
    # Use scalar double precision to catch implicit float32 conversion of the limits.
    a = 0.125 * bias
    u = a * 0.5 / math.hypot(a, 0.5)
    carry = 1.0 + (u * cap / math.hypot(u, cap) if cap else 0.0)
    expected = carry * x + y
    if shared is not None:
        expected += shared
    torch.testing.assert_close(readout, expected.expand(roles, 1, 64), rtol=0, atol=1e-13)
    recovered = new_slots * new_scale[:, None, None]
    torch.testing.assert_close(recovered, expected.expand(1, 4, 64), rtol=0, atol=1e-13)


def test_diagnostics_on_orthogonal_streams_and_known_routes():
    streams = torch.eye(4).expand(2, 8, 4, 4)
    anchor = streams[..., 0, :]
    out = diagnostics.compute_stream_mri(streams, x0_anchor=anchor, sample_tokens=4)
    assert out["erank"] == 4.0
    assert out["anchor_cos_x0"] == 1.0
    assert out["g_max"] == 0.0
    split = diagnostics.compute_stream_mri(
        u_fg=anchor.unsqueeze(2), m_mem=streams[..., 1:, :].unsqueeze(2)
    )
    assert split["erank"] == 4.0 and split["rho_m_u"] == 1.0
    assert not diagnostics.compute_loop_mri([anchor])
    loops = diagnostics.compute_loop_mri([anchor, 2 * anchor], sample_tokens=4)
    assert loops["loop_cos_mean"] == 1.0 and loops["norm_growth"] == 2.0
    assert not diagnostics.compute_moe_routing_mri([], 4)
    ids = torch.tensor([[0, 1], [2, 3]])
    routing = diagnostics.compute_moe_routing_mri([ids, ids.flip(-1)], 4)
    assert routing == {"moe_imb": 1.0, "moe_expert_cv": 0.0, "loop_exp_jaccard": 1.0}
    hybrid = diagnostics.compute_hybrid_mri(2 * anchor, anchor, sample_tokens=4)
    assert hybrid == {"hyb_lin_attn_ratio": 2.0, "hyb_lin_attn_abs_cos": 1.0}
    assert diagnostics.compute_shift_qk_gap(anchor, anchor) == 0.0


def test_controller_metrics_sample_large_inputs():
    out = diagnostics.compute_ctrl_mri(
        rot=torch.zeros(2, 6),
        gamma=torch.ones(2, 65536),
        rc=torch.ones(2, 4, 64),
        rot_kind="haar_dh",
    )
    assert out["rot_deg_p90"] == 0
    assert out["cum_gam"] == 1
    assert out["read_entropy_norm"] == 1


def test_meta_initialization_and_fp32_sharding(monkeypatch):
    from torch.distributed import fsdp

    with torch.device("meta"):
        step = CleanCLBV23Step(128, 8, 3, 4)
    assert step.W_enc.is_meta
    calls = []
    monkeypatch.setattr(fsdp, "fully_shard", lambda m, **kw: calls.append((m, kw)))
    wrapper.shard_clb_v23_fp32_([])
    assert not calls
    wrapper.shard_clb_v23_fp32_([step], reshard_after_forward=True)
    [(module, options)] = calls
    assert module is step
    assert options["reshard_after_forward"]
    policy = options["mp_policy"]
    assert policy.param_dtype == policy.reduce_dtype == torch.float32
    assert not policy.cast_forward_inputs


def test_frozen_kernel_loaded_once_and_fails_closed(monkeypatch):
    assert wrapper._load_frozen_v23_kernels_s4() is wrapper._kernels_s4
    monkeypatch.setattr(wrapper.inspect, "getsourcefile", lambda _: None)
    assert verify_v23_kernels_sha256() == (False, "")
    monkeypatch.delitem(wrapper.sys.modules, wrapper._kernels_s4.__name__)
    monkeypatch.setattr(wrapper.importlib.util, "spec_from_file_location", lambda *_: None)
    with pytest.raises(ImportError, match="Cannot load frozen"):
        wrapper._load_frozen_v23_kernels_s4()


def test_controller_casts_state_to_sublayer_dtype():
    step = CleanCLBV23Step(64, 4, 1, 4)
    y = torch.randn(1, 4, 64)
    slots, _, u = CleanCLBV23Seed(64)(y)
    with torch.no_grad():
        step.W_2.normal_()
    args = (u, y, step.W_enc, step.W_2, step.W_geo, step.p_0, step.R_c_next, 1, 1, 4, 64, 4)
    actual = wrapper._pure_ctrl_and_params(slots.double(), *args)
    expected = wrapper._pure_ctrl_and_params(slots.float(), *args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layer", [0, 1])
def test_opt_in_routes_and_bounded_snapshots(layer, monkeypatch):
    """Check dispatch using CPU reference functions for both kernel destinations."""
    monkeypatch.setenv("CLB_GATHER", "1")
    monkeypatch.setattr(wrapper, "can_use_v17_triton", lambda *args: True)
    monkeypatch.setattr(wrapper, "triton_v23_opt_seed", wrapper.ref_v17_seed)
    monkeypatch.setattr(wrapper, "triton_v23_opt_step", wrapper.ref_v17_step)
    monkeypatch.setattr(wrapper, "_can_run_compiled", lambda *args: True)
    monkeypatch.setattr(
        wrapper, "_COMPILED_CTRL_V23", {1: wrapper._ctrl_v23_m1, 4: wrapper._ctrl_v23_m4}
    )
    step = CleanCLBV23Step(64, 4, layer, 4)
    x = torch.ones(1, 257, 64)
    slots, scales, u = CleanCLBV23Seed(64)(x)
    _, _, result = step(slots, scales, x, u, u_is_unit_rms=True, record_ctrl=True)
    torch.testing.assert_close(result, 2 * x)
    assert step._last_ctrl_snap[2].shape == (128, 1, step.c_dim)


def test_einsum_parity_against_moe_plugin(capsys):
    pytest.importorskip("moe.model")
    script = Path(__file__).resolve().parents[1] / "clean_clb_v23_einsum_minimal.py"
    with torch.random.fork_rng(devices=[]):
        runpy.run_path(str(script), run_name="__main__")
    assert "ALL FP64 PARITY CHECKS PASSED" in capsys.readouterr().out
