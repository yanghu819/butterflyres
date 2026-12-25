# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pack same-Adam-group controller tensors before sharding. No change to CLB shapes or ranks."""

import copy
import logging

import torch
from moe.optim import group_of
from moe.plugins import config_for, module
from torch import nn

clb = module("clean_clb")
CleanCLBSeed, CleanCLBSublayer = clb.CleanCLBSeed, clb.CleanCLBSublayer


def _view(key: str) -> property:
    def unpack(bank: "Bank") -> torch.Tensor:
        lo, hi, shape = bank.view_specs[key]
        return bank.packed[lo:hi].view(shape)

    return property(unpack)


class Bank(nn.Module):
    """Give FSDP one Adam parameter per CLB router.

    Resolve views on each read. FSDP swaps the local shard for a gathered
    tensor before forward, so a view cached at construction would go stale.
    """

    def __init__(self, router: nn.Module) -> None:
        super().__init__()
        tensors = []
        self.view_specs = {}
        offset = 0
        for key, value in router.named_parameters():
            assert group_of("router." + key, value) == "adam"
            tensors.append(value.detach().reshape(-1))
            self.view_specs[key] = (offset, offset + value.numel(), value.shape)
            offset += value.numel()
        self.packed = nn.Parameter(torch.cat(tensors))
        assert group_of("router.packed", self.packed) == "adam"

    # Explicit properties let Dynamo trace each view with a constant offset.
    W_u = _view("W_u")
    W_y = _view("W_y")
    W_phi = _view("W_phi")
    W_x = _view("W_x")
    g_sem = _view("g_sem")
    W_2_glob = _view("W_2_glob")
    W_2_grp = _view("W_2_grp")
    W_geo = _view("W_geo")
    p_0_glob = _view("p_0_glob")
    p_0_grp = _view("p_0_grp")
    r_c_glob = _view("r_c_glob")
    r_c_grp = _view("r_c_grp")
    r_c_chan = _view("r_c_chan")
    r_c0_glob = _view("r_c0_glob")
    r_c0_grp = _view("r_c0_grp")
    r_c0_chan = _view("r_c0_chan")


def pack(model: nn.Module) -> nn.Module:
    for layer in list(model.modules()):
        if isinstance(layer, (CleanCLBSeed, CleanCLBSublayer)):
            layer.router = Bank(layer.router)
    return model


def check() -> None:
    torch.manual_seed(170)
    for name in ("d768-240tpp", "d1024-240tpp"):
        cfg = config_for("clean_clb", name)
        seed = CleanCLBSeed(cfg).cuda()
        step = CleanCLBSublayer(cfg, 1).cuda()
        seed.reset_parameters()
        step.reset_parameters()
        with torch.no_grad():
            for p in step.parameters():
                if p.detach().abs().max() == 0:
                    p.normal_(std=0.05)
        x, y, weight = [torch.randn(2, 32, cfg.width, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        original = nn.ModuleList([seed, step])
        packed = pack(copy.deepcopy(original))
        for layer in packed:
            layer.compile(fullgraph=True, dynamic=False)

        def run(pair):
            x0 = x.detach().clone().requires_grad_()
            y0 = y.detach().clone().requires_grad_()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xh, sc, u = pair[0](x0)
                assert xh.dtype == torch.float32, "set CLB_TUNED=1 with the patched v6 plugin"
                out = pair[1](xh, sc, y0, u)[2]
            (out.float() * weight).sum().backward()
            return out.detach(), x0.grad, y0.grad, torch.cat([p.grad.flatten() for p in pair.parameters()])

        errors = []
        for ref, actual in zip(run(original), run(packed)):
            errors.append(((ref.float() - actual.float()).norm() / ref.float().norm().clamp_min(1e-8)).item())
        logging.warning("CLB packed %s compiled relative L2 (out, x, y, parameters) %s", name, errors)
        if not all(e < 0.01 for e in errors):
            raise RuntimeError("packing or compilation mismatch")


if __name__ == "__main__":
    check()
