# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Batch the plain Adam group for throughput tests with a fixed set of gradients."""

import logging

import torch
from moe import optim


@torch.no_grad()
def batched_adam(group: dict) -> None:
    params = [p for p in group["params"] if p.grad is not None]
    if not params:
        raise ValueError("Adam group has no gradients")
    if any(p.dtype != torch.float32 or p.grad.dtype != torch.float32 for p in params):
        raise ValueError("expected FP32 optimizer shards")
    # All plain Adam parameters have the same schedule and step. Keep local
    # FP32 views for this run only. This state cannot resume a checkpoint.
    local = optim._local
    b1, b2 = group["beta1"], group["beta2"]
    if "shards" not in group:
        group["params_in_use"] = tuple(map(id, params))
        group["shards"] = [local(p) for p in params]
        group["m"] = [torch.zeros_like(w) for w in group["shards"]]
        group["v"] = [torch.zeros_like(w) for w in group["shards"]]
        group["t"] = 0
    if group["params_in_use"] != tuple(map(id, params)):
        raise ValueError("Adam shard list changed")
    group["t"] += 1
    t, m, v = group["t"], group["m"], group["v"]
    grad = [local(p.grad) for p in params]
    torch._foreach_mul_(m, b1)
    torch._foreach_add_(m, grad, alpha=1 - b1)
    torch._foreach_mul_(v, b2)
    torch._foreach_addcmul_(v, grad, grad, value=1 - b2)
    update = torch._foreach_div(m, 1 - b1**t)
    denom = torch._foreach_div(v, 1 - b2**t)
    torch._foreach_sqrt_(denom)
    torch._foreach_add_(denom, group["eps"])
    torch._foreach_div_(update, denom)
    torch._foreach_add_(group["shards"], update, alpha=-group["lr"])


@torch.no_grad()
def step(self: optim.MuonH, closure=None) -> None:
    if closure is not None:
        raise RuntimeError("benchmark does not use closures")
    for group in self.param_groups:
        if group["kind"] == "adam":
            batched_adam(group)
        else:
            # MuonH and AdamH normalize each matrix separately.
            for param in group["params"]:
                if param.grad is None:
                    continue
                if group["kind"] == "muonh":
                    self._muonh(param, group)
                else:
                    self._adam(param, group, hyperball=True)


def check_adam() -> None:
    torch.manual_seed(404)
    w = [torch.randn(n, 64, device="cuda") for n in [0, 1, 32, 256, 64]]
    opts = [
        optim.MuonH(
            [(f"router.{i}", torch.nn.Parameter(x.clone())) for i, x in enumerate(w)],
            adam_lr=1e-3,
            muonh_lr=1e-4,
            beta1=0.9062,
            beta2=0.99,
            eps=1e-8,
        )
        for _ in range(2)
    ]
    ref, fast = [o.param_groups[0]["params"] for o in opts]
    for i in range(40):
        for p, q in zip(ref, fast):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for o in opts:
            o.set_schedule((i + 1) / 50)
        opts[0].step()
        step(opts[1])
    for p, q in zip(ref, fast):
        torch.testing.assert_close(p, q, rtol=2e-6, atol=2e-7)
    logging.warning(
        "Adam 40 updates max abs difference %.8g",
        max((p - q).detach().abs().max().item() for p, q in zip(ref, fast) if p.numel()),
    )


if __name__ == "__main__":
    check_adam()
