# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P0 FP8 backbone with v2.1 direct Clean-CLB and no Butterfly-O or extra RoPE."""

import torch
from fp8 import project
from torch import Tensor, nn
from torch.nn import functional as F

from clean_clb.wrappers import CleanCLBSeed, CleanCLBStep


def norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos + b * sin, -a * sin + b * cos], -1)


def attention(
    u: Tensor, cos: Tensor, sin: Tensor, q0: Tensor, k0: Tensor, v0: Tensor, wo: Tensor, fp8: bool
) -> tuple[Tensor, Tensor]:
    # One readout supplies all three projections in every CLB arm.
    readout = norm(u)
    shape = (*readout.shape[:-1], readout.shape[-1] // 128, 128)
    q = rotary(project(readout, q0, fp8).view(shape), cos, sin)
    k = rotary(project(readout, k0, fp8).view(shape), cos, sin)
    v = project(readout, v0, fp8).view(shape)
    out = F.scaled_dot_product_attention(
        (norm(q) * 1.2).transpose(1, 2), (norm(k) * 1.2).transpose(1, 2), v.transpose(1, 2), is_causal=True
    )
    return project(out.transpose(1, 2).contiguous().view_as(readout), wo, fp8), readout


def mlp(u: Tensor, up: Tensor, down: Tensor, fp8: bool) -> Tensor:
    m = norm(u)
    gate, values = project(m, up, fp8).chunk(2, dim=-1)
    return project(F.silu(gate) * values, down, fp8)


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, tier: str, i: int, layers: int, fp8: bool) -> None:
        super().__init__()
        self.fp8 = fp8
        self.weights = nn.ParameterList()
        for rows, cols in [(dim, dim)] * 4 + [(2 * hidden, dim), (dim, hidden)]:
            w = torch.empty(rows, cols, device="cuda")
            nn.init.normal_(w, std=cols**-0.5)
            self.weights.append(nn.Parameter(w))
        self.seed = self.step = None
        self.last = i == layers - 1
        if tier != "dense":
            streams = int(tier[1])
            with torch.device("cuda"):
                if i == 0:
                    self.seed = CleanCLBSeed(width=dim, streams=streams, attn_roles=1, scale_locked=True)
                self.step = CleanCLBStep(
                    width=dim,
                    n_layer=layers,
                    layer_idx=i,
                    streams=streams,
                    n_roles_out=1,
                    rank_h=128,
                    use_wphi=False,
                    scale_locked=True,
                )

    def forward(self, x: Tensor | tuple, cos: Tensor, sin: Tensor) -> Tensor | tuple:
        state = compute(x, cos, sin, tuple(self.weights), self.fp8, self.seed, self.step)
        return state[2] if self.step is not None and self.last else state


def compute(
    x: Tensor | tuple,
    cos: Tensor,
    sin: Tensor,
    weights: tuple[Tensor, ...],
    fp8: bool,
    seed: CleanCLBSeed | None,
    step: CleanCLBStep | None,
) -> Tensor | tuple:
    q0, k0, v0, wo, up, down = weights
    if step is None:
        h = x + attention(x, cos, sin, q0, k0, v0, wo, fp8)[0]
        return h + mlp(h, up, down, fp8)
    xh, sc, u = seed(x) if seed is not None else x
    assert sc is not None
    y, mean = attention(u, cos, sin, q0, k0, v0, wo, fp8)
    z = mlp(u + y, up, down, fp8)
    # The measured dense model has one CLB update per block.
    return step(xh, sc, y + z, mean)


class Model(nn.Module):
    def __init__(self, tier: str, *, smoke: bool) -> None:
        super().__init__()
        self.dim, hidden, layers, vocab = (256, 896, 3, 1024) if smoke else (4096, 14336, 32, 32768)
        self.embed = nn.Embedding(vocab, self.dim, device="cuda")
        self.head = nn.Linear(self.dim, vocab, bias=False, device="cuda")
        self.blocks = nn.ModuleList()
        for i in range(layers):
            torch.manual_seed(1234 + i)
            self.blocks.append(Block(self.dim, hidden, tier, i, layers, not smoke))

    def forward(self, tokens: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.head(norm(x))
