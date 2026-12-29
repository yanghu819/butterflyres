# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NextTransformer moe/model.py at 9037d07. See LICENSE.NextTransformer.
"""Keep all eight original rows for each router quantile with two four-row microbatches."""

import logging

import torch
import torch.nn.functional as F
from moe.model import Router

_original_balance = Router.balance


def forward(self: Router, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
    c = self.config
    logits = F.linear(x, self.weight.to(x.dtype)).float()
    biased = logits + self.bias.to(x.dtype).float()
    values, chosen = torch.topk(biased, c.top_k + 1, dim=-1)
    index = chosen[:, : c.top_k]
    gates = torch.sigmoid(logits.gather(-1, index))
    gates = (gates * (c.routing_renorm_sum / (gates.sum(-1, keepdim=True) + 1e-9))).to(x.dtype)
    if self.training:
        with torch.no_grad():
            group = c.qb_group_rows * (self.tokens_per_row or x.size(0))
            # QB needs the quantile over the original eight rows. Averaging
            # two four-row quantiles would bias the next routing update.
            scores = logits - values[:, c.top_k :]
            if group % scores.size(0):
                raise ValueError("micro-batches must evenly divide a QB group")
            if not hasattr(self, "pending_scores"):
                self.pending_scores = []
            self.pending_scores.append(scores)
            if len(self.pending_scores) * scores.size(0) == group:
                s = torch.cat(self.pending_scores).view(-1, group, c.routed_experts)
                self.pending_scores.clear()
                q = max(1, group * c.top_k // c.routed_experts)
                beta = torch.topk(s, q, dim=1).values[:, -1]
                self.beta_sum += beta.sum(0)
                self.beta_count += beta.size(0)
            self.load += torch.bincount(index.flatten(), minlength=c.routed_experts).float()
    return index, gates, None


@torch.no_grad()
def balance(self: Router, beta_sum: torch.Tensor, beta_count: torch.Tensor) -> None:
    """Set the bias from the mean group quantiles of the last update (Marin's QB update)."""
    if getattr(self, "pending_scores", None):
        raise RuntimeError("incomplete QB group")
    _original_balance(self, beta_sum, beta_count)


def install() -> None:
    Router.forward = forward
    Router.balance = balance


if __name__ == "__main__":
    from moe.plugins import config_for

    cfg = config_for("baseline", "d1024-240tpp")
    torch.manual_seed(42)
    r = Router(cfg, 0).to("cuda")
    r.tokens_per_row = cfg.sequence_len
    torch.nn.init.normal_(r.weight, std=0.02)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        x = torch.randn(8 * cfg.sequence_len, cfg.width, device="cuda", dtype=torch.bfloat16)
        choices, gates, _ = r(x)
        bufs = (r.beta_sum, r.beta_count, r.load)
        old = [v.clone() for v in bufs]
        for buf in bufs:
            buf.zero_()
        install()
        items = [r(chunk) for chunk in x.chunk(2)]
        assert not r.pending_scores
        for ref, val in zip(
            old + [choices, gates], list(bufs) + [torch.cat(z) for z in zip(*items) if z[0] is not None]
        ):
            torch.testing.assert_close(val, ref, rtol=0, atol=0)
    logging.warning("QB MB8 vs MB4 identical routing indices, gates, quantile sums, counts and loads")
