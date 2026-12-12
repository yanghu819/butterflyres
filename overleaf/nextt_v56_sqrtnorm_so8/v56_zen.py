"""V56-SqrtNorm (9-Line Unified Butterfly-SO(8) Residual Architecture).

Pure-depth residual working memory (zero temporal ops, strict causal):
  - Zero x0_hat, zero DynamicReadout, zero inv_x cascade, zero exp/log/pow/tanh/sigmoid
  - Walsh-8 orthogonal W_c init (1.0 + 0.5*sign*WALSH_8) at zero FLOPs/latency cost
  - Stateless ReadRouter [e_x, s_r] (16G -> R -> n_roles * 8G; 3 on Attn, 1 on MLP)
  - Exact 64D Match WriteRouter [m, s_y, e_x, dr_mean] (32G -> R -> 28G), m = <X_hat, y_hat>
  - Square-Root Branch Norm: y_eff = gamma_y * y / sqrt(rms(y) + eps), eps=1e-3, gamma_y init 2/sqrt(2*L)
  - 1-Line Static Readout: out = sum_i(readout_r[i] * X[i])
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .v56_zen_kernels import (
    can_use_v56_triton,
    triton_v56_read_reduce,
    triton_v56_read_stats,
    triton_v56_write_nextstats,
    triton_v56_write_stats,
)



_WALSH_8 = (
    ( 1.0,  1.0,  1.0,  1.0, -1.0, -1.0, -1.0, -1.0),
    ( 1.0,  1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0),
    ( 1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0),
    ( 1.0, -1.0,  1.0, -1.0,  1.0, -1.0,  1.0, -1.0),
    ( 1.0, -1.0,  1.0, -1.0, -1.0,  1.0, -1.0,  1.0),
    ( 1.0, -1.0, -1.0,  1.0,  1.0, -1.0, -1.0,  1.0),
    ( 1.0, -1.0, -1.0,  1.0, -1.0,  1.0,  1.0, -1.0),
)


def _rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


def make_v56_state(x0_flat: torch.Tensor, groups: int) -> torch.Tensor:
    B, T, D = x0_flat.shape
    return x0_flat.view(B, T, groups, 1, D // groups).expand(B, T, groups, 8, D // groups).contiguous()


def _butterfly_so8(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    c = torch.cos(theta).unsqueeze(-1)
    s = torch.sin(theta).unsqueeze(-1)
    stages = ((1, 0), (2, 4), (4, 8))
    if reverse:
        stages = stages[::-1]
    B, T, G, _, Dh = x.shape
    for stride, offset in stages:
        xr = x.view(B, T, G, 8 // (2 * stride), 2, stride, Dh)
        a, b = xr[:, :, :, :, 0], xr[:, :, :, :, 1]
        ck = c[:, :, :, offset : offset + 4].view(B, T, G, 8 // (2 * stride), stride, 1)
        sk = s[:, :, :, offset : offset + 4].view(B, T, G, 8 // (2 * stride), stride, 1)
        x = torch.stack((a * ck - b * sk, a * sk + b * ck), dim=4).reshape(B, T, G, 8, Dh)
    return x


def _v56_read_glob_impl(
    e_x: torch.Tensor, s_r: torch.Tensor,
    w1: torch.Tensor, w2: torch.Tensor,
    n_roles: int, groups: int, rank: int, dt: torch.dtype,
):
    B, T = e_x.shape[0], e_x.shape[1]
    ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, -1).to(dt)
    h_r = _rms_norm(F.silu(F.linear(ctx_r, w1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
    dr = (F.linear(h_r, w2.to(dt)).float() * (rank ** -0.5)).view(B, T, n_roles, groups, 8)
    dr_mean = dr[:, :, 0] if n_roles == 1 else dr.mean(dim=2)
    return dr, dr_mean


def _v56_write_glob_impl(
    m_in: torch.Tensor, s_y: torch.Tensor, e_x: torch.Tensor, dr_mean: torch.Tensor,
    yh: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, gamma_y: torch.Tensor,
    groups: int, rank: int, dt: torch.dtype,
):
    B, T = yh.shape[0], yh.shape[1]
    ctx_w = torch.cat((m_in, s_y, e_x, dr_mean), dim=-1).reshape(B, T, -1).to(dt)
    h_w = _rms_norm(F.silu(F.linear(ctx_w, w1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
    post = (F.linear(h_w, w2.to(dt)).float() * (rank ** -0.5)).view(B, T, groups, 28)
    theta, dw, g = post.split((12, 8, 8), dim=-1)

    yhf = yh.float()
    ms_D = yhf.square().mean(dim=(-2, -1), keepdim=True)
    y_eff = (yhf * torch.rsqrt(torch.sqrt(ms_D + 1e-3)) * gamma_y.float()).to(dt)
    return theta, dw, g, y_eff


def _v56_readout_impl(X: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    B, T, G, _, Dh = X.shape
    return (X.float() * r.float()).sum(dim=-2).to(X.dtype).reshape(B, T, G * Dh)


_V56_READ_GLOB = _v56_read_glob_impl
_V56_WRITE_GLOB = _v56_write_glob_impl
_V56_READOUT = _v56_readout_impl


def compile_v56_routers(**kw):
    global _V56_READ_GLOB, _V56_WRITE_GLOB, _V56_READOUT
    _V56_READ_GLOB = torch.compile(_v56_read_glob_impl, **kw)
    _V56_WRITE_GLOB = torch.compile(_v56_write_glob_impl, **kw)
    _V56_READOUT = torch.compile(_v56_readout_impl, **kw)


class V56ZenSublayer(nn.Module):
    def __init__(
        self,
        width: int,
        groups: int,
        n_roles: int,
        rank: int,
        sublayer_idx: int,
        num_sublayers: int,
    ):
        super().__init__()
        assert width % groups == 0 and n_roles in (1, 3)
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = 8
        self.n_roles = int(n_roles)
        self.rank = int(rank)
        self.sublayer_idx = int(sublayer_idx)
        self.reverse_bf = (self.sublayer_idx % 2 == 1)
        self.c0 = 2.0 * (float(num_sublayers) ** -0.5)

        self.R_c = nn.Parameter(torch.empty(self.n_roles, groups, 8, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, 8, self.dh))
        self.K = nn.Parameter(torch.empty(groups, 8, self.dh))
        self.gamma_y = nn.Parameter(torch.empty(groups, self.dh))

        self.W_r1 = nn.Parameter(torch.empty(self.rank, groups * 16))
        self.W_r2 = nn.Parameter(torch.empty(groups * self.n_roles * 8, self.rank))

        self.W_p1 = nn.Parameter(torch.empty(self.rank, groups * 32))
        self.W_p2 = nn.Parameter(torch.empty(groups * 28, self.rank))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        if self.R_c.device.type == "meta":
            return
        dev, dt = self.R_c.device, self.R_c.dtype
        eta_r = torch.randn(self.R_c.shape, device=dev, dtype=dt, generator=generator) * 0.02
        eta_r -= eta_r.mean(dim=2, keepdim=True)
        self.R_c.copy_(0.125 + eta_r)

        s = self.sublayer_idx
        sign = 1.0 if ((s // 7) % 2 == 0) else -1.0
        z = torch.tensor(_WALSH_8[s % 7], device=dev, dtype=torch.float32).view(1, 8, 1)
        w_base = (1.0 + 0.5 * sign * z).to(dt)
        eta_w = torch.randn(self.W_c.shape, device=dev, dtype=dt, generator=generator) * 0.02
        eta_w -= eta_w.mean(dim=1, keepdim=True)
        self.W_c.copy_(w_base + eta_w)

        self.K.copy_(torch.randn(self.K.shape, device=dev, dtype=dt, generator=generator) * 0.5)
        self.gamma_y.fill_(self.c0)
        self.W_r1.copy_(torch.randn(self.W_r1.shape, device=dev, dtype=dt, generator=generator) * (self.W_r1.shape[1] ** -0.5))
        self.W_p1.copy_(torch.randn(self.W_p1.shape, device=dev, dtype=dt, generator=generator) * (self.W_p1.shape[1] ** -0.5))
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read(self, X: torch.Tensor, pre_stats=None):
        B, T, G, _, Dh = X.shape
        dt = X.dtype
        use_triton = can_use_v56_triton(X)
        if use_triton:
            e_x, s_r, inv_x = pre_stats if pre_stats is not None else triton_v56_read_stats(X, self.K)
            dr, dr_mean = _V56_READ_GLOB(e_x, s_r, self.W_r1, self.W_r2, self.n_roles, G, self.rank, dt)
            u = triton_v56_read_reduce(X, self.R_c, dr)
            out = u[0].reshape(B, T, G * Dh) if self.n_roles == 1 else tuple(u[i].reshape(B, T, G * Dh) for i in range(self.n_roles))
            return out, (inv_x, e_x, dr_mean)

        Xf = X.float()
        X_hat = _rms_norm(Xf, dim=(-2, -1), eps=1e-6)
        xm = X_hat.mean(dim=-2, keepdim=True)
        e_x = (X_hat * xm).mean(dim=-1)
        s_r = (X_hat * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        dr, dr_mean = _v56_read_glob_impl(e_x, s_r, self.W_r1, self.W_r2, self.n_roles, G, self.rank, dt)
        rcf = self.R_c.float()
        outs = [
            ((rcf[i] + dr[:, :, i].unsqueeze(-1)) * Xf).sum(dim=-2).to(dt).reshape(B, T, G * Dh)
            for i in range(self.n_roles)
        ]
        return (outs[0] if self.n_roles == 1 else tuple(outs)), (X_hat, e_x, dr_mean)

    def write(self, X: torch.Tensor, y: torch.Tensor, carry, next_K=None):
        B, T, G, _, Dh = X.shape
        dt = X.dtype
        yh = y.view(B, T, G, Dh)
        if can_use_v56_triton(X):
            inv_x, e_x, dr_mean = carry
            m_val, s_y = triton_v56_write_stats(X, yh, self.K, inv_x)
            theta, dw, g, y_eff = _V56_WRITE_GLOB(
                m_val, s_y, e_x, dr_mean, yh, self.W_p1, self.W_p2, self.gamma_y, G, self.rank, dt,
            )
            res = triton_v56_write_nextstats(X, y_eff, theta, self.W_c, dw, g, next_K, self.reverse_bf)
            return (res[0], res[1:]) if next_K is not None else (res, None)

        X_hat, e_x, dr_mean = carry
        yhf = yh.float()
        y_hat = _rms_norm(yhf, dim=-1, eps=1e-2)
        m_val = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        theta, dw, g, y_eff = _v56_write_glob_impl(
            m_val, s_y, e_x, dr_mean, yh, self.W_p1, self.W_p2, self.gamma_y, G, self.rank, dt,
        )
        x_rot = _butterfly_so8(X.float(), theta, reverse=self.reverse_bf)
        out_x = (x_rot * (1.0 + g).unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * y_eff.float().unsqueeze(-2)).to(dt)
        return out_x, None


class V56ZenReadout(nn.Module):
    def __init__(self, width: int, groups: int):
        super().__init__()
        self.groups, self.streams, self.dh = groups, 8, width // groups
        self.readout_r = nn.Parameter(torch.empty(groups, 8, self.dh))

    @torch.no_grad()
    def reset_parameters(self, generator: torch.Generator | None = None) -> None:
        if self.readout_r.device.type == "meta":
            return
        eta = torch.randn(self.readout_r.shape, device=self.readout_r.device, dtype=self.readout_r.dtype, generator=generator) * 0.02
        eta -= eta.mean(dim=1, keepdim=True)
        self.readout_r.copy_(0.125 + eta)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        fn = _V56_READOUT if can_use_v56_triton(X) else _v56_readout_impl
        return fn(X, self.readout_r)
