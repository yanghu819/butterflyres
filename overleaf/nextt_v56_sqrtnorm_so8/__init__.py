"""V56-Zen Ultra-Minimalist Butterfly-SO(8) Residual Architecture."""
from __future__ import annotations

import torch
from torch import nn

from nexttransformer.models.backbone import apply_rotary_emb, norm
from nexttransformer.models.lm import ReferenceLM
from nanochat.flash_attention import flash_attn

from .v56_zen import (
    V56ZenReadout,
    V56ZenSublayer,
    compile_v56_routers,
    make_v56_state,
)
from .v56_zen_kernels import can_use_v56_triton, can_use_v56_triton as can_use_butterfly_triton

frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


def _rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


class V56ZenSO8Model(ReferenceLM):
    def __init__(self, config):
        super().__init__(config)
        streams = int(config.option("streams"))
        groups = int(config.option("groups"))
        rank = int(config.option("rank"))
        attn_roles = int(config.option("attn_roles"))
        assert streams == 8 and attn_roles in (1, 3)
        self.bf_streams = 8
        self.bf_groups = groups
        self.bf_attn_roles = attn_roles
        n_sub = 2 * config.layers
        sublayers = [
            V56ZenSublayer(
                width=config.width,
                groups=groups,
                n_roles=(attn_roles if s % 2 == 0 else 1),
                rank=rank,
                sublayer_idx=s,
                num_sublayers=n_sub,
            )
            for s in range(n_sub)
        ]
        self.residual_maps = nn.ModuleList([*sublayers, V56ZenReadout(config.width, groups)])

    def _attention_branch_qkv(self, u_q, u_k, u_v, idx, physical):
        c = self.config
        B, T, _ = u_q.shape
        attn = self.transformer.h[physical].attn
        ve = self.value_embeds[str(physical)](idx).to(u_q.dtype) if str(physical) in self.value_embeds else None
        window = self._window(physical, c.n_layer)
        if u_q is u_k and u_k is u_v:
            xq = xk = xv = norm(u_q)
        else:
            xq, xk, xv = norm(u_q), norm(u_k), norm(u_v)
        q = attn.c_q(xq).view(B, T, attn.n_head, attn.head_dim)
        k = attn.c_k(xk).view(B, T, attn.n_kv_head, attn.head_dim)
        v = attn.c_v(xv).view(B, T, attn.n_kv_head, attn.head_dim)
        if ve is not None:
            ve = ve.view(B, T, attn.n_kv_head, attn.head_dim)
            gate = 3 * torch.sigmoid(attn.ve_gate(xv[..., :attn.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = self.cos[:, :T], self.sin[:, :T]
        q = _rms_norm(apply_rotary_emb(q, cos, sin).float(), dim=-1, eps=1e-6).to(q.dtype) * 1.2
        k = _rms_norm(apply_rotary_emb(k, cos, sin).float(), dim=-1, eps=1e-6).to(k.dtype) * 1.2
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window)
        y = attn.c_proj(y.contiguous().view(B, T, -1))
        self._record("block", physical=physical, virtual=physical, window=window[0], tokens=idx.numel(),
                     sequence_len=T, ve=ve is not None, mixer="softmax", residual=c.method)
        return y

    def _ordinary_hidden(self, idx):
        from . import v56_zen as _ab
        _ab.can_use_v56_triton = can_use_butterfly_triton

        x0_flat = self._embed_reference(idx)
        X = make_v56_state(x0_flat, self.bf_groups)
        sublayers = self.residual_maps[:-1]
        readout = self.residual_maps[-1]
        n_sub = len(sublayers)
        chain = can_use_butterfly_triton(X)
        pre_stats = None
        for s, rm in enumerate(sublayers):
            u, fb = rm.read(X, pre_stats=pre_stats)
            if s % 2 == 0:
                if rm.n_roles == 3:
                    y = self._attention_branch_qkv(u[0], u[1], u[2], idx, s // 2)
                else:
                    y = self._attention_branch_qkv(u, u, u, idx, s // 2)
            else:
                y = self.transformer.h[s // 2].mlp(norm(u))
            next_k = sublayers[s + 1].K if (chain and s + 1 < n_sub) else None
            X, pre_stats = rm.write(X, y, fb, next_K=next_k)
            self._record("residual_map", sublayer=s, streams=self.bf_streams, tokens=idx.numel())
        return readout(X), None


model = V56ZenSO8Model


@torch.no_grad()
def init(model):
    for mod in model.residual_maps:
        mod.reset_parameters()
    if next(model.parameters()).is_cuda:
        compile_v56_routers(dynamic=False)


def check(config):
    if (
        config.option("streams") != 8
        or config.option("rank") < 1
        or config.option("attn_roles") not in (1, 3)
        or config.width % config.option("groups") != 0
        or config.window_pattern != "L"
    ):
        raise ValueError("invalid v56_zen_so8 config")
