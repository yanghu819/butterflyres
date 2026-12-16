"""Qwen3 130M base + open-source NextTransformer ButterflyRes (`qwen3_plus_butterfly_res`).

Pure-residual iso-parameter ablation for SWE-PreTrain (`~22.78M` non-embedding parameters, strictly
<= the `22.82M` Dense Qwen3 baseline; 0 temporal convolutions, 0 n-gram tables, 0 value embeddings,
0 logit softcap, 0 attention edits):
  - Replaces the single additive residual stream with 8 strictly token-wise parallel streams
    partitioned into `G = 8` channel groups of width `Dh = 64` (`X in [1, N, G=8, S=8, Dh=64]`).
  - Exact 3-stage, 12-angle hypercube Butterfly-Givens SO(8) orthogonal rotation
    (alternating strides `(1,2,4) <-> (4,2,1)`, `det = +1`, exact norm preservation, zero Sinkhorn).
  - Uncaged adaLN-Zero `ReadRouter` (`rank = 40`, zero-init output projection) producing 3 distinct
    stream mixes for Attention `(u_q, u_k, u_v)` and 1 mix for MLP `(u_m)`.
  - Match-routed `WriteRouter` with exact Step-0 identity:
    `X <- (1 + g) * ButterflySO8(X, theta) + (W_c + dw) * y`
  - Fused single-warp Triton kernels (`kernels.py`, identical to `yanghu819/butterflyres`) with
    exact pure-PyTorch CPU/non-CUDA fallback.

Scoring interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from butterfly_kernels import (
    can_use_butterfly_triton,
    triton_butterfly_bf_write_nextstats,
    triton_butterfly_read_reduce,
    triton_butterfly_read_stats,
    triton_butterfly_write_stats,
)

BOS_ID, EOS_ID = 128000, 128001
CONFIG = dict(
    vocab=128256,
    hidden=512,
    inter=1728,      # iso-parameter match: 22,784,256 non-emb params (vs 22,820,096 Dense Qwen3)
    layers=6,
    heads=8,
    kv_heads=8,
    head_dim=64,
    rope_theta=500000.0,
    eps=1e-5,
    seq_len=32768,
    bf_streams=8,
    bf_groups=8,     # 8 * 64 = 512, matching Dh=64 fused single-warp Triton kernel
    bf_rank=40,
)

_FA3 = None


def fa3():
    global _FA3
    if _FA3 is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=1)
    return _FA3


def rms_norm(x, w, eps):
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=eps).to(x.dtype)


def _bf_rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


def _butterfly_so8(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Exact 3-stage hypercube Butterfly-Givens SO(8) rotation on x [B, T, G, 8, Dh]."""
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


class ButterflySublayer(nn.Module):
    """Exact open-source NextTransformer ButterflyRes sublayer (ReadRouter + SO(8) WriteRouter)."""

    def __init__(self, width: int, groups: int, streams: int, n_roles: int, rank: int, reverse_bf: bool):
        super().__init__()
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = streams
        self.n_roles = n_roles
        self.ng = groups * streams
        self.rank = rank
        self.reverse_bf = reverse_bf
        self.n_angles = 12

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.W_r1 = nn.Parameter(torch.empty(rank, 2 * self.ng))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        self.W_p1 = nn.Parameter(torch.empty(rank, 4 * self.ng))
        self.W_p2 = nn.Parameter(torch.empty(groups * (self.n_angles + 2 * streams), rank))

    @torch.no_grad()
    def reset_parameters(self, generator=None) -> None:
        if self.R_c.device.type == "meta":
            return
        eta_r = torch.empty_like(self.R_c).normal_(0.0, 0.02, generator=generator)
        self.R_c.copy_((1.0 / self.streams) + eta_r - eta_r.mean(dim=-2, keepdim=True))
        eta_w = torch.empty_like(self.W_c).normal_(0.0, 0.02, generator=generator)
        self.W_c.copy_(1.0 + eta_w - eta_w.mean(dim=-2, keepdim=True))
        self.K.normal_(0.0, 0.5, generator=generator)
        self.W_r1.normal_(0.0, self.W_r1.shape[1] ** -0.5, generator=generator)
        self.W_p1.normal_(0.0, self.W_p1.shape[1] ** -0.5, generator=generator)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def read(self, X: torch.Tensor, pre_stats=None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        if can_use_butterfly_triton(X):
            e_x, s_r, inv_x = pre_stats if pre_stats is not None else triton_butterfly_read_stats(X, self.K)
            ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
            h_r = _bf_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
            dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
            u = triton_butterfly_read_reduce(X, self.R_c, dr)
            out = u[0].reshape(B * T, G * Dh) if self.n_roles == 1 else tuple(u[i].reshape(B * T, G * Dh) for i in range(self.n_roles))
            dr_mean = dr[:, :, 0] if self.n_roles == 1 else dr.mean(dim=2)
            return out, (inv_x, e_x, dr_mean)

        Xf = X.float()
        X_hat = _bf_rms_norm(Xf, dim=(-2, -1), eps=1e-6)
        e_x = (X_hat * X_hat.mean(dim=-2, keepdim=True)).mean(dim=-1)
        s_r = (X_hat * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(B, T, 2 * self.ng).to(dt)
        h_r = _bf_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, self.n_roles, G, N)
        if self.n_roles == 1:
            out = ((self.R_c[0].float() + dr[:, :, 0].unsqueeze(-1)) * Xf).sum(dim=-2).to(dt).reshape(B * T, G * Dh)
            dr_mean = dr[:, :, 0]
        else:
            out = tuple(((self.R_c[i].float() + dr[:, :, i].unsqueeze(-1)) * Xf).sum(dim=-2).to(dt).reshape(B * T, G * Dh) for i in range(self.n_roles))
            dr_mean = dr.mean(dim=2)
        return out, (X_hat, e_x, dr_mean)

    def write(self, X: torch.Tensor, y: torch.Tensor, fb, next_K=None):
        B, T, G, N, Dh = X.shape
        dt = X.dtype
        yh = y.view(B, T, G, Dh)

        if can_use_butterfly_triton(X):
            inv_x, e_x, dr_mean = fb
            m, s_y = triton_butterfly_write_stats(X, yh, self.K, inv_x)
            ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
            h_w = _bf_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
            post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
            theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
            res = triton_butterfly_bf_write_nextstats(X, yh, theta, self.W_c, dw, g, next_K, self.reverse_bf)
            return (res[0], res[1:]) if next_K is not None else (res, None)

        X_hat, e_x, dr_mean = fb
        Xf, yf = X.float(), yh.float()
        y_hat = _bf_rms_norm(yf, dim=-1, eps=1e-2)
        m = (X_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (Dh ** -0.5)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(B, T, 4 * self.ng).to(dt)
        h_w = _bf_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(B, T, G, self.n_angles + 2 * N)
        theta, dw, g = post.split((self.n_angles, N, N), dim=-1)
        x_rot = _butterfly_so8(Xf, theta, reverse=self.reverse_bf)
        return (x_rot * (1.0 + g).unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)).to(dt), None


class ButterflyReadout(nn.Module):
    def __init__(self, width: int, groups: int, streams: int):
        super().__init__()
        self.groups, self.streams, self.dh = groups, streams, width // groups
        self.readout_r = nn.Parameter(torch.empty(groups, streams, self.dh))

    @torch.no_grad()
    def reset_parameters(self, generator=None) -> None:
        if self.readout_r.device.type == "meta":
            return
        eta = torch.empty_like(self.readout_r).normal_(0.0, 0.02, generator=generator)
        self.readout_r.copy_((1.0 / self.streams) + eta - eta.mean(dim=-2, keepdim=True))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        B, T, G, _, Dh = X.shape
        return (X.float() * self.readout_r.float()).sum(dim=-2).to(X.dtype).reshape(B * T, G * Dh)


def rope_tables(T, head_dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    emb = torch.cat([freqs, freqs], -1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    xf = x.float()
    rot = torch.cat([-xf[..., d:], xf[..., :d]], -1)
    return (xf * cos[:, None] + rot * sin[:, None]).to(x.dtype)


def _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa):
    outs = []
    idx64 = torch.arange(64, device=q.device)
    for i in range(cu_seqlens.numel() - 1):
        a, b = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        L = b - a
        if L <= 0:
            continue
        pad = (-L) % 64
        Lp = L + pad
        qs = F.pad(q[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        ks = F.pad(k[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        vs = F.pad(v[a:b].transpose(0, 1).unsqueeze(0).float(), (0, 0, 0, pad))
        tiles = []
        for t0 in range(0, Lp, 64):
            t1 = t0 + 64
            mask = (t0 + idx64)[:, None] >= torch.arange(t1, device=q.device)[None, :]
            ot = F.scaled_dot_product_attention(qs[:, :, t0:t1], ks[:, :, :t1], vs[:, :, :t1],
                                                attn_mask=mask, enable_gqa=enable_gqa)
            tiles.append(ot)
        os_ = torch.cat(tiles, dim=2)
        outs.append(os_[0, :, :L, :].transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[2]))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        self.H, self.KV, self.hd, self.eps = H, KV, hd, c["eps"]
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attn_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))
        self.post_mlp_layernorm = nn.Parameter(torch.ones(D))
        self.q_norm = nn.Parameter(torch.ones(hd))
        self.k_norm = nn.Parameter(torch.ones(hd))

    def attn_branch(self, u_q, u_k, u_v, cos, sin, cu_seqlens, max_seqlen):
        q, k, v = _PRE_QKV(
            u_q, u_k, u_v, self.input_layernorm,
            self.q_proj.weight, self.k_proj.weight, self.v_proj.weight,
            self.q_norm, self.k_norm, cos, sin, self.H, self.KV, self.hd, self.eps,
        )
        if q.is_cuda:
            o = fa3().flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True)
            if isinstance(o, tuple):
                o = o[0]
        else:
            o = _cpu_varlen_causal_attn(q, k, v, cu_seqlens, enable_gqa=(self.H != self.KV))
        return _ATTN_OUT(o, self.o_proj.weight, self.post_attn_layernorm, self.eps)

    def mlp_branch(self, u_m):
        return _MLP_OUT(
            u_m, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_layernorm, self.eps,
        )


def block_pre_qkv(u_q, u_k, u_v, ln, wq, wk, wv, qn, kn, cos, sin, H: int, KV: int, hd: int, eps: float):
    N = u_q.shape[0]
    dt = u_q.dtype
    hq = rms_norm(u_q, ln, eps).to(dt)
    hk = rms_norm(u_k, ln, eps).to(dt)
    hv = rms_norm(u_v, ln, eps).to(dt)
    q = F.linear(hq, wq.to(dt)).view(N, H, hd)
    k = F.linear(hk, wk.to(dt)).view(N, KV, hd)
    v = F.linear(hv, wv.to(dt)).view(N, KV, hd)
    q = apply_rope(rms_norm(q, qn, eps), cos, sin)
    k = apply_rope(rms_norm(k, kn, eps), cos, sin)
    return q, k, v


def block_attn_out(o, wo, ln_pa, eps: float):
    N = o.shape[0]
    a = F.linear(o.reshape(N, -1), wo.to(o.dtype))
    return rms_norm(a, ln_pa, eps)


def block_mlp_out(u_m, ln_pre_mlp, wg, wu, wd, ln_pm, eps: float):
    dt = u_m.dtype
    h = rms_norm(u_m, ln_pre_mlp, eps)
    m = F.linear(F.silu(F.linear(h, wg.to(dt))) * F.linear(h, wu.to(dt)), wd.to(dt))
    return rms_norm(m, ln_pm, eps)


_PRE_QKV, _ATTN_OUT, _MLP_OUT = block_pre_qkv, block_attn_out, block_mlp_out


def compile_blocks(**kw):
    global _PRE_QKV, _ATTN_OUT, _MLP_OUT
    _PRE_QKV = torch.compile(block_pre_qkv, **kw)
    _ATTN_OUT = torch.compile(block_attn_out, **kw)
    _MLP_OUT = torch.compile(block_mlp_out, **kw)


class Qwen3(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        D = c["hidden"]
        S = int(c["bf_streams"])
        G = int(c["bf_groups"])
        R = int(c["bf_rank"])
        assert S == 8 and D % G == 0, f"ButterflyRes requires S=8 and G|D, got S={S}, G={G}, D={D}"
        self.bf_streams = S
        self.bf_groups = G
        self.embed = nn.Embedding(c["vocab"], D)
        self.layers = nn.ModuleList([Block(c) for _ in range(c["layers"])])
        sublayers = [
            ButterflySublayer(
                width=D, groups=G, streams=S,
                n_roles=(3 if s % 2 == 0 else 1), rank=R, reverse_bf=(s % 2 == 1),
            )
            for s in range(2 * c["layers"])
        ]
        self.residual_maps = nn.ModuleList([*sublayers, ButterflyReadout(D, G, S)])
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, c["vocab"], bias=False)

    @torch.no_grad()
    def init_weights(self, seed):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        for blk in self.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        for n, p in self.named_parameters():
            if p.ndim == 1:
                p.fill_(1.0)
        for mod in self.residual_maps:
            mod.reset_parameters(generator=g)

    def hidden(self, ids, cos, sin, cu_seqlens, max_seqlen):
        """ids [N] (windows flattened) -> final-normed hidden states [N, D] in bf16."""
        x0 = self.embed(ids).to(torch.bfloat16)
        N, D = x0.shape
        G, S, Dh = self.bf_groups, self.bf_streams, D // self.bf_groups
        X = x0.view(1, N, G, 1, Dh).expand(1, N, G, S, Dh).contiguous()
        sublayers = self.residual_maps[:-1]
        n_sub = len(sublayers)
        chain = can_use_butterfly_triton(X)
        pre_stats = None
        for s in range(n_sub):
            rm = sublayers[s]
            u, fb = rm.read(X, pre_stats=pre_stats)
            blk = self.layers[s // 2]
            if s % 2 == 0:
                y = blk.attn_branch(u[0], u[1], u[2], cos, sin, cu_seqlens, max_seqlen)
            else:
                y = blk.mlp_branch(u)
            next_k = sublayers[s + 1].K if (chain and s + 1 < n_sub) else None
            X, pre_stats = rm.write(X, y, fb, next_K=next_k)
        x = self.residual_maps[-1](X)
        return rms_norm(x, self.norm, self.c["eps"])


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed.weight.numel()
    head = model.lm_head.weight.numel()
    non_emb = total - emb - head
    return {
        "total_params": total,
        "embed_params": emb,
        "lm_head_params": head,
        "embedding_plus_head_params": emb + head,
        "non_embedding_params": non_emb,
        "active_non_embedding_params": non_emb,
    }


def doc_boundaries(ids_2d):
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    starts[:, 1:] = ids_2d[:, :-1] == EOS_ID
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


class _M:
    """SWE-PreTrain scoring model wrapper."""

    def __init__(self, model, tok, device, context):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None
        self.context = context
        self._rope = rope_tables(context, model.c["head_dim"], model.c["rope_theta"], device)

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def token_offsets(self, text):
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids)
        cos, sin = self._rope[0][:T].repeat(B, 1), self._rope[1][:T].repeat(B, 1)
        h = self.model.hidden(ids.flatten(), cos, sin, cu, mx)
        W = self.model.lm_head.weight.to(torch.bfloat16)
        out = torch.empty(B * T, W.shape[0], dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir, device):
    from tokenizers import Tokenizer
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    model = Qwen3(cfg["model"]).to(device)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, torch.device(device), cfg["model"]["seq_len"])
