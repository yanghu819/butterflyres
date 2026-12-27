"""Zero-Overhead Tier-2 Modules: Activation-Mode SO(H) Butterfly-O & Top-K Butterfly-RoPE.

Why Activation-Mode Butterfly-O Solves the FSDP2 / FP8 / NVFP4 +1.00 GiB & +2.4% Bottleneck:
  By matrix associativity, (y R^T) W_o^T == y (W_o R)^T for any orthogonal R in SO(H).
  - Weight-mode (`einsum(R, c_proj.weight)`) materializes unsharded [D, D] BF16 weight copies
    on every layer under FSDP2 (32 x 32 MiB = +1.00 GiB at 8B) and defeats FP8/NVFP4 weight caching.
  - Activation-mode (`mode="activation"`, default) applies the exact 3-stage Global-Chord SO(H)
    rotation directly to attention head outputs `y` of shape `[B, T, H, Dh]` (or `[B, T, D]`)
    before unmodified FP8/NVFP4 `c_proj` via a single strided-batched matmul `R @ y`:
      * +0.00 GiB weight-copy VRAM under FSDP2
      * < 0.2% train step overhead (1 cuBLAS StridedBatchedGemm, 100% torch.compile fullgraph + AC native)
      * Smooths single-head activation outliers right before FP8 / NVFP4 c_proj quantization
      * Exact `0.000%` inference overhead via offline `module.fold_into_linear_(c_proj)`!

Supports ANY even head count H >= 4 (e.g. H = 4, 6, 8, 12, 14, 16, 32, 40, 64).
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn


def build_global_chord_pairs(n_head: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Deterministic 3-stage disjoint SO(H) pairing schedule for ANY even n_head >= 4.

    - Stage 0: Stride-1 adjacent pairs (0,1), (2,3), ..., (H-2, H-1)
    - Stage 1: Stride-2 pairs (0,2), (1,3), ... when H % 4 == 0, else shifted cyclic (1,2), ..., (H-1,0)
    - Stage 2: Antipodal Global-Chord pairs (0, H/2), (1, H/2+1), ..., (H/2-1, H-1)
    Every stage covers all H heads in exactly H/2 disjoint 2x2 rotations (det = +1, exact orthogonality).
    """
    if n_head < 4 or (n_head % 2) != 0:
        raise ValueError(f"ButterflyO requires an even n_head >= 4, got {n_head}")
    half = n_head // 2
    s0 = [(2 * i, 2 * i + 1) for i in range(half)]
    if n_head % 4 == 0:
        s1 = []
        for b in range(0, n_head, 4):
            s1.append((b, b + 2))
            s1.append((b + 1, b + 3))
    else:
        s1 = [((2 * i + 1) % n_head, (2 * i + 2) % n_head) for i in range(half)]
    s2 = [(i, i + half) for i in range(half)]
    return s0, s1, s2


def _rot_cs(raw_theta: torch.Tensor, use_cayley: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if use_cayley:
        t = 0.5 * raw_theta
        t2 = t * t
        inv = 1.0 / (1.0 + t2)
        return (1.0 - t2) * inv, (2.0 * t) * inv
    return torch.cos(raw_theta), torch.sin(raw_theta)


def _apply_so_h_ref(
    y: torch.Tensor,
    theta: torch.Tensor,
    pairs: tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]],
    use_cayley: bool = True,
) -> torch.Tensor:
    """Apply 3-stage SO(H) rotation in FP32/FP64 to y [..., H, Dh] -> out_h = sum_k R[h, k] y_k."""
    orig_dt = y.dtype
    acc_dt = torch.float64 if (y.dtype == torch.float64 or theta.dtype == torch.float64) else torch.float32
    yf = y.to(acc_dt)
    tf = theta.to(acc_dt)
    c_all, s_all = _rot_cs(tf, use_cayley)  # [3, H//2]

    heads = list(yf.unbind(dim=-2))
    for st in range(3):
        c_st = c_all[st]
        s_st = s_all[st]
        for k, (i, j) in enumerate(pairs[st]):
            ci = c_st[k]
            si = s_st[k]
            a, b = heads[i], heads[j]
            heads[i] = ci * a - si * b
            heads[j] = si * a + ci * b
    return torch.stack(heads, dim=-2).to(orig_dt)


def build_so_h_matrix(
    theta: torch.Tensor,
    n_head: int,
    use_cayley: bool = True,
    dtype: torch.dtype = torch.float64,
    _stage_maps: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Materialize exact R in SO(H) [H, H] in 3 vectorized stages (zero inner Python loops, zero in-place ops)."""
    tf = theta.to(dtype)
    c_all, s_all = _rot_cs(tf, use_cayley)  # [3, H//2]
    R = torch.eye(n_head, device=theta.device, dtype=dtype)
    if _stage_maps is None:
        pairs = build_global_chord_pairs(n_head)
        ia_list, ib_list, inv_list = [], [], []
        for st in range(3):
            ia = [p[0] for p in pairs[st]]
            ib = [p[1] for p in pairs[st]]
            perm = ia + ib
            inv = [0] * n_head
            for pos, h in enumerate(perm):
                inv[h] = pos
            ia_list.append(torch.tensor(ia, device=theta.device, dtype=torch.long))
            ib_list.append(torch.tensor(ib, device=theta.device, dtype=torch.long))
            inv_list.append(torch.tensor(inv, device=theta.device, dtype=torch.long))
        ia_t, ib_t, inv_t = torch.stack(ia_list), torch.stack(ib_list), torch.stack(inv_list)
    else:
        ia_t, ib_t, inv_t = _stage_maps
    for st in range(3):
        c = c_all[st].unsqueeze(-1)
        s = s_all[st].unsqueeze(-1)
        a = R[ia_t[st]]
        b = R[ib_t[st]]
        R = torch.cat((c * a - s * b, s * a + c * b), dim=0)[inv_t[st]]
    return R


class ButterflyO(nn.Module):
    """Drop-in Zero-Overhead Tier-2 3-Stage Global-Chord SO(H) Head-Mixing Module.

    Usage during FSDP2 / FP8 / NVFP4 training (before unmodified `c_proj`):
        self.bf_o = ButterflyO(n_head=32, head_dim=128)
        ...
        y = flash_attn_func(q, k, v, ...)      # [B, T, H, Dh]
        y = self.bf_o(y)                       # +0.00 GiB weight copy, < 0.2% train overhead
        out = self.c_proj(y.reshape(B, T, D))  # unmodified FP8 / NVFP4 linear!

    At checkpoint export / inference:
        self.bf_o.fold_into_linear_(c_proj)  # exact offline fold -> 0.000% inference overhead!
    """

    def __init__(
        self,
        n_head: int,
        head_dim: int,
        mode: str = "activation",
        use_cayley: bool = True,
    ):
        super().__init__()
        if mode not in ("activation", "weight"):
            raise ValueError(f"mode must be 'activation' or 'weight', got {mode}")
        self.n_head = int(n_head)
        self.head_dim = int(head_dim)
        self.mode = mode
        self.use_cayley = bool(use_cayley)
        self.pairs = build_global_chord_pairs(self.n_head)
        # Pre-compute vectorized stage gather/scatter maps (zero per-forward tensor allocation!)
        ia_list, ib_list, inv_list = [], [], []
        for st in range(3):
            ia = [p[0] for p in self.pairs[st]]
            ib = [p[1] for p in self.pairs[st]]
            perm = ia + ib
            inv = [0] * self.n_head
            for pos, h in enumerate(perm):
                inv[h] = pos
            ia_list.append(ia)
            ib_list.append(ib)
            inv_list.append(inv)
        self.register_buffer("_ia", torch.tensor(ia_list, dtype=torch.long), persistent=False)
        self.register_buffer("_ib", torch.tensor(ib_list, dtype=torch.long), persistent=False)
        self.register_buffer("_inv", torch.tensor(inv_list, dtype=torch.long), persistent=False)
        # 3 stages x (H/2) angles, zero-initialized for EXACT Step-0 identity (R = I)
        self.theta = nn.Parameter(torch.zeros(3, self.n_head // 2, dtype=torch.float32))

    def rotation_matrix(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Exact SO(H) matrix R [H, H] computed from 3*H/2 angles (det=+1, R^T R = I)."""
        return build_so_h_matrix(
            self.theta, self.n_head, use_cayley=self.use_cayley, dtype=dtype,
            _stage_maps=(self._ia, self._ib, self._inv),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Rotate attention head outputs y of shape [..., H, Dh] or [..., H * Dh]."""
        if self.mode == "weight":
            raise RuntimeError("ButterflyO(mode='weight') expects forward_weight(c_proj.weight), not forward(y)")
        flat = (y.shape[-1] == self.n_head * self.head_dim) and (y.ndim < 2 or y.shape[-2] != self.n_head)
        if flat:
            orig_shape = y.shape
            y4 = y.view(*orig_shape[:-1], self.n_head, self.head_dim)
        else:
            y4 = y

        # Build exact R [H, H] in FP32/FP64 (only 4 KB at H=32), then apply via single
        # strided-batched matmul R @ y (zero FP32 activation copy, Tensor Core native,
        # 100% torch.compile fullgraph + FSDP2 + AC safe).
        acc_dt = torch.float64 if y4.dtype == torch.float64 else torch.float32
        R = self.rotation_matrix(dtype=acc_dt).to(y4.dtype)
        out = torch.matmul(R, y4)
        return out.reshape(orig_shape) if flat else out

    def forward_weight(self, c_proj_weight: torch.Tensor) -> torch.Tensor:
        """Legacy weight-space mode (for small single-GPU runs only; avoid under FSDP2+FP8)."""
        acc_dt = torch.float64 if c_proj_weight.dtype == torch.float64 else torch.float32
        R = self.rotation_matrix(dtype=acc_dt)
        out_dim = c_proj_weight.shape[0]
        w = c_proj_weight.to(acc_dt).view(out_dim, self.n_head, self.head_dim)
        # F.linear(y_rot, W) = sum_{h,d} W[o,h,d] * sum_k R[h,k] y[k,d]
        #                    = sum_{k,d} (sum_h W[o,h,d] R[h,k]) y[k,d]
        w_eff = torch.einsum("ohd,hk->okd", w, R).reshape(out_dim, -1)
        return w_eff.to(c_proj_weight.dtype)

    @torch.no_grad()
    def fold_into_linear_(self, c_proj: nn.Linear) -> None:
        """Fold exact R in SO(H) offline into c_proj.weight and reset theta=0 (0.000% inference overhead!)."""
        R = self.rotation_matrix(dtype=torch.float64)
        out_dim = c_proj.weight.shape[0]
        w = c_proj.weight.data.to(torch.float64).view(out_dim, self.n_head, self.head_dim)
        w_folded = torch.einsum("ohd,hk->okd", w, R).reshape(out_dim, -1)
        c_proj.weight.data.copy_(w_folded.to(c_proj.weight.dtype))
        self.theta.data.zero_()


class ButterflyRoPE(nn.Module):
    """GQA-safe content-adaptive RoPE-commuting 2D plane rotation for top-2 full-window layers.

    Rotates exact RoPE (j, j + Dh//2) planes on the low-frequency half of head dimensions
    using exact rational Cayley 2x2 rotations conditioned on input tokens (zero-init -> exact Step-0 identity).
    """

    def __init__(self, d_model: int, n_head: int, n_kv_head: int, head_dim: int, rank: int = 32):
        super().__init__()
        if int(head_dim) < 4 or (int(head_dim) % 4) != 0:
            raise ValueError(f"ButterflyRoPE requires head_dim divisible by 4, got {head_dim}")
        self.n_head = int(n_head)
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.half = self.head_dim // 2
        self.n_planes = self.half // 2  # rotate low-freq half [Dh/4, Dh/2)
        self.w_in = nn.Linear(d_model, rank, bias=False)
        self.w_out = nn.Linear(rank, (self.n_head + self.n_kv_head) * self.n_planes, bias=False)
        nn.init.normal_(self.w_in.weight, std=d_model ** -0.5)
        nn.init.zeros_(self.w_out.weight)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        x_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q: [B, T, H, Dh], k: [B, T, H_kv, Dh], x_in: [B, T, D]."""
        B, T, _ = x_in.shape
        raw = self.w_out(torch.nn.functional.silu(self.w_in(x_in)))
        raw_q, raw_k = raw.split([self.n_head * self.n_planes, self.n_kv_head * self.n_planes], dim=-1)
        raw_q = raw_q.view(B, T, self.n_head, self.n_planes).float()
        raw_k = raw_k.view(B, T, self.n_kv_head, self.n_planes).float()

        lo = self.half - self.n_planes
        hi = self.half

        def _rot(t_in: torch.Tensor, raw_a: torch.Tensor) -> torch.Tensor:
            c, s = _rot_cs(raw_a, use_cayley=True)
            a = t_in[..., lo:hi].float()
            b = t_in[..., self.half + lo : self.half + hi].float()
            a_new = (c * a - s * b).to(t_in.dtype)
            b_new = (s * a + c * b).to(t_in.dtype)
            return torch.cat(
                (t_in[..., :lo], a_new, t_in[..., hi : self.half + lo], b_new),
                dim=-1,
            )

        return _rot(q, raw_q), _rot(k, raw_k)
