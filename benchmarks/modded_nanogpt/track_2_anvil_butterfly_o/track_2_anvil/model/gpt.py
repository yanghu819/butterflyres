"""Track 2 Medium GPT (16 layers, D=1024, H=8, head_dim=128) on the ANVIL-2 Full-FP8 + 84.6M N-gram
+ Sampled-Softmax + CUDA-Graph engine, augmented with Zero-Expansion 8-Site PrefixButterflySO2."""
import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from track_2_anvil.model.attention import AttnArgs, CausalSelfAttention, Yarn
from track_2_anvil.model.layers import CastedLinearT, next_multiple_of_n, norm
from track_2_anvil.ngram_table import NGRAM_SIGN_POOL_ROWS
from track_2_anvil.perf.kernels.cross_entropy import (
    FusedSoftcappedCrossEntropy,
    lm_head_inverse_scale,
    quantize_lm_head_dual,
)
from track_2_anvil.perf.kernels.fp8_attention_quant import PackedQKVFP8Cache
from track_2_anvil.perf.kernels.mlp import (
    FusedLinearReLUSquareFunction,
    quantize_dual_layout_fused,
    quantize_mlp_weights_dual,
    quantize_weights_dual_ntiles,
)
from track_2_anvil.perf.kernels.ngram_embed import ngram_embedding
from track_2_anvil.perf.kernels.sampled_cross_entropy import SampledSoftcappedCrossEntropy
from track_2_anvil.perf.kernels.value_embed import value_embed_lookup
from track_2_anvil.perf.residual_fusion import rms_norm_with_head, scale, scale_add
from track_2_anvil.sampled_softmax import SampledLoss

# Layer topology (16 full Medium layers, uniform head_dim=128 -> 100% native kernels-community/flash-attn3,
# zero bank padding across 8 GPUs: 128 QK head-pairs, 32 VO matrices, 32 MLP matrices).
NUM_LAYERS = 16
NO_ATTN_LAYERS = ()
NO_MLP_LAYERS = ()
ATTN_LAYERS = tuple(range(NUM_LAYERS))
LONG_WINDOW_LAYERS = (0, 4, 11, 15)           # exact Track 2 WR #18 long-window positions
PAIRED_HEAD_LAYERS = (1, 3, 5, 7, 9, 12, 14)  # short-window paired-head layers

MIXED_QK64 = bool(int(os.environ.get("MIXED_QK64", "0")))
HALF_V = bool(int(os.environ.get("HALF_V", "0")))
NARROW_HEAD_DIM = 64
NARROW_ATTN_SCALE = float(os.environ.get("NARROW_ATTN_SCALE", "0.13"))
WIDE_ATTN_SCALE = float(os.environ.get("WIDE_ATTN_SCALE", "0.10"))

if MIXED_QK64:
    WIDE_QK_LAYERS = LONG_WINDOW_LAYERS
    HALF_V_LAYERS = (2, 6, 10, 13) if HALF_V else ()
    NARROW_QK_LAYERS = tuple(i for i in ATTN_LAYERS if i not in WIDE_QK_LAYERS + HALF_V_LAYERS)
    ATTN_WIDTH_GROUPS = {
        k: v for k, v in (("narrow", NARROW_QK_LAYERS), ("half_v", HALF_V_LAYERS), ("wide", WIDE_QK_LAYERS)) if v
    }
    ATTN_BANK_ORDER = sum(ATTN_WIDTH_GROUPS.values(), ())
    NUM_QK64_SLOTS = len(NARROW_QK_LAYERS) + len(HALF_V_LAYERS)
else:
    WIDE_QK_LAYERS = ATTN_LAYERS
    HALF_V_LAYERS = ()
    NARROW_QK_LAYERS = ()
    ATTN_WIDTH_GROUPS = {"wide": ATTN_LAYERS}
    ATTN_BANK_ORDER = ATTN_LAYERS
    NUM_QK64_SLOTS = 0

ATTN_GATE_LAYERS = (0, 4, 11, 15)
XSA_LAYERS = (0, 2, 4, 6, 8, 10, 11, 13)      # all non-paired layers before layer 15
CACHE_LAYERS = (5, 11)                        # 1/3 and 2/3 depth snapshots
SKIP_LAYER = 9                                # gated skip from cache[5]
VALUE_EMBED_LAYERS = (1, 2, 13, 15)
VALUE_EMBED_GATE_LAYERS = (1, 2, 13)
VALUE_EMBED_GATE_CHANNELS = 6

X0_INJECT_LAYERS = (0, 1, 2, 4, 6, 8, 10, 12, 14)
BIGRAM_INJECT_LAYERS = (0, 1, 3, 5, 8, 11, 14)
assert 15 not in set(X0_INJECT_LAYERS + BIGRAM_INJECT_LAYERS)

POST_GATE_LAYER = 8
PRE_GATE_XSA_LAYERS = tuple(i for i in XSA_LAYERS if i < POST_GATE_LAYER)
POST_GATE_XSA_LAYERS = tuple(i for i in XSA_LAYERS if i >= POST_GATE_LAYER)
PRE_GATE_X0_LAYERS = tuple(i for i in X0_INJECT_LAYERS if i < POST_GATE_LAYER)
PRE_GATE_BIGRAM_LAYERS = tuple(i for i in BIGRAM_INJECT_LAYERS if i < POST_GATE_LAYER)
POST_GATE_X0_LAYERS = tuple(i for i in X0_INJECT_LAYERS if i >= POST_GATE_LAYER)
POST_GATE_BIGRAM_LAYERS = tuple(i for i in BIGRAM_INJECT_LAYERS if i >= POST_GATE_LAYER)
PRE_GATE_ATTN_GATE_LAYERS = tuple(i for i in ATTN_GATE_LAYERS if i < POST_GATE_LAYER)
POST_GATE_ATTN_GATE_LAYERS = tuple(i for i in ATTN_GATE_LAYERS if i >= POST_GATE_LAYER)

MUDD_GROUPS = 16                              # 1024 / 16 = 64 channels per group
LAST_LAYER_MUDD_COEFS = 14
MUDD_GATE_HEAD_LANES = 8                      # num_heads = 8
MUDD_GATE_SCALE = 0.1
NUM_MLP_SLOTS = 16
MLP_HIDDEN_DIM = int(os.environ.get("MLP_HIDDEN_DIM", "4096"))

FP8_ATTN_X_SCALE = 8.0 / 448.0
FP8_ATTN_GRAD_SCALE = 1.0 / 448.0
EVAL_CE_SLAB_ROWS = 32768

FP8_MLP_X_SCALE = 32.0 / 448.0                # exact sqrt(1024) / 448 for D=1024 RMSNorm
FP8_GRAD_SCALE = 2 ** -6
FP8_POST_HEADROOM = 1.03
FP8_DPRE_HEADROOM = 1.25
FP8_EXACT_SCALE_CALLS = 16

ReLUSqrdMLP = FusedLinearReLUSquareFunction.apply


@dataclass(slots=True)
class ForwardScheduleConfig:
    mtp_weights: torch.Tensor
    prefix_weight: torch.Tensor
    ws_short: int
    ws_long: int
    train_max_seq_len: int
    sampled_loss: SampledLoss | None = None


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, num_heads: int, head_dim: int, model_dim: int, max_seq_len: int,
                 *, ngram_dim: int, world_size: int, device: torch.device):
        super().__init__()
        assert num_layers == NUM_LAYERS
        self.world_size = world_size
        self.device = device
        self.ngram_dim = ngram_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.model_dim = model_dim
        self.vocab_size = next_multiple_of_n(vocab_size, n=128)

        self.register_buffer("prefix_table", torch.full((self.vocab_size,), -1, dtype=torch.int64), persistent=False)
        self.register_buffer("ngram_cache", torch.zeros(2 * max_seq_len, ngram_dim, dtype=torch.bfloat16, device=device),
                             persistent=False)
        self.register_buffer("canon_mask", torch.zeros(self.vocab_size, self.vocab_size // 8, dtype=torch.uint8), persistent=False)

        # Tuned FP8 head scales for D=1024 Medium (x_s=32/448 exact RMSNorm bound, w_s=2.5/448 zero clip, grad_s=(0.75/8)/448)
        self.lm_head = CastedLinearT(model_dim, self.vocab_size, x_s=32.0/448.0, w_s=2.5/448.0, grad_s=(0.75 / 8.0) / 448.0)
        nn.init.normal_(self.lm_head.weight, mean=0, std=0.005)
        self.register_buffer("_lm_head_f8_row", torch.empty(model_dim, self.vocab_size, dtype=torch.float8_e4m3fn, device=device), persistent=False)
        self.register_buffer("_lm_head_f8_col", torch.empty_strided((model_dim, self.vocab_size), (1, model_dim), dtype=torch.float8_e4m3fn, device=device), persistent=False)
        self.register_buffer("_lm_head_inv_w_s", lm_head_inverse_scale(self.lm_head.w_s, device), persistent=False)

        self.embed = nn.Embedding(self.vocab_size, model_dim)
        with torch.no_grad():
            self.embed.weight.copy_(self.lm_head.weight.T)

        self.init_attn(model_dim, head_dim, num_heads, max_seq_len)
        self.init_mlp(model_dim)
        self.init_misc(model_dim, num_layers)
        self.init_mudd(num_layers, model_dim)
        self.init_mudd_gate(model_dim)

        # Zero-Expansion 8-Site Single-Point PrefixButterflySO2 (toggleable via USE_BUTTERFLY=0/1)
        self.use_butterfly = bool(int(os.environ.get("USE_BUTTERFLY", "1")))
        self.bf_groups = 16
        self.bf_dh = model_dim // self.bf_groups
        self.bf_sites = num_layers // 2
        if self.use_butterfly:
            self.bf_w1 = nn.Parameter(torch.empty(self.bf_sites, 64, 64))
            nn.init.normal_(self.bf_w1, 0.0, 64 ** -0.5)
            self.bf_w2 = nn.Parameter(torch.zeros(self.bf_sites, self.bf_groups * 2, 64))
            self.bf_out_alpha = nn.Parameter(torch.zeros(self.bf_groups, 1))
        self.use_bf_head = bool(int(os.environ.get("USE_BF_HEAD", "0")))
        if self.use_bf_head:
            self.bf_head_bank = nn.Parameter(torch.zeros(num_layers, num_heads, 32))
        self.use_bf_lm = bool(int(os.environ.get("USE_BF_LM", "0")))
        self.use_bf_skip = bool(int(os.environ.get("USE_BF_SKIP", "0")))
        self.use_bf_o = bool(int(os.environ.get("USE_BF_O", "0")))
        if self.use_bf_lm:
            self.bf_lm_w1 = nn.Parameter(torch.empty(64, 32).normal_(0.0, 32 ** -0.5))
            self.bf_lm_w2 = nn.Parameter(torch.zeros(32, 64))
        if self.use_bf_skip:
            self.bf_skip_w = nn.Parameter(torch.zeros(16, 64))
        if self.use_bf_o:
            n_angles = 12 if num_heads == 8 else (6 if num_heads == 6 else num_heads)
            self.bf_o_theta = nn.Parameter(torch.zeros(len(ATTN_LAYERS), n_angles))

        for name, param in self.named_parameters():
            param.label = name.replace('.weight', '')

    def _apply_bf_2stage(self, x: Tensor, w1: Tensor, w2: Tensor) -> Tensor:
        B, T, D = x.shape
        h = F.silu(F.linear(x[..., :32], w1.type_as(x)))
        th = 0.75 * torch.tanh(F.linear(h, w2.type_as(x))).float()
        dh = D // 32
        th1 = th[..., :16].unsqueeze(-1)
        c1, s1 = torch.cos(th1).to(x.dtype), torch.sin(th1).to(x.dtype)
        x1 = x.view(B, T, 16, 2, dh)
        a1, b1 = x1[:, :, :, 0, :], x1[:, :, :, 1, :]
        x = torch.stack([c1 * a1 - s1 * b1, s1 * a1 + c1 * b1], dim=3).reshape(B, T, 32, dh)
        th2 = th[..., 16:].view(B, T, 8, 2, 1)
        c2, s2 = torch.cos(th2).to(x.dtype), torch.sin(th2).to(x.dtype)
        x2 = x.view(B, T, 8, 2, 2, dh)
        a2, b2 = x2[:, :, :, 0, :, :], x2[:, :, :, 1, :, :]
        return torch.stack([c2 * a2 - s2 * b2, s2 * a2 + c2 * b2], dim=3).reshape(B, T, D)

    def _apply_bf_skip(self, x: Tensor, skip: Tensor) -> Tensor:
        B, T, D = skip.shape
        feat = torch.cat([norm(x[..., :32]), norm(skip[..., :32])], dim=-1)
        th = 0.75 * torch.tanh(F.linear(feat, self.bf_skip_w.type_as(skip))).float().unsqueeze(-1)
        c, s = torch.cos(th).to(skip.dtype), torch.sin(th).to(skip.dtype)
        sg = skip.view(B, T, 16, 2, D // 32)
        sa, sb = sg[:, :, :, 0, :], sg[:, :, :, 1, :]
        return torch.stack([c * sa - s * sb, s * sa + c * sb], dim=3).reshape(B, T, D)

    def init_attn(self, model_dim, head_dim, num_heads, max_seq_len):
        self.attn = nn.ModuleDict({
            str(layer): CausalSelfAttention(
                num_heads, head_dim, qk_dim=self.attn_qk_dim(layer), v_dim=self.attn_v_dim(layer),
                val_max_seq_len=max_seq_len, paired=layer in PAIRED_HEAD_LAYERS,
            )
            for layer in ATTN_LAYERS
        })
        if MIXED_QK64:
            self.yarn = Yarn(NARROW_HEAD_DIM, max_seq_len, attn_scale=NARROW_ATTN_SCALE, device=self.device)
            self.yarn_paired_head = Yarn(NARROW_HEAD_DIM, max_seq_len, paired=True, attn_scale=NARROW_ATTN_SCALE, device=self.device)
            self.yarn_wide = Yarn(head_dim, max_seq_len, attn_scale=WIDE_ATTN_SCALE, device=self.device)
            assert not set(PAIRED_HEAD_LAYERS) & set(WIDE_QK_LAYERS)
        else:
            self.yarn = Yarn(head_dim, max_seq_len, attn_scale=WIDE_ATTN_SCALE, device=self.device)
            self.yarn_paired_head = Yarn(head_dim, max_seq_len, paired=True, attn_scale=WIDE_ATTN_SCALE, device=self.device)
            self.yarn_wide = Yarn(head_dim, max_seq_len, attn_scale=WIDE_ATTN_SCALE, device=self.device)

        num_ve = len(VALUE_EMBED_LAYERS)
        self.value_embeds = nn.Parameter(0.01 * torch.randn(num_ve * self.vocab_size, model_dim, dtype=torch.bfloat16))
        self.ve_gate_bank = nn.Parameter(torch.zeros(len(VALUE_EMBED_GATE_LAYERS), num_heads, 12))

        num_slots = len(ATTN_BANK_ORDER)
        hdim = num_heads * head_dim
        assert hdim == model_dim

        # QK bank: 16 * 8 = 128 head-pairs of (256, 1024) -> exact multiple of 8, ZERO padding!
        num_qk_groups = num_slots * num_heads
        self._num_qk_groups = num_qk_groups
        num_qk_padded = next_multiple_of_n(num_qk_groups, n=self.world_size)
        self.qk_bank = nn.Parameter(torch.empty(num_qk_padded, 2 * head_dim, model_dim))
        self.qk_bank.reshape = (num_qk_padded, 2 * head_dim, model_dim)

        # VO bank: 16 * 2 = 32 matrices of (1024, 1024) -> exact multiple of 8, ZERO padding!
        num_vo_real = 2 * num_slots
        num_vo_padded = next_multiple_of_n(num_vo_real, n=self.world_size)
        self.vo_bank = nn.Parameter(torch.empty(num_vo_padded, hdim, model_dim))
        self.vo_bank.reshape = (num_vo_padded, hdim, model_dim)

        std = 0.5 * model_dim ** -0.5
        bound = (3 ** 0.5) * std
        with torch.no_grad():
            self.qk_bank[:num_qk_groups].uniform_(-bound, bound)
            if num_qk_padded > num_qk_groups:
                self.qk_bank[num_qk_groups:].zero_()
            self.vo_bank[:num_vo_real].uniform_(-bound, bound)
            if num_vo_padded > num_vo_real:
                self.vo_bank[num_vo_real:].zero_()

        self.attn_fp8 = nn.ModuleDict({
            group: PackedQKVFP8Cache(
                len(layers),
                rows=num_heads * (2 * self.attn_qk_dim(layers[0]) + self.attn_v_dim(layers[0])),
                cols=model_dim, device=self.device,
            )
            for group, layers in ATTN_WIDTH_GROUPS.items()
        })
        self.register_buffer("_attn_x_scale", torch.tensor([FP8_ATTN_X_SCALE], device=self.device), persistent=False)
        self.register_buffer("_attn_grad_scale", torch.tensor([FP8_ATTN_GRAD_SCALE], device=self.device), persistent=False)

    def attn_qk_dim(self, layer: int) -> int:
        return self.head_dim if layer in WIDE_QK_LAYERS else NARROW_HEAD_DIM

    def attn_v_dim(self, layer: int) -> int:
        return NARROW_HEAD_DIM if layer in HALF_V_LAYERS else self.head_dim

    def init_mlp(self, model_dim):
        self.mlp_hdim = MLP_HIDDEN_DIM
        self.mlp_bank = nn.Parameter(torch.empty(NUM_MLP_SLOTS, 2, self.mlp_hdim, model_dim))
        self.mlp_bank.reshape = (2 * NUM_MLP_SLOTS, self.mlp_hdim, model_dim)
        self.mlp_bank.frozen_matrices = frozenset()
        std = 0.5 * model_dim ** -0.5
        bound = (3 ** 0.5) * std
        with torch.no_grad():
            self.mlp_bank[:, 0, :, :].uniform_(-bound, bound)
            self.mlp_bank[:, 1, :, :].zero_()
        self.init_mlp_fp8(model_dim)

    def init_mlp_fp8(self, model_dim):
        n, h, d, dev = NUM_MLP_SLOTS, self.mlp_hdim, model_dim, self.device
        f32, e4m3 = torch.float32, torch.float8_e4m3fn
        col_major = lambda: torch.empty(n, d, h, dtype=e4m3, device=dev).transpose(1, 2)
        num_tiles = quantize_weights_dual_ntiles(h, d)
        buffers = {
            "_mlp_up_f8": torch.empty(n, h, d, dtype=e4m3, device=dev),
            "_mlp_up_f8_col": col_major(),
            "_mlp_down_f8": col_major(),
            "_mlp_down_f8_row": torch.empty(n, h, d, dtype=e4m3, device=dev),
            "_mlp_up_scales": torch.ones(n, dtype=f32, device=dev),
            "_mlp_down_scales": torch.ones(n, dtype=f32, device=dev),
            "_mlp_up_partial_amax": torch.zeros(n, num_tiles, dtype=f32, device=dev),
            "_mlp_down_partial_amax": torch.zeros(n, num_tiles, dtype=f32, device=dev),
            "_mlp_x_scale": torch.tensor(FP8_MLP_X_SCALE, dtype=f32, device=dev),
            "_mlp_grad_scale": torch.tensor(FP8_GRAD_SCALE, dtype=f32, device=dev),
            "_mlp_up_dequant": torch.ones(n, dtype=f32, device=dev),
            "_mlp_dq_bwd": torch.ones(n, dtype=f32, device=dev),
            "_mlp_post_scales": torch.ones(n, dtype=f32, device=dev),
            "_mlp_post_amax": torch.zeros(n, 1, dtype=f32, device=dev),
            "_mlp_dpre_scales": torch.full((n,), FP8_GRAD_SCALE, dtype=f32, device=dev),
            "_mlp_dpre_amax": torch.zeros(n, 1, dtype=f32, device=dev),
            "_mlp_fold_p": torch.ones(n, dtype=f32, device=dev),
            "_mlp_down_scales_folded": torch.ones(n, dtype=f32, device=dev),
            "_mlp_dq_bwd_folded": torch.ones(n, dtype=f32, device=dev),
        }
        for name, buf in buffers.items():
            self.register_buffer(name, buf, persistent=False)
        self.mlp_quantize_calls = 0

    def init_misc(self, model_dim, num_layers):
        self.smear_gate = nn.Linear(12, 1, bias=False)
        nn.init.zeros_(self.smear_gate.weight)
        ngram_sign_pool = torch.randn(NGRAM_SIGN_POOL_ROWS, self.ngram_dim).sign().to(torch.bfloat16)
        self.register_buffer('ngram_sign_pool', ngram_sign_pool)
        self.post_lambdas = nn.Parameter(torch.ones(num_layers, 2))
        self.resid_lambdas = nn.Parameter(torch.full((num_layers, 2), 1.05 ** 0.5))
        pad = (-num_layers * 2 - 2) % self.world_size
        self.scalars = nn.Parameter(
            torch.cat(
                [
                    *[torch.tensor([0.5, 1.0]) for _ in range(num_layers)],
                    torch.zeros(1),
                    -1.5 * torch.ones(1),
                    torch.ones(pad),
                ]
            )
        )

    def init_mudd(self, num_layers: int, model_dim: int):
        num_mudd_layers = 2
        self._mudd_scale = 0.1
        mudd_dim = 64
        max_num_coef = LAST_LAYER_MUDD_COEFS
        self.mudd_w1 = nn.Parameter(torch.empty(num_mudd_layers, mudd_dim, model_dim))
        for j in range(num_mudd_layers):
            nn.init.kaiming_uniform_(self.mudd_w1.data[j], a=math.sqrt(5))
        self.mudd_w2 = nn.Parameter(torch.zeros(num_mudd_layers, max_num_coef, mudd_dim))
        bs_init = torch.zeros(num_mudd_layers, max_num_coef)
        bs_init[0, 6] = 2.0 / self._mudd_scale
        bs_init[0, 7] = 2.0 / self._mudd_scale
        bs_init[0, 8] = (1.05 ** 0.5) / self._mudd_scale
        bs_init[0, 9] = 1.0 / self._mudd_scale
        bs_init[0, 10] = 0.0
        bs_init[0, 11] = 0.05 / self._mudd_scale
        bs_init[0, 12] = (1.05 ** 0.5) / self._mudd_scale
        bs_init[0, 13] = 1.0 / self._mudd_scale
        bs_init[1, 1] = -0.5 / self._mudd_scale
        self.mudd_b2 = nn.Parameter(bs_init)
        self.mudd_w2g = nn.Parameter(torch.zeros(max_num_coef, MUDD_GROUPS, mudd_dim))

    def forward_mudd(self, x, id, num_coef):
        x = F.gelu(F.linear(x, self.mudd_w1[id]))
        x = (F.linear(x, self.mudd_w2[id, :num_coef]) + self.mudd_b2[id, :num_coef]) * self._mudd_scale
        return x.split(1, dim=-1)

    def forward_mudd_grouped(self, x, id, num_coef):
        h = F.gelu(F.linear(x, self.mudd_w1[id]))
        y = (F.linear(h, self.mudd_w2[id, :num_coef]) + self.mudd_b2[id, :num_coef]) * self._mudd_scale
        deltas = torch.einsum("btd,kgd->btkg", h, self.mudd_w2g[:num_coef]) * self._mudd_scale
        return y.split(1, dim=-1), deltas

    def init_mudd_gate(self, model_dim: int):
        self._mudd_gate_scale = nn.Parameter(torch.tensor(MUDD_GATE_SCALE))
        mudd_gate_dim = 64
        H = MUDD_GATE_HEAD_LANES
        assert self.num_heads == H
        pre_attn_start = H * len(PRE_GATE_XSA_LAYERS)
        pre_x0_start = pre_attn_start + H * len(PRE_GATE_ATTN_GATE_LAYERS)
        pre_bigram_start = pre_x0_start + len(PRE_GATE_X0_LAYERS)
        self._mudd_gate_pre_num_coef = pre_bigram_start + len(PRE_GATE_BIGRAM_LAYERS)

        post_attn_start = H * len(POST_GATE_XSA_LAYERS)
        post_x0_start = post_attn_start + H * len(POST_GATE_ATTN_GATE_LAYERS)
        post_bigram_start = post_x0_start + len(POST_GATE_X0_LAYERS)
        post_skip_lane = post_bigram_start + len(POST_GATE_BIGRAM_LAYERS)
        self._mudd_gate_post_num_coef = post_skip_lane + 1

        max_num_coef = max(self._mudd_gate_pre_num_coef, self._mudd_gate_post_num_coef)
        self.mudd_gate_w1 = nn.Parameter(torch.empty(2, mudd_gate_dim, model_dim))
        self.mudd_gate_w2 = nn.Parameter(torch.zeros(2, max_num_coef, mudd_gate_dim))
        for j in range(2):
            nn.init.kaiming_uniform_(self.mudd_gate_w1.data[j], a=math.sqrt(5))

        bs_init = torch.zeros(2, max_num_coef)
        attn_gate_bias = 0.25 / MUDD_GATE_SCALE
        bigram_gate_bias = 0.05 / MUDD_GATE_SCALE
        skip_gate_bias = 0.5 / MUDD_GATE_SCALE
        bs_init[0, pre_attn_start:pre_x0_start].fill_(attn_gate_bias)
        bs_init[0, pre_bigram_start:self._mudd_gate_pre_num_coef].fill_(bigram_gate_bias)
        bs_init[1, post_attn_start:post_x0_start].fill_(attn_gate_bias)
        bs_init[1, post_bigram_start:post_skip_lane].fill_(bigram_gate_bias)
        bs_init[1, post_skip_lane].fill_(skip_gate_bias)
        self.mudd_gate_b2 = nn.Parameter(bs_init)

    def forward_mudd_gate(self, x, id, num_coef):
        x = F.gelu(F.linear(x, self.mudd_gate_w1[id]))
        return (F.linear(x, self.mudd_gate_w2[id, :num_coef]) + self.mudd_gate_b2[id, :num_coef]) * self._mudd_gate_scale.type_as(x)

    @staticmethod
    def _unpack_lanes(gate, start, layers, gates, width=1):
        for k, layer in enumerate(layers):
            lo = start + k * width
            gates[layer] = gate[..., lo:lo + width]
        return start + len(layers) * width

    def unpack_pre_mudd_gate(self, gate, xsa_alphas, attn_gates, x0_gates, bigram_gates):
        lane = self._unpack_lanes(gate, 0, PRE_GATE_XSA_LAYERS, xsa_alphas, width=MUDD_GATE_HEAD_LANES)
        lane = self._unpack_lanes(gate, lane, PRE_GATE_ATTN_GATE_LAYERS, attn_gates, width=MUDD_GATE_HEAD_LANES)
        lane = self._unpack_lanes(gate, lane, PRE_GATE_X0_LAYERS, x0_gates)
        lane = self._unpack_lanes(gate, lane, PRE_GATE_BIGRAM_LAYERS, bigram_gates)
        assert lane == self._mudd_gate_pre_num_coef

    def unpack_post_mudd_gate(self, gate, xsa_alphas, attn_gates, x0_gates, bigram_gates):
        lane = self._unpack_lanes(gate, 0, POST_GATE_XSA_LAYERS, xsa_alphas, width=MUDD_GATE_HEAD_LANES)
        lane = self._unpack_lanes(gate, lane, POST_GATE_ATTN_GATE_LAYERS, attn_gates, width=MUDD_GATE_HEAD_LANES)
        lane = self._unpack_lanes(gate, lane, POST_GATE_X0_LAYERS, x0_gates)
        lane = self._unpack_lanes(gate, lane, POST_GATE_BIGRAM_LAYERS, bigram_gates)
        assert lane + 1 == self._mudd_gate_post_num_coef
        return gate[..., lane:lane + 1]

    def _inject(self, i, x, x0, x0_bigram, x0_gates, bigram_gates):
        if i in X0_INJECT_LAYERS:
            x = x + x0 * x0_gates[i]
        if i in BIGRAM_INJECT_LAYERS and i != 0:
            x[..., :self.ngram_dim] = x[..., :self.ngram_dim] + x0_bigram * bigram_gates[i]
        return x

    def _mlp(self, x_normed, c_fc, c_proj, fp8_args):
        if fp8_args is None:
            return ReLUSqrdMLP(x_normed, c_fc, c_proj)
        return ReLUSqrdMLP(x_normed, c_fc, c_proj, *fp8_args)

    def _attn_weights(self, o_scales_bank: Tensor | None = None):
        H, head_dim, dim = self.num_heads, self.head_dim, self.qk_bank.shape[-1]
        num_slots = len(ATTN_BANK_ORDER)
        qk_heads = self.qk_bank[:self._num_qk_groups].view(num_slots, 2 * H, head_dim, dim)
        qk_full = qk_heads.flatten(1, 2).unbind(0)
        qk_narrow = (
            qk_heads[:NUM_QK64_SLOTS, :, :NARROW_HEAD_DIM].reshape(
                NUM_QK64_SLOTS, 2 * H * NARROW_HEAD_DIM, dim).unbind(0)
            if NUM_QK64_SLOTS > 0 else ()
        )
        if self.use_bf_o and H == 8:
            # Single register-resident fused kernel for ALL 16 layers: 3-stage radix-2 SO(8) Butterfly-O + o_scale!
            vo_2d = self.vo_bank[:2 * num_slots].view(num_slots, 2, dim, H * head_dim)
            v_list = vo_2d[:, 0].unbind(0)
            o_all = vo_2d[:, 1].view(num_slots, dim, H, head_dim)
            th = 1.5 * torch.tanh(self.bf_o_theta.float())  # (num_slots, 12)
            c, s = torch.cos(th).to(o_all.dtype), torch.sin(th).to(o_all.dtype)
            if o_scales_bank is not None:
                sc = o_scales_bank.to(o_all.dtype).view(num_slots, 1)
                c1, s1 = c[:, 0:4] * sc, s[:, 0:4] * sc
            else:
                c1, s1 = c[:, 0:4], s[:, 0:4]
            c2, s2 = c[:, 4:8], s[:, 4:8]
            c3, s3 = c[:, 8:12], s[:, 8:12]
            h0, h1, h2, h3, h4, h5, h6, h7 = o_all.unbind(2)
            c10, c11, c12, c13 = [t.view(num_slots, 1, 1) for t in c1.unbind(1)]
            s10, s11, s12, s13 = [t.view(num_slots, 1, 1) for t in s1.unbind(1)]
            c20, c21, c22, c23 = [t.view(num_slots, 1, 1) for t in c2.unbind(1)]
            s20, s21, s22, s23 = [t.view(num_slots, 1, 1) for t in s2.unbind(1)]
            c30, c31, c32, c33 = [t.view(num_slots, 1, 1) for t in c3.unbind(1)]
            s30, s31, s32, s33 = [t.view(num_slots, 1, 1) for t in s3.unbind(1)]
            # Stage 1 (stride 1): (0,1), (2,3), (4,5), (6,7)
            u0, u1 = c10 * h0 + s10 * h1, -s10 * h0 + c10 * h1
            u2, u3 = c11 * h2 + s11 * h3, -s11 * h2 + c11 * h3
            u4, u5 = c12 * h4 + s12 * h5, -s12 * h4 + c12 * h5
            u6, u7 = c13 * h6 + s13 * h7, -s13 * h6 + c13 * h7
            # Stage 2 (stride 2): (0,2), (1,3), (4,6), (5,7)
            w0, w2 = c20 * u0 + s20 * u2, -s20 * u0 + c20 * u2
            w1, w3 = c21 * u1 + s21 * u3, -s21 * u1 + c21 * u3
            w4, w6 = c22 * u4 + s22 * u6, -s22 * u4 + c22 * u6
            w5, w7 = c23 * u5 + s23 * u7, -s23 * u5 + c23 * u7
            # Stage 3 (stride 4): (0,4), (1,5), (2,6), (3,7)
            v0, v4 = c30 * w0 + s30 * w4, -s30 * w0 + c30 * w4
            v1, v5 = c31 * w1 + s31 * w5, -s31 * w1 + c31 * w5
            v2, v6 = c32 * w2 + s32 * w6, -s32 * w2 + c32 * w6
            v3, v7 = c33 * w3 + s33 * w7, -s33 * w3 + c33 * w7
            o_list = torch.stack((v0, v1, v2, v3, v4, v5, v6, v7), dim=2).reshape(num_slots, dim, H * head_dim).unbind(0)
        else:
            vo = self.vo_bank[:2 * num_slots].unbind(0)
            v_list = vo[0::2]
            o_list = vo[1::2]
        weights = {}
        for slot, layer in enumerate(ATTN_BANK_ORDER):
            qk_w = qk_full[slot] if layer in WIDE_QK_LAYERS else qk_narrow[slot]
            v_w, o_w = v_list[slot], o_list[slot]
            v_dim = self.attn_v_dim(layer)
            if v_dim < head_dim:
                v_w = v_w.view(H, head_dim, dim)[:, :v_dim].reshape(H * v_dim, dim)
                o_w = o_w.view(dim, H, head_dim)[:, :, :v_dim].reshape(dim, H * v_dim)
            weights[layer] = (qk_w, v_w, o_w)
        return weights

    def forward(self, input_seq: Tensor, target_seq: Tensor, seqlens: Tensor, bigram_input_seq: Tensor,
                schedule_cfg: ForwardScheduleConfig, ngram_sink: Tensor | None = None,
                value_embed_grad: Tensor | None = None):
        assert input_seq.ndim == 1
        mtp_weights, train_max_seq_len = schedule_cfg.mtp_weights, schedule_cfg.train_max_seq_len
        prefix_weight = schedule_cfg.prefix_weight
        ws_short, ws_long = schedule_cfg.ws_short, schedule_cfg.ws_long
        bm_sizes = [ws_long if i in LONG_WINDOW_LAYERS else ws_short for i in range(self.num_layers)]
        key_offset = [i in LONG_WINDOW_LAYERS for i in range(self.num_layers)]

        use_fp8 = self.training
        attn_f8_weights = self._attn_fp8_weights() if use_fp8 else None
        mlp_up_f8 = self._mlp_up_f8.unbind(0) if use_fp8 else None

        sa_lambdas = self.scalars[: 2 * self.num_layers].view(-1, 2)
        smear_lambda = self.scalars[2 * self.num_layers]
        skip_lambda = self.scalars[2 * self.num_layers + 1]
        resid_lambdas_attn = self.resid_lambdas[:, 0].bfloat16().unbind(0)
        resid_lambdas_mlp = self.resid_lambdas[:, 1].bfloat16().unbind(0)
        post_lambdas_attn = self.post_lambdas[:, 0].bfloat16().unbind(0)
        post_lambdas_mlp = self.post_lambdas[:, 1].bfloat16().unbind(0)
        ve_gates = [None] * self.num_layers
        for layer, gate in zip(VALUE_EMBED_GATE_LAYERS, self.ve_gate_bank.unbind(0)):
            ve_gates[layer] = gate
        bf_head_ws = self.bf_head_bank.unbind(0) if self.use_bf_head else None
        attn_gates = [None] * self.num_layers
        xsa_alphas = [None] * self.num_layers
        x0_gates = [None] * self.num_layers
        bigram_gates = [None] * self.num_layers
        o_scales_bank = (
            torch.stack([
                sa_lambdas[layer, 1] if layer == self.num_layers - 1 else sa_lambdas[layer, 1] * post_lambdas_attn[layer]
                for layer in ATTN_BANK_ORDER
            ])
            if self.use_bf_o else None
        )
        attn_weights = self._attn_weights(o_scales_bank)
        mlp_all = self.mlp_bank.flatten(0, 1).unbind(0)
        mlp_fcs = mlp_all[0::2]
        mlp_projs = mlp_all[1::2]

        x = self.embed(input_seq)
        x0_bigram = ngram_embedding(self.ngram_cache, bigram_input_seq, self.ngram_sign_pool, input_seq,
                                    ngram_sink)[None]
        ve_planes = value_embed_lookup(self.value_embeds, input_seq, len(VALUE_EMBED_LAYERS), value_embed_grad)
        ve = [None] * self.num_layers
        for layer, plane in zip(VALUE_EMBED_LAYERS, ve_planes):
            ve[layer] = plane

        smear_gate_out = smear_lambda * torch.sigmoid(self.smear_gate(x[1:, :self.smear_gate.weight.size(-1)]))
        x = torch.cat([x[:1], x[1:] + smear_gate_out * x[:-1]])
        x = x0 = norm(x[None])

        pre_gate = self.forward_mudd_gate(x0, id=0, num_coef=self._mudd_gate_pre_num_coef)
        self.unpack_pre_mudd_gate(pre_gate, xsa_alphas, attn_gates, x0_gates, bigram_gates)

        x = x0.clone()
        x[..., :self.ngram_dim] = x[..., :self.ngram_dim] + x0_bigram * bigram_gates[0]
        post_skip_gate = None
        cache = {0: x}
        B, T, D = x.shape
        m = x if self.use_butterfly else None

        for i in range(self.num_layers):
            c_fc = mlp_fcs[i]
            c_proj = mlp_projs[i]
            mu = None

            if i == POST_GATE_LAYER:
                post_gate = self.forward_mudd_gate(x, id=1, num_coef=self._mudd_gate_post_num_coef)
                post_skip_gate = self.unpack_post_mudd_gate(post_gate, xsa_alphas, attn_gates, x0_gates, bigram_gates)

            if i == SKIP_LAYER:
                assert post_skip_gate is not None
                skip_src = self._apply_bf_skip(x, cache[5]) if self.use_bf_skip else cache[5]
                x = x + (torch.sigmoid(skip_lambda) * post_skip_gate) * skip_src

            ve_gate_head = None
            if i in VALUE_EMBED_GATE_LAYERS:
                attn_in_normed, ve_gate_head = rms_norm_with_head(x, VALUE_EMBED_GATE_CHANNELS)
            else:
                attn_in_normed = norm(x)
            qkv_fp8 = None
            if use_fp8:
                attn_x_f8 = quantize_dual_layout_fused(attn_in_normed.detach().view(-1, D),
                                                       self._attn_x_scale, fmt=torch.float8_e4m3fn)
                qkv_fp8 = (*attn_f8_weights[i], self._attn_x_scale, self._attn_grad_scale, *attn_x_f8)

            if i == self.num_layers - 1:
                cache[14] = x
                mu = self.forward_mudd(x, id=0, num_coef=LAST_LAYER_MUDD_COEFS)
                v_mudd = (mu[0] * cache[0] + mu[1] * cache[11] + mu[2] * x).view(B, T, self.num_heads, self.head_dim)
                x = (1 + mu[5]) * x + mu[3] * cache[0] + mu[4] * cache[11]
                ve_gate = torch.cat([mu[6], mu[7]], dim=-1).repeat_interleave(
                    self.num_heads // 2, dim=-1
                ).unsqueeze(-1)
                ve_view = ve[i].view(B, T, self.num_heads, self.head_dim)
                aux_v = (ve_gate * ve_view + v_mudd).view(B, T, -1)
            elif ve[i] is not None:
                gate_in = torch.cat([ve_gate_head, ve[i][None, ..., :VALUE_EMBED_GATE_CHANNELS]], dim=-1)
                ve_gate_out = 2 * torch.sigmoid(F.linear(gate_in, ve_gates[i])).view(B, T, self.num_heads, 1)
                aux_v = (ve_gate_out * ve[i].view(B, T, self.num_heads, self.head_dim)).view(B, T, -1)
            else:
                aux_v = None

            if i in LONG_WINDOW_LAYERS:
                yarn = self.yarn_wide
            elif i in PAIRED_HEAD_LAYERS:
                yarn = self.yarn_paired_head
            else:
                yarn = self.yarn
            attn_args = AttnArgs(
                sa_lambdas=sa_lambdas[i],
                seqlens=seqlens,
                bm_size=bm_sizes[i],
                yarn=yarn,
                key_offset=key_offset[i],
                attn_gate_w=attn_gates[i] if i in ATTN_GATE_LAYERS else None,
                aux_v=aux_v,
                xsa_alpha=xsa_alphas[i],
                train_max_seq_len=train_max_seq_len,
                o_gain=post_lambdas_attn[i] if mu is None else None,
                bf_head_w=bf_head_ws[i] if bf_head_ws is not None else None,
                bf_o_prescaled=self.use_bf_o,
            )
            qk_w, v_w, o_w = attn_weights[i]
            attn_out = self.attn[str(i)](attn_in_normed, attn_args, qk_w, v_w, o_w, qkv_fp8)

            if mu is not None:
                x = mu[8] * x + mu[9] * attn_out + mu[10] * cache[0]
                x[..., :self.ngram_dim] = x[..., :self.ngram_dim] + mu[11] * x0_bigram
            else:
                x = scale(resid_lambdas_attn[i], x) + attn_out
                x = self._inject(i, x, x0, x0_bigram, x0_gates, bigram_gates)

            mlp_in = norm(x)
            fold_p = post_lambdas_mlp[i] if use_fp8 and mu is None else None
            if use_fp8:
                x_f8 = quantize_dual_layout_fused(mlp_in.detach().view(-1, D), self._mlp_x_scale, fmt=torch.float8_e4m3fn)
                fp8_args = self._mlp_fp8_args(i, mlp_up_f8[i], x_f8, fold_p)
            else:
                fp8_args = None
            mlp_out = self._mlp(mlp_in, c_fc, c_proj, fp8_args)
            if mu is not None:
                x = mu[12] * x + mu[13] * mlp_out
            elif fold_p is not None:
                x = scale(resid_lambdas_mlp[i], x) + mlp_out
            else:
                x = scale_add(resid_lambdas_mlp[i], x, post_lambdas_mlp[i], mlp_out)

            if self.use_butterfly and (i % 2 == 1):
                k = i // 2
                feat = torch.cat([norm(x[..., :32]), norm(m[..., :32])], dim=-1)
                h_bf = F.silu(F.linear(feat, self.bf_w1[k].type_as(x)))
                ctrl = F.linear(h_bf, self.bf_w2[k].type_as(x)).view(B, T, self.bf_groups, 2).float()
                th = 1.5 * torch.tanh(ctrl[..., 0:1])
                gm_s = 0.25 * torch.tanh(ctrl[..., 1:2])
                c, s = torch.cos(th), torch.sin(th)
                xg = x.view(B, T, self.bf_groups, self.bf_dh).float()
                mg = m.view(B, T, self.bf_groups, self.bf_dh).float()
                x = (c * xg - s * mg).bfloat16().view(B, T, D)
                m = ((1.0 + gm_s) * (s * xg + c * mg)).bfloat16().view(B, T, D)

            if i in CACHE_LAYERS:
                cache[i] = x

        if self.use_butterfly:
            x = x + (0.5 * torch.tanh(self.bf_out_alpha).float() * m.view(B, T, self.bf_groups, self.bf_dh).float()).bfloat16().view(B, T, D)

        norm_cache11 = norm(cache[11])
        sources = [
            cache[0], cache[11], cache[14], ve[1][None].to(dtype=x.dtype), cache[5],
            ve[2][None].to(dtype=x.dtype), ve[15][None].to(dtype=x.dtype), ve[13][None].to(dtype=x.dtype),
            mlp_in, norm_cache11,
        ]
        mu, deltas = self.forward_mudd_grouped(x, id=1, num_coef=len(sources))
        grouped = lambda t: t.unflatten(-1, (MUDD_GROUPS, -1))
        mixed = grouped(x)
        for k, src in enumerate(sources):
            mixed = mixed + (mu[k] + deltas[..., k, :]).unsqueeze(-1) * grouped(src)
        x = mixed.flatten(-2)

        x_out = norm(x)
        if self.use_bf_lm:
            x_out = self._apply_bf_2stage(x_out, self.bf_lm_w1, self.bf_lm_w2)
        return self._loss(x_out, input_seq, target_seq, mtp_weights, prefix_weight, schedule_cfg.sampled_loss)

    def _loss(self, x, input_seq, target_seq, mtp_weights, prefix_weight, sampled_loss):
        if self.training and sampled_loss is not None:
            n = target_seq.size(0)
            loss_per_token = SampledSoftcappedCrossEntropy.apply(
                x.view(-1, x.size(-1)), mtp_weights, sampled_loss.target_pos[:n], sampled_loss.prefix_pos[:n],
                prefix_weight, self.lm_head.weight, sampled_loss.rows, sampled_loss.rows_t, sampled_loss.vocab_pos,
                self.lm_head.x_s, self.lm_head.w_s, self.lm_head.grad_s,
            )
        elif self.training:
            prefix_target_seq = self.prefix_table[target_seq]
            loss_per_token = FusedSoftcappedCrossEntropy.apply(
                x.view(-1, x.size(-1)), target_seq, mtp_weights, prefix_target_seq, prefix_weight,
                self.lm_head.weight, self._lm_head_f8_col, self._lm_head_f8_row,
                self.lm_head.x_s, self.lm_head.w_s, self.lm_head.grad_s,
            )
        else:
            x = x.view(-1, x.size(-1))
            shifts = torch.arange(8, dtype=torch.uint8, device=x.device)
            slab_losses = []
            for lo in range(0, x.size(0), EVAL_CE_SLAB_ROWS):
                hi = min(lo + EVAL_CE_SLAB_ROWS, x.size(0))
                logits = (23 * torch.sigmoid((self.lm_head(x[lo:hi]) + 5) / 7.5)).float()
                dropped = (self.canon_mask[input_seq[lo:hi], :, None] >> shifts & 1).view(logits.shape).bool()
                logits = logits.masked_fill(dropped, -60.0)
                slab_losses.append(F.cross_entropy(logits, target_seq[lo:hi], reduction="none"))
            loss_per_token = torch.cat(slab_losses)
        return loss_per_token

    def cast_matrix_weights_bf16(self):
        for m in self.modules():
            if isinstance(m, (nn.Embedding, nn.Linear)):
                m.weight.data = m.weight.data.bfloat16()
        params = [
            self.ve_gate_bank, self.qk_bank, self.vo_bank, self.mlp_bank,
            self.mudd_w1, self.mudd_w2, self.mudd_w2g, self.mudd_b2,
            self.mudd_gate_w1, self.mudd_gate_w2, self.mudd_gate_b2,
        ]
        if self.use_butterfly:
            params.extend([self.bf_w1, self.bf_w2, self.bf_out_alpha])
        if self.use_bf_head:
            params.append(self.bf_head_bank)
        if self.use_bf_lm:
            params.extend([self.bf_lm_w1, self.bf_lm_w2])
        if self.use_bf_skip:
            params.append(self.bf_skip_w)
        for param in params:
            param.data = param.data.bfloat16()

    @property
    def yarns(self) -> tuple[Yarn, ...]:
        return (self.yarn, self.yarn_paired_head, self.yarn_wide)

    def limit_yarn_rebuild(self, rows: int):
        for yarn in self.yarns:
            yarn.rebuild_rows = rows

    def complete_yarn_tables(self):
        for yarn in self.yarns:
            yarn.ensure_full()

    @property
    def lm_head_f8_col(self) -> Tensor:
        return self._lm_head_f8_col

    def quantize_attn_fp8(self):
        H, head_dim, dim = self.num_heads, self.head_dim, self.qk_bank.shape[-1]
        num_slots = len(ATTN_BANK_ORDER)
        with torch.no_grad():
            qk_heads = self.qk_bank[:self._num_qk_groups].view(num_slots, 2 * H, head_dim, dim)
            v_heads = self.vo_bank[:2 * num_slots].view(num_slots, 2, H, head_dim, dim)[:, 0]
            start = 0
            for group, layers in ATTN_WIDTH_GROUPS.items():
                slots = slice(start, start + len(layers))
                start += len(layers)
                qk_dim, v_dim = self.attn_qk_dim(layers[0]), self.attn_v_dim(layers[0])
                qk = qk_heads[slots, :, :qk_dim].reshape(len(layers), 2 * H * qk_dim, dim)
                v = v_heads[slots, :, :v_dim].reshape(len(layers), H * v_dim, dim)
                self.attn_fp8[group].refresh(qk, v)

    @staticmethod
    def _refresh_delayed_scale(amax_buf, scale_buf, gain, floor):
        a = torch.nan_to_num(amax_buf.amax(dim=1), nan=0.0, posinf=0.0, neginf=0.0).clamp(max=1e12)
        new = (a * gain).clamp(min=floor)
        scale_buf.copy_(torch.where(a > 0, new, scale_buf))
        amax_buf.zero_()

    def quantize_mlp_fp8(self, refresh_lm: bool):
        with torch.no_grad():
            self._quantize_mlp_weights_and_scales()
            if refresh_lm:
                quantize_lm_head_dual(self.lm_head.weight, self._lm_head_f8_row, self._lm_head_f8_col, self._lm_head_inv_w_s)

    def _quantize_mlp_weights_and_scales(self):
        e4m3_max = torch.finfo(torch.float8_e4m3fn).max
        e5m2_max = torch.finfo(torch.float8_e5m2).max
        up_weights, down_weights = self.mlp_bank[:, 0], self.mlp_bank[:, 1]
        exact = self.mlp_quantize_calls < FP8_EXACT_SCALE_CALLS
        self.mlp_quantize_calls += 1

        if exact:
            self._mlp_up_scales[:] = (up_weights.reshape(NUM_MLP_SLOTS, -1).abs().amax(dim=1).clamp(min=1e-12) / e4m3_max).float()
            self._mlp_down_scales[:] = (down_weights.reshape(NUM_MLP_SLOTS, -1).abs().amax(dim=1).clamp(min=1e-12) / e4m3_max).float()
        quantize_mlp_weights_dual(up_weights, self._mlp_up_scales, self._mlp_up_partial_amax,
                                  row=self._mlp_up_f8, col_t=self._mlp_up_f8_col.transpose(1, 2), update_scales=not exact)
        quantize_mlp_weights_dual(down_weights, self._mlp_down_scales, self._mlp_down_partial_amax,
                                  row=self._mlp_down_f8_row, col_t=self._mlp_down_f8.transpose(1, 2), update_scales=not exact)

        torch.mul(self._mlp_up_scales, FP8_MLP_X_SCALE, out=self._mlp_up_dequant)
        torch.mul(self._mlp_down_scales, FP8_GRAD_SCALE, out=self._mlp_dq_bwd)
        self._refresh_delayed_scale(self._mlp_post_amax, self._mlp_post_scales, FP8_POST_HEADROOM / e4m3_max, 1e-6)
        self._refresh_delayed_scale(self._mlp_dpre_amax, self._mlp_dpre_scales, FP8_DPRE_HEADROOM / e5m2_max, 1e-12)

        post_lambdas = self.post_lambdas[:, 1].bfloat16().float()
        self._mlp_fold_p[:NUM_LAYERS - 1].copy_(post_lambdas[:NUM_LAYERS - 1])
        torch.mul(self._mlp_down_scales, self._mlp_fold_p, out=self._mlp_down_scales_folded)
        torch.mul(self._mlp_dq_bwd, self._mlp_fold_p, out=self._mlp_dq_bwd_folded)

    def rearm_fp8_bootstrap(self):
        with torch.no_grad():
            self.mlp_quantize_calls = 0
            for amax in (self._mlp_up_partial_amax, self._mlp_down_partial_amax, self._mlp_post_amax, self._mlp_dpre_amax):
                amax.zero_()
            self._mlp_dpre_scales.fill_(FP8_GRAD_SCALE)
            self._mlp_post_scales.fill_(1.0)

    def _attn_fp8_weights(self):
        weights = {}
        for group, layers in ATTN_WIDTH_GROUPS.items():
            cache = self.attn_fp8[group]
            for j, layer in enumerate(layers):
                weights[layer] = (cache.row[j], cache.col[j], cache.scales[j:j+1])
        return weights

    def _mlp_fp8_args(self, slot, up_f8, x_f8, fold_p):
        x_row, x_t = x_f8
        if fold_p is not None:
            down_scales, dq_bwd = self._mlp_down_scales_folded, self._mlp_dq_bwd_folded
        else:
            down_scales, dq_bwd = self._mlp_down_scales, self._mlp_dq_bwd
        return (up_f8, self._mlp_up_dequant[slot:slot+1], x_row, self._mlp_down_f8[slot], down_scales[slot],
                self._mlp_post_scales[slot], self._mlp_post_amax[slot], self._mlp_down_f8_row[slot], dq_bwd[slot], x_t,
                self._mlp_x_scale, self._mlp_up_f8_col[slot], self._mlp_up_scales[slot], self._mlp_grad_scale,
                self._mlp_dpre_scales[slot], self._mlp_dpre_amax[slot]) + ((fold_p,) if fold_p is not None else ())
