"""
Train a language model on ~100M tokens with val loss evaluation.
Code is based on Nanochat (https://github.com/karpathy/nanochat), with modifications to support the slowrun setting.

Usage:
    torchrun --standalone --nproc_per_node=8 train.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import math
import time
import json
import sys
import shutil
import argparse
from types import SimpleNamespace
from functools import partial
from dataclasses import dataclass
from contextlib import nullcontext

import numpy as np
import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch import Tensor
import wandb
import tiktoken
try:
    from fp8_swiglu import (
        fp8_swiglu_forward, fp8_qkv_forward, fp8_linear,
        register_fp8_linear_buffers, refresh_fp8_mlp_caches,
        fp8_cached_gate_up, fp8_cached_linear, fp8_cached_swiglu,
    )
except Exception:
    fp8_swiglu_forward = fp8_qkv_forward = fp8_linear = None
    register_fp8_linear_buffers = refresh_fp8_mlp_caches = None
    fp8_cached_gate_up = fp8_cached_linear = fp8_cached_swiglu = None

_script_start = time.time()

# =============================================================================
# CLI arguments
# =============================================================================

parser = argparse.ArgumentParser(description="Train GPT model")
parser.add_argument("--device-batch-size", type=int, default=4)
parser.add_argument("--num-epochs", type=int, default=11)
parser.add_argument("--patience", type=int, default=-1)
parser.add_argument("--run-name", type=str, default=None,
                    help="Run name under runs/ (default: random 6-char string)")
parser.add_argument("--scalar-lr", type=float, default=0.1)
parser.add_argument("--matrix-lr", type=float, default=0.04)
parser.add_argument("--weight-decay", type=float, default=1.3)
parser.add_argument("--swa-wd-high", type=float, default=1.50, help="Anti-phase WD high factor at end of each SWA epoch")
parser.add_argument("--total-batch-size", type=int, default=524288)
parser.add_argument("--save-result", type=str, default="")
parser.add_argument("--n_layer", type=int, default=30)
parser.add_argument("--n_head", type=int, default=14)
parser.add_argument("--n_embd", type=int, default=1792)
parser.add_argument("--lr_multiplier", type=float, default=0.25)
parser.add_argument("--input_bin", type=str, default=None)
parser.add_argument("--input_val_bin", type=str, default=None)
parser.add_argument("--output_json", type=str, default=None)
parser.add_argument("--wandb_group", type=str, default=None)
parser.add_argument("--dropout", type=float, default=0.05)   # 0.1 in entry 20
parser.add_argument("--dropout-dupe", type=float, default=-1.0, help="Optional dropout override starting at dupe-layers epoch (-1=keep --dropout)")
parser.add_argument("--dropout-swa", type=float, default=-1.0, help="Optional dropout override starting at SWA start epoch (-1=keep current)")
parser.add_argument("--dropout-ep11", type=float, default=-1.0, help="Optional dropout override for final epoch (-1=keep current)")
parser.add_argument("--dupe-start-epoch", type=int, default=7,
                    help="Epoch to enable layer duplication")
parser.add_argument("--dupe-layers-start", type=int, default=15,
                    help="First decoder layer to duplicate (inclusive)")
parser.add_argument("--dupe-layers-end", type=int, default=21,
                    help="Last decoder layer to duplicate (exclusive)")
parser.add_argument("--dupe-loops", type=int, default=2,
                    help="Number of extra replay passes through dupe layers")
parser.add_argument("--warmdown-ratio", type=float, default=None,
                    help="Override warmdown ratio (default 0.2)")
parser.add_argument("--logit-cap", type=float, default=10.0,
                    help="Logit soft-capping value (0=disabled)")
parser.add_argument("--logit-avg", type=int, default=3,
                    help="Number of late checkpoints for logit (probability) averaging (0=disabled)")
parser.add_argument("--logit-avg-dir", type=str, default="logit_avg_ckpts",
                    help="Directory to save/load epoch checkpoints for logit averaging")
parser.add_argument("--logit-avg-mode", type=str, default="both",
                    choices=["equal", "weighted", "both"],
                    help="Weight scheme: equal, linear recency weighted, or compare both")
parser.add_argument("--eval-logit-avg", action="store_true",
                    help="Skip training and only run logit-avg eval on saved checkpoints")
parser.add_argument("--swa-last-epochs", type=int, default=3,
                    help="SWA: cosine-cycle LR in last N epochs for checkpoint diversity (0=off)")
parser.add_argument("--stoch-depth", type=float, default=0.0,   # 0.05 in entry 20
                    help="Stochastic depth max drop rate (linear schedule, 0=off)")
parser.add_argument("--mtp-weight", type=float, default=0.3,
                    help="Multi-token prediction weight (0=off)")
parser.add_argument("--iha", action="store_true", default=True,
                    help="Enable Interleaved Head Attention (cross-head Q/K/V mixing)")
parser.add_argument("--no-iha", action="store_false", dest="iha",
                    help="Disable IHA cross-head mixing")
parser.add_argument("--iha-lr", type=float, default=0.02,
                    help="LR for IHA mixing matrices")
parser.add_argument("--no-doc-shuffle", action="store_true",
                    help="Disable per-epoch document reshuffling (still shuffles batch order)")
# --- every-step meta-gradient step (default for this entry; --mg-every 0 --dropout 0.1 --stoch-depth 0.05 = entry 20) ---
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--mg-every", type=int, default=1, help="meta-gradient step every N steps (1 = every step, the record; 0 = off = entry 20)")
parser.add_argument("--mg-step-norm", type=float, default=0.5, help="L2 norm of the temporary step on the plastic matrices")
parser.add_argument("--mg-step-schedule", type=str, default="lr", choices=["const", "lr"],
                    help="lr: scale the step norm by the warmdown learning-rate multiplier")
parser.add_argument("--mg-plastic", type=str, default="matrix_all", choices=["matrix_all", "mlp_all"])
parser.add_argument("--max-train-steps", type=int, default=0, help="Stop after this many steps (0 = full num_epochs)")
parser.add_argument("--use-butterfly", type=int, default=1, help="Enable Single-Point PrefixButterflySO2 (0/1)")
parser.add_argument("--bf-stride", type=int, default=2, help="Layer stride for PrefixButterflySO2 (2=15 sites, 3=10 sites, 5=6 sites)")
parser.add_argument("--bf-o", type=int, default=0, help="Enable zero-overhead weight-fused cyclic SO(H) Butterfly-O folded into c_proj (0/1)")
parser.add_argument("--bf-o-stages", type=int, default=2, help="Number of Givens stages for Butterfly-O (2=cyclic stride-1, 3=+antipodal chord H/2)")
parser.add_argument("--bf-skip", type=int, default=0, help="Enable dynamic Butterfly-UNet SO(2) orthogonal skip fusion (0/1)")
parser.add_argument("--bf-skip-static", type=int, default=0, help="Enable zero-overfit static group-wise SO(2) Butterfly-UNet skip fusion (240 angles, 0/1)")
parser.add_argument("--bf-static", type=int, default=0, help="Enable zero-overfit static group-wise 2-stream SO(2) ButterflyRes depth memory (0/1)")
parser.add_argument("--align-epochs", type=int, default=0, help="Align dupe-layers and epoch eval boundaries to num_iterations/num_epochs schedule (0/1)")
parser.add_argument("--bf-skip-stride", type=int, default=1, help="Stride over decoder U-Net skip connections for Butterfly-Skip (1=all 15, 3=5 sites)")
parser.add_argument("--bf-head", type=int, default=0, help="Enable 2-stage cyclic brick-wall Butterfly-Head SO(2) mixing (0/1)")
parser.add_argument("--bf-swiglu", type=int, default=0, help="Enable dynamic Butterfly-SwiGLU SO(2) (gate,up) rotation (0/1)")
parser.add_argument("--bf-rope", type=int, default=0, help="Enable content-adaptive Butterfly-RoPE SO(2) phase mixing (0/1)")
parser.add_argument("--bf-rope-long-only", type=int, default=0, help="Restrict Butterfly-RoPE to L layers (0=all, 1=L29, 2=L27+L29, 3=all non-dupe L layers 3,7,11,23,27,29)")
parser.add_argument("--skip-mid-evals", type=int, default=0, help="Skip mid-training epoch val evals before dupe/SWA to save wall-clock (0/1)")
parser.add_argument("--bf-lr", type=float, default=0.004, help="AdamW LR for Butterfly SO(2) modules")
parser.add_argument("--bf-wd", type=float, default=0.0, help="AdamW WD for PrefixButterflySO2")
parser.add_argument("--xsa-mode", choices=("off", "decoder", "all"), default="all", help="Learnable Exclusive Self-Attention mode")
parser.add_argument("--use-fp8-mlp", type=int, default=0, help="Enable Hopper FP8 SwiGLU MLP (0/1)")
parser.add_argument("--use-fp8-attn", type=int, default=0, help="Enable Hopper FP8 Attention QKV+O (0/1)")
parser.add_argument("--doc-seed-offset", type=int, default=0, help="Seed offset for document/batch shuffling")
parser.add_argument("--save-ens-logprobs", type=str, default="", help="Prefix path to save per-rank ensemble log-probs")
parser.add_argument("--trajectory-ensemble", type=int, default=1, help="Enable Peak/Min/Cycle/Window Trajectory Probability Ensemble (0/1)")
parser.add_argument("--traj-mode", type=str, default="legacy14", choices=["legacy14", "exact12", "exact13", "exact17"], help="Trajectory ensemble tracker mode")
parser.add_argument("--use-canon-mask", type=int, default=1, help="Also report exact GPT-2 BPE canonical-masked val loss")
args = parser.parse_args()

# Resolve output path
if args.output_json and not args.save_result:
    args.save_result = args.output_json

# =============================================================================
# Hardwired d12 (GPT-2 small) hyperparameters
# =============================================================================

# Architecture (defaults = d12 GPT-2 small)
DEPTH = args.n_layer if args.n_layer is not None else 12
N_EMBD = args.n_embd if args.n_embd is not None else 768
N_HEAD = args.n_head if args.n_head is not None else 6
HEAD_DIM = N_EMBD // N_HEAD
MAX_SEQ_LEN = 2048
WINDOW_PATTERN = "SSSL"
TOTAL_BATCH_SIZE = args.total_batch_size
EVAL_TOKENS = 10_000_000
DATA_DIR = "fineweb_data"
BOS_ID = 50256  # <|endoftext|>
RUNS_DIR = "runs"

# Base optimizer hyperparameters
BASE_MATRIX_LR = args.matrix_lr
BASE_SCALAR_LR = args.scalar_lr
BASE_EMBEDDING_LR = 0.15
BASE_UNEMBEDDING_LR = 0.002

# Apply LR multiplier if provided (scales all LRs uniformly)
_lr_mult = args.lr_multiplier if args.lr_multiplier is not None else 1.0
MATRIX_LR = BASE_MATRIX_LR * _lr_mult
UNEMBEDDING_LR = BASE_UNEMBEDDING_LR * _lr_mult
EMBEDDING_LR = BASE_EMBEDDING_LR * _lr_mult
SCALAR_LR = BASE_SCALAR_LR * _lr_mult

WEIGHT_DECAY = args.weight_decay
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = args.warmdown_ratio if args.warmdown_ratio is not None else 0.2
FINAL_LR_FRAC = 0.0
WARMDOWN_POWER = 0.5      # sqrt-shaped warmdown (stays ~41% higher at midpoint than linear)
WD_PRE_HOLD_FRAC = 0.40   # hold at base WD for first 40% of training, then decay to LOW by SWA start
WD_SWA_LOW_FACTOR = 0.65  # WD at start of each SWA epoch (LR is high → less regularization)
WD_SWA_HIGH_FACTOR = args.swa_wd_high # WD at end of each SWA epoch (LR has decayed → more regularization)
LOGIT_CAP = args.logit_cap

# =============================================================================
# Utilities
# =============================================================================

def get_dist_info():
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        return True, int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    return False, 0, 0, 1

def print0(s="", **kwargs):
    if int(os.environ.get('RANK', 0)) == 0:
        print(s, **kwargs)

class DummyWandb:
    def __init__(self): self.summary = {}
    def log(self, *a, **kw): pass
    def finish(self): pass

class TeeStream:
    """Save terminal output to file."""
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")
    def write(self, data):
        for stream in self.streams: stream.write(data)
        return len(data)
    def flush(self):
        for stream in self.streams: stream.flush()
    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)
    def fileno(self):
        return self.streams[0].fileno()

def resolve_run_dir(run_name):
    if run_name:
        return run_name, os.path.join(RUNS_DIR, run_name)
    name = time.strftime('%Y%m%d_%H%M%S')
    return name, os.path.join(RUNS_DIR, name)

# =============================================================================
def load_state_dict_into_model(model, state_dict):
    """Load a state dict into model, handling dtype conversion."""
    for name, p in model.named_parameters():
        if name in state_dict:
            p.data.copy_(state_dict[name].to(p.device, dtype=p.dtype))

# =============================================================================
# Flash Attention (FA3 on Hopper)
# =============================================================================

def _load_fa3():
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel
        return get_kernel('kernels-community/flash-attn3', version=1)
    except ImportError:
        print0("Warning: kernels package not found. Install with: pip install -U kernels")
        return None
    except Exception as e:
        print0(f"Warning: Failed to load FA3 kernel: {e}")
        return None

_fa3 = _load_fa3()

def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """Flash Attention for training (FA3 only). q,k,v: (B, T, H, D)."""
    return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)

# =============================================================================
# GPT Model
# =============================================================================

@dataclass
class GPTConfig:
    sequence_len: int = MAX_SEQ_LEN
    vocab_size: int = 50257
    n_layer: int = DEPTH
    n_head: int = N_HEAD
    n_kv_head: int = N_HEAD
    n_embd: int = N_EMBD
    window_pattern: str = WINDOW_PATTERN
    dropout: float = 0.0
    stoch_depth: float = 0.05
    use_iha: bool = False
    iha_mix_v: bool = True
    use_butterfly: bool = True
    bf_static: bool = False
    bf_stride: int = 2
    bf_o: bool = False
    bf_o_stages: int = 2
    bf_skip: bool = False
    bf_skip_static: bool = False
    bf_skip_stride: int = 1
    bf_head: bool = False
    bf_swiglu: bool = False
    bf_rope: bool = False
    bf_rope_long_only: int = 0
    xsa_mode: str = "all"
    xsa_eps: float = 1e-4
    use_fp8_mlp: bool = False
    use_fp8_attn: bool = False

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

def has_ve(layer_idx, n_layer):
    """Value Embedding on alternating layers, last layer always included."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        # Attention gate: per-head gating to enable context-based no-op
        self.attn_gate_channels = 12
        self.attn_gate = nn.Linear(self.attn_gate_channels, self.n_head, bias=False)
        # IHA: cross-head mixing matrices (Interleaved Head Attention)
        # Mixing is fused into projection weights at forward time.
        # Cost: [H,H]@[H,d*C] matmul is negligible vs the [B*T,C]@[C,H*d] projection.
        self.xsa_eps = config.xsa_eps
        self.use_iha = config.use_iha
        self.use_fp8_attn = config.use_fp8_attn
        self.bf_head = config.bf_head
        self.bf_o = config.bf_o
        self.bf_o_stages = config.bf_o_stages
        if config.bf_rope and config.bf_rope_long_only == 1:
            self.bf_rope = (layer_idx == config.n_layer - 1)
        elif config.bf_rope and config.bf_rope_long_only == 2:
            self.bf_rope = (layer_idx in (config.n_layer - 3, config.n_layer - 1))
        elif config.bf_rope and config.bf_rope_long_only == 3:
            # All 6 non-dupe full-context L layers (3, 7, 11, 23, 27, 29 for 30L SSSL; excludes dupe layers 15..20)
            pat = config.window_pattern.upper()
            is_long = (pat[layer_idx % len(pat)] == "L") or (layer_idx == config.n_layer - 1)
            in_dupe = (15 <= layer_idx < 21)
            self.bf_rope = is_long and (not in_dupe)
        else:
            self.bf_rope = config.bf_rope
        if self.bf_head:
            self.bf_head_w = nn.Parameter(torch.zeros(self.n_head, 32))
        if self.bf_o:
            self.bf_o_theta = nn.Parameter(torch.zeros((self.n_head // 2) * self.bf_o_stages))
        if self.bf_rope:
            self.bf_rope_pairs = self.head_dim // 4
            self.bf_rope_w = nn.Parameter(torch.zeros(2 * self.n_head * self.bf_rope_pairs, 32))
        if self.use_iha:
            self.q_mix = nn.Parameter(torch.zeros(self.n_head, self.n_head))
            self.k_mix = nn.Parameter(torch.zeros(self.n_kv_head, self.n_kv_head))
            self.iha_mix_v = config.iha_mix_v
            if self.iha_mix_v:
                self.v_mix = nn.Parameter(torch.zeros(self.n_kv_head, self.n_kv_head))

    def _fuse_mix(self, weight, mix, H):
        """Fuse mixing matrix into projection weight: W_fused[h] = sum_m mix[h,m]*W[m]."""
        d = self.head_dim
        return (mix @ weight.view(H, d, -1).flatten(1)).view_as(weight)

    def _build_bf_o_matrix(self, dtype):
        """Construct exact HxH SO(H) Butterfly rotation matrix on tiny HxH registers (1-pass weight fusion)."""
        H_o = self.n_head
        half_h = H_o // 2
        th = 1.5 * torch.tanh(self.bf_o_theta.float())
        c, s = torch.cos(th), torch.sin(th)
        R = torch.eye(H_o, device=th.device, dtype=torch.float32)
        c1, s1 = c[:half_h], s[:half_h]
        a1, b1 = R[0::2], R[1::2]
        R = torch.stack((c1[:, None] * a1 + s1[:, None] * b1,
                         -s1[:, None] * a1 + c1[:, None] * b1), dim=1).reshape(H_o, H_o)
        if self.bf_o_stages >= 2:
            c2, s2 = c[half_h:2 * half_h], s[half_h:2 * half_h]
            R_sh = torch.roll(R, shifts=-1, dims=0)
            a2, b2 = R_sh[0::2], R_sh[1::2]
            R_sh = torch.stack((c2[:, None] * a2 + s2[:, None] * b2,
                                -s2[:, None] * a2 + c2[:, None] * b2), dim=1).reshape(H_o, H_o)
            R = torch.roll(R_sh, shifts=1, dims=0)
        if self.bf_o_stages >= 3:
            c3, s3 = c[2 * half_h:3 * half_h], s[2 * half_h:3 * half_h]
            a3, b3 = R[:half_h], R[half_h:]
            R = torch.cat((c3[:, None] * a3 + s3[:, None] * b3,
                           -s3[:, None] * a3 + c3[:, None] * b3), dim=0)
        if self.bf_o_stages >= 4:
            # Stage 4: disjoint stride-2 butterfly pairs across 4-head blocks (exact SO(H) for any even H)
            c4, s4 = c[3 * half_h:4 * half_h], s[3 * half_h:4 * half_h]
            idx_a, idx_b = [], []
            for base in range(0, H_o, 4):
                if base + 3 < H_o:
                    idx_a.extend([base, base + 1])
                    idx_b.extend([base + 2, base + 3])
                elif base + 1 < H_o:
                    idx_a.append(base)
                    idx_b.append(base + 1)
            ia = torch.tensor(idx_a, device=R.device, dtype=torch.long)
            ib = torch.tensor(idx_b, device=R.device, dtype=torch.long)
            a4, b4 = R[ia], R[ib]
            R_new = R.clone()
            R_new[ia] = c4[:, None] * a4 + s4[:, None] * b4
            R_new[ib] = -s4[:, None] * a4 + c4[:, None] * b4
            R = R_new
        return R.to(dtype)

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        B, T, C = x.size()
        if self.use_iha:
            wq = self._fuse_mix(self.c_q.weight, self.q_mix, self.n_head)
            wk = self._fuse_mix(self.c_k.weight, self.k_mix, self.n_kv_head)
            wv = self._fuse_mix(self.c_v.weight, self.v_mix, self.n_kv_head) if self.iha_mix_v else self.c_v.weight
        else:
            wq, wk, wv = self.c_q.weight, self.c_k.weight, self.c_v.weight
        if self.use_fp8_attn and self.training and fp8_qkv_forward is not None:
            q, k, v = fp8_qkv_forward(x, wq, wk, wv)
            q = q.view(B, T, self.n_head, self.head_dim)
            k = k.view(B, T, self.n_kv_head, self.head_dim)
            v = v.view(B, T, self.n_kv_head, self.head_dim)
        else:
            q = F.linear(x, wq).view(B, T, self.n_head, self.head_dim)
            k = F.linear(x, wk).view(B, T, self.n_kv_head, self.head_dim)
            v = F.linear(x, wv).view(B, T, self.n_kv_head, self.head_dim)
        # Value residual (ResFormer)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.bf_rope:
            xp = norm(x[..., :32])
            ang = torch.tanh(F.linear(xp, self.bf_rope_w.type_as(x))).float()
            ang = ang.view(B, T, 2, self.n_head, self.bf_rope_pairs)
            cq, sq = torch.cos(ang[:, :, 0]).to(q.dtype), torch.sin(ang[:, :, 0]).to(q.dtype)
            ck, sk = torch.cos(ang[:, :, 1]).to(k.dtype), torch.sin(ang[:, :, 1]).to(k.dtype)
            half_d = self.head_dim // 2
            p = self.bf_rope_pairs
            q_s1, q_s2 = q[..., half_d:half_d + p], q[..., half_d + p:]
            q = torch.cat([q[..., :half_d], cq * q_s1 - sq * q_s2, sq * q_s1 + cq * q_s2], dim=-1)
            k_s1, k_s2 = k[..., half_d:half_d + p], k[..., half_d + p:]
            k = torch.cat([k[..., :half_d], ck * k_s1 - sk * k_s2, sk * k_s1 + ck * k_s2], dim=-1)
        q, k = norm(q), norm(k)
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        if xsa_alpha is not None:
            v_ref = v
            if self.n_kv_head != self.n_head:
                v_ref = v_ref.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
            alpha = torch.tanh(xsa_alpha).type_as(y).view(1, 1, self.n_head, 1)
            v_hat = v_ref / v_ref.square().sum(dim=-1, keepdim=True).clamp_min(self.xsa_eps ** 2).sqrt()
            xsa_coeff = ((y * v_hat).sum(dim=-1, keepdim=True)) * alpha
            y = torch.addcmul(y, v_hat, xsa_coeff, value=-1.0)
        # Attention gate: per-head sigmoid gate
        y = y * torch.sigmoid(self.attn_gate(x[..., :self.attn_gate_channels])).unsqueeze(-1)
        if self.bf_head and self.n_head % 2 == 0:
            # 2-stage cyclic brick-wall SO(2) butterfly across heads (works for any even H=14,8,16...)
            xp = norm(x[..., :32])
            th = 1.2 * torch.tanh(F.linear(xp, self.bf_head_w.type_as(x))).float()  # (B, T, H)
            half_h = self.n_head // 2
            th1 = th[..., :half_h].unsqueeze(-1)
            c1, s1 = torch.cos(th1).to(y.dtype), torch.sin(th1).to(y.dtype)
            ya, yb = y[:, :, 0::2, :], y[:, :, 1::2, :]
            y = torch.stack([c1 * ya - s1 * yb, s1 * ya + c1 * yb], dim=3).reshape(B, T, self.n_head, self.head_dim)
            y_sh = torch.roll(y, shifts=-1, dims=2)
            th2 = th[..., half_h:].unsqueeze(-1)
            c2, s2 = torch.cos(th2).to(y.dtype), torch.sin(th2).to(y.dtype)
            ya2, yb2 = y_sh[:, :, 0::2, :], y_sh[:, :, 1::2, :]
            y_sh = torch.stack([c2 * ya2 - s2 * yb2, s2 * ya2 + c2 * yb2], dim=3).reshape(B, T, self.n_head, self.head_dim)
            y = torch.roll(y_sh, shifts=1, dims=2)
        y = y.contiguous().view(B, T, -1)
        wo = self.c_proj.weight
        if self.bf_o and self.n_head % 2 == 0:
            # Single-pass matrix-fused SO(H) Butterfly-O folded directly into c_proj.weight
            R = self._build_bf_o_matrix(wo.dtype)
            wo = torch.einsum("hm,cmd->chd", R, wo.view(-1, self.n_head, self.head_dim)).reshape(wo.shape)
        if self.use_fp8_attn and self.training and fp8_linear is not None:
            return self.resid_dropout(fp8_linear(y, wo))
        return self.resid_dropout(F.linear(y, wo.type_as(y)))

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 256 * ((8 * config.n_embd // 3 + 255) // 256)
        self.hidden = hidden
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.use_fp8_mlp = config.use_fp8_mlp and (fp8_cached_swiglu is not None)
        if self.use_fp8_mlp:
            register_fp8_linear_buffers(self, "gate", self.c_gate)
            register_fp8_linear_buffers(self, "fc", self.c_fc)
            register_fp8_linear_buffers(self, "proj", self.c_proj)
        self.bf_swiglu = config.bf_swiglu
        self.bf_mlp_groups = 16
        if self.bf_swiglu:
            assert hidden % self.bf_mlp_groups == 0
            self.bf_swiglu_w = nn.Parameter(torch.zeros(self.bf_mlp_groups, 32))

    def forward(self, x):
        if self.bf_swiglu:
            B, T, _ = x.shape
            if self.use_fp8_mlp and self.training:
                gate, up = fp8_cached_gate_up(
                    x, self.c_gate.weight, self.c_fc.weight,
                    self._fp8_gate_row, self._fp8_gate_col_t, self._fp8_gate_s,
                    self._fp8_fc_row, self._fp8_fc_col_t, self._fp8_fc_s,
                )
            else:
                gate, up = self.c_gate(x), self.c_fc(x)
            th = 1.0 * torch.tanh(F.linear(norm(x[..., :32]), self.bf_swiglu_w.type_as(x))).float().unsqueeze(-1)
            c, s = torch.cos(th).to(gate.dtype), torch.sin(th).to(gate.dtype)
            gh = gate.view(B, T, self.bf_mlp_groups, -1)
            uh = up.view(B, T, self.bf_mlp_groups, -1)
            gt = (c * gh - s * uh).view(B, T, self.hidden)
            ut = (s * gh + c * uh).view(B, T, self.hidden)
            h = F.silu(gt) * ut
            if self.use_fp8_mlp and self.training:
                return self.resid_dropout(fp8_cached_linear(h, self.c_proj.weight, self._fp8_proj_row, self._fp8_proj_col_t, self._fp8_proj_s))
            return self.resid_dropout(self.c_proj(h))
        if self.use_fp8_mlp and self.training:
            return self.resid_dropout(fp8_cached_swiglu(x, self))
        return self.resid_dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))

class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        # Stochastic depth: linear schedule from 0 at layer 0 to stoch_depth at last layer
        self.drop_prob = config.stoch_depth * (layer_idx / max(config.n_layer - 1, 1))

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        # Stochastic depth: blend with identity when dropped (compile-friendly, no graph break)
        if self.training and self.drop_prob > 0:
            keep = (torch.rand((), device=x.device) >= self.drop_prob).to(x.dtype)
            x_in = x
            x = x + self.attn(norm(x), ve, cos_sin, window_size, xsa_alpha=xsa_alpha)
            x = x + self.mlp(norm(x))
            x = x_in + keep * (x - x_in)
        else:
            x = x + self.attn(norm(x), ve, cos_sin, window_size, xsa_alpha=xsa_alpha)
            x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab}")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, padded_vocab, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.ve_projs = nn.ModuleDict({str(i): nn.Linear(config.n_embd, kv_dim, bias=False) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # U-Net skip connections: encoder layer i → decoder layer (n_layer - 1 - i)
        self.encoder_layers = config.n_layer // 2
        self.skip_weights = nn.Parameter(torch.ones(self.encoder_layers))
        self.xsa_alphas = nn.Parameter(torch.zeros(config.n_layer, config.n_head))
        self.use_butterfly = config.use_butterfly
        self.bf_static = config.bf_static
        self.bf_stride = config.bf_stride
        self.bf_groups = 16
        assert config.n_embd % self.bf_groups == 0
        self.bf_dh = config.n_embd // self.bf_groups
        self.bf_sites = config.n_layer // self.bf_stride
        self.bf_skip = config.bf_skip
        self.bf_skip_static = config.bf_skip_static
        self.bf_skip_stride = max(1, config.bf_skip_stride)
        if self.bf_skip:
            self.bf_skip_w = nn.Parameter(torch.zeros(self.encoder_layers, self.bf_groups, 64))
        if self.bf_skip_static:
            self.bf_skip_theta = nn.Parameter(torch.zeros(self.encoder_layers, self.bf_groups))
        if self.use_butterfly:
            self.bf_w1 = nn.Parameter(torch.empty(self.bf_sites, 64, 64))
            self.bf_w2 = nn.Parameter(torch.zeros(self.bf_sites, self.bf_groups * 2, 64))
            self.bf_out_alpha = nn.Parameter(torch.zeros(self.bf_groups, 1))
        elif self.bf_static:
            self.bf_static_theta = nn.Parameter(torch.zeros(self.bf_sites, self.bf_groups))
            self.bf_out_alpha = nn.Parameter(torch.zeros(self.bf_groups, 1))
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim, base=10000)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._dupe_layers = None  # (start, end) or None
        self.mtp_weight = args.mtp_weight
        if self.mtp_weight > 0:
            self.mtp_proj = nn.Linear(2 * config.n_embd, config.n_embd, bias=False)
            self.mtp_block = Block(config, config.n_layer)

    def set_dupe_layers(self, start, end, loops=2):
        assert start >= self.encoder_layers, "dupe layers must be decoder-only"
        assert end <= self.config.n_layer
        self._dupe_layers = (start, end)
        self._dupe_loops = loops
        print0(f"Dupe layers {start}-{end-1}: {loops} extra replays ({loops+1} total passes)")

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = 3**0.5 * self.config.n_embd**-0.5
        normal_std = self.config.n_embd ** -0.5
        all_blocks = list(self.transformer.h)
        if self.mtp_weight > 0:
            all_blocks.append(self.mtp_block)
            torch.nn.init.uniform_(self.mtp_proj.weight, -s, s)
        for block in all_blocks:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=normal_std)
            torch.nn.init.uniform_(block.mlp.c_gate.weight, -s, s)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=normal_std)
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
            torch.nn.init.zeros_(block.attn.attn_gate.weight)
            # IHA: initialize mixing matrices to identity (baseline-equivalent)
            if block.attn.use_iha:
                torch.nn.init.eye_(block.attn.q_mix)
                torch.nn.init.eye_(block.attn.k_mix)
                if block.attn.iha_mix_v:
                    torch.nn.init.eye_(block.attn.v_mix)
            if block.attn.bf_head:
                torch.nn.init.zeros_(block.attn.bf_head_w)
            if block.attn.bf_o:
                torch.nn.init.zeros_(block.attn.bf_o_theta)
            if block.attn.bf_rope:
                torch.nn.init.zeros_(block.attn.bf_rope_w)
            if block.mlp.bf_swiglu:
                torch.nn.init.zeros_(block.mlp.bf_swiglu_w)
        if self.bf_skip:
            self.bf_skip_w.zero_()
        if self.bf_skip_static:
            self.bf_skip_theta.zero_()
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.1)
        for proj in self.ve_projs.values():
            torch.nn.init.uniform_(proj.weight, -s, s)
        self.skip_weights.fill_(1.0)
        self.xsa_alphas.zero_()
        if self.use_butterfly:
            torch.nn.init.normal_(self.bf_w1, mean=0.0, std=64 ** -0.5)
            self.bf_w2.zero_()
            self.bf_out_alpha.zero_()
        elif self.bf_static:
            self.bf_static_theta.zero_()
            self.bf_out_alpha.zero_()
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim, base=10000)
        self.cos = cos
        self.sin = sin
        if self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary(self, seq_len, head_dim, base=10000):
        device = self.transformer.wte.weight.device
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        long_w, short_w = config.sequence_len, config.sequence_len // 2
        char_to_w = {"L": (long_w, 0), "S": (short_w, 0)}
        sizes = [char_to_w[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        sizes[-1] = (long_w, 0)  # final layer always full context
        return sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def _avg_causal_attended_keys(self, window, seq_len):
        if window < 0 or window >= seq_len - 1:
            return (seq_len + 1) / 2
        max_keys = min(window + 1, seq_len)
        return max_keys - max_keys * (max_keys - 1) / (2 * seq_len)

    def estimate_flops(self):
        nparams = sum(p.numel() for p in self.parameters())
        # Exclude non-matmul params: embedding lookup + elementwise scalars
        nparams_exclude = (self.transformer.wte.weight.numel()
                          + self.resid_lambdas.numel()
                          + self.x0_lambdas.numel()
                          + self.skip_weights.numel())
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Exact causal sliding-window attention FLOPs: 12 * h * q * E[keys attended per query]
        attn_flops = sum(12 * h * q * self._avg_causal_attended_keys(w[0], t) for w in self.window_sizes)
        return 6 * (nparams - nparams_exclude) + attn_flops

    def setup_optimizer(self):
        ddp, rank, local_rank, world_size = get_dist_info()
        # Separate IHA mixing params (small H×H matrices) from large matrix params
        iha_params = []
        iha_param_ids = set()
        all_blocks = list(self.transformer.h)
        if self.mtp_weight > 0:
            all_blocks_for_iha = all_blocks + [self.mtp_block]
        else:
            all_blocks_for_iha = all_blocks
        bf_mod_params = []
        for block in all_blocks_for_iha:
            if block.attn.use_iha:
                iha_params.append(block.attn.q_mix)
                iha_params.append(block.attn.k_mix)
                iha_param_ids.add(id(block.attn.q_mix))
                iha_param_ids.add(id(block.attn.k_mix))
                if block.attn.iha_mix_v:
                    iha_params.append(block.attn.v_mix)
                    iha_param_ids.add(id(block.attn.v_mix))
            if block.attn.bf_head:
                bf_mod_params.append(block.attn.bf_head_w)
                iha_param_ids.add(id(block.attn.bf_head_w))
            if block.attn.bf_o:
                bf_mod_params.append(block.attn.bf_o_theta)
                iha_param_ids.add(id(block.attn.bf_o_theta))
            if block.attn.bf_rope:
                bf_mod_params.append(block.attn.bf_rope_w)
                iha_param_ids.add(id(block.attn.bf_rope_w))
            if block.mlp.bf_swiglu:
                bf_mod_params.append(block.mlp.bf_swiglu_w)
                iha_param_ids.add(id(block.mlp.bf_swiglu_w))
        all_h_params = list(self.transformer.h.parameters())
        matrix_params = [p for p in all_h_params if id(p) not in iha_param_ids] + list(self.ve_projs.parameters())
        if self.mtp_weight > 0:
            mtp_params = [p for p in list(self.mtp_block.parameters()) + list(self.mtp_proj.parameters()) if id(p) not in iha_param_ids]
            matrix_params += mtp_params
        ve_params = []
        embed_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        skip_params = [self.skip_weights]

        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=UNEMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
            dict(kind='adamw', params=embed_params, lr=EMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
            dict(kind='adamw', params=ve_params, lr=EMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
            dict(kind='adamw', params=resid_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=SCALAR_LR, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=skip_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
        ]
        # IHA mixing matrices: use AdamW with dedicated or scalar-like LR
        if iha_params:
            iha_lr = args.iha_lr if args.iha_lr is not None else SCALAR_LR
            param_groups.append(dict(kind='adamw', params=iha_params, lr=iha_lr, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0))
        if self.config.xsa_mode != "off":
            param_groups.append(dict(kind='adamw', params=[self.xsa_alphas], lr=SCALAR_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0))
        all_bf_params = list(bf_mod_params)
        if self.use_butterfly:
            all_bf_params.extend([self.bf_w1, self.bf_w2, self.bf_out_alpha])
        elif self.bf_static:
            all_bf_params.extend([self.bf_static_theta, self.bf_out_alpha])
        if self.bf_skip:
            all_bf_params.append(self.bf_skip_w)
        if self.bf_skip_static:
            all_bf_params.append(self.bf_skip_theta)
        if all_bf_params:
            param_groups.append(dict(kind='adamw', params=all_bf_params,
                                     lr=args.bf_lr, betas=ADAM_BETAS, eps=1e-10, weight_decay=args.bf_wd))
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(kind='muon', params=group_params, lr=MATRIX_LR,
                                     momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=WEIGHT_DECAY))

        optimizer = DistMuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _xsa_enabled(self, layer_idx):
        if self.config.xsa_mode == "off":
            return False
        if self.config.xsa_mode == "decoder":
            return layer_idx >= self.encoder_layers
        return True

    def _butterfly_step(self, x, m, site_idx):
        B, T, D = x.shape
        if self.bf_static and not self.use_butterfly:
            th = (1.5 * torch.tanh(self.bf_static_theta[site_idx].float())).view(1, 1, self.bf_groups, 1)
            c, s = torch.cos(th).to(x.dtype), torch.sin(th).to(x.dtype)
            xg = x.view(B, T, self.bf_groups, self.bf_dh)
            mg = m.view(B, T, self.bf_groups, self.bf_dh)
            x = (c * xg - s * mg).view(B, T, D)
            m = (s * xg + c * mg).view(B, T, D)
            return x, m
        feat = torch.cat([norm(x[..., :32]), norm(m[..., :32])], dim=-1)
        h_bf = F.silu(F.linear(feat, self.bf_w1[site_idx].type_as(x)))
        ctrl = F.linear(h_bf, self.bf_w2[site_idx].type_as(x)).view(B, T, self.bf_groups, 2).float()
        th = 1.5 * torch.tanh(ctrl[..., 0:1])
        gm_s = 0.25 * torch.tanh(ctrl[..., 1:2])
        c, s = torch.cos(th).to(x.dtype), torch.sin(th).to(x.dtype)
        g_m = (1.0 + gm_s).to(x.dtype)
        xg = x.view(B, T, self.bf_groups, self.bf_dh)
        mg = m.view(B, T, self.bf_groups, self.bf_dh)
        x = (c * xg - s * mg).view(B, T, D)
        m = (g_m * (s * xg + c * mg)).view(B, T, D)
        return x, m

    def _run_decoder_layers(self, x, x0, encoder_outputs, start, end, T, m=None, is_replay=False):
        """Run decoder layers [start, end), with U-Net skip connections and replay-safe ButterflyRes."""
        cos_sin = (self.cos[:, :T], self.sin[:, :T])
        for i in range(start, end):
            j = self.config.n_layer - 1 - i
            if 0 <= j < self.encoder_layers:
                sk_idx = i - self.encoder_layers
                if (not is_replay) and self.bf_skip and (sk_idx % self.bf_skip_stride == 0):
                    B_, T_, D_ = x.shape
                    enc_j = encoder_outputs[j]
                    feat_sk = torch.cat([norm(x[..., :32]), norm(enc_j[..., :32])], dim=-1)
                    dth = 0.75 * torch.tanh(F.linear(feat_sk, self.bf_skip_w[sk_idx].type_as(x))).float().unsqueeze(-1)
                    th0 = torch.atan(self.skip_weights[sk_idx].float())
                    scale_sk = (1.0 + self.skip_weights[sk_idx].float().square()).sqrt()
                    th_sk = th0 + dth
                    cs = (scale_sk * torch.cos(th_sk)).to(x.dtype)
                    ss = (scale_sk * torch.sin(th_sk)).to(x.dtype)
                    xg = x.view(B_, T_, self.bf_groups, self.bf_dh)
                    sg = enc_j.view(B_, T_, self.bf_groups, self.bf_dh)
                    x = (cs * xg + ss * sg).view(B_, T_, D_)
                elif (not is_replay) and self.bf_skip_static and (sk_idx % self.bf_skip_stride == 0):
                    B_, T_, D_ = x.shape
                    enc_j = encoder_outputs[j]
                    dth = (0.75 * torch.tanh(self.bf_skip_theta[sk_idx].float())).view(1, 1, self.bf_groups, 1)
                    th0 = torch.atan(self.skip_weights[sk_idx].float())
                    scale_sk = (1.0 + self.skip_weights[sk_idx].float().square()).sqrt()
                    th_sk = th0 + dth
                    cs = (scale_sk * torch.cos(th_sk)).to(x.dtype)
                    ss = (scale_sk * torch.sin(th_sk)).to(x.dtype)
                    xg = x.view(B_, T_, self.bf_groups, self.bf_dh)
                    sg = enc_j.view(B_, T_, self.bf_groups, self.bf_dh)
                    x = (cs * xg + ss * sg).view(B_, T_, D_)
                else:
                    x = x + self.skip_weights[sk_idx] * encoder_outputs[j]
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            xsa_alpha = self.xsa_alphas[i] if self._xsa_enabled(i) else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i], xsa_alpha=xsa_alpha)
            if (not is_replay) and (self.use_butterfly or self.bf_static) and ((i + 1) % self.bf_stride == 0):
                x, m = self._butterfly_step(x, m, i // self.bf_stride)
        return x, m

    def forward(self, idx, targets=None, loss_reduction='mean'):
        B, T = idx.size()
        x = norm(self.transformer.wte(idx))
        x0 = x
        m = x0 if (self.use_butterfly or self.bf_static) else None
        cos_sin = (self.cos[:, :T], self.sin[:, :T])

        # Encoder half: run layers and collect outputs for skip connections
        encoder_outputs = []
        for i in range(self.encoder_layers):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            xsa_alpha = self.xsa_alphas[i] if self._xsa_enabled(i) else None
            x = self.transformer.h[i](x, ve, cos_sin, self.window_sizes[i], xsa_alpha=xsa_alpha)
            if (self.use_butterfly or self.bf_static) and ((i + 1) % self.bf_stride == 0):
                x, m = self._butterfly_step(x, m, i // self.bf_stride)
            encoder_outputs.append(x)

        # Decoder half
        dupe = self._dupe_layers
        if dupe is None:
            x, m = self._run_decoder_layers(x, x0, encoder_outputs,
                                            self.encoder_layers, self.config.n_layer, T, m)
        else:
            x, m = self._run_decoder_layers(x, x0, encoder_outputs,
                                            self.encoder_layers, dupe[1], T, m)
            for _ in range(self._dupe_loops):
                x, m = self._run_decoder_layers(x, x0, encoder_outputs,
                                                dupe[0], dupe[1], T, m, is_replay=True)
            x, m = self._run_decoder_layers(x, x0, encoder_outputs,
                                            dupe[1], self.config.n_layer, T, m)

        if self.use_butterfly or self.bf_static:
            B_, T_, D_ = x.shape
            x = x + (0.5 * torch.tanh(self.bf_out_alpha).float() * m.view(B_, T_, self.bf_groups, self.bf_dh).float()).to(x.dtype).view(B_, T_, D_)
        x = norm(x)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        logits = LOGIT_CAP * torch.tanh(logits / LOGIT_CAP) if LOGIT_CAP > 0 else logits
        if targets is None:
            return logits
        lm_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                                  ignore_index=-1, reduction=loss_reduction)
        if loss_reduction != 'mean':
            return lm_loss
        if self.mtp_weight <= 0:
            return lm_loss, {'lm_loss': lm_loss}
        mtp_emb = norm(self.transformer.wte(targets[:, :-1].clamp(min=0)))
        combined = self.mtp_proj(torch.cat([x[:, :-1], mtp_emb], dim=-1))
        mT = combined.size(1)
        mtp_out = norm(self.mtp_block(combined, None, (self.cos[:, :mT], self.sin[:, :mT]), (-1, -1)))
        mtp_logits = self.lm_head(mtp_out)[..., :self.config.vocab_size].float()
        if LOGIT_CAP > 0:
            mtp_logits = LOGIT_CAP * torch.tanh(mtp_logits / LOGIT_CAP)
        mtp_loss = F.cross_entropy(mtp_logits.view(-1, mtp_logits.size(-1)),
                                   targets[:, 1:].reshape(-1), ignore_index=-1)
        loss = lm_loss + self.mtp_weight * mtp_loss
        return loss, {'lm_loss': lm_loss, 'mtp_loss': mtp_loss}

# =============================================================================
# Optimizer: MuonAdamW (Muon for matrices, AdamW for embeddings/scalars)
# =============================================================================

# Polar Express coefficients for orthogonalization
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    p.add_(exp_avg / ((exp_avg_sq / bias2).sqrt() + eps_t), alpha=-(lr_t / bias1))

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # MuonEq-R row normalization
    g /= g.float().norm(dim=-1, keepdim=True).clamp_min(1e-7).to(g.dtype)
    # Polar Express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)

class DistMuonAdamW(torch.optim.Optimizer):
    """Distributed MuonAdamW with ZeRO-2 style sharding."""
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0)
        self._adamw_lr_t = torch.tensor(0.0)
        self._adamw_beta1_t = torch.tensor(0.0)
        self._adamw_beta2_t = torch.tensor(0.0)
        self._adamw_eps_t = torch.tensor(0.0)
        self._adamw_wd_t = torch.tensor(0.0)
        self._muon_momentum_t = torch.tensor(0.0)
        self._muon_lr_t = torch.tensor(0.0)
        self._muon_wd_t = torch.tensor(0.0)
        self._muon_beta2_t = torch.tensor(0.0)

    def _reduce_adamw(self, group, world_size):
        infos = {}
        for p in group['params']:
            grad = p.grad
            if p.numel() < 1024 or p.shape[0] % world_size != 0:
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=infos)

    def _reduce_muon(self, group, world_size):
        params = group['params']
        chunk_size = (len(params) + world_size - 1) // world_size
        padded = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        stacked_grads = torch.empty(padded, *shape, dtype=dtype, device=device)
        stacked_grads[:len(params)].copy_(torch.stack([p.grad for p in params]))
        if len(params) < padded:
            stacked_grads[len(params):].zero_()
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads, chunk_size=chunk_size)

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        for p in group['params']:
            pinfo = info['param_infos'][p]
            pinfo['future'].wait()
            state = self.state[p]
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p_slice, pinfo['grad_slice'], state['exp_avg'], state['exp_avg_sq'],
                           self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                           self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group, info, gather_list, rank):
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(s, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        updated = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            owned = torch.stack([params[start_idx + i] for i in range(num_owned)])
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(info['grad_chunk'][:num_owned], owned,
                          state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                          self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                          group["ns_steps"], red_dim)
            updated[:num_owned].copy_(owned)
        if num_owned < chunk_size:
            updated[num_owned:].zero_()
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    @torch.no_grad()
    def step(self):
        rank, world_size = dist.get_rank(), dist.get_world_size()
        reduce_infos = []
        for group in self.param_groups:
            if group['kind'] == 'adamw': reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon': reduce_infos.append(self._reduce_muon(group, world_size))
        gather_list = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw': self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon': self._compute_muon(group, info, gather_list, rank)
        for info in gather_list:
            info["future"].wait()
            if info.get("params") is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))
# =============================================================================
# Dataloader: BOS-aligned best-fit packing
# =============================================================================

class DataLoader:
    """Loads flat tokens , chunks into batches.

    doc_shuffle=False: applies the stored default sequence permutation (bitwise match
    with the old chunked pipeline), shuffles batch order each epoch.
    doc_shuffle=True: reshuffles documents each epoch, re-chunks, re-shuffles sequences.

    Always yields (x, y, epoch).
    """

    def __init__(self, filepath, B, T, device="cuda", doc_shuffle=False, seed_offset=0):
        data = torch.load(filepath, weights_only=True)
        all_tokens = data["tokens"].long()
        raw_doc_starts = data["doc_starts"].long()
        bos_id = int(data["bos_id"])
        assert bos_id == BOS_ID, f"data bos_id {bos_id} != expected {BOS_ID}"

        doc_ends = torch.cat([raw_doc_starts[1:], torch.tensor([all_tokens.numel()])])
        self.doc_tokens = [all_tokens[s:e] for s, e in zip(raw_doc_starts.tolist(), doc_ends.tolist())]
        self.default_shuffle_seed = data["seq_shuffle_seed"]
        self.seed_offset = int(seed_offset)
        if doc_shuffle and self.seed_offset != 0:
            g0 = torch.Generator()
            g0.manual_seed(self.seed_offset + 7777)
            perm0 = torch.randperm(len(self.doc_tokens), generator=g0)
            self.doc_tokens = [self.doc_tokens[i] for i in perm0.tolist()]

        _, rank, _, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.B = B
        self.T = T
        self.seq_size = T + 1
        self.doc_shuffle = doc_shuffle
        self.epoch = 1
        from concurrent.futures import ThreadPoolExecutor
        self._prefetch_exec = ThreadPoolExecutor(max_workers=1) if doc_shuffle else None
        self._prefetch_fut = None
        self._build_batches()
        self._schedule_prefetch()

    def _compute_epoch_batches(self, doc_tokens, epoch_num):
        if self.doc_shuffle:
            g_doc = torch.Generator()
            g_doc.manual_seed(epoch_num + self.seed_offset)
            perm_doc = torch.randperm(len(doc_tokens), generator=g_doc)
            doc_tokens = [doc_tokens[i] for i in perm_doc.tolist()]
        tokens = torch.cat(doc_tokens)
        num_seqs = len(tokens) // self.seq_size
        all_seqs = tokens[:num_seqs * self.seq_size].view(num_seqs, self.seq_size)
        if self.doc_shuffle:
            g = torch.Generator()
            g.manual_seed(epoch_num + 1000 + self.seed_offset)
            all_seqs = all_seqs[torch.randperm(num_seqs, generator=g)]
        else:
            perm = np.random.RandomState(self.default_shuffle_seed).permutation(num_seqs)
            all_seqs = all_seqs[torch.from_numpy(perm)]
        seqs_per_step = self.B * self.world_size
        num_steps = len(all_seqs) // seqs_per_step
        usable = num_steps * seqs_per_step
        all_seqs = all_seqs[:usable].view(num_steps, self.world_size, self.B, self.seq_size)
        rank_data = all_seqs[:, self.rank].contiguous()
        return doc_tokens, rank_data, num_steps, usable * self.T

    def _schedule_prefetch(self):
        if self._prefetch_exec is not None:
            self._prefetch_fut = self._prefetch_exec.submit(
                self._compute_epoch_batches, list(self.doc_tokens), self.epoch + 1
            )

    def _build_batches(self):
        tokens = torch.cat(self.doc_tokens)
        num_seqs = len(tokens) // self.seq_size
        all_seqs = tokens[:num_seqs * self.seq_size].view(num_seqs, self.seq_size)
        if self.doc_shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch + 1000 + self.seed_offset)
            all_seqs = all_seqs[torch.randperm(num_seqs, generator=g)]
        else:
            perm = np.random.RandomState(self.default_shuffle_seed).permutation(num_seqs)
            all_seqs = all_seqs[torch.from_numpy(perm)]
        seqs_per_step = self.B * self.world_size
        num_steps = len(all_seqs) // seqs_per_step
        usable = num_steps * seqs_per_step
        all_seqs = all_seqs[:usable].view(num_steps, self.world_size, self.B, self.seq_size)
        self.rank_data = all_seqs[:, self.rank].contiguous()
        self.num_steps = num_steps
        self.total_tokens = usable * self.T
        self.pos = 0

    def __iter__(self):
        return self

    def _next_epoch(self):
        self.epoch += 1
        print0(f"Starting epoch {self.epoch}")
        if self.doc_shuffle:
            if self._prefetch_fut is not None:
                self.doc_tokens, self.rank_data, self.num_steps, self.total_tokens = self._prefetch_fut.result()
                self.pos = 0
                self._schedule_prefetch()
            else:
                g = torch.Generator()
                g.manual_seed(self.epoch + self.seed_offset)
                perm = torch.randperm(len(self.doc_tokens), generator=g)
                self.doc_tokens = [self.doc_tokens[i] for i in perm.tolist()]
                self._build_batches()
        else:
            self.pos = 0
            g = torch.Generator()
            g.manual_seed(self.epoch)
            self.rank_data = self.rank_data[torch.randperm(self.num_steps, generator=g)]

    def __next__(self):
        if self.pos >= self.num_steps:
            self._next_epoch()
        batch = self.rank_data[self.pos].to(self.device, non_blocking=True)
        self.pos += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous(), self.epoch

# =============================================================================
# Loss evaluation
# =============================================================================

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """Compute bits per byte and mean cross-entropy loss on a set of batches."""
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    total_loss = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_tokens = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y, _ = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none').view(-1)
        y = y.view(-1)
        mask = y != -1
        total_loss += loss2d[mask].sum()
        total_tokens += mask.sum()
        num_bytes2d = token_bytes[y]
        total_nats += (loss2d * (num_bytes2d > 0)).sum()
        total_bytes += num_bytes2d.sum()
    if dist.is_initialized():
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
    total_nats, total_bytes = total_nats.item(), total_bytes.item()
    total_loss, total_tokens = total_loss.item(), total_tokens.item()
    bpb = total_nats / (math.log(2) * total_bytes) if total_bytes > 0 else float('inf')
    loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return bpb, loss


@torch.no_grad()
def evaluate_bpb_logit_avg(eval_model, ckpt_paths, weights, steps):
    """Evaluate using probability averaging across checkpoints (proper ensemble).

    Loads each checkpoint from disk once, runs all val batches for it, then
    moves to the next — one CPU->GPU weight transfer per checkpoint, not per batch.
    Accumulates running scalar totals instead of per-token tensors.
    """
    dev = orig_model.get_device()
    V   = orig_model.config.vocab_size

    # Pre-fetch all val batches to CPU (token ids, tiny ~10 MB)
    val_loader = build_val_loader()
    all_x, all_y = [], []
    for _ in range(steps):
        x, y, _ = next(val_loader)
        all_x.append(x.cpu())
        all_y.append(y.cpu())

    BT = all_y[0].numel()

    # Per-batch accumulated weighted target probs, kept on GPU
    # Shape: (steps, BT) — only target-token probs, not full vocab
    batch_target_probs = torch.zeros(steps, BT, dtype=torch.float32, device=dev)

    # Checkpoint-outer, batch-inner: each checkpoint loaded exactly once
    for path, w in zip(ckpt_paths, weights):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        load_state_dict_into_model(orig_model, ckpt)
        del ckpt
        for i, (x, y) in enumerate(zip(all_x, all_y)):
            y_flat = y.view(-1).to(dev)
            with autocast_ctx:
                logits = eval_model(x.to(dev))
            probs = torch.softmax(logits.view(BT, V).float(), dim=-1)
            tgt   = probs[torch.arange(BT, device=dev), y_flat.clamp_min(0)]
            batch_target_probs[i].add_(tgt, alpha=w)

    # Compute metrics from accumulated target probs using running totals
    total_nats   = torch.tensor(0.0, dtype=torch.float64, device=dev)
    total_bytes  = torch.tensor(0, dtype=torch.int64, device=dev)
    total_loss   = torch.tensor(0.0, dtype=torch.float64, device=dev)
    total_tokens = torch.tensor(0, dtype=torch.int64, device=dev)

    for i, y in enumerate(all_y):
        y_flat = y.view(-1).to(dev)
        mask = y_flat != -1
        log_probs = batch_target_probs[i].clamp_min(1e-40).log()
        num_bytes_batch = token_bytes[y_flat.clamp_min(0)]

        total_nats   += (log_probs.neg() * (num_bytes_batch > 0)).sum().double()
        total_bytes  += num_bytes_batch.sum()
        total_loss   += log_probs[mask].neg().sum().double()
        total_tokens += mask.sum()

    del batch_target_probs

    if dist.is_initialized():
        dist.all_reduce(total_nats,   op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes,  op=dist.ReduceOp.SUM)
        dist.all_reduce(total_loss,   op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)

    bpb  = total_nats.item()  / (math.log(2) * total_bytes.item())  if total_bytes.item()  > 0 else float('inf')
    loss = total_loss.item()  / total_tokens.item()                  if total_tokens.item() > 0 else float('inf')
    return bpb, loss

# =============================================================================
# Training
# =============================================================================

# Compute init
ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
master_process = ddp_rank == 0
torch.manual_seed(args.seed)

if ddp and torch.cuda.is_available():
    device = torch.device("cuda", ddp_local_rank)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed(args.seed)
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

device_type = device.type
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# GPU info for MFU
gpu_peak_flops = float('inf')
if device_type == "cuda":
    gpu_name = torch.cuda.get_device_name(0).lower()
    if "h100" in gpu_name: gpu_peak_flops = 989e12
    elif "a100" in gpu_name: gpu_peak_flops = 312e12
    elif "4090" in gpu_name: gpu_peak_flops = 165.2e12

# FA3 status
if _fa3 is not None:
    print0("Using Flash Attention 3 (Hopper GPU detected)")
else:
    raise RuntimeError("Flash Attention 3 is required but not available. A Hopper (sm90) GPU is needed.")

# Run / logging paths
run_name, run_dir = resolve_run_dir(args.run_name)
if dist.is_initialized():
    shared = [run_name]
    dist.broadcast_object_list(shared, src=0)
    run_name = shared[0]
    run_dir = os.path.join(RUNS_DIR, run_name)
_ckpt_root = os.environ.get("SLOWRUN_CKPT_ROOT", "")
checkpoints_dir = os.path.join(_ckpt_root, run_name, "checkpoints") if _ckpt_root else os.path.join(run_dir, "checkpoints")
terminal_log_path = os.path.join(run_dir, "terminal.log")
stdout_orig = sys.stdout
stderr_orig = sys.stderr
artifacts_log_f = None
result_path = os.path.join(run_dir, "result.json")
if master_process:
    os.makedirs(checkpoints_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "wandb"), exist_ok=True)
    shutil.copy2(__file__, os.path.join(run_dir, "train.py"))
    artifacts_log_f = open(terminal_log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = TeeStream(sys.stdout, artifacts_log_f)
    sys.stderr = TeeStream(sys.stderr, artifacts_log_f)

# wandb
_wandb_kwargs = {"project": "slowrun", "name": run_name, "dir": os.path.join(run_dir, "wandb")}
if args.wandb_group:
    _wandb_kwargs["group"] = args.wandb_group
wandb_run = DummyWandb() if not master_process else wandb.init(**_wandb_kwargs)
if master_process:
    wandb_run.log_code(".")

# Print hyperparameters
print0(f"--- Hyperparameters ---")
print0(f"  n_layer={DEPTH}, n_embd={N_EMBD}, n_head={N_HEAD}, head_dim={HEAD_DIM}")
print0(f"  seq_len={MAX_SEQ_LEN}, window_pattern={WINDOW_PATTERN}")
print0(f"  stoch_depth={args.stoch_depth}")
print0(f"  total_batch_size={TOTAL_BATCH_SIZE}, device_batch_size={args.device_batch_size}")
print0(f"  matrix_lr={MATRIX_LR}, scalar_lr={SCALAR_LR}, embedding_lr={EMBEDDING_LR}, unembedding_lr={UNEMBEDDING_LR}")
print0(f"  weight_decay={WEIGHT_DECAY}, adam_betas={ADAM_BETAS}")
print0(f"  warmup_ratio={WARMUP_RATIO}, warmdown_ratio={WARMDOWN_RATIO}, final_lr_frac={FINAL_LR_FRAC}")
print0(f"  num_epochs={args.num_epochs}, patience={args.patience}")
print0(f"  dropout={args.dropout}, doc_shuffle={not args.no_doc_shuffle}")
print0(f"  run={run_name}")
print0(f"  run_dir={run_dir}")
if args.iha:
    print0(f"  iha=True, iha_lr={args.iha_lr}")
print0(f"-----------------------")

# Load GPT-2 tokenizer and compute token_bytes for BPB evaluation
encoder = tiktoken.get_encoding("gpt2")
vocab_size = encoder.n_vocab  # 50257
print0(f"Vocab size: {vocab_size:,}")

eot_id = encoder._special_tokens['<|endoftext|>']
token_bytes_list = []
for i in range(vocab_size):
    if i == eot_id:
        token_bytes_list.append(0)
    else:
        token_bytes_list.append(len(encoder.decode_single_token_bytes(i)))
token_bytes = torch.tensor(token_bytes_list, dtype=torch.int32, device=device)

# Build model
config = GPTConfig(vocab_size=vocab_size, dropout=args.dropout,
                   stoch_depth=args.stoch_depth,
                   use_iha=args.iha, iha_mix_v=args.iha,
                   use_butterfly=bool(args.use_butterfly),
                   bf_static=bool(args.bf_static),
                   bf_stride=args.bf_stride, bf_o=bool(args.bf_o), bf_o_stages=args.bf_o_stages,
                   bf_skip=bool(args.bf_skip), bf_skip_static=bool(args.bf_skip_static), bf_skip_stride=args.bf_skip_stride,
                   bf_head=bool(args.bf_head), bf_swiglu=bool(args.bf_swiglu),
                   bf_rope=bool(args.bf_rope), bf_rope_long_only=args.bf_rope_long_only,
                   xsa_mode=args.xsa_mode,
                   use_fp8_mlp=bool(args.use_fp8_mlp),
                   use_fp8_attn=bool(args.use_fp8_attn))
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()
if args.use_fp8_mlp and refresh_fp8_mlp_caches is not None:
    refresh_fp8_mlp_caches(model)

param_counts = sum(p.numel() for p in model.parameters())
transformer_params = sum(p.numel() for p in model.transformer.h.parameters())
ve_params = sum(p.numel() for p in model.ve_projs.parameters())
lm_head_params = sum(p.numel() for p in model.lm_head.parameters())
other_params = param_counts - transformer_params - ve_params - lm_head_params
num_flops_per_token = model.estimate_flops()
print0(f"Parameters: {param_counts:,} (transformer: {transformer_params:,}, value_embeds: {ve_params:,}, lm_head: {lm_head_params:,}, other: {other_params:,})")
print0(f"FLOPs per token: {num_flops_per_token:e}")

# Compile
orig_model = model
model = torch.compile(model, dynamic=False)

# Optimizer
optimizer = model.setup_optimizer()

# ---- every-step meta-gradient step ----
MG = args.mg_every > 0
mg_params, mg_owned = [], []   # plastic matrices; indices of the ones this rank owns in the Muon step
if MG:
    owned_ids = set()
    for g in optimizer.param_groups:
        if g["kind"] == "muon":   # Muon updates params[rank*chunk:(rank+1)*chunk] on this rank and all-gathers the rest
            chunk = (len(g["params"]) + ddp_world_size - 1) // ddp_world_size
            owned_ids.update(id(p) for p in g["params"][ddp_rank * chunk:(ddp_rank + 1) * chunk])
    muon_ids = {id(p) for g in optimizer.param_groups if g["kind"] == "muon" for p in g["params"]}
    for name, p in orig_model.named_parameters():
        if id(p) in muon_ids and (args.mg_plastic == "matrix_all" or ".mlp." in name):
            mg_params.append(p)
            if id(p) in owned_ids:
                mg_owned.append(len(mg_params) - 1)
    print0(f"[mg] every {args.mg_every} steps, step norm {args.mg_step_norm} ({args.mg_step_schedule}), "
           f"{len(mg_params)} plastic matrices, {sum(p.numel() for p in mg_params):,} parameters; "
           f"rank {ddp_rank} restores {len(mg_owned)} of them")
mg_owned_params = [mg_params[i] for i in mg_owned]

@torch.no_grad()
def mg_temporary_step(step):
    """theta_P <- theta_P - eta * g_P / ||g_P|| with g the gradient accumulated so far on this rank.
    Returns (scaled gradient of the owned matrices, alpha) so the caller can undo the step: the Muon
    step overwrites every matrix this rank does not own with the owner's all-gathered copy, so only
    the owned matrices need restoring."""
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in mg_params]
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).clamp_min(1e-12)
    eta = args.mg_step_norm * (get_lr_multiplier(step) if args.mg_step_schedule == "lr" else 1.0)
    alpha = -eta / float(norm)
    kept = [grads[i].clone() for i in mg_owned]
    torch._foreach_add_(mg_params, grads, alpha=alpha)
    return kept, alpha

# Dataloaders
_train_path = args.input_bin if args.input_bin else os.path.join(DATA_DIR, "fineweb_train.pt")
_val_path = args.input_val_bin if args.input_val_bin else os.path.join(DATA_DIR, "fineweb_val.pt")
train_loader = DataLoader(_train_path, args.device_batch_size, MAX_SEQ_LEN, device=device, doc_shuffle=not args.no_doc_shuffle, seed_offset=args.doc_seed_offset)
build_val_loader = lambda: DataLoader(_val_path, args.device_batch_size, MAX_SEQ_LEN, device=device)
TOKENS_PER_EPOCH = train_loader.total_tokens
x, y, current_epoch = next(train_loader)

# Training config
tokens_per_fwdbwd = args.device_batch_size * MAX_SEQ_LEN * ddp_world_size
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd
num_iterations = args.max_train_steps if args.max_train_steps > 0 else round(TOKENS_PER_EPOCH * args.num_epochs / TOTAL_BATCH_SIZE)
print0(f"Batch size: {TOTAL_BATCH_SIZE:,} tokens, grad accum: {grad_accum_steps} steps")
print0(f"Training for {args.num_epochs} epoch(s) (~{num_iterations} steps estimated)")
print0(f"Eval set: {EVAL_TOKENS:,} tokens")

# Schedulers
def get_lr_multiplier(it):
    warmup = round(WARMUP_RATIO * num_iterations)
    warmdown = round(WARMDOWN_RATIO * num_iterations)
    if it < warmup: return (it + 1) / warmup
    elif it <= num_iterations - warmdown: return 1.0
    else:
        progress = (num_iterations - it) / warmdown
        shaped = progress ** WARMDOWN_POWER  # concave (stays higher longer) when POWER < 1
        return shaped + (1 - shaped) * FINAL_LR_FRAC

def get_muon_momentum(it):
    return (1 - min(it / 300, 1)) * 0.85 + min(it / 300, 1) * 0.95

steps_per_epoch = num_iterations / args.num_epochs
_swa_start_step = (num_iterations - args.swa_last_epochs * steps_per_epoch) if args.swa_last_epochs > 0 else -1

def get_wd_multiplier(it):
    """Anti-phase WD: hold at 1.0 pre-SWA, decay to LOW by SWA start, then sawtooth LOW→HIGH per SWA epoch (anti-phase with the LR cosine cycle)."""
    if _swa_start_step >= 0 and it >= _swa_start_step:
        cycle_pos = (it - _swa_start_step) % steps_per_epoch
        frac = cycle_pos / steps_per_epoch
        return WD_SWA_LOW_FACTOR + (WD_SWA_HIGH_FACTOR - WD_SWA_LOW_FACTOR) * frac
    t = it / num_iterations
    if t < WD_PRE_HOLD_FRAC:
        return 1.0
    swa_start_frac = _swa_start_step / num_iterations if _swa_start_step > 0 else 1.0
    decay_frac = (t - WD_PRE_HOLD_FRAC) / max(swa_start_frac - WD_PRE_HOLD_FRAC, 1e-6)
    decay_frac = min(max(decay_frac, 0.0), 1.0)
    return 1.0 - (1.0 - WD_SWA_LOW_FACTOR) * decay_frac

# Training loop
step = 0
min_val_bpb = float("inf")
min_val_loss = float("inf")
epochs_without_improvement = 0
smooth_train_loss = 0
total_training_time = 0
timed_steps = 0
timing_start_step = 4  # skip first compile + 3 warmup steps
eval_steps = EVAL_TOKENS // (args.device_batch_size * MAX_SEQ_LEN * ddp_world_size)
dupe_active = False

late_checkpoint_paths = []  # paths to saved epoch checkpoints for logit averaging
# Zero-overhead GPU-sharded Trajectory Tracker (legacy14 or exact12)
class Exact12Tracker:
    """Exact every-step FP32 GPU-sharded trajectory tracker for 12 closed-form ensemble members."""
    def __init__(self, params, rank, world_size, device, num_iterations, num_epochs, track_swa_cycles=False):
        self.params = list(params)
        self.rank = rank
        self.ws = world_size
        self.device = device
        self.track_swa_cycles = bool(track_swa_cycles)
        sizes = [p.numel() for p in self.params]
        self.total = sum(sizes)
        self.chunk = (self.total + world_size - 1) // world_size
        self.lo = min(rank * self.chunk, self.total)
        self.hi = min(self.lo + self.chunk, self.total)
        self.pieces = []
        off = 0
        for p, n in zip(self.params, sizes):
            a, b = max(off, self.lo), min(off + n, self.hi)
            if a < b:
                self.pieces.append((p, a - off, b - off, a - self.lo))
            off += n
        spe = num_iterations / float(num_epochs)
        self.e6 = int(round(6 * spe))
        self.e7 = int(round(7 * spe))
        self.e7_half = (self.e6 + self.e7) // 2
        self.e8 = int(round(8 * spe))
        self.e9 = int(round(9 * spe))
        self.e10 = int(round(10 * spe))
        self.e11 = int(num_iterations)
        self.e9_tr = self.e8 + int(round(0.60 * (self.e9 - self.e8)))
        self.e10_tr = self.e9 + int(round(0.60 * (self.e10 - self.e9)))
        self.e11_tr = self.e10 + int(round(0.60 * (self.e11 - self.e10)))
        self.live = torch.zeros(self.chunk, dtype=torch.float32, device=device)
        self.ema61 = None
        self.ema121 = None
        self.ema61_steps = 0
        self.ema121_steps = 0
        self.avg_ep7_full = None
        self.cnt_ep7_full = 0
        self.avg_ep7_half = None
        self.cnt_ep7_half = 0
        self.avg_ep8_full = None
        self.cnt_ep8_full = 0
        self.avg_last_cyc = None
        self.cnt_last_cyc = 0
        self.avg_swa_cyc = None
        self.cnt_swa_cyc = 0
        self.avg_swa_tr = None
        self.cnt_swa_tr = 0
        self.archived = {}

    @torch.no_grad()
    def _read_live(self):
        for p, a, b, d in self.pieces:
            self.live[d:d + (b - a)].copy_(p.data.detach().reshape(-1)[a:b])

    @torch.no_grad()
    def _archive_cpu(self, name, tensor):
        self.archived[name] = tensor.detach().to(device="cpu", dtype=torch.float32).clone()

    @torch.no_grad()
    def update(self, step_1idx):
        t = int(step_1idx)
        need_ema61 = (1 <= t <= self.e8)
        need_ema121 = (1 <= t <= self.e7)
        need_ep7_full = (self.e6 < t <= self.e7)
        need_ep7_half = (self.e7_half < t <= self.e7)
        need_ep8_full = (self.e7 < t <= self.e8)
        need_swa_cyc = self.track_swa_cycles and (self.e8 < t <= self.e10)
        need_swa_tr = self.track_swa_cycles and ((self.e9_tr < t <= self.e9) or (self.e10_tr < t <= self.e10) or (self.e11_tr < t <= self.e11))
        need_last_cyc = (self.e10 < t <= self.e11)
        need_snap = t in (self.e7, self.e8, self.e9, self.e10, self.e11)
        if not (need_ema61 or need_ema121 or need_ep7_full or need_ep7_half or need_ep8_full or need_swa_cyc or need_swa_tr or need_last_cyc or need_snap):
            return
        self._read_live()
        if need_ema61:
            a61 = 1.0 / 61.0
            if self.ema61 is None:
                self.ema61 = self.live * a61
            else:
                self.ema61.mul_(1.0 - a61).add_(self.live, alpha=a61)
            self.ema61_steps += 1
        if need_ema121:
            a121 = 1.0 / 121.0
            if self.ema121 is None:
                self.ema121 = self.live * a121
            else:
                self.ema121.mul_(1.0 - a121).add_(self.live, alpha=a121)
            self.ema121_steps += 1
        if need_ep7_full:
            if self.avg_ep7_full is None:
                self.avg_ep7_full = self.live.clone()
            else:
                self.avg_ep7_full.add_(self.live)
            self.cnt_ep7_full += 1
        if need_ep7_half:
            if self.avg_ep7_half is None:
                self.avg_ep7_half = self.live.clone()
            else:
                self.avg_ep7_half.add_(self.live)
            self.cnt_ep7_half += 1
        if need_ep8_full:
            if self.avg_ep8_full is None:
                self.avg_ep8_full = self.live.clone()
            else:
                self.avg_ep8_full.add_(self.live)
            self.cnt_ep8_full += 1
        if need_swa_cyc:
            if self.avg_swa_cyc is None:
                self.avg_swa_cyc = self.live.clone()
            else:
                self.avg_swa_cyc.add_(self.live)
            self.cnt_swa_cyc += 1
        if need_swa_tr:
            if self.avg_swa_tr is None:
                self.avg_swa_tr = self.live.clone()
            else:
                self.avg_swa_tr.add_(self.live)
            self.cnt_swa_tr += 1
        if need_last_cyc:
            if self.avg_last_cyc is None:
                self.avg_last_cyc = self.live.clone()
            else:
                self.avg_last_cyc.add_(self.live)
            self.cnt_last_cyc += 1
        if t == self.e7:
            self._archive_cpu("ep7_snap", self.live)
            if self.avg_ep7_half is not None and self.cnt_ep7_half > 0:
                self._archive_cpu("avg_ep7_half", self.avg_ep7_half / float(self.cnt_ep7_half))
                self.avg_ep7_half = None
            if self.avg_ep7_full is not None and self.cnt_ep7_full > 0:
                self._archive_cpu("avg_ep7_full", self.avg_ep7_full / float(self.cnt_ep7_full))
                self.avg_ep7_full = None
            if self.ema61 is not None and self.ema61_steps > 0:
                corr = 1.0 / (1.0 - (1.0 - 1.0 / 61.0) ** self.ema61_steps)
                self._archive_cpu("ema61_ep7", self.ema61 * corr)
            if self.ema121 is not None and self.ema121_steps > 0:
                corr = 1.0 / (1.0 - (1.0 - 1.0 / 121.0) ** self.ema121_steps)
                self._archive_cpu("ema121_ep7", self.ema121 * corr)
                self.ema121 = None
        elif t == self.e8:
            self._archive_cpu("ep8_snap", self.live)
            if self.avg_ep8_full is not None and self.cnt_ep8_full > 0:
                self._archive_cpu("avg_ep8_full", self.avg_ep8_full / float(self.cnt_ep8_full))
                self.avg_ep8_full = None
            if self.ema61 is not None and self.ema61_steps > 0:
                corr = 1.0 / (1.0 - (1.0 - 1.0 / 61.0) ** self.ema61_steps)
                self._archive_cpu("ema61_ep8", self.ema61 * corr)
                self.ema61 = None
        elif t == self.e9:
            self._archive_cpu("ep9_snap", self.live)
            if self.avg_swa_cyc is not None and self.cnt_swa_cyc > 0:
                self._archive_cpu("avg_ep9_cycle", self.avg_swa_cyc / float(self.cnt_swa_cyc))
                self.avg_swa_cyc = None
                self.cnt_swa_cyc = 0
            if self.avg_swa_tr is not None and self.cnt_swa_tr > 0:
                self._archive_cpu("trough_ep9", self.avg_swa_tr / float(self.cnt_swa_tr))
                self.avg_swa_tr = None
                self.cnt_swa_tr = 0
        elif t == self.e10:
            self._archive_cpu("ep10_snap", self.live)
            if self.avg_swa_cyc is not None and self.cnt_swa_cyc > 0:
                self._archive_cpu("avg_ep10_cycle", self.avg_swa_cyc / float(self.cnt_swa_cyc))
                self.avg_swa_cyc = None
                self.cnt_swa_cyc = 0
            if self.avg_swa_tr is not None and self.cnt_swa_tr > 0:
                self._archive_cpu("trough_ep10", self.avg_swa_tr / float(self.cnt_swa_tr))
                self.avg_swa_tr = None
                self.cnt_swa_tr = 0
        elif t == self.e11:
            self._archive_cpu("ep11_snap", self.live)
            if self.avg_last_cyc is not None and self.cnt_last_cyc > 0:
                self._archive_cpu("avg_last_cycle", self.avg_last_cyc / float(self.cnt_last_cyc))
                self.avg_last_cyc = None
            if self.avg_swa_tr is not None and self.cnt_swa_tr > 0:
                self._archive_cpu("trough_ep11", self.avg_swa_tr / float(self.cnt_swa_tr))
                self.avg_swa_tr = None
                self.cnt_swa_tr = 0

    @torch.no_grad()
    def finalize_post_loop(self):
        self._read_live()
        self._archive_cpu("ep11_snap", self.live)
        if "avg_last_cycle" not in self.archived and self.avg_last_cyc is not None and self.cnt_last_cyc > 0:
            self._archive_cpu("avg_last_cycle", self.avg_last_cyc / float(self.cnt_last_cyc))
            self.avg_last_cyc = None
        if "trough_ep11" not in self.archived and self.avg_swa_tr is not None and self.cnt_swa_tr > 0:
            self._archive_cpu("trough_ep11", self.avg_swa_tr / float(self.cnt_swa_tr))
            self.avg_swa_tr = None
        self.live = None
        self.ema61 = self.ema121 = self.avg_ep7_full = self.avg_ep7_half = self.avg_ep8_full = self.avg_last_cyc = self.avg_swa_cyc = self.avg_swa_tr = None

    @torch.no_grad()
    def load_member(self, name):
        if name == "minima_swa_dec":
            # Norm-preserved recency-weighted SWA of ep9, ep10, ep11 (1/6, 2/6, 3/6)
            sh9 = self.archived["ep9_snap"].to(device=self.device, dtype=torch.float32)
            sh10 = self.archived["ep10_snap"].to(device=self.device, dtype=torch.float32)
            sh11 = self.archived["ep11_snap"].to(device=self.device, dtype=torch.float32)
            sh_avg = (1.0 / 6.0) * sh9 + (2.0 / 6.0) * sh10 + (3.0 / 6.0) * sh11
            full_avg = torch.empty(self.chunk * self.ws, dtype=torch.float32, device=self.device)
            full_ref = torch.empty(self.chunk * self.ws, dtype=torch.float32, device=self.device)
            if dist.is_initialized():
                dist.all_gather_into_tensor(full_avg, sh_avg.contiguous())
                dist.all_gather_into_tensor(full_ref, sh11.contiguous())
            else:
                full_avg.copy_(sh_avg)
                full_ref.copy_(sh11)
            off = 0
            for p in self.params:
                n = p.numel()
                t = full_avg[off:off + n].view_as(p)
                if p.ndim >= 2 and n >= 4096:
                    ref_t = full_ref[off:off + n].view_as(p)
                    nr, na = ref_t.norm(), t.norm()
                    if na > 0:
                        t = t * (nr / na)
                p.data.copy_(t.to(p.dtype))
                off += n
            del sh9, sh10, sh11, sh_avg, full_avg, full_ref
            return
        shard_gpu = self.archived[name].to(device=self.device, dtype=torch.float32)
        full = torch.empty(self.chunk * self.ws, dtype=torch.float32, device=self.device)
        if dist.is_initialized():
            dist.all_gather_into_tensor(full, shard_gpu.contiguous())
        else:
            full.copy_(shard_gpu)
        off = 0
        for p in self.params:
            n = p.numel()
            p.data.copy_(full[off:off + n].view_as(p).to(p.dtype))
            off += n
        del shard_gpu, full

_exact12_tracker = None
if args.trajectory_ensemble and args.traj_mode in ("exact12", "exact13", "exact17") and not args.eval_logit_avg:
    _exact12_tracker = Exact12Tracker(orig_model.parameters(), ddp_rank, ddp_world_size, device, num_iterations, args.num_epochs, track_swa_cycles=(args.traj_mode == "exact17"))
    print0(f"Exact12 tracker initialized: chunk={_exact12_tracker.chunk:,} ({_exact12_tracker.chunk * 4 / 1e9:.2f} GB/buffer), "
           f"boundaries e6={_exact12_tracker.e6}, e7_half={_exact12_tracker.e7_half}, e7={_exact12_tracker.e7}, "
           f"e8={_exact12_tracker.e8}, e9={_exact12_tracker.e9}, e10={_exact12_tracker.e10}, e11={_exact12_tracker.e11}")

_traj_n_swa = max(args.swa_last_epochs, 0)
_traj_end_step = num_iterations
_traj_ep7_start = int(round(6 * steps_per_epoch))
_traj_ep7_end = int(round(7 * steps_per_epoch))
_traj_ep8_end = int(round(8 * steps_per_epoch))
_traj_peak_steps = {int(round(_swa_start_step + c * steps_per_epoch)): c for c in range(_traj_n_swa)} if _swa_start_step >= 0 else {}
_traj_min_steps = {min(_traj_end_step - 1, int(round(_swa_start_step + (c + 1) * steps_per_epoch)) - 1): c for c in range(_traj_n_swa)} if _swa_start_step >= 0 else {}
_traj_all_params = list(orig_model.parameters())
_traj_my_idx = [i for i in range(len(_traj_all_params)) if (i % ddp_world_size) == ddp_rank]
_traj_my_params = [_traj_all_params[i] for i in _traj_my_idx]
_traj_ep7_snap = None
_traj_ep8_snap = None
_traj_ep7_avg_sum = []
_traj_ep7_avg_cnt = 0
_traj_ep7_avg_bf16 = None
_traj_ep8_avg_sum = []
_traj_ep8_avg_cnt = 0
_traj_ep8_avg_bf16 = None
_traj_peaks = {}
_traj_mins = {}
_traj_cycle_sums = {}
_traj_cycle_cnts = {c: 0 for c in range(_traj_n_swa)}
_traj_cycle_bf16 = {}
_traj_trough_sums = {}
_traj_trough_cnts = {c: 0 for c in range(_traj_n_swa)}
_traj_trough_bf16 = {}
_traj_late_windows = (500,)
_traj_late_sums = {}
_traj_late_cnts = {w: 0 for w in _traj_late_windows}
_traj_avg_every = 8

@torch.no_grad()
def _traj_clone_owned_bf16():
    return [p.data.detach().to(dtype=(torch.float32 if p.numel() < 4096 else torch.bfloat16)).clone() for p in _traj_my_params]

@torch.no_grad()
def _traj_accum_gpu(sum_list):
    if not sum_list:
        return [p.data.detach().float().clone() for p in _traj_my_params]
    for acc, p in zip(sum_list, _traj_my_params):
        acc.add_(p.data.float())
    return sum_list

@torch.no_grad()
def _traj_finalize_bf16(sum_list, cnt):
    inv = 1.0 / float(cnt)
    return [(t * inv).to(dtype=(torch.float32 if t.numel() < 4096 else torch.bfloat16)) for t in sum_list]

@torch.no_grad()
def _traj_tick(cur_step):
    global _traj_ep7_snap, _traj_ep8_snap, _traj_ep7_avg_sum, _traj_ep7_avg_cnt, _traj_ep7_avg_bf16
    global _traj_ep8_avg_sum, _traj_ep8_avg_cnt, _traj_ep8_avg_bf16
    if _exact12_tracker is not None:
        _exact12_tracker.update(cur_step + 1)
        return
    if not (args.trajectory_ensemble and _swa_start_step >= 0):
        return
    if cur_step == _traj_ep7_end - 1:
        _traj_ep7_snap = _traj_clone_owned_bf16()
    if cur_step == _traj_ep8_end - 1:
        _traj_ep8_snap = _traj_clone_owned_bf16()
    need_peak = cur_step in _traj_peak_steps
    need_min = cur_step in _traj_min_steps
    in_swa = cur_step >= int(round(_swa_start_step))
    need_avg = (cur_step % _traj_avg_every == 0 or cur_step >= _traj_end_step - 2) and (cur_step >= min(_traj_ep7_start, max(0, _traj_end_step - 500)) or in_swa)
    if not (need_peak or need_min or need_avg):
        return
    if need_peak:
        _traj_peaks[_traj_peak_steps[cur_step]] = _traj_clone_owned_bf16()
    if need_min:
        c_done = _traj_min_steps[cur_step]
        _traj_mins[c_done] = _traj_clone_owned_bf16()
    if need_avg:
        if _traj_ep7_start <= cur_step < _traj_ep7_end:
            _traj_ep7_avg_sum = _traj_accum_gpu(_traj_ep7_avg_sum)
            _traj_ep7_avg_cnt += 1
        elif cur_step >= _traj_ep7_end and _traj_ep7_avg_sum:
            _traj_ep7_avg_bf16 = _traj_finalize_bf16(_traj_ep7_avg_sum, _traj_ep7_avg_cnt)
            _traj_ep7_avg_sum = []
        if _traj_ep7_end <= cur_step < _traj_ep8_end:
            _traj_ep8_avg_sum = _traj_accum_gpu(_traj_ep8_avg_sum)
            _traj_ep8_avg_cnt += 1
        elif cur_step >= _traj_ep8_end and _traj_ep8_avg_sum:
            _traj_ep8_avg_bf16 = _traj_finalize_bf16(_traj_ep8_avg_sum, _traj_ep8_avg_cnt)
            _traj_ep8_avg_sum = []
        if in_swa:
            c = min(_traj_n_swa - 1, int((cur_step - _swa_start_step) // steps_per_epoch))
            _traj_cycle_sums[c] = _traj_accum_gpu(_traj_cycle_sums.get(c, []))
            _traj_cycle_cnts[c] += 1
            cyc_frac = ((cur_step - _swa_start_step) - c * steps_per_epoch) / max(1.0, float(steps_per_epoch))
            if cyc_frac >= 0.65:
                _traj_trough_sums[c] = _traj_accum_gpu(_traj_trough_sums.get(c, []))
                _traj_trough_cnts[c] += 1
            for prev_c in range(c):
                if prev_c in _traj_cycle_sums and _traj_cycle_sums[prev_c]:
                    _traj_cycle_bf16[prev_c] = _traj_finalize_bf16(_traj_cycle_sums[prev_c], _traj_cycle_cnts[prev_c])
                    del _traj_cycle_sums[prev_c]
                if prev_c in _traj_trough_sums and _traj_trough_sums[prev_c]:
                    _traj_trough_bf16[prev_c] = _traj_finalize_bf16(_traj_trough_sums[prev_c], _traj_trough_cnts[prev_c])
                    del _traj_trough_sums[prev_c]
        for w in _traj_late_windows:
            if cur_step >= _traj_end_step - w:
                _traj_late_sums[w] = _traj_accum_gpu(_traj_late_sums.get(w, []))
                _traj_late_cnts[w] += 1
logit_avg_count = args.logit_avg
if logit_avg_count > 0 and master_process:
    os.makedirs(args.logit_avg_dir, exist_ok=True)
if logit_avg_count > 0:
    print0(f"Logit averaging: saving last {logit_avg_count} epoch checkpoints to {args.logit_avg_dir}/")

if args.eval_logit_avg:
    print0("--eval-logit-avg set: skipping training, loading checkpoints from disk.")
else:
    # Initial val evaluation
    model.eval()
    val_loader = build_val_loader()
    with autocast_ctx:
        val_bpb, val_loss = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
    print0(f"Step {step:05d} | Val BPB: {val_bpb:.6f} | Val Loss: {val_loss:.6f}")
    wandb_run.log({"step": step, "val/bpb": val_bpb, "val/loss": val_loss})
    min_val_bpb = val_bpb
    min_val_loss = val_loss
    model.train()

_sched_dupe_step = int(round((args.dupe_start_epoch - 1) * steps_per_epoch))
_sched_swa_step = int(round(_swa_start_step)) if _swa_start_step >= 0 else -1
_sched_final_ep_step = int(round((args.num_epochs - 1) * steps_per_epoch))
_sched_epoch_ends = {int(round(e * steps_per_epoch)): e for e in range(1, args.num_epochs + 1)}
_swa_drop_applied = False
_ep11_drop_applied = False

def _set_model_dropout(m, p_val):
    cnt = 0
    for mod in m.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = float(p_val)
            cnt += 1
    return cnt

while not args.eval_logit_avg and (step < num_iterations if args.align_epochs else current_epoch <= args.num_epochs):
    if not dupe_active and (step >= _sched_dupe_step if args.align_epochs else current_epoch >= args.dupe_start_epoch):
        print0(f"\n=== Enabling dupe-layers at epoch {args.dupe_start_epoch} (step {step}) ===")
        orig_model.set_dupe_layers(args.dupe_layers_start, args.dupe_layers_end, args.dupe_loops)
        if args.dropout_dupe >= 0.0:
            n_d = _set_model_dropout(orig_model, args.dropout_dupe)
            print0(f"=== Progressive dropout (dupe start): set {n_d} Dropout modules to p={args.dropout_dupe} ===")
        model = torch.compile(orig_model, dynamic=False)
        # model = orig_model # replace compile with this line for eager mode
        dupe_active = True
        timing_start_step = step + 4  # skip dupe recompile + 3 warmup steps
        gc.enable(); gc.collect()
    if not _swa_drop_applied and args.dropout_swa >= 0.0 and _sched_swa_step >= 0 and step >= _sched_swa_step:
        n_d = _set_model_dropout(orig_model, args.dropout_swa)
        print0(f"\n=== Progressive dropout (SWA start, step {step}): set {n_d} Dropout modules to p={args.dropout_swa} ===")
        model = torch.compile(orig_model, dynamic=False)
        _swa_drop_applied = True
    if not _ep11_drop_applied and args.dropout_ep11 >= 0.0 and step >= _sched_final_ep_step:
        n_d = _set_model_dropout(orig_model, args.dropout_ep11)
        print0(f"\n=== Progressive dropout (final epoch, step {step}): set {n_d} Dropout modules to p={args.dropout_ep11} ===")
        model = torch.compile(orig_model, dynamic=False)
        _ep11_drop_applied = True

    # Training step
    synchronize()
    t0 = time.time()
    if MG and step % args.mg_every == 0 and grad_accum_steps >= 2:
        # split pairing: the first half of this step's micro-batches adapts, the second half is
        # evaluated at the adapted point; the optimizer receives the ordinary full-batch mean gradient
        half = grad_accum_steps // 2
        for micro_step in range(grad_accum_steps):
            with autocast_ctx:
                loss, metrics = model(x, y)
            train_loss = loss.detach()
            (loss / grad_accum_steps).backward()
            x, y, epoch = next(train_loader)
            if micro_step == half - 1:
                mg_kept, mg_alpha = mg_temporary_step(step)
                if args.use_fp8_mlp and refresh_fp8_mlp_caches is not None:
                    refresh_fp8_mlp_caches(orig_model)
        with torch.no_grad():
            torch._foreach_add_(mg_owned_params, mg_kept, alpha=-mg_alpha)   # restore the owned matrices
        del mg_kept
    else:
        for micro_step in range(grad_accum_steps):
            with autocast_ctx:
                loss, metrics = model(x, y)
            train_loss = loss.detach()
            (loss / grad_accum_steps).backward()
            x, y, epoch = next(train_loader)

    # Update optimizer
    lrm = get_lr_multiplier(step)
    # SWA: cosine-cycle LR in final epochs for diverse checkpoints to average
    if _swa_start_step >= 0 and step >= _swa_start_step:
        cycle_pos = (step - _swa_start_step) % steps_per_epoch
        swa_base = max(lrm, 0.05)
        lrm = 0.05 + (swa_base - 0.05) * (1 + math.cos(math.pi * cycle_pos / steps_per_epoch)) / 2
    # WD schedule: pre-SWA decay from base to 0.65×base, then anti-phase sawtooth
    # during SWA's N epochs (0.65→1.50×base per epoch, anti-phase with LR cosine cycle).
    wdm = get_wd_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if "initial_wd" not in group:
            group["initial_wd"] = group.get("weight_decay", 0.0)
        group["weight_decay"] = group["initial_wd"] * wdm
        if group['kind'] == 'muon':
            group["momentum"] = get_muon_momentum(step)
    optimizer.step()
    if args.use_fp8_mlp and refresh_fp8_mlp_caches is not None:
        refresh_fp8_mlp_caches(orig_model)
    model.zero_grad(set_to_none=True)
    _traj_tick(step)
    train_loss_f = train_loss.item()
    synchronize()
    dt = time.time() - t0

    step += 1

    # Logging
    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased = smooth_train_loss / (1 - ema_beta**step)
    pct = 100 * step / num_iterations
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / dt / (gpu_peak_flops * ddp_world_size)
    if step >= timing_start_step:
        total_training_time += dt
        timed_steps += 1
    eta_str = f" | eta: {(num_iterations - step) * total_training_time / timed_steps / 60:.1f}m" if timed_steps > 0 else ""
    dupe_str = " [DUPE]" if dupe_active else ""
    print0(f"step {step:05d} ({pct:.2f}%) | loss: {debiased:.6f} | dt: {dt*1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f}%{dupe_str}{eta_str}")
    wandb_run.log({"step": step, "train/loss": debiased, "train/mfu": mfu,
                   **{f"train/{k}": v.item() for k, v in metrics.items()}})

    # Synchronize epoch across ranks (different ranks may exhaust data at different steps)
    if ddp:
        epoch_tensor = torch.tensor([epoch], dtype=torch.long, device=device)
        dist.all_reduce(epoch_tensor, op=dist.ReduceOp.MAX)
        epoch = epoch_tensor.item()

    # Epoch boundary: evaluate at aligned schedule boundaries (--align-epochs 1) or dataloader epoch rollover
    _ep_hit = _sched_epoch_ends.get(step) if args.align_epochs else (current_epoch if epoch != current_epoch else None)
    if _ep_hit is not None:
        do_eval = (not args.skip_mid_evals) or (_ep_hit >= args.dupe_start_epoch)
        if do_eval:
            model.eval()
            val_loader = build_val_loader()
            with autocast_ctx:
                val_bpb, val_loss = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
            print0(f"Step {step:05d} | Epoch {_ep_hit} | Val BPB: {val_bpb:.6f} | Val Loss: {val_loss:.6f}")
            wandb_run.log({"step": step, "epoch": _ep_hit, "val/bpb": val_bpb, "val/loss": val_loss})
            # Early stopping
            if val_bpb < min_val_bpb:
                min_val_bpb = val_bpb
                min_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if args.patience >= 0 and epochs_without_improvement >= args.patience:
                    print0(f"Early stopping: no improvement for {args.patience} epoch(s)")
                    break
        else:
            print0(f"Step {step:05d} | Epoch {_ep_hit} finished (mid-eval skipped)")
        # Save checkpoint to disk for logit averaging
        if logit_avg_count > 0:
            ckpt_path = os.path.join(args.logit_avg_dir, f"epoch_{_ep_hit:03d}.pt")
            if master_process:
                ckpt = {name: p.data.float().cpu() for name, p in orig_model.named_parameters()}
                torch.save(ckpt, ckpt_path)
                del ckpt
            late_checkpoint_paths.append(ckpt_path)
            if len(late_checkpoint_paths) > logit_avg_count:
                old = late_checkpoint_paths.pop(0)
                if master_process and os.path.exists(old):
                    os.remove(old)
            print0(f"  Saved checkpoint {ckpt_path} ({len(late_checkpoint_paths)}/{logit_avg_count})")

        model.train()
        current_epoch = _ep_hit + 1 if args.align_epochs else epoch

    if args.max_train_steps > 0 and step >= args.max_train_steps:
        print0(f"Reached max_train_steps={args.max_train_steps}")
        break

    # GC management
    if step == 1:
        gc.collect(); gc.freeze(); gc.disable()

# Guarantee final SWA minimum snapshot matches post-loop model exactly
if args.trajectory_ensemble and not args.eval_logit_avg:
    synchronize()
    if ddp: dist.barrier()
    if _exact12_tracker is not None:
        _exact12_tracker.finalize_post_loop()
    elif _traj_n_swa > 0:
        _traj_mins[_traj_n_swa - 1] = _traj_clone_owned_bf16()

# =============================================================================
# Post-training: evaluate checkpoint averages
# =============================================================================

# Evaluate logit (probability) average
if logit_avg_count > 0:
    # In eval-only mode, discover checkpoints from disk; otherwise use what was saved during training
    if args.eval_logit_avg:
        import glob as _glob
        all_disk = sorted(_glob.glob(os.path.join(args.logit_avg_dir, "epoch_*.pt")))
        ckpt_paths_for_logit = all_disk[-logit_avg_count:]
    else:
        ckpt_paths_for_logit = late_checkpoint_paths

    if len(ckpt_paths_for_logit) >= 2:
        n = len(ckpt_paths_for_logit)
        print0(f"\n--- Evaluating logit avg ({n} checkpoints: {[os.path.basename(p) for p in ckpt_paths_for_logit]}) ---")

        la_model = torch.compile(orig_model, dynamic=False)
        la_model.eval()

        def _run_mode(label, weights):
            print0(f"  [{label}] weights: {[f'{w:.3f}' for w in weights]}")
            bpb, loss = evaluate_bpb_logit_avg(la_model, ckpt_paths_for_logit, weights, eval_steps)
            print0(f"  [{label}] Val BPB: {bpb:.6f} | Val Loss: {loss:.6f}")
            wandb_run.log({f"logit_avg_{label}/bpb": bpb, f"logit_avg_{label}/loss": loss})
            return bpb, loss

        equal_w    = [1.0 / n] * n
        raw_w      = list(range(1, n + 1))
        weighted_w = [w / sum(raw_w) for w in raw_w]

        if args.logit_avg_mode in ("equal", "both"):
            eq_bpb, eq_loss = _run_mode("equal", equal_w)
            if eq_loss < min_val_loss:
                min_val_loss, min_val_bpb = eq_loss, eq_bpb
                print0(f"  ** New best! (logit avg equal weights)")

        if args.logit_avg_mode in ("weighted", "both"):
            wt_bpb, wt_loss = _run_mode("weighted", weighted_w)
            if wt_loss < min_val_loss:
                min_val_loss, min_val_bpb = wt_loss, wt_bpb
                print0(f"  ** New best! (logit avg recency weights)")


# Post-training: Exact Every-Step FP32-Sharded 12-Member Trajectory Probability Ensemble
if args.trajectory_ensemble and not args.eval_logit_avg and _exact12_tracker is not None:
    if ddp: dist.barrier()
    optimizer = None
    gc.collect(); torch.cuda.empty_cache()
    EXACT12_SPECS = [
        ("ep7_snap",       0.0119),
        ("ep8_snap",       0.0239),
        ("ep9_snap",       0.2273),
        ("ep10_snap",      0.2123),
        ("ep11_snap",      0.2929),
        ("avg_ep7_half",   0.0214),
        ("avg_ep7_full",   0.0195),
        ("ema61_ep7",      0.0129),
        ("ema121_ep7",     0.0092),
        ("avg_ep8_full",   0.0376),
        ("ema61_ep8",      0.0240),
        ("avg_last_cycle", 0.1071),
    ]
    if args.traj_mode == "exact17":
        # Pre-committed symmetric prior adding full SWA cycle & bottom-40% trough centroids across all 3 SWA cycles (Ep9/10/11)
        EXACT_SPECS = [
            ("ep7_snap",       0.0100),
            ("ep8_snap",       0.0200),
            ("ep9_snap",       0.1250),
            ("ep10_snap",      0.1350),
            ("ep11_snap",      0.1600),
            ("avg_ep7_half",   0.0180),
            ("avg_ep7_full",   0.0170),
            ("ema61_ep7",      0.0110),
            ("ema121_ep7",     0.0080),
            ("avg_ep8_full",   0.0320),
            ("ema61_ep8",      0.0200),
            ("avg_ep9_cycle",  0.0640),
            ("avg_ep10_cycle", 0.0750),
            ("avg_last_cycle", 0.0850),
            ("trough_ep9",     0.0650),
            ("trough_ep10",    0.0750),
            ("trough_ep11",    0.0800),
        ]
    elif args.traj_mode == "exact13":
        # Fixed prior: blend 6.5% norm-preserved minima_swa_dec (~3.210 single-weight) alongside Exact12
        EXACT_SPECS = [
            ("ep7_snap",       0.0119),
            ("ep8_snap",       0.0239),
            ("ep9_snap",       0.2200),
            ("ep10_snap",      0.2050),
            ("ep11_snap",      0.2720),
            ("avg_ep7_half",   0.0214),
            ("avg_ep7_full",   0.0195),
            ("ema61_ep7",      0.0129),
            ("ema121_ep7",     0.0092),
            ("avg_ep8_full",   0.0376),
            ("ema61_ep8",      0.0240),
            ("avg_last_cycle", 0.0776),
            ("minima_swa_dec", 0.0650),
        ]
    else:
        EXACT_SPECS = EXACT12_SPECS
    avail_specs = [(n, w) for n, w in EXACT_SPECS if (n in _exact12_tracker.archived or (n == "minima_swa_dec" and all(k in _exact12_tracker.archived for k in ("ep9_snap", "ep10_snap", "ep11_snap"))))]
    tot_w = sum(w for _, w in avail_specs)
    member_specs_12 = [(n, w / tot_w) for n, w in avail_specs]
    n_members = len(member_specs_12)
    print0(f"\n--- {args.traj_mode.capitalize()} Trajectory Ensemble ({n_members} members): " + ", ".join(f"{n}:{w:.4f}" for n, w in member_specs_12) + " ---")

    canon_mask_gpu = None
    if args.use_canon_mask:
        try:
            if os.environ.get("MODDED_NANOGPT_DIR"): sys.path.insert(0, os.environ["MODDED_NANOGPT_DIR"])
            from track_1_short.canonical_mask import build_canonical_mask
            vocab_cm = ((vocab_size + 7) // 8) * 8
            cm_np = build_canonical_mask(vocab_cm) if master_process else None
            canon_mask_gpu = torch.empty((vocab_cm, vocab_cm // 8), dtype=torch.uint8, device=device)
            if master_process:
                canon_mask_gpu.copy_(torch.from_numpy(cm_np))
            if ddp: dist.broadcast(canon_mask_gpu, src=0)
        except Exception as e:
            print0(f"Canonical mask skipped: {e}")
            canon_mask_gpu = None

    val_batches = []
    vl = build_val_loader()
    for _ in range(eval_steps):
        vx, vy, _ = next(vl)
        val_batches.append((vx.cpu(), vy.cpu()))
    del vl

    la_eval_model = torch.compile(orig_model, dynamic=False)
    la_eval_model.eval()
    def _reduce_nll_12(log_p_vec):
        tl = (-log_p_vec).sum().double()
        tt = torch.tensor(log_p_vec.numel(), dtype=torch.int64, device=device)
        if ddp:
            dist.all_reduce(tl, op=dist.ReduceOp.SUM)
            dist.all_reduce(tt, op=dist.ReduceOp.SUM)
        return (tl / tt).item()

    log_p_ens = None
    log_p_ens12 = None
    log_p_ens_cm = None
    log_p_min3_eq = None
    log_p_min3_wt = None
    w12_map = dict(EXACT12_SPECS)
    min3_wt_map = {"ep9_snap": 1.0 / 6.0, "ep10_snap": 2.0 / 6.0, "ep11_snap": 3.0 / 6.0}
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    for mi, (mname, w_m) in enumerate(member_specs_12):
        synchronize()
        if ddp: dist.barrier()
        _exact12_tracker.load_member(mname)
        synchronize()
        if ddp: dist.barrier()
        cur_lp_raw = []
        cur_lp_cm = []
        with torch.no_grad(), autocast_ctx:
            for vx_c, vy_c in val_batches:
                vx = vx_c.to(device)
                vy = vy_c.to(device)
                logits = la_eval_model(vx)
                lp = -F.cross_entropy(logits.view(-1, logits.size(-1)), vy.view(-1), ignore_index=-1, reduction="none")
                cur_lp_raw.append(lp)
                if canon_mask_gpu is not None:
                    vxf = vx.view(-1)
                    cm_row = canon_mask_gpu[vxf]
                    dropped = (cm_row[:, :, None] >> shifts & 1).view(vxf.size(0), -1)[:, :vocab_size].bool()
                    logits_cm = logits.view(-1, vocab_size).masked_fill(dropped, -60.0)
                    lp_cm = -F.cross_entropy(logits_cm, vy.view(-1), ignore_index=-1, reduction="none")
                    cur_lp_cm.append(lp_cm + math.log(w_m))
        cat_lp_raw = torch.cat(cur_lp_raw)
        m_loss = _reduce_nll_12(cat_lp_raw)
        print0(f"  member [{mi+1:02d}/{n_members:02d}] {mname:15s} (w={w_m:.4f}) | Val Loss: {m_loss:.6f}")
        cat_lp = cat_lp_raw + math.log(w_m)
        log_p_ens = cat_lp if log_p_ens is None else torch.logaddexp(log_p_ens, cat_lp)
        if args.traj_mode in ("exact13", "exact17") and mname in w12_map:
            lp12 = cat_lp_raw + math.log(w12_map[mname])
            log_p_ens12 = lp12 if log_p_ens12 is None else torch.logaddexp(log_p_ens12, lp12)
        if mname in min3_wt_map:
            lp_eq = cat_lp_raw + math.log(1.0 / 3.0)
            lp_wt = cat_lp_raw + math.log(min3_wt_map[mname])
            log_p_min3_eq = lp_eq if log_p_min3_eq is None else torch.logaddexp(log_p_min3_eq, lp_eq)
            log_p_min3_wt = lp_wt if log_p_min3_wt is None else torch.logaddexp(log_p_min3_wt, lp_wt)
        if canon_mask_gpu is not None:
            cat_lp_cm = torch.cat(cur_lp_cm)
            log_p_ens_cm = cat_lp_cm if log_p_ens_cm is None else torch.logaddexp(log_p_ens_cm, cat_lp_cm)

    if log_p_min3_eq is not None:
        print0(f"Min-3 Prob-Avg (equal, WR #21 protocol): {_reduce_nll_12(log_p_min3_eq):.6f}")
        print0(f"Min-3 Prob-Avg (recency, WR #21 protocol): {_reduce_nll_12(log_p_min3_wt):.6f}")
    if log_p_ens12 is not None:
        print0(f"Trajectory-12 (Exact12) Val Loss (unmasked): {_reduce_nll_12(log_p_ens12):.6f}")
    ens_loss = _reduce_nll_12(log_p_ens)
    print0(f"Trajectory-{n_members} Ensemble Val Loss (unmasked): {ens_loss:.6f}")
    if ens_loss < min_val_loss:
        min_val_loss = ens_loss
    if log_p_ens_cm is not None:
        ens_cm_loss = _reduce_nll_12(log_p_ens_cm)
        print0(f"Trajectory-{n_members} Ensemble Val Loss (+CanonMask): {ens_cm_loss:.6f}")

# Post-training: Diversity-Preserving 14-Member Trajectory Probability Ensemble (5 epoch ckpts + 9 diverse averages)
if args.trajectory_ensemble and not args.eval_logit_avg and _exact12_tracker is None:
    if ddp: dist.barrier()
    raw_members = []
    if _traj_ep7_snap is not None:
        raw_members.append(("ep7_snap", 1.5, _traj_ep7_snap))
    if _traj_ep8_snap is not None:
        raw_members.append(("ep8_snap", 3.5, _traj_ep8_snap))
    if _traj_ep7_avg_bf16 is not None:
        raw_members.append(("ep7_avg", 2.5, _traj_ep7_avg_bf16))
    elif _traj_ep7_avg_sum and _traj_ep7_avg_cnt > 0:
        raw_members.append(("ep7_avg", 2.5, _traj_finalize_bf16(_traj_ep7_avg_sum, _traj_ep7_avg_cnt)))
    if _traj_ep8_avg_bf16 is not None:
        raw_members.append(("ep8_avg", 5.0, _traj_ep8_avg_bf16))
    elif _traj_ep8_avg_sum and _traj_ep8_avg_cnt > 0:
        raw_members.append(("ep8_avg", 5.0, _traj_finalize_bf16(_traj_ep8_avg_sum, _traj_ep8_avg_cnt)))
    peak_slots = {1: 4.0, 2: 5.0, 3: 4.0}
    for c in range(1, _traj_n_swa):
        if c in _traj_peaks:
            raw_members.append((f"peak_c{c+1}", peak_slots.get(c, 4.0), _traj_peaks[c]))
    min_slots = [14.0, 16.0, 17.0, 17.0, 17.0]
    for c in range(_traj_n_swa):
        if c in _traj_mins:
            raw_members.append((f"min_c{c+1}", min_slots[min(c, len(min_slots) - 1)], _traj_mins[c]))
    for c in range(_traj_n_swa):
        w_cyc = 8.5 if c == _traj_n_swa - 1 else (6.0 if c == _traj_n_swa - 2 else 4.0)
        if c in _traj_cycle_bf16:
            raw_members.append((f"cyc_avg_c{c+1}", w_cyc, _traj_cycle_bf16[c]))
        elif c in _traj_cycle_sums and _traj_cycle_cnts[c] > 0:
            raw_members.append((f"cyc_avg_c{c+1}", w_cyc, _traj_finalize_bf16(_traj_cycle_sums[c], _traj_cycle_cnts[c])))
    if 500 in _traj_late_sums and _traj_late_cnts[500] > 0:
        raw_members.append(("late_500", 6.5, _traj_finalize_bf16(_traj_late_sums[500], _traj_late_cnts[500])))
    if len(_traj_mins) >= 2:
        min_keys = sorted(_traj_mins.keys())
        rw = list(range(1, len(min_keys) + 1))
        wm = [r / sum(rw) for r in rw]
        m_swa = [sum(w * _traj_mins[mk][j].float() for w, mk in zip(wm, min_keys)) for j in range(len(_traj_my_idx))]
        ref_sh = _traj_mins[min_keys[-1]]
        m_swa_dec = []
        for avg, ref_t in zip(m_swa, ref_sh):
            if avg.ndim >= 2 and avg.numel() >= 4096:
                nr, na = ref_t.float().norm(), avg.norm()
                avg = avg * (nr / na) if na > 0 else avg
            m_swa_dec.append(avg.to(dtype=(torch.float32 if avg.numel() < 4096 else torch.bfloat16)))
        raw_members.append(("minima_swa_dec", 6.5, m_swa_dec))

    if len(raw_members) >= 2:
        tot_slots = sum(s for _, s, _ in raw_members)
        member_specs = [(n, s / tot_slots, sh) for n, s, sh in raw_members]
        n_members = len(member_specs)
        print0(f"\n--- Trajectory Ensemble ({n_members} members): " + ", ".join(f"{n}:{w:.3f}" for n, w, _ in member_specs) + " ---")

        canon_mask_gpu = None
        if args.use_canon_mask:
            try:
                if os.environ.get("MODDED_NANOGPT_DIR"): sys.path.insert(0, os.environ["MODDED_NANOGPT_DIR"])
                from track_1_short.canonical_mask import build_canonical_mask
                vocab_cm = ((vocab_size + 7) // 8) * 8
                cm_np = build_canonical_mask(vocab_cm) if master_process else None
                canon_mask_gpu = torch.empty((vocab_cm, vocab_cm // 8), dtype=torch.uint8, device=device)
                if master_process:
                    canon_mask_gpu.copy_(torch.from_numpy(cm_np))
                if ddp: dist.broadcast(canon_mask_gpu, src=0)
            except Exception as e:
                print0(f"Canonical mask skipped: {e}")
                canon_mask_gpu = None

        val_batches = []
        vl = build_val_loader()
        for _ in range(eval_steps):
            vx, vy, _ = next(vl)
            val_batches.append((vx.cpu(), vy.cpu()))
        del vl

        la_eval_model = torch.compile(orig_model, dynamic=False)
        la_eval_model.eval()
        def _reduce_nll(log_p_vec):
            tl = (-log_p_vec).sum().double()
            tt = torch.tensor(log_p_vec.numel(), dtype=torch.int64, device=device)
            if ddp:
                dist.all_reduce(tl, op=dist.ReduceOp.SUM)
                dist.all_reduce(tt, op=dist.ReduceOp.SUM)
            return (tl / tt).item()

        log_p_ens = None
        log_p_ens_cm = None
        log_p_min3_eq = None
        log_p_min3_wt = None
        min_names = [f"min_c{c+1}" for c in range(_traj_n_swa)]
        min_wt_map = {f"min_c{c+1}": (c + 1.0) / sum(range(1, _traj_n_swa + 1)) for c in range(_traj_n_swa)} if _traj_n_swa > 0 else {}
        shifts = torch.arange(8, dtype=torch.uint8, device=device)
        for mi, (mname, w_m, sh_list) in enumerate(member_specs):
            synchronize()
            if ddp: dist.barrier()
            with torch.no_grad():
                for p, val in zip(_traj_my_params, sh_list):
                    p.data.copy_(val.to(p.device, p.dtype))
                if ddp:
                    for idx_p, p in enumerate(_traj_all_params):
                        dist.broadcast(p.data, src=(idx_p % ddp_world_size))
            synchronize()
            if ddp: dist.barrier()
            cur_lp_raw = []
            cur_lp_cm = []
            with torch.no_grad(), autocast_ctx:
                for vx_c, vy_c in val_batches:
                    vx = vx_c.to(device)
                    vy = vy_c.to(device)
                    logits = la_eval_model(vx)
                    lp = -F.cross_entropy(logits.view(-1, logits.size(-1)), vy.view(-1), ignore_index=-1, reduction="none")
                    cur_lp_raw.append(lp)
                    if canon_mask_gpu is not None:
                        vxf = vx.view(-1)
                        cm_row = canon_mask_gpu[vxf]
                        dropped = (cm_row[:, :, None] >> shifts & 1).view(vxf.size(0), -1)[:, :vocab_size].bool()
                        logits_cm = logits.view(-1, vocab_size).masked_fill(dropped, -60.0)
                        lp_cm = -F.cross_entropy(logits_cm, vy.view(-1), ignore_index=-1, reduction="none")
                        cur_lp_cm.append(lp_cm + math.log(w_m))
            cat_lp_raw = torch.cat(cur_lp_raw)
            m_loss = _reduce_nll(cat_lp_raw)
            print0(f"  member [{mi+1:02d}/{n_members:02d}] {mname:15s} (w={w_m:.4f}) | Val Loss: {m_loss:.6f}")
            cat_lp = cat_lp_raw + math.log(w_m)
            log_p_ens = cat_lp if log_p_ens is None else torch.logaddexp(log_p_ens, cat_lp)
            if mname in min_names and _traj_n_swa >= 2:
                lp_eq = cat_lp_raw + math.log(1.0 / _traj_n_swa)
                lp_wt = cat_lp_raw + math.log(min_wt_map[mname])
                log_p_min3_eq = lp_eq if log_p_min3_eq is None else torch.logaddexp(log_p_min3_eq, lp_eq)
                log_p_min3_wt = lp_wt if log_p_min3_wt is None else torch.logaddexp(log_p_min3_wt, lp_wt)
            if canon_mask_gpu is not None:
                cat_lp_cm = torch.cat(cur_lp_cm)
                log_p_ens_cm = cat_lp_cm if log_p_ens_cm is None else torch.logaddexp(log_p_ens_cm, cat_lp_cm)

        if log_p_min3_eq is not None:
            print0(f"Min-{_traj_n_swa} Prob-Avg (equal, WR #21 protocol): {_reduce_nll(log_p_min3_eq):.6f}")
            print0(f"Min-{_traj_n_swa} Prob-Avg (recency, WR #21 protocol): {_reduce_nll(log_p_min3_wt):.6f}")
        ens_loss = _reduce_nll(log_p_ens)
        print0(f"Trajectory-{n_members} Ensemble Val Loss (unmasked): {ens_loss:.6f}")
        if ens_loss < min_val_loss:
            min_val_loss = ens_loss
        if log_p_ens_cm is not None:
            ens_cm_loss = _reduce_nll(log_p_ens_cm)
            print0(f"Trajectory-{n_members} Ensemble Val Loss (+CanonMask): {ens_cm_loss:.6f}")
        if args.save_ens_logprobs:
            os.makedirs(os.path.dirname(args.save_ens_logprobs) or ".", exist_ok=True)
            torch.save({
                "log_p": log_p_ens.detach().cpu().float(),
                "log_p_cm": log_p_ens_cm.detach().cpu().float() if log_p_ens_cm is not None else None,
                "train_time_s": float(total_training_time),
                "val_loss": float(ens_loss),
            }, f"{args.save_ens_logprobs}.rank{ddp_rank}.pt")
            if ddp: dist.barrier()
            print0(f"Saved ensemble log-probs to {args.save_ens_logprobs}.rank*.pt")

# Summary
print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.2f} MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
final_train_loss = smooth_train_loss / (1 - 0.9**step) if step > 0 else float('inf')
print0(f"Final train loss: {final_train_loss:.6f}")
print0(f"Min val BPB: {min_val_bpb:.6f}")
print0(f"Min val Loss: {min_val_loss:.6f}")
wandb_run.summary["final_train_loss"] = final_train_loss
wandb_run.summary["best_val_loss"] = min_val_loss

_result_out = args.save_result or result_path
if master_process:
    result = {
        "matrix_lr": args.matrix_lr,
        "weight_decay": args.weight_decay,
        "num_epochs": args.num_epochs,
        "val_loss": val_loss,
        "best_val_loss": min_val_loss,
        "wandb_url": getattr(wandb_run, "url", None),
    }
    with open(_result_out, "w") as f:
        json.dump(result, f, indent=2)
    print0(f"Result saved to {_result_out}")

total_wall_time = time.time() - _script_start
print0(f"Total wall time: {total_wall_time:.2f}s ({total_wall_time/60:.2f}m)")

wandb_run.finish()
if dist.is_initialized():
    dist.destroy_process_group()
if artifacts_log_f is not None:
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout = stdout_orig
    sys.stderr = stderr_orig
    artifacts_log_f.close()
