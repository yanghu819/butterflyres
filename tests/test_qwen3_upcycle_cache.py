"""Compare Qwen3 cache updates against full-prefix inference on CPU."""

import pytest
import torch


def tiny_qwen(tier):
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from experiments.qwen3_upcycle.train_qwen3_upcycle import ButterflyQwen3Model

    cfg = Qwen3Config(
        vocab_size=97,
        hidden_size=128,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        attn_implementation="sdpa",
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(23)
        model = ButterflyQwen3Model(Qwen3ForCausalLM(cfg), tier=tier, clb_rank_h=4)
        for block in model.base.model.layers:
            if block.bf_rope is not None:
                # Zero initialization would hide a cache that stores unrotated keys.
                block.bf_rope.w_out.weight.normal_(std=0.15)
            if model.use_bfo:
                block.layer.self_attn.o_proj.bf_o.theta.normal_(std=0.12)
    return model.eval()


@pytest.mark.parametrize(
    "tier", ["vanilla", "clb_v23", "tier2_zero_ovh", "tier3_clb_s4", "tier3_haar_s4"]
)
@torch.no_grad()
def test_cached_generation_matches_full_prefix(tier):
    model = tiny_qwen(tier)
    from transformers.cache_utils import DynamicCache

    # The prompt length also equals the head count, which is ambiguous for flat projections.
    prompt = torch.tensor([[5, 1, 12, 37]])
    cache = DynamicCache()
    tokens = prompt
    result = model.forward_logits(tokens, past_key_values=cache, use_cache=True)
    for _ in range(4):
        expected = model.forward_logits(tokens)[:, -1:, :]
        torch.testing.assert_close(result[:, -1:, :], expected, rtol=2e-5, atol=2e-6)
        for i in range(model.n_layer):
            assert cache.get_seq_length(i) == tokens.size(1)
        next_token = expected.argmax(-1)
        tokens = torch.cat((tokens, next_token), dim=1)
        result = model.forward_logits(next_token, past_key_values=cache, use_cache=True)
    assert torch.equal(model.generate_greedy(prompt, 4), tokens[:, prompt.size(1):])


@torch.no_grad()
def test_butterfly_rope_chunked_prefill_with_mask():
    model = tiny_qwen("tier2_zero_ovh")
    from transformers.cache_utils import DynamicCache

    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    cache = DynamicCache()
    model.forward_logits(tokens[:, :3], past_key_values=cache, use_cache=True)
    mask = torch.ones(6, 6, dtype=torch.bool).tril()[None, None, 3:, :]
    actual = model.forward_logits(
        tokens[:, 3:], past_key_values=cache, use_cache=True, attention_mask=mask
    )
    expected = model.forward_logits(tokens)[:, 3:]
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def test_scaling_attention_uses_available_butterfly_projection():
    pytest.importorskip("pyarrow")
    from experiments.scaling_fp8_depth.train_scaling_lab import AttnBranch

    layer = AttnBranch(128, 4, 2, use_bfo=True, use_bf_rope=True)
    x = torch.randn(1, 4, 128)
    cos = torch.ones(1, 4, 1, 16)
    y, _ = layer(x, cos, torch.zeros_like(cos))
    assert y.shape == x.shape
    y.square().sum().backward()
    assert layer.bf_o.theta.grad.abs().sum() > 0
