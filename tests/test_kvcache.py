"""The contiguous KV cache, and the forward pass run through it."""

import pytest
import torch
from conftest import TINY_CONFIG

from sluice.kvcache import ContiguousKVCache
from sluice.model.attention import causal_attention
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama

CFG = ModelConfig.from_dict(TINY_CONFIG)
SEQUENCE = [1, 17, 5, 42, 9, 63, 0, 8, 8, 30, 2, 11]


def kv(tokens: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    shape = (tokens, CFG.num_kv_heads, CFG.head_dim)
    return torch.randn(shape, generator=g), torch.randn(shape, generator=g)


def test_write_returns_everything_so_far_and_length_waits_for_advance():
    cache = ContiguousKVCache(CFG, capacity=8)
    k1, v1 = kv(3, 0)
    keys, values = cache.write(0, k1, v1)
    assert len(cache) == 0 and keys.shape[0] == 3
    cache.write(1, k1, v1)  # every layer writes at the same offset
    cache.advance(3)
    k2, v2 = kv(2, 1)
    keys, values = cache.write(0, k2, v2)
    torch.testing.assert_close(keys, torch.cat([k1, k2]))
    torch.testing.assert_close(values, torch.cat([v1, v2]))
    cache.advance(2)
    assert len(cache) == 5


def test_rejects_overflow_and_bad_capacity():
    cache = ContiguousKVCache(CFG, capacity=4)
    with pytest.raises(ValueError):
        cache.write(0, *kv(5))
    with pytest.raises(ValueError):
        cache.advance(5)
    with pytest.raises(ValueError):
        ContiguousKVCache(CFG, capacity=0)
    with pytest.raises(ValueError):
        ContiguousKVCache(CFG, capacity=CFG.max_position_embeddings + 1)


def test_reset_starts_a_new_sequence():
    cache = ContiguousKVCache(CFG, capacity=4)
    cache.advance(4)
    cache.reset()
    assert len(cache) == 0
    cache.write(0, *kv(4))


def test_queries_at_the_end_of_a_longer_key_run():
    # Attention for the last 2 of 6 tokens equals the last 2 rows of the full pass.
    g = torch.Generator().manual_seed(7)
    q = torch.randn(6, 4, 8, generator=g)
    k = torch.randn(6, 2, 8, generator=g)
    v = torch.randn(6, 2, 8, generator=g)
    full = causal_attention(q, k, v)
    torch.testing.assert_close(causal_attention(q[4:], k, v), full[4:])
    torch.testing.assert_close(causal_attention(q[5:], k, v), full[5:])


def test_one_token_at_a_time_matches_full_forward(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    full = model(torch.tensor(SEQUENCE))
    cache = model.new_cache()
    steps = torch.cat([model(torch.tensor([t]), cache) for t in SEQUENCE])
    assert len(cache) == len(SEQUENCE)
    torch.testing.assert_close(steps, full, atol=1e-5, rtol=1e-4)


def test_prefill_in_chunks_matches_full_forward(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    full = model(torch.tensor(SEQUENCE))
    cache = model.new_cache(len(SEQUENCE))
    chunks = [SEQUENCE[:5], SEQUENCE[5:6], SEQUENCE[6:]]
    out = torch.cat([model(torch.tensor(c), cache) for c in chunks])
    torch.testing.assert_close(out, full, atol=1e-5, rtol=1e-4)


def test_forward_that_would_overflow_leaves_cache_untouched(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    cache = model.new_cache(4)
    model(torch.tensor(SEQUENCE[:3]), cache)
    with pytest.raises(ValueError):
        model(torch.tensor(SEQUENCE[3:5]), cache)
    assert len(cache) == 3


def test_cache_matches_weights_dtype(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint, dtype=torch.bfloat16)
    cache = model.new_cache(8)
    assert cache.keys.dtype == torch.bfloat16
    assert model(torch.tensor(SEQUENCE[:3]), cache).dtype == torch.bfloat16
