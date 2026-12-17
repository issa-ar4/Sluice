import math

import pytest
import torch

from sluice.model.attention import causal_attention, expand_kv


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def naive_attention(q, k, v):
    """Loop-by-loop attention to check the vectorized version against."""
    tokens, heads, d = q.shape
    group = heads // k.shape[1]
    out = torch.zeros_like(q)
    for h in range(heads):
        kv = h // group
        for t in range(tokens):
            scores = torch.stack([q[t, h] @ k[s, kv] for s in range(t + 1)]) / math.sqrt(d)
            w = torch.softmax(scores, dim=0)
            out[t, h] = sum(w[s] * v[s, kv] for s in range(t + 1))
    return out


@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2), (4, 1), (6, 3)])
def test_matches_naive_loop(heads, kv_heads):
    g = gen()
    q = torch.randn(5, heads, 8, generator=g)
    k = torch.randn(5, kv_heads, 8, generator=g)
    v = torch.randn(5, kv_heads, 8, generator=g)
    torch.testing.assert_close(causal_attention(q, k, v), naive_attention(q, k, v))


def test_matches_torch_sdpa():
    g = gen(1)
    q = torch.randn(7, 4, 16, generator=g)
    k = torch.randn(7, 2, 16, generator=g)
    v = torch.randn(7, 2, 16, generator=g)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1),
        expand_kv(k, 2).transpose(0, 1),
        expand_kv(v, 2).transpose(0, 1),
        is_causal=True,
    ).transpose(0, 1)
    torch.testing.assert_close(causal_attention(q, k, v), ref)


def test_first_token_only_sees_itself():
    g = gen(2)
    q = torch.randn(3, 2, 4, generator=g)
    k = torch.randn(3, 2, 4, generator=g)
    v = torch.randn(3, 2, 4, generator=g)
    torch.testing.assert_close(causal_attention(q, k, v)[0], v[0])


def test_later_tokens_do_not_change_earlier_outputs():
    g = gen(3)
    q = torch.randn(6, 2, 4, generator=g)
    k = torch.randn(6, 1, 4, generator=g)
    v = torch.randn(6, 1, 4, generator=g)
    full = causal_attention(q, k, v)
    prefix = causal_attention(q[:4], k[:4], v[:4])
    torch.testing.assert_close(full[:4], prefix)


def test_expand_kv_groups_neighbouring_query_heads():
    k = torch.arange(2.0).view(1, 2, 1)  # two kv heads, values 0 and 1
    assert expand_kv(k, 3).flatten().tolist() == [0, 0, 0, 1, 1, 1]
    assert expand_kv(k, 1) is k


def test_half_precision_keeps_dtype():
    g = gen(4)
    q, k, v = (torch.randn(4, 2, 8, generator=g).to(torch.bfloat16) for _ in range(3))
    out = causal_attention(q, k, v)
    assert out.dtype == torch.bfloat16
    ref = causal_attention(q.float(), k.float(), v.float())
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        causal_attention(torch.zeros(3, 4, 8), torch.zeros(3, 3, 8), torch.zeros(3, 3, 8))
    with pytest.raises(ValueError):
        causal_attention(torch.zeros(3, 4, 8), torch.zeros(2, 2, 8), torch.zeros(2, 2, 8))
