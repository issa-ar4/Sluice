"""Causal grouped-query attention over one sequence.

In grouped-query attention (GQA) several query heads share one key/value head.
With ``num_heads = 8`` and ``num_kv_heads = 2``, query heads 0-3 read key/value
head 0 and heads 4-7 read head 1. Storing 2 key/value heads instead of 8 is
what shrinks the KV cache by 4x; the attention math is otherwise unchanged.
"""

from __future__ import annotations

import math

import torch


def expand_kv(x: torch.Tensor, queries_per_kv: int) -> torch.Tensor:
    """Repeat each key/value head so there is one per query head.

    ``[tokens, kv_heads, head_dim]`` becomes ``[tokens, kv_heads * queries_per_kv,
    head_dim]`` with copies next to each other, matching how query heads are
    grouped: query head ``h`` reads key/value head ``h // queries_per_kv``.
    """
    if queries_per_kv == 1:
        return x
    return x.repeat_interleave(queries_per_kv, dim=1)


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Attention where each token sees itself and the tokens before it.

    ``q`` is ``[tokens, heads, head_dim]``; ``k`` and ``v`` are ``[tokens,
    kv_heads, head_dim]`` with ``heads`` a multiple of ``kv_heads``. Returns
    ``[tokens, heads, head_dim]``. Scores and the softmax are computed in
    float32 whatever the input dtype, because half-precision exponentials lose
    too much on long sequences.
    """
    tokens, heads, head_dim = q.shape
    if k.shape != v.shape or k.shape[0] != tokens or k.shape[2] != head_dim:
        raise ValueError(
            f"mismatched shapes q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)}"
        )
    if heads % k.shape[1]:
        raise ValueError(f"{heads} query heads can't share {k.shape[1]} key/value heads")
    group = heads // k.shape[1]
    k = expand_kv(k, group)
    v = expand_kv(v, group)

    # Move heads first: [heads, tokens, head_dim].
    qh, kh, vh = (t.transpose(0, 1).float() for t in (q, k, v))
    scores = qh @ kh.transpose(1, 2) / math.sqrt(head_dim)  # [heads, tokens, tokens]
    future = torch.ones(tokens, tokens, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ vh  # [heads, tokens, head_dim]
    return out.transpose(0, 1).to(q.dtype)
