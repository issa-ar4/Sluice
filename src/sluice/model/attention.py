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

    ``q`` is ``[q_tokens, heads, head_dim]``; ``k`` and ``v`` are ``[kv_tokens,
    kv_heads, head_dim]`` with ``heads`` a multiple of ``kv_heads``. Returns
    ``[q_tokens, heads, head_dim]``.

    The queries are the last ``q_tokens`` of the ``kv_tokens`` positions, so
    ``kv_tokens`` may be longer than ``q_tokens``: that is a decode step, where
    the new token attends to keys already held in the KV cache. Query ``i``
    sits at position ``kv_tokens - q_tokens + i`` and sees keys up to there.

    Scores and the softmax are computed in float32 whatever the input dtype,
    because half-precision exponentials lose too much on long sequences.
    """
    q_tokens, heads, head_dim = q.shape
    kv_tokens = k.shape[0]
    if k.shape != v.shape or kv_tokens < q_tokens or k.shape[2] != head_dim:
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
    scores = qh @ kh.transpose(1, 2) / math.sqrt(head_dim)  # [heads, q_tokens, kv_tokens]
    # Key j is in query i's future when j > i + offset.
    future = torch.ones(q_tokens, kv_tokens, dtype=torch.bool, device=q.device).triu(
        kv_tokens - q_tokens + 1
    )
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ vh  # [heads, q_tokens, head_dim]
    return out.transpose(0, 1).to(q.dtype)


def batched_paged_attention(
    q: torch.Tensor,
    key_store: torch.Tensor,
    value_store: torch.Tensor,
    block_tables: torch.Tensor,
    q_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Causal attention for a packed batch of sequences, reading keys through block tables.

    ``q`` is ``[total, heads, head_dim]``: each sequence's new tokens back to
    back, ``q_lens[b]`` of them for sequence ``b``. ``key_store`` and
    ``value_store`` are one layer's ``[num_blocks * block_size, kv_heads,
    head_dim]`` cache, already holding the new tokens, and ``block_tables[b]``
    lists sequence ``b``'s blocks (padded with any block id). ``kv_lens[b]``
    is its length including the new tokens, so its new tokens sit at
    positions ``kv_lens[b] - q_lens[b] ..``. Returns ``[total, heads,
    head_dim]`` in the same packed order.

    The sequences are padded to the longest one and attended to in one
    batched matrix multiply, with a mask that hides both the future and the
    padding. Each sequence's result equals :func:`causal_attention` on its
    own keys.
    """
    batch, width = block_tables.shape
    total, heads, head_dim = q.shape
    kv_heads = key_store.shape[1]
    if heads % kv_heads:
        raise ValueError(f"{heads} query heads can't share {kv_heads} key/value heads")
    if int(q_lens.sum()) != total or bool((q_lens > kv_lens).any()):
        raise ValueError(f"q_lens {q_lens.tolist()} don't fit {total} tokens or kv_lens")
    if int(kv_lens.max()) > width * block_size:
        raise ValueError("a sequence is longer than its block table")
    max_q, max_kv = int(q_lens.max()), int(kv_lens.max())

    # Unpack the queries into [batch, max_q, heads, head_dim].
    seq_of = torch.repeat_interleave(torch.arange(batch, device=q.device), q_lens)
    starts = torch.cumsum(q_lens, 0) - q_lens
    row = torch.arange(total, device=q.device) - starts[seq_of]
    qp = q.new_zeros(batch, max_q, heads, head_dim)
    qp[seq_of, row] = q

    # Gather every sequence's keys and values through its block table.
    def gather(store: torch.Tensor) -> torch.Tensor:
        blocks = store.view(-1, block_size, kv_heads, head_dim)[block_tables]
        return blocks.reshape(batch, width * block_size, kv_heads, head_dim)[:, :max_kv]

    group = heads // kv_heads
    k = expand_kv(gather(key_store).flatten(0, 1), group).view(batch, max_kv, heads, head_dim)
    v = expand_kv(gather(value_store).flatten(0, 1), group).view(batch, max_kv, heads, head_dim)

    qh, kh, vh = (t.transpose(1, 2).float() for t in (qp, k, v))  # [batch, heads, len, dim]
    scores = qh @ kh.transpose(2, 3) / math.sqrt(head_dim)  # [batch, heads, max_q, max_kv]
    i = torch.arange(max_q, device=q.device).view(1, max_q, 1)
    j = torch.arange(max_kv, device=q.device).view(1, 1, max_kv)
    query_pos = (kv_lens - q_lens).view(batch, 1, 1) + i
    visible = (j <= query_pos) & (j < kv_lens.view(batch, 1, 1))
    # Padding query rows would see nothing and softmax to NaN; let them see
    # key 0. Their outputs are thrown away below.
    visible = visible | ((i >= q_lens.view(batch, 1, 1)) & (j == 0))
    scores = scores.masked_fill(~visible.unsqueeze(1), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ vh  # [batch, heads, max_q, head_dim]
    return out.transpose(1, 2)[seq_of, row].to(q.dtype)
