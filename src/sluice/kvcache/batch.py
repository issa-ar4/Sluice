"""Plan one forward pass over several sequences in a paged cache.

Every sequence in the pass brings some new tokens: a whole prompt when it is
prefilling, one token when it is decoding. The plan packs all of them into
one flat run of tokens, so every per-token step of the model (embedding,
projections, norms, the MLP) runs once over the whole batch. Only attention
needs to know where one sequence ends and the next begins, and it gets that
from the per-sequence lengths and block tables here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from sluice.kvcache.blocks import OutOfBlocks
from sluice.kvcache.paged import PagedKVCache, PagedSequence


@dataclass
class BatchPlan:
    cache: PagedKVCache
    sequences: list[PagedSequence]
    new_tokens: list[int]  # new tokens of each sequence, in batch order
    positions: torch.Tensor  # [total] each new token's position in its sequence
    slots: torch.Tensor  # [total] where each new token's keys and values go
    block_tables: torch.Tensor  # [batch, max_blocks] padded with block 0
    q_lens: torch.Tensor  # [batch] new tokens per sequence
    kv_lens: torch.Tensor  # [batch] tokens per sequence once these are stored

    @property
    def total(self) -> int:
        return int(self.q_lens.sum())

    def commit(self) -> None:
        """Count every sequence's new tokens as stored, after all layers wrote them."""
        for seq, n in zip(self.sequences, self.new_tokens, strict=True):
            seq.advance(n)


def plan_batch(
    cache: PagedKVCache,
    sequences: Sequence[PagedSequence],
    new_tokens: Sequence[int],
    token_ids: Sequence[list[int]] | None = None,
) -> BatchPlan:
    """Take slots for every sequence's new tokens and describe the pass.

    All or nothing: if the cache runs out of blocks part way, the sequences
    already given slots are rolled back and OutOfBlocks is raised, so the
    scheduler can preempt someone and try again with the cache as it was.
    """
    if len(sequences) != len(new_tokens) or not sequences:
        raise ValueError("need one token count per sequence, and at least one sequence")
    if len({id(s) for s in sequences}) != len(sequences):
        raise ValueError("a sequence appears twice in one batch")
    if any(n <= 0 for n in new_tokens):
        raise ValueError(f"every sequence needs at least one new token, got {list(new_tokens)}")
    device = cache.keys.device
    slots, positions, tables = [], [], []
    done: list[PagedSequence] = []
    try:
        for i, (seq, n) in enumerate(zip(sequences, new_tokens, strict=True)):
            if seq.cache is not cache:
                raise ValueError(f"sequence {seq.seq_id} belongs to another cache")
            seq.reserve(n, None if token_ids is None else token_ids[i])
            done.append(seq)
            slots.append(seq._slots)
            positions.append(torch.arange(seq.length, seq.length + n, device=device))
            tables.append(seq.table.blocks)
    except (OutOfBlocks, ValueError):
        for seq in done:
            seq._rollback()
        raise
    width = max(len(t) for t in tables)
    block_tables = torch.zeros(len(tables), width, dtype=torch.long, device=device)
    for i, t in enumerate(tables):
        block_tables[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    q_lens = torch.tensor(list(new_tokens), dtype=torch.long, device=device)
    kv_lens = torch.tensor([s.length for s in sequences], device=device) + q_lens
    return BatchPlan(
        cache=cache,
        sequences=list(sequences),
        new_tokens=list(new_tokens),
        positions=torch.cat(positions),
        slots=torch.cat(slots),
        block_tables=block_tables,
        q_lens=q_lens,
        kv_lens=kv_lens,
    )
