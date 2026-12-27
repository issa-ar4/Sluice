"""The paged KV cache: key and value tensors cut into blocks, read through block tables.

One pair of tensors holds every sequence's keys and values, shaped
``[num_layers, num_blocks * block_size, kv_heads, head_dim]``. Row ``slot``
of a layer is one token's keys or values, and a sequence's block table says
which slots are its tokens: token ``i`` is at ``table[i // block_size] *
block_size + i % block_size``. Blocks are handed out as a sequence grows, so
a sequence's tokens are scattered across the tensor in whatever blocks were
free, and attention gathers them back into order through the table before
attending.

:class:`PagedSequence` gives the model the same interface as the contiguous
cache, so the forward pass runs unchanged on either, and tests can check the
two give the same logits.
"""

from __future__ import annotations

import torch

from sluice.kvcache.blocks import BLOCK_SIZE, BlockManager, BlockTable
from sluice.model.config import ModelConfig


def gather_blocks(
    store: torch.Tensor, blocks: torch.Tensor, num_tokens: int, block_size: int
) -> torch.Tensor:
    """The first ``num_tokens`` rows of a sequence, in order, read through its blocks.

    ``store`` is one layer's ``[num_blocks * block_size, ...]`` tensor and
    ``blocks`` the sequence's block ids in order. Each block's rows are
    contiguous, so this indexes ``blocks`` whole and then trims the unused
    end of the last block.
    """
    if num_tokens > blocks.numel() * block_size:
        raise ValueError(f"{blocks.numel()} blocks can't hold {num_tokens} tokens")
    rows = store.view(-1, block_size, *store.shape[1:])[blocks]  # [blocks, block_size, ...]
    return rows.reshape(-1, *store.shape[1:])[:num_tokens]


class PagedKVCache:
    """Block storage shared by many sequences, plus the block manager."""

    def __init__(
        self,
        cfg: ModelConfig,
        num_blocks: int,
        block_size: int = BLOCK_SIZE,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        prefix_caching: bool = False,
    ) -> None:
        self.cfg = cfg
        self.block_size = block_size
        self.manager = BlockManager(num_blocks, block_size, prefix_caching)
        shape = (cfg.num_layers, num_blocks * block_size, cfg.num_kv_heads, cfg.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self._sequences: dict[int, PagedSequence] = {}

    def sequence(self, seq_id: int) -> PagedSequence:
        """The cache view for ``seq_id``, made empty the first time it's asked for."""
        if seq_id not in self._sequences:
            self._sequences[seq_id] = PagedSequence(self, seq_id)
        return self._sequences[seq_id]

    def free(self, seq_id: int) -> None:
        """Give a finished sequence's blocks back."""
        seq = self._sequences.pop(seq_id, None)
        if seq_id in self.manager.tables:
            self.manager.free(seq_id)
        if seq is not None:
            seq.length = 0

    def cached_prefix(self, tokens: list[int]) -> list[int]:
        """Cached blocks that hold the start of ``tokens``; see
        :meth:`BlockManager.cached_prefix`."""
        return self.manager.cached_prefix(tokens)

    def attach_prefix(self, seq_id: int, tokens: list[int], blocks: list[int]) -> int:
        """Start ``seq_id`` on cached blocks, so its first forward pass only
        needs the tokens after them. Returns how many tokens they cover."""
        if seq_id in self:
            raise ValueError(f"sequence {seq_id} already has a cache")
        cached = self.manager.attach_prefix(seq_id, tokens, blocks)
        self.sequence(seq_id).length = cached
        return cached

    def copy_blocks(self, copies: list[tuple[int, int]]) -> None:
        """Copy every layer's keys and values from one block to another."""
        size = self.block_size
        for src, dst in copies:
            for store in (self.keys, self.values):
                store[:, dst * size : (dst + 1) * size] = store[:, src * size : (src + 1) * size]

    def __contains__(self, seq_id: int) -> bool:
        """Whether ``seq_id`` holds a cache view or any blocks."""
        return seq_id in self._sequences or seq_id in self.manager.tables

    @property
    def num_free_blocks(self) -> int:
        return self.manager.allocator.num_free


class PagedSequence:
    """One sequence's view of a :class:`PagedKVCache`, used like a contiguous cache.

    The first layer of a forward pass takes slots for the new tokens from the
    block manager; every layer then writes its keys and values into those
    slots and reads the whole sequence back through the block table. As with
    the contiguous cache, ``len`` moves only when :meth:`advance` is called,
    and a pass that fails before then is rolled back at the start of the next
    one, giving back any blocks it took.
    """

    def __init__(self, cache: PagedKVCache, seq_id: int) -> None:
        self.cache = cache
        self.seq_id = seq_id
        self.length = 0
        self.capacity = cache.cfg.max_position_embeddings
        self._slots: torch.Tensor | None = None  # where this pass's new tokens go
        self._blocks: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.length

    @property
    def table(self) -> BlockTable | None:
        return self.cache.manager.tables.get(self.seq_id)

    def write(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store the new tokens' keys and values; return the sequence's so far.

        Raises OutOfBlocks, with nothing changed, if there aren't enough free
        blocks for the new tokens.
        """
        n = k.shape[0]
        if layer == 0 or self._slots is None:
            self.reserve(n)
        elif self._slots.numel() != n:
            raise ValueError(f"layer {layer} wrote {n} tokens, layer 0 wrote {self._slots.numel()}")
        keys, values = self.cache.keys[layer], self.cache.values[layer]
        keys[self._slots] = k
        values[self._slots] = v
        total, size = self.length + n, self.cache.block_size
        return (
            gather_blocks(keys, self._blocks, total, size),
            gather_blocks(values, self._blocks, total, size),
        )

    def reserve(self, n: int, tokens: list[int] | None = None) -> None:
        """Take slots for the next ``n`` tokens, undoing any pass that never advanced.

        ``tokens`` are their ids, which prefix caching needs; without them
        this sequence's blocks are never cached. A shared, partly filled last
        block is copied first (copy-on-write). Raises OutOfBlocks, with
        nothing changed, if there aren't enough free blocks.
        """
        self._rollback()
        if self.length + n > self.capacity:
            raise ValueError(f"sequence would be {self.length + n} tokens, max {self.capacity}")
        slots, copies = self.cache.manager.append_cow(self.seq_id, n, tokens)
        self.cache.copy_blocks(copies)
        device = self.cache.keys.device
        self._slots = torch.tensor(slots, dtype=torch.long, device=device)
        self._blocks = torch.tensor(self.table.blocks, dtype=torch.long, device=device)

    def advance(self, new_tokens: int) -> None:
        """Count the tokens the last pass wrote as stored."""
        pending = 0 if self._slots is None else self._slots.numel()
        if new_tokens != pending:
            raise ValueError(f"can't advance by {new_tokens}; the last pass wrote {pending}")
        self.length += new_tokens
        self._slots = self._blocks = None
        self.cache.manager.commit(self.seq_id, self.length)

    def _rollback(self) -> None:
        """Undo a pass that wrote but never advanced."""
        table = self.table
        if table is not None and table.num_tokens > self.length:
            self.cache.manager.truncate(self.seq_id, self.length)
        self._slots = self._blocks = None
