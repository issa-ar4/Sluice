"""Fixed-size KV cache blocks: the allocator and per-sequence block tables.

The contiguous cache reserves room for a sequence's longest possible reply up
front. Most replies stop far short of that, so most of the memory sits empty,
and it can't be lent to anyone else. A paged cache works like virtual memory
instead: GPU memory is cut into blocks of ``BLOCK_SIZE`` token slots, and a
sequence takes one more block only when its last block is full. A sequence's
block table lists its blocks in order, so token ``i`` lives in block
``table[i // BLOCK_SIZE]`` at offset ``i % BLOCK_SIZE``. The most a sequence
can waste is one partly filled block.

Blocks carry reference counts so that two sequences can share one, for
example a prompt prefix that several requests have in common. A shared block
is returned to the free list only when the last sequence using it lets go.

This module only does the bookkeeping. The tensors that hold the keys and
values, and the reads through a block table, are in :mod:`sluice.kvcache.paged`.
"""

from __future__ import annotations

from collections.abc import Iterator

from sluice.model.config import ModelConfig

BLOCK_SIZE = 16


class OutOfBlocks(RuntimeError):
    """Raised when an allocation needs more free blocks than there are."""


def blocks_for(tokens: int, block_size: int = BLOCK_SIZE) -> int:
    """How many blocks hold ``tokens`` tokens."""
    return -(-tokens // block_size)


def blocks_that_fit(
    cfg: ModelConfig, memory_bytes: int, dtype: str = "float16", block_size: int = BLOCK_SIZE
) -> int:
    """How many blocks fit in ``memory_bytes`` of KV cache memory."""
    per_block = cfg.kv_bytes_per_token(dtype) * block_size
    return memory_bytes // per_block


class BlockAllocator:
    """Hands out block ids from a free list and counts their owners.

    The free list is a stack, so a block that was just freed is reused first;
    its memory is the likeliest to still be in cache.
    """

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.num_blocks = num_blocks
        # Reversed so blocks come out 0, 1, 2… at first, which keeps tests
        # and early debugging readable.
        self._free = list(range(num_blocks - 1, -1, -1))
        self._refs = [0] * num_blocks

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def can_allocate(self, n: int) -> bool:
        return n <= len(self._free)

    def allocate(self, n: int = 1) -> list[int]:
        """``n`` fresh blocks, each with one owner. All or nothing."""
        if n < 0:
            raise ValueError(f"can't allocate {n} blocks")
        if n > len(self._free):
            raise OutOfBlocks(f"need {n} blocks, {len(self._free)} free")
        out = [self._free.pop() for _ in range(n)]
        for b in out:
            self._refs[b] = 1
        return out

    def share(self, block: int) -> None:
        """Add an owner to a block that is already in use."""
        self._check(block)
        self._refs[block] += 1

    def free(self, block: int) -> None:
        """Drop one owner; the block goes back on the free list at zero."""
        self._check(block)
        self._refs[block] -= 1
        if self._refs[block] == 0:
            self._free.append(block)

    def refcount(self, block: int) -> int:
        if not 0 <= block < self.num_blocks:
            raise ValueError(f"no block {block}")
        return self._refs[block]

    def _check(self, block: int) -> None:
        if not 0 <= block < self.num_blocks:
            raise ValueError(f"no block {block}")
        if self._refs[block] == 0:
            raise ValueError(f"block {block} is not in use (freed twice?)")


class BlockTable:
    """The blocks holding one sequence's tokens, in order."""

    def __init__(self, block_size: int = BLOCK_SIZE) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.block_size = block_size
        self.blocks: list[int] = []
        self.num_tokens = 0

    @property
    def capacity(self) -> int:
        """Token slots in the blocks already held."""
        return len(self.blocks) * self.block_size

    def blocks_needed(self, n: int) -> int:
        """Extra blocks that appending ``n`` tokens would take."""
        return max(0, blocks_for(self.num_tokens + n, self.block_size) - len(self.blocks))

    def append(self, n: int, allocator: BlockAllocator) -> list[int]:
        """Make room for ``n`` more tokens and return their slots.

        A slot is ``block * block_size + offset``, the token's row in a cache
        tensor laid out as ``[num_blocks * block_size, ...]``. If there aren't
        enough free blocks, raises OutOfBlocks and changes nothing, so the
        scheduler can preempt someone and try again.
        """
        if n < 0:
            raise ValueError(f"can't append {n} tokens")
        self.blocks += allocator.allocate(self.blocks_needed(n))
        start = self.num_tokens
        self.num_tokens += n
        return [self.slot(i) for i in range(start, start + n)]

    def slot(self, i: int) -> int:
        """Where token ``i`` of the sequence lives."""
        if not 0 <= i < self.num_tokens:
            raise IndexError(f"token {i} of a {self.num_tokens}-token sequence")
        return self.blocks[i // self.block_size] * self.block_size + i % self.block_size

    def slots(self) -> list[int]:
        """Every token's slot, in order."""
        return [self.slot(i) for i in range(self.num_tokens)]

    def fork(self, allocator: BlockAllocator) -> BlockTable:
        """A second table over the same blocks, for a sequence that shares
        this one's tokens so far. Each block gains an owner; whichever
        sequence writes into a shared block first will need its own copy,
        which copy-on-write handles in milestone 5."""
        child = BlockTable(self.block_size)
        for b in self.blocks:
            allocator.share(b)
        child.blocks = list(self.blocks)
        child.num_tokens = self.num_tokens
        return child

    def truncate(self, n: int, allocator: BlockAllocator) -> None:
        """Keep only the first ``n`` tokens, giving back blocks no longer needed."""
        if not 0 <= n <= self.num_tokens:
            raise ValueError(f"can't truncate a {self.num_tokens}-token sequence to {n}")
        keep = blocks_for(n, self.block_size)
        for b in reversed(self.blocks[keep:]):
            allocator.free(b)
        self.blocks = self.blocks[:keep]
        self.num_tokens = n

    def free(self, allocator: BlockAllocator) -> None:
        """Give every block back and empty the table."""
        for b in reversed(self.blocks):
            allocator.free(b)
        self.blocks = []
        self.num_tokens = 0

    def __iter__(self) -> Iterator[int]:
        return iter(self.blocks)


class BlockManager:
    """The allocator plus a block table for each running sequence."""

    def __init__(self, num_blocks: int, block_size: int = BLOCK_SIZE) -> None:
        self.allocator = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.tables: dict[int, BlockTable] = {}

    def can_append(self, seq_id: int, n: int) -> bool:
        table = self.tables.get(seq_id) or BlockTable(self.block_size)
        return self.allocator.can_allocate(table.blocks_needed(n))

    def append(self, seq_id: int, n: int) -> list[int]:
        """Slots for ``n`` more tokens of ``seq_id``, starting a table if new."""
        table = self.tables.get(seq_id)
        new = table is None
        if new:
            table = BlockTable(self.block_size)
        slots = table.append(n, self.allocator)
        if new:
            self.tables[seq_id] = table
        return slots

    def fork(self, parent: int, child: int) -> None:
        if child in self.tables:
            raise ValueError(f"sequence {child} already has a table")
        self.tables[child] = self.tables[parent].fork(self.allocator)

    def free(self, seq_id: int) -> None:
        self.tables.pop(seq_id).free(self.allocator)

    def utilization(self) -> float:
        """Share of slots in used blocks that hold a token. Shared blocks
        count once."""
        used = self.allocator.num_used
        if used == 0:
            return 1.0
        filled: dict[int, int] = {}
        for table in self.tables.values():
            for i, b in enumerate(table.blocks):
                held = min(self.block_size, table.num_tokens - i * self.block_size)
                filled[b] = max(filled.get(b, 0), held)
        return sum(filled.values()) / (used * self.block_size)
