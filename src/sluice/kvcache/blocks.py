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

Prefix caching keeps full blocks findable by their contents. A full block's
key is a hash of the key of the block before it and its own token ids, so
two prompts that agree on their first 64 tokens map their first four blocks
to the same keys. A new sequence looks its prompt up block by block and
shares every block it finds, skipping the prefill for those tokens. A cached
block that nobody holds any more isn't freed at once: it waits in an
eviction list, oldest first, and is only reused when the free list is empty,
so a prefix that comes back soon is still there.

Copy-on-write keeps sharing safe. Only full blocks are cached, and a full
block is never written again, but a forked sequence can share a partly
filled last block. Before a sequence writes into a block someone else also
holds, it gets a private copy of that block, and the caller copies the
cached keys and values across.

This module only does the bookkeeping. The tensors that hold the keys and
values, and the reads through a block table, are in :mod:`sluice.kvcache.paged`.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence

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

    A block registered under a prefix key goes to the eviction list instead
    of the free list when its last owner lets go. It still counts as free,
    since it can be taken at any time: :meth:`allocate` uses the free list
    first, then evicts the block that has waited longest, forgetting its key.
    """

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self.num_blocks = num_blocks
        # Reversed so blocks come out 0, 1, 2… at first, which keeps tests
        # and early debugging readable.
        self._free = list(range(num_blocks - 1, -1, -1))
        self._refs = [0] * num_blocks
        self._key_of: dict[int, int] = {}  # block -> its prefix key
        self._block_of: dict[int, int] = {}  # prefix key -> block
        self._evictable: OrderedDict[int, None] = OrderedDict()  # unowned cached blocks
        self.evictions = 0

    @property
    def num_free(self) -> int:
        """Blocks that can be handed out: free, or cached and unowned."""
        return len(self._free) + len(self._evictable)

    @property
    def num_used(self) -> int:
        return self.num_blocks - self.num_free

    def can_allocate(self, n: int) -> bool:
        return n <= self.num_free

    def allocate(self, n: int = 1) -> list[int]:
        """``n`` fresh blocks, each with one owner. All or nothing."""
        if n < 0:
            raise ValueError(f"can't allocate {n} blocks")
        if n > self.num_free:
            raise OutOfBlocks(f"need {n} blocks, {self.num_free} free")
        out = []
        for _ in range(n):
            if self._free:
                b = self._free.pop()
            else:
                b, _ = self._evictable.popitem(last=False)
                self.unregister(b)
                self.evictions += 1
            self._refs[b] = 1
            out.append(b)
        return out

    # Prefix keys ---------------------------------------------------------

    def register(self, block: int, key: int) -> None:
        """Make a full, written block findable under ``key``. If another block
        already holds that content, the first one stays the cached copy."""
        self._check(block)
        if key in self._block_of or block in self._key_of:
            return
        self._block_of[key] = block
        self._key_of[block] = key

    def unregister(self, block: int) -> None:
        key = self._key_of.pop(block, None)
        if key is not None:
            del self._block_of[key]

    def lookup(self, key: int) -> int | None:
        """The cached block holding ``key``'s content, owned or not."""
        return self._block_of.get(key)

    def is_cached(self, block: int) -> bool:
        return block in self._key_of

    def take(self, block: int) -> None:
        """Add an owner to a cached block, bringing it back if it was
        waiting to be evicted."""
        if self._refs[block] == 0:
            if block not in self._evictable:
                raise ValueError(f"block {block} is neither in use nor cached")
            del self._evictable[block]
        self._refs[block] += 1

    def share(self, block: int) -> None:
        """Add an owner to a block that is already in use."""
        self._check(block)
        self._refs[block] += 1

    def free(self, block: int) -> None:
        """Drop one owner; the block goes back on the free list at zero."""
        self._check(block)
        self._refs[block] -= 1
        if self._refs[block] == 0:
            if block in self._key_of:
                self._evictable[block] = None  # newest at the end
            else:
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

    def blocks_needed(self, n: int, allocator: BlockAllocator | None = None) -> int:
        """Extra blocks that appending ``n`` tokens would take, counting the
        private copy of a shared last block if ``allocator`` is given."""
        more = max(0, blocks_for(self.num_tokens + n, self.block_size) - len(self.blocks))
        if allocator is not None and n > 0 and self._shared_tail(allocator):
            more += 1
        return more

    def _shared_tail(self, allocator: BlockAllocator) -> bool:
        """Whether the next token would go into a block someone else holds."""
        if not self.blocks or self.num_tokens % self.block_size == 0:
            return False
        return allocator.refcount(self.blocks[-1]) > 1

    def append(self, n: int, allocator: BlockAllocator) -> list[int]:
        """Make room for ``n`` more tokens and return their slots.

        A slot is ``block * block_size + offset``, the token's row in a cache
        tensor laid out as ``[num_blocks * block_size, ...]``. If there aren't
        enough free blocks, raises OutOfBlocks and changes nothing, so the
        scheduler can preempt someone and try again.
        """
        return self.append_cow(n, allocator)[0]

    def append_cow(
        self, n: int, allocator: BlockAllocator
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """:meth:`append`, also returning the copies the caller must make.

        If the last block is partly filled and shared, the new tokens can't
        go into it without changing it for its other owners. This sequence
        takes a fresh block instead and drops its hold on the shared one,
        and ``(source, destination)`` asks the caller to copy the cached
        keys and values across before anything reads them.
        """
        if n < 0:
            raise ValueError(f"can't append {n} tokens")
        copies: list[tuple[int, int]] = []
        cow = n > 0 and self._shared_tail(allocator)
        fresh = allocator.allocate(self.blocks_needed(n) + (1 if cow else 0))
        if cow:
            src, dst = self.blocks[-1], fresh.pop(0)
            allocator.free(src)
            self.blocks[-1] = dst
            copies.append((src, dst))
        self.blocks += fresh
        start = self.num_tokens
        self.num_tokens += n
        return [self.slot(i) for i in range(start, start + n)], copies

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
        which :meth:`append_cow` handles."""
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


def block_key(parent: int, tokens: Sequence[int]) -> int:
    """The prefix key of a full block: its tokens and everything before them.

    Chaining through the parent's key means equal keys need equal prefixes
    all the way back, not just one equal block. Python's hash of a tuple of
    ints is the same in every run, so keys are stable across restarts too.
    """
    return hash((parent, tuple(tokens)))


ROOT_KEY = 0


def prefix_keys(tokens: Sequence[int], block_size: int) -> list[int]:
    """The key of every full block of ``tokens``, in order."""
    keys, parent = [], ROOT_KEY
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = block_key(parent, tokens[start : start + block_size])
        keys.append(parent)
    return keys


class BlockManager:
    """The allocator plus a block table for each running sequence.

    With ``prefix_caching`` on, each table also remembers its token ids, and
    every block that fills up is registered under its prefix key once its
    keys and values are written (:meth:`commit`), for later sequences to
    find with :meth:`cached_prefix`.
    """

    def __init__(
        self, num_blocks: int, block_size: int = BLOCK_SIZE, prefix_caching: bool = False
    ) -> None:
        self.allocator = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.tables: dict[int, BlockTable] = {}
        # Token ids and registered prefix keys per sequence; a sequence whose
        # token ids aren't all known gets None and is never cached.
        self._tokens: dict[int, list[int] | None] = {}
        self._keys: dict[int, list[int]] = {}

    def can_append(self, seq_id: int, n: int) -> bool:
        table = self.tables.get(seq_id) or BlockTable(self.block_size)
        return self.allocator.can_allocate(table.blocks_needed(n, self.allocator))

    def append(self, seq_id: int, n: int, tokens: Sequence[int] | None = None) -> list[int]:
        """Slots for ``n`` more tokens of ``seq_id``, starting a table if new."""
        return self.append_cow(seq_id, n, tokens)[0]

    def append_cow(
        self, seq_id: int, n: int, tokens: Sequence[int] | None = None
    ) -> tuple[list[int], list[tuple[int, int]]]:
        """:meth:`append`, plus the block copies copy-on-write needs. ``tokens``
        are the new tokens' ids, which prefix caching needs to register the
        blocks they fill."""
        if tokens is not None and len(tokens) != n:
            raise ValueError(f"{len(tokens)} token ids for {n} tokens")
        table = self.tables.get(seq_id)
        new = table is None
        if new:
            table = BlockTable(self.block_size)
        slots, copies = table.append_cow(n, self.allocator)
        if new:
            self.tables[seq_id] = table
            self._tokens[seq_id] = []
            self._keys[seq_id] = []
        known = self._tokens[seq_id]
        if known is not None:
            if tokens is None:
                self._tokens[seq_id] = None
            else:
                known.extend(int(t) for t in tokens)
        return slots, copies

    def truncate(self, seq_id: int, n: int) -> None:
        """Keep the first ``n`` tokens of a sequence, as after a failed pass."""
        self.tables[seq_id].truncate(n, self.allocator)
        known = self._tokens.get(seq_id)
        if known is not None:
            del known[n:]
        keys = self._keys.get(seq_id)
        if keys is not None:
            del keys[n // self.block_size :]

    def commit(self, seq_id: int, num_tokens: int) -> None:
        """The first ``num_tokens`` tokens of ``seq_id`` now hold their keys and
        values; register any block they fill."""
        if not self.prefix_caching:
            return
        known = self._tokens.get(seq_id)
        if known is None:
            return
        table, keys = self.tables[seq_id], self._keys[seq_id]
        parent = keys[-1] if keys else ROOT_KEY
        for b in range(len(keys), num_tokens // self.block_size):
            parent = block_key(parent, known[b * self.block_size : (b + 1) * self.block_size])
            keys.append(parent)
            self.allocator.register(table.blocks[b], parent)

    def cached_prefix(self, tokens: Sequence[int]) -> list[int]:
        """The cached blocks holding the longest run of ``tokens``' full blocks.

        The last token is never covered: a sequence has to run at least one
        token through the model to get logits to sample from.
        """
        if not self.prefix_caching:
            return []
        out = []
        for key in prefix_keys(tokens[: len(tokens) - 1], self.block_size):
            block = self.allocator.lookup(key)
            if block is None:
                break
            out.append(block)
        return out

    def attach_prefix(self, seq_id: int, tokens: Sequence[int], blocks: Sequence[int]) -> int:
        """Start ``seq_id``'s table on cached blocks found by :meth:`cached_prefix`
        for the same tokens, and return how many tokens they hold."""
        if seq_id in self.tables:
            raise ValueError(f"sequence {seq_id} already has a table")
        table = BlockTable(self.block_size)
        for b in blocks:
            self.allocator.take(b)
        table.blocks = list(blocks)
        table.num_tokens = len(blocks) * self.block_size
        self.tables[seq_id] = table
        self._tokens[seq_id] = [int(t) for t in tokens[: table.num_tokens]]
        self._keys[seq_id] = prefix_keys(self._tokens[seq_id], self.block_size)
        return table.num_tokens

    def fork(self, parent: int, child: int) -> None:
        if child in self.tables:
            raise ValueError(f"sequence {child} already has a table")
        self.tables[child] = self.tables[parent].fork(self.allocator)
        known = self._tokens.get(parent)
        self._tokens[child] = None if known is None else list(known)
        self._keys[child] = list(self._keys.get(parent, []))

    def free(self, seq_id: int) -> None:
        self.tables.pop(seq_id).free(self.allocator)
        self._tokens.pop(seq_id, None)
        self._keys.pop(seq_id, None)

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
