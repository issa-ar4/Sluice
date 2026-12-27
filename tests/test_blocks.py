"""The block allocator, block tables and block manager."""

import random

import pytest
from conftest import TINY_CONFIG

from sluice.kvcache import (
    BLOCK_SIZE,
    BlockAllocator,
    BlockManager,
    BlockTable,
    OutOfBlocks,
    blocks_for,
    blocks_that_fit,
)
from sluice.model.config import ModelConfig

# --- Allocator ---


def test_allocates_in_order_then_reuses_the_last_freed():
    a = BlockAllocator(4)
    assert a.allocate(3) == [0, 1, 2]
    a.free(1)
    assert a.allocate() == [1]  # the block just freed comes back first
    assert (a.num_used, a.num_free) == (3, 1)


def test_allocation_is_all_or_nothing():
    a = BlockAllocator(3)
    a.allocate(2)
    with pytest.raises(OutOfBlocks):
        a.allocate(2)
    assert a.num_free == 1  # nothing was taken
    assert a.can_allocate(1) and not a.can_allocate(2)


def test_refcounts():
    a = BlockAllocator(2)
    (b,) = a.allocate()
    a.share(b)
    assert a.refcount(b) == 2
    a.free(b)
    assert a.refcount(b) == 1 and a.num_free == 1  # still held by one owner
    a.free(b)
    assert a.refcount(b) == 0 and a.num_free == 2


def test_double_free_and_bad_ids_are_caught():
    a = BlockAllocator(2)
    (b,) = a.allocate()
    a.free(b)
    with pytest.raises(ValueError, match="freed twice"):
        a.free(b)
    with pytest.raises(ValueError):
        a.share(b)
    for bad in (-1, 2):
        with pytest.raises(ValueError):
            a.free(bad)
    with pytest.raises(ValueError):
        BlockAllocator(0)
    with pytest.raises(ValueError):
        a.allocate(-1)


# --- Block tables ---


def test_slots_follow_the_block_table():
    a = BlockAllocator(10)
    a.allocate(2)  # take blocks 0 and 1 so the table's blocks aren't trivial
    t = BlockTable(block_size=4)
    assert t.append(5, a) == [8, 9, 10, 11, 12]  # block 2 (slots 8-11), block 3 (12)
    assert t.blocks == [2, 3] and t.num_tokens == 5 and t.capacity == 8
    assert t.append(3, a) == [13, 14, 15]  # fills block 3, no new block
    assert t.blocks == [2, 3]
    assert t.append(1, a) == [16]  # block 4
    assert t.slot(0) == 8 and t.slot(8) == 16
    assert t.slots() == list(range(8, 17))
    with pytest.raises(IndexError):
        t.slot(9)


def test_blocks_needed():
    t = BlockTable(block_size=4)
    assert t.blocks_needed(0) == 0
    assert t.blocks_needed(4) == 1
    assert t.blocks_needed(5) == 2
    t.append(3, BlockAllocator(4))
    assert t.blocks_needed(1) == 0 and t.blocks_needed(2) == 1


def test_append_that_does_not_fit_changes_nothing():
    a = BlockAllocator(2)
    t = BlockTable(block_size=4)
    t.append(6, a)
    with pytest.raises(OutOfBlocks):
        t.append(3, a)  # needs a third block
    assert (t.num_tokens, t.blocks, a.num_free) == (6, [0, 1], 0)
    assert t.append(2, a) == [6, 7]  # what still fits works


def test_free_returns_every_block():
    a = BlockAllocator(8)
    t = BlockTable(block_size=4)
    t.append(13, a)
    t.free(a)
    assert a.num_free == 8 and t.num_tokens == 0 and t.blocks == []


def test_fork_shares_blocks_until_both_let_go():
    a = BlockAllocator(4)
    parent = BlockTable(block_size=4)
    parent.append(6, a)
    child = parent.fork(a)
    assert child.blocks == parent.blocks and child.num_tokens == 6
    assert all(a.refcount(b) == 2 for b in parent.blocks)
    # Block 1 is half full and shared, so the child's next tokens can't go
    # into it: the child copies it (copy-on-write) and then grows.
    assert parent.blocks_needed(4, a) == 2  # its own copy of block 1, then one more
    slots, copies = child.append_cow(4, a)
    assert copies == [(1, 2)]
    assert child.blocks == [0, 2, 3] and parent.blocks == [0, 1]
    assert [a.refcount(b) for b in range(4)] == [2, 1, 1, 1]
    assert slots == [2 * 4 + 2, 2 * 4 + 3, 3 * 4, 3 * 4 + 1]
    parent.free(a)
    assert a.num_used == 3  # the child still holds block 0 and its own two
    child.free(a)
    assert a.num_free == 4


def test_helpers():
    assert [blocks_for(n, 16) for n in (0, 1, 16, 17, 32)] == [0, 1, 1, 2, 2]
    cfg = ModelConfig.from_dict(TINY_CONFIG)
    per_block = cfg.kv_bytes_per_token("float16") * BLOCK_SIZE
    assert blocks_that_fit(cfg, per_block * 10 + per_block - 1) == 10


# --- Manager ---


def test_manager_tracks_sequences():
    m = BlockManager(num_blocks=6, block_size=4)
    assert m.append(1, 5) == [0, 1, 2, 3, 4]
    assert m.append(2, 3) == [8, 9, 10]
    assert m.append(1, 1) == [5]
    assert m.can_append(2, 1) and m.can_append(3, 12) and not m.can_append(3, 13)
    m.fork(1, 3)
    assert m.tables[3].slots() == m.tables[1].slots()
    with pytest.raises(ValueError):
        m.fork(1, 3)
    for s in (1, 2, 3):
        m.free(s)
    assert m.allocator.num_free == 6 and m.tables == {}


def test_failed_append_for_a_new_sequence_leaves_no_table():
    m = BlockManager(num_blocks=1, block_size=4)
    with pytest.raises(OutOfBlocks):
        m.append(7, 5)
    assert 7 not in m.tables


def test_utilization():
    m = BlockManager(num_blocks=8, block_size=4)
    assert m.utilization() == 1.0
    m.append(1, 5)  # 2 blocks, 5 of 8 slots
    m.append(2, 4)  # 1 block, full
    assert m.utilization() == pytest.approx(9 / 12)
    m.fork(1, 3)  # shared blocks count once
    assert m.utilization() == pytest.approx(9 / 12)


# --- Under a random workload ---


def check_invariants(m: BlockManager) -> None:
    a = m.allocator
    owners: dict[int, int] = {}
    for table in m.tables.values():
        assert len(table.blocks) == blocks_for(table.num_tokens, table.block_size)
        for b in table.blocks:
            owners[b] = owners.get(b, 0) + 1
    for b in range(a.num_blocks):
        assert a.refcount(b) == owners.get(b, 0), f"block {b}"
    free = set(a._free)
    assert len(free) == a.num_free  # no block on the free list twice
    assert free == {b for b in range(a.num_blocks) if b not in owners}


def test_random_workload_never_leaks_or_double_books():
    rng = random.Random(0)
    m = BlockManager(num_blocks=64, block_size=BLOCK_SIZE)
    next_id = 0
    for _ in range(3000):
        action = rng.random()
        live = list(m.tables)
        if action < 0.35 or not live:
            n = rng.randint(1, 120)
            if m.can_append(next_id, n):
                m.append(next_id, n)
            else:
                with pytest.raises(OutOfBlocks):
                    m.append(next_id, n)
            next_id += 1
        elif action < 0.75:
            seq = rng.choice(live)
            n = rng.randint(1, 20)
            try:
                m.append(seq, n)
            except OutOfBlocks:
                assert not m.can_append(seq, n)
        elif action < 0.85:
            m.fork(rng.choice(live), next_id)
            next_id += 1
        else:
            m.free(rng.choice(live))
        check_invariants(m)
    for seq in list(m.tables):
        m.free(seq)
    assert m.allocator.num_free == 64


def test_waste_is_less_than_one_block_per_sequence():
    """The point of paging: a sequence wastes at most block_size - 1 slots,
    where a contiguous cache sized for the longest reply wastes the rest."""
    rng = random.Random(1)
    m = BlockManager(num_blocks=16384)
    max_len = 2048
    lengths = [rng.randint(1, max_len) for _ in range(100)]
    for seq, n in enumerate(lengths):
        m.append(seq, n)
    used_slots = m.allocator.num_used * BLOCK_SIZE
    assert used_slots - sum(lengths) < len(lengths) * BLOCK_SIZE
    contiguous_slots = len(lengths) * max_len
    assert used_slots < 0.6 * contiguous_slots
