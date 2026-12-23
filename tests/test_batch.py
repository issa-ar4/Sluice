"""Batched forward passes over sequences of different lengths, and fragmentation."""

import random

import pytest
import torch
from conftest import TINY_CONFIG

from sluice.kvcache import OutOfBlocks, blocks_for
from sluice.model.attention import batched_paged_attention, causal_attention
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama

CFG = ModelConfig.from_dict(TINY_CONFIG)
TOL = {"atol": 1e-4, "rtol": 1e-4}


def tokens(n: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, CFG.vocab_size, (n,), generator=g).tolist()


def test_batched_attention_matches_one_sequence_at_a_time():
    g = torch.Generator().manual_seed(0)
    heads, kv_heads, dim, bs = 4, 2, 8, 4
    store_k = torch.randn(32 * bs, kv_heads, dim, generator=g)
    store_v = torch.randn(32 * bs, kv_heads, dim, generator=g)
    # (new tokens, total length): a decode, a whole prefill, a partial prefill.
    shapes = [(1, 13), (9, 9), (3, 6)]
    perm = torch.randperm(32, generator=g)
    tables, used = [], 0
    for _, kv in shapes:
        need = blocks_for(kv, bs)
        tables.append(perm[used : used + need].tolist())
        used += need
    width = max(len(t) for t in tables)
    block_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables])
    q_lens = torch.tensor([q for q, _ in shapes])
    kv_lens = torch.tensor([kv for _, kv in shapes])
    q = torch.randn(int(q_lens.sum()), heads, dim, generator=g)

    got = batched_paged_attention(q, store_k, store_v, block_tables, q_lens, kv_lens, bs)
    start = 0
    for (n, kv), table in zip(shapes, tables, strict=True):
        rows = torch.cat([torch.arange(b * bs, b * bs + bs) for b in table])[:kv]
        want = causal_attention(q[start : start + n], store_k[rows], store_v[rows])
        torch.testing.assert_close(got[start : start + n], want, **TOL)
        start += n


def test_batched_attention_checks_its_inputs():
    k = torch.zeros(8, 1, 4)
    with pytest.raises(ValueError):  # three query heads can't share... two kv heads
        batched_paged_attention(
            torch.zeros(1, 3, 4), torch.zeros(8, 2, 4), torch.zeros(8, 2, 4),
            torch.tensor([[0]]), torch.tensor([1]), torch.tensor([1]), 4,
        )  # fmt: skip
    with pytest.raises(ValueError):  # more new tokens than the sequence holds
        batched_paged_attention(
            torch.zeros(2, 1, 4), k, k, torch.tensor([[0]]), torch.tensor([2]), torch.tensor([1]), 4
        )
    with pytest.raises(ValueError):  # longer than its block table
        batched_paged_attention(
            torch.zeros(1, 1, 4), k, k, torch.tensor([[0]]), torch.tensor([1]), torch.tensor([5]), 4
        )


@pytest.fixture
def model(tiny_checkpoint):
    return Llama.from_pretrained(tiny_checkpoint)


def reference(model: Llama, chunks: list[list[int]]) -> list[torch.Tensor]:
    """Logits for each chunk of one sequence, run alone through the contiguous cache."""
    cache = model.new_cache()
    return [model(torch.tensor(c), cache) for c in chunks]


def test_batch_of_prefills_and_decodes_matches_each_alone(model):
    # Three sequences whose prompts differ in length, then six decode rounds
    # in one batch each, then a round mixing a new prompt with decodes.
    prompts = [tokens(n, seed) for seed, n in enumerate([3, 17, 8])]
    decodes = [tokens(6, 10 + i) for i in range(3)]
    late = tokens(11, 99)

    cache = model.new_paged_cache(num_blocks=64, block_size=4)
    seqs = [cache.sequence(i) for i in range(3)]
    got = [[out] for out in model.forward_batch([torch.tensor(p) for p in prompts], seqs)]
    for step in range(6):
        outs = model.forward_batch([torch.tensor([d[step]]) for d in decodes], seqs)
        for g, out in zip(got, outs, strict=True):
            g.append(out)
    newcomer = cache.sequence(3)
    mixed = model.forward_batch(
        [torch.tensor(late), torch.tensor([7]), torch.tensor([8, 9])],
        [newcomer, seqs[0], seqs[2]],
    )

    for i in range(3):
        chunks = [prompts[i]] + [[t] for t in decodes[i]]
        for g, w in zip(got[i], reference(model, chunks), strict=True):
            torch.testing.assert_close(g, w, **TOL)
    torch.testing.assert_close(mixed[0], reference(model, [late])[0], **TOL)
    tail0 = reference(model, [prompts[0] + decodes[0], [7]])[1]
    tail2 = reference(model, [prompts[2] + decodes[2], [8, 9]])[1]
    torch.testing.assert_close(mixed[1], tail0, **TOL)
    torch.testing.assert_close(mixed[2], tail2, **TOL)
    assert [len(s) for s in seqs] == [3 + 6 + 1, 17 + 6, 8 + 6 + 2] and len(newcomer) == 11


def test_out_of_blocks_leaves_the_whole_batch_as_it_was(model):
    cache = model.new_paged_cache(num_blocks=6, block_size=4)
    a, b = cache.sequence(0), cache.sequence(1)
    model.forward_batch([torch.tensor(tokens(8, 1)), torch.tensor(tokens(4, 2))], [a, b])
    free = cache.num_free_blocks  # 3 used, 3 free
    with pytest.raises(OutOfBlocks):
        # a fits in its next block, b's 13 new tokens don't.
        model.forward_batch([torch.tensor([5]), torch.tensor(tokens(13, 3))], [a, b])
    assert (len(a), len(b), cache.num_free_blocks) == (8, 4, free)
    assert cache.manager.tables[0].num_tokens == 8
    model.forward_batch([torch.tensor([5]), torch.tensor([6])], [a, b])
    assert (len(a), len(b)) == (9, 5)


def test_bad_batches_are_refused(model):
    cache = model.new_paged_cache(num_blocks=8, block_size=4)
    other = model.new_paged_cache(num_blocks=8, block_size=4)
    a = cache.sequence(0)
    with pytest.raises(ValueError):
        model.forward_batch([torch.tensor([1]), torch.tensor([2])], [a, a])
    with pytest.raises(ValueError):
        model.forward_batch([torch.tensor([1]), torch.tensor([2])], [a, other.sequence(0)])
    with pytest.raises(ValueError):
        model.forward_batch([torch.tensor([], dtype=torch.long)], [a])
    assert len(a) == 0 and cache.num_free_blocks == 8, "a refused batch kept its blocks"


def test_freed_holes_are_reused_with_no_external_fragmentation(model):
    # Fill the cache with eight 2-block sequences, free every other one, and
    # start a sequence needing all eight freed blocks. They're scattered, but
    # a block table doesn't need them together, so it fits and runs right.
    cache = model.new_paged_cache(num_blocks=16, block_size=4)
    seqs = [cache.sequence(i) for i in range(8)]
    model.forward_batch([torch.tensor(tokens(8, i)) for i in range(8)], seqs)
    assert cache.num_free_blocks == 0
    for i in range(0, 8, 2):
        cache.free(i)
    long = tokens(32, 50)
    big = cache.sequence(100)
    [got] = model.forward_batch([torch.tensor(long)], [big])
    blocks = cache.manager.tables[100].blocks
    assert len(blocks) == 8 and blocks != list(range(min(blocks), min(blocks) + 8))
    torch.testing.assert_close(got, reference(model, [long])[0], **TOL)


def test_churn_keeps_waste_under_one_block_per_sequence(model):
    # Sequences of random lengths start, decode together in batches and
    # finish at random. After every step no block is lost, each sequence
    # holds exactly the blocks its length needs, and a survivor's logits
    # still match running it alone.
    rng = random.Random(4)
    bs, num_blocks = 4, 40
    cache = model.new_paged_cache(num_blocks=num_blocks, block_size=bs)
    history: dict[int, list[list[int]]] = {}
    outputs: dict[int, list[torch.Tensor]] = {}
    next_id = 0
    for step in range(30):
        live = list(history)
        batch_ids, batch_tokens = [], []
        if len(live) < 6 and cache.num_free_blocks >= 5:
            prompt = tokens(rng.randint(1, 12), 1000 + step)
            history[next_id], outputs[next_id] = [], []
            batch_ids.append(next_id)
            batch_tokens.append(prompt)
            next_id += 1
        for sid in live:
            batch_ids.append(sid)
            batch_tokens.append([rng.randrange(CFG.vocab_size)])
        try:
            outs = model.forward_batch(
                [torch.tensor(t) for t in batch_tokens], [cache.sequence(s) for s in batch_ids]
            )
        except OutOfBlocks:
            victim = rng.choice(list(history))
            cache.free(victim)
            del history[victim], outputs[victim]
            continue
        for sid, toks, out in zip(batch_ids, batch_tokens, outs, strict=True):
            history[sid].append(toks)
            outputs[sid].append(out)
        if live and rng.random() < 0.3:
            done = rng.choice(live)
            cache.free(done)
            del history[done], outputs[done]

        alloc = cache.manager.allocator
        assert alloc.num_free + alloc.num_used == num_blocks
        held = 0
        for sid in history:
            table = cache.manager.tables[sid]
            assert len(table.blocks) == blocks_for(table.num_tokens, bs)
            assert table.capacity - table.num_tokens < bs
            held += len(table.blocks)
        assert held == alloc.num_used

    survivor = max(history, key=lambda s: len(history[s]))
    want = reference(model, history[survivor])
    for g, w in zip(outputs[survivor], want, strict=True):
        torch.testing.assert_close(g, w, **TOL)


def test_paged_fits_far_more_short_sequences_than_contiguous():
    # Memory for 256 tokens, a 256-token limit per sequence, and requests
    # that actually use 10 tokens. The contiguous cache reserves the limit for
    # each; the paged one only the blocks each request fills.
    memory_tokens, limit, used, bs = 256, 256, 10, 16
    contiguous = memory_tokens // limit
    paged = (memory_tokens // bs) // blocks_for(used, bs)
    assert (contiguous, paged) == (1, 16)
