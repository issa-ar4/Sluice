"""The paged KV cache: block-table reads, and a forward pass that matches the contiguous cache."""

import pytest
import torch
from conftest import TINY_CONFIG

from sluice.kvcache import OutOfBlocks, PagedKVCache, gather_blocks
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama

CFG = ModelConfig.from_dict(TINY_CONFIG)
PROMPT = [1, 17, 5, 42, 9, 63, 0, 8, 8, 30, 2, 11, 4, 4, 19]
DECODE = [7, 21, 3, 50, 6, 6, 12, 33, 1, 2, 40]


def test_gather_reads_blocks_in_table_order():
    # 4 blocks of 3 rows; row r holds the value r.
    store = torch.arange(12, dtype=torch.float32).view(12, 1, 1)
    got = gather_blocks(store, torch.tensor([2, 0, 3]), 7, block_size=3)
    assert got.flatten().tolist() == [6, 7, 8, 0, 1, 2, 9]
    with pytest.raises(ValueError):
        gather_blocks(store, torch.tensor([2]), 4, block_size=3)


def test_truncate_gives_back_whole_blocks():
    cache = PagedKVCache(CFG, num_blocks=8, block_size=4)
    cache.manager.append(0, 10)  # 3 blocks
    table = cache.manager.tables[0]
    table.truncate(5, cache.manager.allocator)
    assert table.num_tokens == 5 and len(table.blocks) == 2
    assert cache.num_free_blocks == 6
    with pytest.raises(ValueError):
        table.truncate(6, cache.manager.allocator)


def contiguous_logits(model: Llama, chunks: list[list[int]]) -> list[torch.Tensor]:
    cache = model.new_cache()
    return [model(torch.tensor(c), cache) for c in chunks]


def chunks_of(prompt: list[int], decode: list[int]) -> list[list[int]]:
    return [prompt] + [[t] for t in decode]


@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_paged_matches_contiguous(tiny_checkpoint, block_size):
    model = Llama.from_pretrained(tiny_checkpoint)
    chunks = chunks_of(PROMPT, DECODE)
    want = contiguous_logits(model, chunks)
    cache = model.new_paged_cache(num_blocks=64, block_size=block_size)
    seq = cache.sequence(0)
    for c, w in zip(chunks, want, strict=True):
        torch.testing.assert_close(model(torch.tensor(c), seq), w)
    assert len(seq) == len(PROMPT) + len(DECODE)


def test_interleaved_sequences_get_scattered_blocks_and_same_logits(tiny_checkpoint):
    # Two sequences decode in turn, so their blocks alternate in the storage
    # tensor. Each must still see only its own tokens, in order.
    model = Llama.from_pretrained(tiny_checkpoint)
    a_chunks = chunks_of(PROMPT[:6], DECODE)
    b_chunks = chunks_of(PROMPT[6:], DECODE[::-1])
    want_a, want_b = contiguous_logits(model, a_chunks), contiguous_logits(model, b_chunks)

    cache = model.new_paged_cache(num_blocks=32, block_size=2)
    a, b = cache.sequence(1), cache.sequence(2)
    for ca, cb, wa, wb in zip(a_chunks, b_chunks, want_a, want_b, strict=True):
        torch.testing.assert_close(model(torch.tensor(ca), a), wa)
        torch.testing.assert_close(model(torch.tensor(cb), b), wb)
    blocks_a, blocks_b = cache.manager.tables[1].blocks, cache.manager.tables[2].blocks
    assert not set(blocks_a) & set(blocks_b)
    assert blocks_a != list(range(blocks_a[0], blocks_a[0] + len(blocks_a))), (
        "blocks never interleaved"
    )


def test_out_of_blocks_changes_nothing_and_retry_works(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    want = contiguous_logits(model, chunks_of(PROMPT, DECODE[:2]))
    cache = model.new_paged_cache(num_blocks=4, block_size=4)
    hog, seq = cache.sequence(9), cache.sequence(0)
    model(torch.tensor([3, 3, 3, 3, 3]), hog)  # takes 2 of the 4 blocks
    with pytest.raises(OutOfBlocks):
        model(torch.tensor(PROMPT), seq)  # needs 4
    assert len(seq) == 0 and cache.num_free_blocks == 2

    cache.free(9)
    assert cache.num_free_blocks == 4
    got = [model(torch.tensor(c), seq) for c in chunks_of(PROMPT, DECODE[:1])]
    for g, w in zip(got, want, strict=False):
        torch.testing.assert_close(g, w)


def test_a_pass_that_never_advanced_is_rolled_back(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    want = contiguous_logits(model, [PROMPT[:5], PROMPT[5:7]])
    cache = model.new_paged_cache(num_blocks=16, block_size=4)
    seq = cache.sequence(0)
    model(torch.tensor(PROMPT[:5]), seq)
    # A pass that dies after writing layer 0: slots and a new block are taken.
    k = torch.zeros(6, CFG.num_kv_heads, CFG.head_dim)
    seq.write(0, k, k)
    assert cache.manager.tables[0].num_tokens == 11 and cache.num_free_blocks == 13
    # The next pass starts from the 5 tokens that were really stored.
    torch.testing.assert_close(model(torch.tensor(PROMPT[5:7]), seq), want[1])
    assert len(seq) == 7 and cache.num_free_blocks == 14


def test_writes_must_agree_within_a_pass(tiny_checkpoint):
    cache = PagedKVCache(CFG, num_blocks=8, block_size=4)
    seq = cache.sequence(0)
    k = torch.zeros(3, CFG.num_kv_heads, CFG.head_dim)
    seq.write(0, k, k)
    with pytest.raises(ValueError):
        seq.write(1, k[:2], k[:2])
    with pytest.raises(ValueError):
        seq.advance(2)
    seq.advance(3)
    assert len(seq) == 3


def test_cache_follows_weights_dtype(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint, dtype=torch.bfloat16)
    cache = model.new_paged_cache(num_blocks=4)
    assert cache.keys.dtype == torch.bfloat16 and cache.block_size == 16
    model(torch.tensor(PROMPT[:3]), cache.sequence(0))
