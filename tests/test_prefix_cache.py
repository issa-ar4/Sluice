"""Prefix caching and copy-on-write: block keys, the eviction list, and outputs
that don't change when prompts share cached blocks."""

import random

import pytest
import torch
from conftest import TINY_CONFIG, random_state_dict

from sluice.engine import Engine, EngineConfig
from sluice.generate import complete
from sluice.kvcache import PagedKVCache
from sluice.kvcache.blocks import BlockManager, block_key, prefix_keys
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import SamplingParams

CFG = ModelConfig.from_dict(TINY_CONFIG)


@pytest.fixture(scope="module")
def model() -> Llama:
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


def test_keys_chain_through_the_whole_prefix():
    a = prefix_keys([1, 2, 3, 4, 5, 6, 7, 8, 9], 4)
    b = prefix_keys([1, 2, 3, 4, 5, 6, 7, 0, 9], 4)
    assert len(a) == 2  # the ninth token doesn't fill a block
    assert a[0] == b[0] and a[1] != b[1]
    # The same four tokens after a different first block get another key.
    c = prefix_keys([9, 9, 9, 9, 5, 6, 7, 8], 4)
    assert c[1] != a[1] and c[1] == block_key(c[0], [5, 6, 7, 8])
    assert prefix_keys([1, 2, 3, 4, 5, 6, 7, 8, 9], 4) == a  # the same every time


def test_full_blocks_are_cached_once_written_and_found_later():
    m = BlockManager(8, block_size=4, prefix_caching=True)
    m.append(1, 10, list(range(10)))
    assert m.cached_prefix(list(range(10))) == []  # nothing committed yet
    m.commit(1, 10)
    # Two full blocks are cached; the partly filled third isn't.
    assert m.cached_prefix(list(range(20))) == m.tables[1].blocks[:2]
    # Never the last token: a 9-token prompt can use one block, an 8-token one too.
    assert len(m.cached_prefix(list(range(9)))) == 2
    assert len(m.cached_prefix(list(range(8)))) == 1
    assert m.cached_prefix([0, 1, 2, 9, 4, 5]) == []
    # A second sequence shares them.
    hit = m.cached_prefix(list(range(12)))
    assert m.attach_prefix(2, list(range(12)), hit) == 8
    assert [m.allocator.refcount(b) for b in hit] == [2, 2]
    slots = m.append(2, 4, [8, 9, 10, 11])
    assert len(m.tables[2].blocks) == 3 and slots[0] // 4 not in hit


def test_unowned_cached_blocks_wait_and_are_evicted_oldest_first():
    m = BlockManager(4, block_size=2, prefix_caching=True)
    m.append(1, 4, [1, 2, 3, 4])
    m.commit(1, 4)
    m.append(2, 2, [7, 7])
    m.commit(2, 2)
    m.free(1)
    m.free(2)
    a = m.allocator
    assert a.num_free == 4 and a.num_used == 0  # cached blocks still count as free
    # Coming back to a cached prefix revives its blocks instead of recomputing.
    hit = m.cached_prefix([1, 2, 3, 4, 5])
    assert len(hit) == 2
    m.attach_prefix(3, [1, 2, 3, 4, 5], hit)
    assert a.num_free == 2
    m.free(3)
    # The free list empties first, then the oldest cached block goes: [7, 7]
    # was let go before [1, 2, 3, 4] was given back the second time.
    got = a.allocate(2)
    assert a.evictions == 1 and m.cached_prefix([7, 7, 0]) == []
    assert len(m.cached_prefix([1, 2, 3, 4, 5])) == 2
    # A table gives its blocks back last first, so [3, 4] waited longer than
    # [1, 2] and goes next, which leaves the shorter prefix findable.
    got += a.allocate(1)
    assert a.evictions == 2 and len(m.cached_prefix([1, 2, 3, 4, 5])) == 1
    for b in got:
        a.free(b)
    assert a.num_free == 4


def test_random_workload_never_leaks_with_caching():
    rng = random.Random(3)
    m = BlockManager(40, block_size=4, prefix_caching=True)
    prefixes = [[rng.randrange(50) for _ in range(rng.randint(4, 20))] for _ in range(5)]
    live: dict[int, int] = {}
    for step in range(3000):
        if live and rng.random() < 0.4:
            sid = rng.choice(list(live))
            m.free(sid)
            del live[sid]
            continue
        prompt = rng.choice(prefixes) + [rng.randrange(50) for _ in range(rng.randint(1, 8))]
        hit = m.cached_prefix(prompt)
        cached = 0
        need = -(-len(prompt) // 4) - len(hit) + sum(1 for b in hit if m.allocator.refcount(b) == 0)
        if need > m.allocator.num_free:
            continue
        if hit:
            cached = m.attach_prefix(step, prompt, hit)
        m.append(step, len(prompt) - cached, prompt[cached:])
        m.commit(step, len(prompt))
        live[step] = len(prompt)
        # Every owned block's count matches the tables holding it.
        owners: dict[int, int] = {}
        for t in m.tables.values():
            for b in t.blocks:
                owners[b] = owners.get(b, 0) + 1
        assert all(m.allocator.refcount(b) == n for b, n in owners.items())
        assert m.allocator.num_used == len(owners)
    for sid in list(live):
        m.free(sid)
    assert m.allocator.num_used == 0 and m.allocator.num_free == 40


def test_a_cached_prefix_gives_the_same_logits_as_prefilling_it(model):
    prompt = [5, 9, 30, 7, 11, 3, 3, 60, 21, 4]
    cold = model.new_paged_cache(16, block_size=4, prefix_caching=True)
    full = model.forward_batch([torch.tensor(prompt)], [cold.sequence(1)])[0]
    cold.free(1)  # its two full blocks stay cached
    hit = cold.cached_prefix(prompt)
    assert len(hit) == 2
    assert cold.attach_prefix(2, prompt, hit) == 8
    rest = model.forward_batch([torch.tensor(prompt[8:])], [cold.sequence(2)])[0]
    torch.testing.assert_close(rest, full[8:])


def test_copy_on_write_keeps_forked_sequences_apart(model):
    cache = model.new_paged_cache(16, block_size=4)
    base = [5, 9, 30, 7, 11, 3]  # one full block and half of another
    model.forward_batch([torch.tensor(base)], [cache.sequence(1)])
    cache.manager.fork(1, 2)
    cache.sequence(2).length = len(base)
    shared = cache.manager.tables[1].blocks[1]
    # Each continues differently; the second write into the shared block
    # must not change what the first sees.
    a = model.forward_batch([torch.tensor([40, 41])], [cache.sequence(1)])[0]
    b = model.forward_batch([torch.tensor([50, 51])], [cache.sequence(2)])[0]
    assert cache.manager.tables[1].blocks[1] != cache.manager.tables[2].blocks[1]
    assert shared in (cache.manager.tables[1].blocks[1], cache.manager.tables[2].blocks[1])
    again = model.forward_batch([torch.tensor([60])], [cache.sequence(1)])[0]
    for got, tokens in ((a, base + [40, 41]), (b, base + [50, 51]), (again, base + [40, 41, 60])):
        alone = PagedKVCache(CFG, 16, block_size=4, dtype=got.dtype)
        ref = model.forward_batch([torch.tensor(tokens)], [alone.sequence(9)])[0]
        torch.testing.assert_close(got[-1], ref[-1])


def prompts_with_shared_prefix(n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    system = [rng.randrange(3, CFG.vocab_size) for _ in range(23)]
    return [
        system + [rng.randrange(3, CFG.vocab_size) for _ in range(rng.randint(1, 9))]
        for _ in range(n)
    ]


def test_engine_outputs_dont_change_and_prefill_shrinks(model):
    prompts = prompts_with_shared_prefix(12, 4)
    params = SamplingParams(temperature=0.0, max_tokens=10)
    off = Engine(
        model, EngineConfig(num_blocks=64, block_size=4, max_num_seqs=4, prefix_caching=False)
    )
    on = Engine(model, EngineConfig(num_blocks=64, block_size=4, max_num_seqs=4))
    want = off.generate(prompts, params)
    got = on.generate(prompts, params)
    assert got == want
    for p, g in zip(prompts, got, strict=True):
        assert g == complete(model, p, params)
    # The first batch of four prefills the system prompt; the rest find its
    # five full blocks (20 tokens) in the cache.
    assert on.stats.cached_tokens >= 8 * 20
    assert on.stats.prefill_tokens + on.stats.cached_tokens == off.stats.prefill_tokens
    assert on.cache.manager.allocator.num_used == 0


def test_preempted_requests_find_their_own_blocks_again(model):
    prompts = prompts_with_shared_prefix(8, 9)
    params = SamplingParams(temperature=0.0, max_tokens=30)
    engine = Engine(model, EngineConfig(num_blocks=40, block_size=4, max_num_seqs=8))
    got = engine.generate(prompts, params)
    assert engine.stats.preemptions > 0
    for p, g in zip(prompts, got, strict=True):
        assert g == complete(model, p, params)


def test_benchmark_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "prefix_cache.py"
    spec = importlib.util.spec_from_file_location("prefix_cache_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        ["--requests", "10", "--max-seqs", "4", "--record", "Smoke", "--results", str(results)]
    )
    assert "| off |" in out and "| on |" in out and "## Smoke" in results.read_text()


def test_scheduler_counts_the_copy_a_shared_tail_needs(model):
    from sluice.scheduler import Scheduler
    from sluice.scheduler import Sequence as SchedSeq

    cache = model.new_paged_cache(8, block_size=4)
    sched = Scheduler(cache)
    seq = SchedSeq(1, [5, 9, 30, 7, 11, 3], 4)
    model.forward_batch([torch.tensor(seq.prompt)], [cache.sequence(1)])
    assert sched._new_blocks(seq, 1) == 0  # room left in its half-full block
    cache.manager.fork(1, 2)
    assert sched._new_blocks(seq, 1) == 1  # now that block is shared and must be copied
