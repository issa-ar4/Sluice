"""Scheduler queues and admission control.

The tests play the engine's part themselves: after each ``schedule()`` they
take the blocks the scheduled tokens need, the way the forward pass will,
and append an output token to each sequence the step samples for.
"""

import random

import pytest
from conftest import TINY_CONFIG

from sluice.kvcache import PagedKVCache, blocks_for
from sluice.model.config import ModelConfig
from sluice.scheduler import Scheduler, SchedulerConfig, SeqStatus, Sequence

CFG = ModelConfig.from_dict(TINY_CONFIG)
BS = 4  # tokens per block


def make(num_blocks: int, **config) -> Scheduler:
    return Scheduler(PagedKVCache(CFG, num_blocks, block_size=BS), SchedulerConfig(**config))


def seq(seq_id: int, prompt_len: int, max_tokens: int = 8) -> Sequence:
    return Sequence(seq_id, list(range(1, prompt_len + 1)), max_tokens)


def run_step(s: Scheduler) -> list[tuple[int, int, bool]]:
    """Schedule one step and do the engine's part. Returns (id, tokens, prefill)."""
    out = s.schedule()
    for item in out.scheduled:
        s.cache.manager.append(item.seq.seq_id, item.num_tokens)
        if item.sample:
            item.seq.output.append(7)
    return [(i.seq.seq_id, i.num_tokens, i.prefill) for i in out.scheduled]


def test_admits_first_come_first_served_within_the_token_budget():
    s = make(64, max_num_seqs=8, max_num_batched_tokens=20)
    for i, n in enumerate([8, 8, 8, 2]):
        s.add(seq(i, n))
    assert run_step(s) == [(0, 8, True), (1, 8, True)]
    # Next step: two decodes, then the third prompt; the fourth fits too.
    assert run_step(s) == [(0, 1, False), (1, 1, False), (2, 8, True), (3, 2, True)]
    assert [q.seq_id for q in s.running] == [0, 1, 2, 3]
    assert not s.waiting


def test_batch_size_is_capped():
    s = make(64, max_num_seqs=3, max_num_batched_tokens=100)
    for i in range(5):
        s.add(seq(i, 2))
    assert [x[0] for x in run_step(s)] == [0, 1, 2]
    assert [x[0] for x in run_step(s)] == [0, 1, 2]  # still full: decodes only
    s.finish(s.running[1], "stop")
    assert run_step(s) == [(0, 1, False), (2, 1, False), (3, 2, True)]


def test_admission_leaves_the_watermark_free():
    # 10 blocks, watermark 2: a 6-block prompt and a 2-block one fit (8),
    # a third 2-block prompt would leave no spare and must wait.
    s = make(10, watermark_blocks=2, max_num_batched_tokens=100)
    s.add(seq(0, 24))
    s.add(seq(1, 8))
    s.add(seq(2, 8))
    assert [x[0] for x in run_step(s)] == [0, 1]
    assert s.cache.num_free_blocks == 2
    assert [q.seq_id for q in s.waiting] == [2]


def test_a_long_prompt_at_the_head_is_not_overtaken():
    s = make(8, watermark_blocks=0, max_num_batched_tokens=100)
    s.add(seq(0, 16))  # 4 blocks
    s.add(seq(1, 20))  # 5 blocks: doesn't fit next to the first
    s.add(seq(2, 4))  # 1 block: would fit, but arrived later
    assert [x[0] for x in run_step(s)] == [0]
    assert [q.seq_id for q in s.waiting] == [1, 2]
    s.finish(s.running[0], "stop")
    assert [x[0] for x in run_step(s)] == [1, 2]


def test_requests_that_could_never_run_are_rejected():
    s = make(8, max_num_seqs=8, watermark_blocks=1, max_num_batched_tokens=40, max_model_len=64)
    s.add(seq(0, 70, max_tokens=1))  # a prompt over max_model_len
    s.add(seq(1, 50, max_tokens=1))  # prompt over the step's token budget
    s.add(seq(2, 30, max_tokens=8))  # 8 blocks with its first output, 7 usable
    s.add(seq(3, 4))
    out = s.schedule()
    reasons = {q.seq_id: q.finish_reason for q in out.rejected}
    assert reasons == {0: "too_long", 1: "prompt_over_budget", 2: "over_memory"}
    assert all(q.status is SeqStatus.FINISHED for q in out.rejected)
    assert [i.seq.seq_id for i in out.scheduled] == [3]


def test_out_of_memory_preempts_the_newest_and_admits_nobody():
    s = make(3, watermark_blocks=0, max_num_batched_tokens=100, max_num_seqs=8)
    s.add(seq(0, 4))  # fills its only block exactly
    s.add(seq(1, 4))
    s.add(seq(2, 4))
    assert [x[0] for x in run_step(s)] == [0, 1, 2]
    s.add(seq(3, 4))
    # Every decode needs a new block and none is free: the oldest keeps
    # going, the newest two give theirs back, and the new request waits.
    out = s.schedule()
    assert [i.seq.seq_id for i in out.scheduled] == [0]
    assert [q.seq_id for q in out.preempted] == [2, 1]
    assert [q.seq_id for q in s.running] == [0]
    assert [q.seq_id for q in s.preempted] == [1, 2]
    assert [q.seq_id for q in s.waiting] == [3]
    assert s.cache.num_free_blocks == 2


def test_a_lone_sequence_out_of_room_preempts_itself():
    s = make(2, watermark_blocks=0, max_num_batched_tokens=100)
    s.add(seq(0, 4))
    s.add(seq(1, 4))
    run_step(s)
    s.preempt(s.running[1])  # leaves sequence 0 alone with one free block
    s.cache.manager.append(99, 4)  # someone else takes the free block
    out = s.schedule()
    assert [q.seq_id for q in out.preempted] == [0] and not out.scheduled
    s.cache.manager.free(99)


def test_preempted_sequences_come_back_first_and_recompute():
    s = make(16, watermark_blocks=0, max_num_batched_tokens=100)
    s.add(seq(0, 6))
    run_step(s)
    run_step(s)
    run_step(s)
    victim = s.running[0]
    assert victim.tokens == list(range(1, 7)) + [7, 7, 7]  # the prefill sampled one too
    s.add(seq(1, 3))
    s.preempt(victim)
    assert victim.status is SeqStatus.PREEMPTED and victim.preemptions == 1
    assert 0 not in s.cache and s.cache.num_free_blocks == 16
    # It is admitted before the newer request and prefills all 9 tokens.
    assert run_step(s) == [(0, 9, True), (1, 3, True)]
    assert victim.status is SeqStatus.RUNNING
    with pytest.raises(ValueError):
        s.preempt(seq(9, 2))


def test_finish_frees_blocks_from_any_queue():
    s = make(16)
    s.add(seq(0, 5))
    s.add(seq(1, 5))
    run_step(s)
    s.finish(s.running[0], "length")
    s.finish(s.running[0], "stop")
    s.add(seq(2, 3))
    s.finish(s.waiting[0], "cancelled")
    assert not s.has_work()
    assert s.cache.num_free_blocks == 16


def test_bad_requests_and_settings():
    s = make(8)
    s.add(seq(0, 2))
    with pytest.raises(ValueError):
        s.add(seq(0, 3))  # id already queued
    with pytest.raises(ValueError):
        s.add(Sequence(1, [], 4))
    with pytest.raises(ValueError):
        s.add(seq(2, 2, max_tokens=0))
    with pytest.raises(ValueError):
        SchedulerConfig(max_num_seqs=8, max_num_batched_tokens=4)


@pytest.mark.parametrize("seed", range(5))
def test_random_load_never_overcommits_and_drains(seed):
    """Many requests of mixed lengths arriving over time. Every block the
    scheduler promised must be there when the engine takes it, the queues
    never share a sequence, and once the load stops everything finishes and
    every block comes back, preempting whenever decodes run out of room."""
    rng = random.Random(seed)
    s = make(24, max_num_seqs=6, max_num_batched_tokens=48, watermark_blocks=1)
    next_id, done, preemptions = 0, [], 0
    for step in range(2000):
        if step < 300 and rng.random() < 0.5:
            s.add(seq(next_id, rng.randint(1, 30), max_tokens=rng.randint(1, 25)))
            next_id += 1
        out = s.schedule()
        done += out.rejected
        preemptions += len(out.preempted)
        assert out.num_tokens <= 48 and len(out.scheduled) <= 6
        for item in out.scheduled:
            need = s.cache.manager.tables.get(item.seq.seq_id)
            want = need.blocks_needed(item.num_tokens) if need else blocks_for(item.num_tokens, BS)
            assert want <= s.cache.num_free_blocks
            s.cache.manager.append(item.seq.seq_id, item.num_tokens)
            if item.sample:
                item.seq.output.append(7)
            if len(item.seq.output) >= item.seq.max_tokens:
                s.finish(item.seq, "length")
                done.append(item.seq)
        ids = [q.seq_id for q in [*s.waiting, *s.running, *s.preempted]]
        assert len(ids) == len(set(ids))
        if step > 300 and not s.has_work():
            break
    assert not s.has_work()
    assert preemptions > 0  # the load is heavy enough to need them
    assert len(done) == next_id
    assert s.cache.num_free_blocks == 24
    assert all(q.finish_reason in ("length", "over_memory", "prompt_over_budget") for q in done)
