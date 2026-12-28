"""Chunked prefill: long prompts split across steps, decodes never left waiting."""

import random

import pytest
from conftest import TINY_CONFIG, random_state_dict
from test_scheduler import BS, make, run_step, seq

from sluice.engine import Engine, EngineConfig
from sluice.generate import complete
from sluice.kvcache import blocks_for
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import SamplingParams
from sluice.scheduler import SeqStatus

CFG = ModelConfig.from_dict(TINY_CONFIG)
EOS = TINY_CONFIG["eos_token_id"]


def test_a_prompt_over_the_budget_is_split_and_samples_once():
    s = make(64, max_num_seqs=4, max_num_batched_tokens=8, chunked_prefill=True)
    s.add(seq(0, 20))
    sizes = []
    for _ in range(3):
        [item] = s.schedule().scheduled
        s.cache.manager.append(0, item.num_tokens)
        sizes.append((item.start, item.num_tokens, item.prefill, item.sample))
    assert sizes == [(0, 8, True, False), (8, 8, True, False), (16, 4, True, True)]
    assert s.running[0].num_computed == 20 and not s.running[0].prefilling
    # Without chunking the same prompt could never run.
    s = make(64, max_num_seqs=4, max_num_batched_tokens=8)
    s.add(seq(0, 20))
    assert s.schedule().rejected[0].finish_reason == "prompt_over_budget"


def test_decodes_keep_running_while_a_long_prompt_prefills():
    s = make(64, max_num_seqs=4, max_num_batched_tokens=10, chunked_prefill=True)
    s.add(seq(0, 3, max_tokens=50))
    s.add(seq(1, 3, max_tokens=50))
    run_step(s)
    s.add(seq(2, 40))
    steps = [run_step(s) for _ in range(6)]
    for step in steps[:5]:
        # Both decodes, then the chunk the rest of the budget allows.
        assert step == [(0, 1, False), (1, 1, False), (2, 8, True)]
    # The fifth chunk was the last and sampled, so now it decodes too.
    assert steps[5] == [(0, 1, False), (1, 1, False), (2, 1, False)]
    assert s.running[2].num_computed == 41 and len(s.running[2].output) == 2


def test_requests_behind_a_long_prefill_wait_their_turn():
    """A short request that arrives while a long prompt is being prefilled
    joins in the step that feeds the prompt's last chunk, using the budget
    that chunk leaves, and not before."""
    s = make(64, max_num_seqs=4, max_num_batched_tokens=8, chunked_prefill=True)
    s.add(seq(0, 30))
    assert run_step(s) == [(0, 8, True)]
    s.add(seq(1, 2))
    assert run_step(s) == [(0, 8, True)]
    assert run_step(s) == [(0, 8, True)]
    assert run_step(s) == [(0, 6, True), (1, 2, True)]
    assert run_step(s) == [(0, 1, False), (1, 1, False)]


def test_a_preempted_prefill_starts_over():
    s = make(64, max_num_seqs=4, max_num_batched_tokens=8, chunked_prefill=True)
    s.add(seq(0, 20))
    run_step(s)
    victim = s.running[0]
    s.preempt(victim)
    assert victim.num_computed == 0 and not victim.prefilling
    assert run_step(s) == [(0, 8, True)]
    assert victim.status is SeqStatus.RUNNING and victim.num_computed == 8


@pytest.mark.parametrize("seed", range(5))
def test_random_load_with_chunks_never_overcommits_and_drains(seed):
    """Prompts up to five times the token budget, arriving over time, in a
    cache small enough to preempt. Every step stays within the budget, every
    promised block is there when taken, and everything finishes."""
    rng = random.Random(seed)
    s = make(28, max_num_seqs=6, max_num_batched_tokens=16, chunked_prefill=True)
    next_id, done, preemptions, chunks = 0, [], 0, 0
    for step in range(4000):
        if step < 300 and rng.random() < 0.3:
            s.add(seq(next_id, rng.randint(1, 80), max_tokens=rng.randint(1, 20)))
            next_id += 1
        out = s.schedule()
        done += out.rejected
        preemptions += len(out.preempted)
        assert out.num_tokens <= 16 and len(out.scheduled) <= 6
        assert len(s.running) <= 6
        for item in out.scheduled:
            table = s.cache.manager.tables.get(item.seq.seq_id)
            want = (
                table.blocks_needed(item.num_tokens) if table else blocks_for(item.num_tokens, BS)
            )
            assert want <= s.cache.num_free_blocks
            s.cache.manager.append(item.seq.seq_id, item.num_tokens)
            chunks += not item.sample
            if item.sample:
                item.seq.output.append(7)
            if len(item.seq.output) >= item.seq.max_tokens:
                s.finish(item.seq, "length")
                done.append(item.seq)
        if step > 300 and not s.has_work():
            break
    assert not s.has_work()
    assert chunks > 0 and preemptions > 0
    assert len(done) == next_id
    assert s.cache.num_free_blocks == 28
    assert all(q.finish_reason in ("length", "over_memory") for q in done)


@pytest.fixture(scope="module")
def model() -> Llama:
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


@pytest.mark.parametrize("sampled", [False, True])
def test_engine_with_small_budget_matches_running_alone(model, sampled):
    """Long prompts through an 12-token budget, with preemptions: every
    request produces exactly what it does alone, and no step goes over."""
    rng = random.Random(3)
    ps = [[rng.randrange(3, CFG.vocab_size) for _ in range(rng.randint(1, 90))] for _ in range(10)]
    params = [
        SamplingParams(
            temperature=0.8 if sampled else 0.0,
            top_k=20 if sampled else 0,
            seed=50 + i,
            max_tokens=rng.randint(1, 20),
        )
        for i in range(len(ps))
    ]
    engine = Engine(
        model,
        EngineConfig(num_blocks=40, block_size=4, max_num_seqs=4, max_num_batched_tokens=12),
        eos_token_id=EOS,
    )
    seen = []
    ids = [engine.add_request(p, sp) for p, sp in zip(ps, params, strict=True)]
    while engine.has_unfinished():
        before = engine.stats.prefill_tokens + engine.stats.decode_tokens
        outs = engine.step()
        assert engine.stats.prefill_tokens + engine.stats.decode_tokens - before <= 12
        seen += [o.request_id for o in outs if o.token is not None]
    got = [engine.result(i) for i in ids]
    want = [complete(model, p, sp, eos_token_id=EOS) for p, sp in zip(ps, params, strict=True)]
    assert got == want
    assert engine.stats.prefill_chunks > 0
    # Every token was reported once: no output for a chunk that sampled nothing.
    assert sorted(seen) == sorted(i for i, c in zip(ids, got, strict=True) for _ in c.tokens)
    assert engine.cache.num_free_blocks == 40


def test_benchmark_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "chunked_prefill.py"
    spec = importlib.util.spec_from_file_location("chunked_prefill_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        [
            "--chat",
            "2",
            "--chat-tokens",
            "6",
            "--long",
            "1",
            "--long-len",
            "40",
            "--first-long",
            "0",
            "--chunks",
            "16",
            "--record",
            "Smoke",
            "--results",
            str(results),
        ]
    )
    assert "| whole prompts |" in out and "| chunks of 16 |" in out
    assert "## Smoke" in results.read_text()
