"""Many concurrent requests of mixed lengths, and the static-batching baseline.

Time here is counted in engine steps rather than seconds, so the tests are
exact and don't depend on the machine: the clock reads the engine's step
count, and sleeping while idle moves it forward.
"""

import random
import statistics

import pytest
from conftest import TINY_CONFIG, random_state_dict

from sluice.baselines import Request
from sluice.engine import Engine, EngineConfig, serve
from sluice.generate import complete
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import SamplingParams

CFG = ModelConfig.from_dict(TINY_CONFIG)
EOS = TINY_CONFIG["eos_token_id"]


@pytest.fixture(scope="module")
def model() -> Llama:
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


class StepClock:
    """Time in engine steps, plus whatever idle time was slept through."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.idle = 0.0

    def __call__(self) -> float:
        return self.engine.stats.steps + self.idle

    def sleep(self, d: float) -> None:
        self.idle += d


def workload(n: int, seed: int, sampled: bool = False) -> list[Request]:
    """Mixed lengths, as real traffic has: short and long prompts, short and
    long answers, arriving a few steps apart."""
    rng = random.Random(seed)
    out, t = [], 0.0
    for i in range(n):
        prompt = [rng.randrange(3, CFG.vocab_size) for _ in range(rng.choice([2, 5, 12, 30]))]
        params = SamplingParams(
            temperature=0.8 if sampled else 0.0,
            top_k=16 if sampled else 0,
            seed=1000 + i,
            max_tokens=rng.choice([1, 4, 16, 40]),
        )
        out.append(Request(prompt, params, arrival=t))
        t += rng.choice([0, 0, 1, 3])
    return out


def run(model, requests, **config):
    engine = Engine(model, EngineConfig(**config), eos_token_id=EOS)
    clock = StepClock(engine)
    stats = serve(engine, requests, clock=clock, sleep=clock.sleep)
    return engine, stats


@pytest.mark.parametrize("sampled", [False, True])
def test_forty_concurrent_requests_each_match_running_alone(model, sampled):
    requests = workload(40, seed=7, sampled=sampled)
    engine, stats = run(
        model, requests, num_blocks=24, block_size=4, max_num_seqs=8, max_num_batched_tokens=96
    )
    for req, s in zip(requests, stats, strict=True):
        assert s.completion == complete(model, req.prompt, req.params, eos_token_id=EOS)
        assert len(s.token_times) == len(s.completion.tokens)
        assert all(b >= a for a, b in zip(s.token_times, s.token_times[1:], strict=False))
    assert engine.stats.preemptions > 0  # the cache was tight enough to matter
    assert max(engine.stats.batch_sizes) == 8
    assert engine.cache.num_free_blocks == 24 and not engine.cache.manager.tables


def test_static_batching_gives_the_same_outputs(model):
    requests = workload(30, seed=8)
    _, stats = run(
        model, requests, num_blocks=64, block_size=4, max_num_seqs=8, static_batching=True
    )
    for req, s in zip(requests, stats, strict=True):
        assert s.completion == complete(model, req.prompt, req.params, eos_token_id=EOS)


def test_static_batching_admits_only_between_batches(model):
    engine = Engine(
        model, EngineConfig(num_blocks=64, block_size=4, max_num_seqs=4, static_batching=True)
    )
    long = engine.add_request([5, 6, 7], SamplingParams(temperature=0.0, max_tokens=20))
    short = engine.add_request([8, 9], SamplingParams(temperature=0.0, max_tokens=2))
    engine.step()  # both prefill together
    engine.step()  # short finishes here
    late = engine.add_request([10, 11], SamplingParams(temperature=0.0, max_tokens=2))
    while not engine.requests[long].seq.done:
        outs = engine.step()
        assert all(o.request_id != late for o in outs), "admitted while the batch ran"
    assert engine.requests[short].seq.done
    while engine.has_unfinished():
        engine.step()
    assert engine.result(late).tokens


def test_continuous_batching_beats_static_on_mixed_lengths(model):
    """With mixed answer lengths a static batch holds every slot until its
    longest request ends, so later requests wait. Continuous batching
    refills a slot as soon as it frees."""
    requests = workload(60, seed=9)
    common = dict(num_blocks=128, block_size=4, max_num_seqs=8, max_num_batched_tokens=256)
    cont_engine, cont = run(model, requests, **common)
    stat_engine, stat = run(model, requests, static_batching=True, **common)
    assert [s.completion for s in cont] == [s.completion for s in stat]

    def ttft(stats):
        return statistics.mean(s.time_to_first_token for s in stats if s.token_times)

    def finish(stats):
        return max(s.arrival + s.latency for s in stats)

    def fill(engine):
        return statistics.mean(engine.stats.batch_sizes)

    assert cont_engine.stats.steps < stat_engine.stats.steps
    assert finish(cont) < finish(stat)
    assert ttft(cont) < ttft(stat)
    assert fill(cont_engine) > fill(stat_engine)


def test_bench_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "bench" / "compare_batching.py"
    spec = importlib.util.spec_from_file_location("compare_batching", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = tmp_path / "RESULTS.md"
    out = module.main(
        ["--requests", "12", "--max-seqs", "4", "--record", "Smoke", "--results", str(results)]
    )
    for name in ("naive (one at a time)", "static batching", "continuous batching"):
        assert f"| {name} |" in out
    assert results.read_text().startswith("# Results") and "## Smoke" in results.read_text()
