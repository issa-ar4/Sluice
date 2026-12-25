"""The engine step loop, checked request by request against generating each alone."""

import random

import pytest
from conftest import TINY_CONFIG, random_state_dict

from sluice.engine import Engine, EngineConfig
from sluice.generate import complete
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import GREEDY, SamplingParams

CFG = ModelConfig.from_dict(TINY_CONFIG)
EOS = TINY_CONFIG["eos_token_id"]


@pytest.fixture(scope="module")
def model() -> Llama:
    # Scaled-up random weights give each step a clear winning token, so
    # batched and single passes can't pick different tokens on rounding noise.
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


def prompts(n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(3, CFG.vocab_size) for _ in range(rng.randint(1, 20))] for _ in range(n)]


def alone(model, prompt, params, **kw):
    return complete(model, prompt, params, **kw)


def test_one_request_matches_complete(model):
    engine = Engine(model, EngineConfig(num_blocks=32, block_size=4))
    params = SamplingParams(temperature=0.0, max_tokens=12)
    [got] = engine.generate([[5, 9, 30, 7]], params)
    assert got == alone(model, [5, 9, 30, 7], params)
    assert engine.cache.num_free_blocks == 32


@pytest.mark.parametrize("sampled", [False, True])
def test_many_requests_with_preemption_match_running_alone(model, sampled):
    """A cache far too small for every request at once forces preemptions;
    every request must still produce exactly what it does alone."""
    ps = prompts(12, seed=1)
    rng = random.Random(2)
    params = [
        SamplingParams(
            temperature=0.8 if sampled else 0.0,
            top_k=20 if sampled else 0,
            seed=100 + i,
            max_tokens=rng.randint(1, 30),
        )
        for i in range(len(ps))
    ]
    engine = Engine(
        model,
        EngineConfig(num_blocks=14, block_size=4, max_num_seqs=6, max_num_batched_tokens=64),
        eos_token_id=EOS,
    )
    got = engine.generate(ps, params)
    want = [alone(model, p, sp, eos_token_id=EOS) for p, sp in zip(ps, params, strict=True)]
    assert got == want
    assert engine.stats.preemptions > 0 and engine.stats.recomputed_tokens > 0
    assert max(engine.stats.batch_sizes) > 1
    assert engine.cache.num_free_blocks == 14 and not engine.cache.manager.tables


def test_requests_arriving_mid_run(model):
    """Requests added while others are decoding join the next steps' batches."""
    ps = prompts(8, seed=3)
    params = SamplingParams(temperature=0.0, max_tokens=10)
    engine = Engine(model, EngineConfig(num_blocks=12, block_size=4, max_num_seqs=4))
    ids, pending, steps = [], list(ps), 0
    while pending or engine.has_unfinished():
        if pending and steps % 3 == 0:
            ids.append(engine.add_request(pending.pop(0), params))
        engine.step()
        steps += 1
    for i, p in zip(ids, ps, strict=True):
        assert engine.result(i) == alone(model, p, params)


def test_step_outputs_stream_each_token_once(model):
    engine = Engine(model, EngineConfig(num_blocks=8, block_size=4, max_num_seqs=3))
    params = SamplingParams(temperature=0.0, max_tokens=6)
    ids = [engine.add_request(p, params) for p in prompts(5, seed=4)]
    streamed = {i: [] for i in ids}
    finished = set()
    while engine.has_unfinished():
        for o in engine.step():
            assert o.request_id not in finished
            if o.token is not None:
                streamed[o.request_id].append(o.token)
            if o.finished:
                finished.add(o.request_id)
    assert finished == set(ids)
    for i in ids:
        assert streamed[i] == engine.result(i).tokens


def test_stops_and_rejections(model):
    decode = lambda toks: "".join(chr(97 + t % 26) for t in toks)  # noqa: E731
    engine = Engine(model, EngineConfig(num_blocks=16, block_size=4), decode=decode)
    prompt = [5, 9, 30, 7]
    free = alone(model, prompt, SamplingParams(temperature=0.0, max_tokens=8), decode=decode)
    stop_tok = SamplingParams(temperature=0.0, max_tokens=8, stop_token_ids=[free.tokens[2]])
    stop_str = SamplingParams(temperature=0.0, max_tokens=8, stop=[free.text[3:5]])
    a = engine.add_request(prompt, stop_tok)
    b = engine.add_request(prompt, stop_str)
    c = engine.add_request(prompt, SamplingParams(max_tokens=0))
    d = engine.add_request(list(range(3, 63)) * 2, GREEDY)  # 120 tokens: more blocks than exist
    while engine.has_unfinished():
        engine.step()
    assert engine.result(a) == alone(model, prompt, stop_tok, decode=decode)
    assert engine.result(b) == alone(model, prompt, stop_str, decode=decode)
    assert engine.result(c).tokens == [] and engine.result(c).finish_reason == "length"
    assert engine.result(d).finish_reason == "over_memory"
    with pytest.raises(ValueError):
        Engine(model).add_request([1, 2], SamplingParams(stop=["x"]))  # no decoder
    with pytest.raises(ValueError):
        engine.result(engine.add_request([4, 5], GREEDY))  # not finished yet


def test_generation_stops_at_the_last_position(model):
    limit = CFG.max_position_embeddings
    prompt = [7] * (limit - 3)
    params = SamplingParams(temperature=0.0, max_tokens=50)
    engine = Engine(model, EngineConfig(num_blocks=64, block_size=4, max_num_batched_tokens=256))
    [got] = engine.generate([prompt], params)
    assert got == alone(model, prompt, params)
    # Every position is used; the last token sampled is never fed back.
    assert got.finish_reason == "length" and len(prompt) + len(got.tokens) == limit + 1
