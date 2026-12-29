"""Streaming each request's output from a background engine, and cancelling mid-generation."""

import asyncio
import random
import threading
import time

import pytest
from conftest import TINY_CONFIG, random_state_dict

from sluice.engine import Engine, EngineConfig, StreamingEngine, TextStreamer
from sluice.generate import complete
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import SamplingParams

CFG = ModelConfig.from_dict(TINY_CONFIG)
EOS = TINY_CONFIG["eos_token_id"]


def letters(tokens):
    return "".join(chr(97 + t % 26) for t in tokens)


@pytest.fixture(scope="module")
def model() -> Llama:
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


def running(model, decode=None, **cfg) -> StreamingEngine:
    cfg = {"num_blocks": 64, "block_size": 4, "max_num_seqs": 8} | cfg
    return StreamingEngine(Engine(model, EngineConfig(**cfg), eos_token_id=EOS, decode=decode))


def prompts(n, seed):
    rng = random.Random(seed)
    return [[rng.randrange(3, CFG.vocab_size) for _ in range(rng.randint(1, 20))] for _ in range(n)]


# TextStreamer -----------------------------------------------------------


def test_text_pieces_add_up_and_hold_back_what_could_change():
    t = TextStreamer(stop=["END"])
    assert t.piece("hel", False) == "hel"
    assert t.piece("hello E", False) == "lo "  # "E" might start "END"
    assert t.piece("hello EN", False) == ""
    assert t.piece("hello ENx", False) == "ENx"  # it didn't
    assert t.piece("hello ENx\ufffd", False) == ""  # an unfinished character waits
    assert t.piece("hello ENxé", False) == "é"
    assert t.piece("hello ENxé", True) == ""
    assert t.sent == "hello ENxé"


def test_text_cut_at_a_stop_string_never_leaks_it():
    t = TextStreamer(stop=["xyz", "yo"])
    pieces = [t.piece("abx", False), t.piece("abxy", False), t.piece("ab", True)]
    assert pieces == ["ab", "", ""]  # "x", then "xy", could start "xyz"
    assert "".join(pieces) == "ab"


def test_text_already_sent_is_never_taken_back():
    t = TextStreamer()
    assert t.piece("abc", False) == "abc"
    assert t.piece("abX", False) == ""  # changed under us; nothing to send
    assert t.piece("abcd", True) == "d"


# StreamingEngine --------------------------------------------------------


def test_streams_match_running_alone_with_many_threads(model):
    ps = prompts(10, seed=1)
    params = [
        SamplingParams(temperature=0.7, top_k=20, seed=i, max_tokens=12 + i) for i in range(10)
    ]
    got = [None] * len(ps)
    with running(model) as eng:

        def client(i):
            stream = eng.submit(ps[i], params[i])
            events = list(stream)
            got[i] = (events, stream.result())

        threads = [threading.Thread(target=client, args=(i,)) for i in range(len(ps))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    for i, (events, result) in enumerate(got):
        want = complete(model, ps[i], params[i], eos_token_id=EOS)
        assert result == want
        assert [e.token for e in events if e.token is not None] == want.tokens
        assert events[-1].finished and events[-1].finish_reason == want.finish_reason
        assert all(not e.finished for e in events[:-1])


def test_streamed_text_adds_up_and_stops_before_the_stop_string(model):
    prompt = [5, 9, 30, 7]
    free = complete(model, prompt, SamplingParams(temperature=0, max_tokens=12), decode=letters)
    stop = free.text[4:7]
    params = SamplingParams(temperature=0, max_tokens=12, stop=[stop])
    with running(model, decode=letters) as eng:
        events = list(eng.submit(prompt, params))
    text = "".join(e.text for e in events)
    assert text == complete(model, prompt, params, decode=letters).text == free.text[:4]
    assert events[-1].finish_reason == "stop"


def test_cancel_mid_generation_frees_blocks_and_spares_the_others(model):
    ps = prompts(4, seed=2)
    long = SamplingParams(temperature=0, max_tokens=100)
    short = SamplingParams(temperature=0, max_tokens=20)
    # No end-of-sequence token and a short pause per step, so the long
    # request is certainly still running when the reader cancels it.
    eng = StreamingEngine(Engine(model, EngineConfig(num_blocks=64, block_size=4)))
    step = eng.engine.step

    def slow_step():
        time.sleep(0.005)
        return step()

    eng.engine.step = slow_step
    with eng:
        victim = eng.submit(ps[0], long)
        others = [eng.submit(p, short) for p in ps[1:]]
        seen = [victim.get(timeout=10) for _ in range(3)]
        assert victim.cancel()
        rest = list(victim)
        assert rest[-1].finished and rest[-1].finish_reason == "abort"
        assert not victim.cancel()  # already over
        results = [o.result(timeout=30) for o in others]
        done = victim.result()
    assert done.finish_reason == "abort" and 3 <= len(done.tokens) < 100
    assert [e.token for e in seen] == done.tokens[:3]
    for p, r in zip(ps[1:], results, strict=True):
        assert r == complete(model, p, short)
    assert not eng.engine.cache.manager.tables  # every block given back
    assert eng.engine.stats.aborted == 1


def test_cancel_while_waiting_or_prefilling(model):
    # One request at a time, and a budget that splits the long prompt.
    eng = running(model, max_num_seqs=1, max_num_batched_tokens=8)
    long_prompt = list(range(3, 63))
    first = eng.submit(long_prompt, SamplingParams(temperature=0, max_tokens=5))
    queued = eng.submit([4, 5, 6], SamplingParams(temperature=0, max_tokens=5))
    eng.engine.step()  # the first chunk of the long prompt
    assert eng.engine.requests[first.request_id].seq.prefilling
    assert queued.cancel() and first.cancel()  # one waiting, one half prefilled
    assert [e.finish_reason for e in queued] == ["abort"]
    assert [e.finish_reason for e in first] == ["abort"]
    assert not eng.engine.has_unfinished() and not eng.engine.cache.manager.tables
    eng.start()
    again = eng.submit([4, 5, 6], SamplingParams(temperature=0, max_tokens=5))
    assert again.result(timeout=10) == complete(
        model, [4, 5, 6], SamplingParams(temperature=0, max_tokens=5), eos_token_id=EOS
    )
    eng.close()


def test_leaving_a_with_block_cancels(model):
    eng = running(model)  # stepped by hand, so the request can't finish on its own first
    with eng.submit([7, 8, 9], SamplingParams(temperature=0, max_tokens=100)) as stream:
        eng.engine.step()
        assert not stream.finished
    assert stream.finish_reason == "abort"
    assert eng.engine.stats.aborted == 1 and not eng.engine.cache.manager.tables
    eng.close()


def test_async_iteration(model):
    async def main(eng):
        stream = eng.submit([3, 4, 5], SamplingParams(temperature=0, max_tokens=8))
        return [e async for e in stream]

    with running(model) as eng:
        events = asyncio.run(main(eng))
    want = complete(model, [3, 4, 5], SamplingParams(temperature=0, max_tokens=8), eos_token_id=EOS)
    assert [e.token for e in events if e.token is not None] == want.tokens


def test_requests_that_end_before_starting(model):
    with running(model) as eng:
        nothing = eng.submit([3, 4], SamplingParams(max_tokens=0))
        assert [(e.token, e.finish_reason) for e in nothing] == [(None, "length")]
        with pytest.raises(ValueError):
            eng.submit([1, 2], SamplingParams(stop=["x"]))  # no decoder: refused here
    with pytest.raises(RuntimeError):
        eng.submit([1, 2])
    with running(model, num_blocks=16) as small:
        too_big = small.submit(list(range(3, 63)) * 2, SamplingParams(max_tokens=4))
        assert [(e.token, e.finish_reason) for e in too_big] == [(None, "over_memory")]


def test_close_ends_unfinished_streams(model):
    eng = running(model).start()
    stream = eng.submit([3, 4, 5], SamplingParams(temperature=0, max_tokens=120))
    stream.get(timeout=10)
    eng.close()
    assert list(stream)[-1].finish_reason == "abort"
    with pytest.raises(EOFError):
        stream.get()


def test_engine_failure_reaches_every_reader(model):
    eng = running(model)

    def broken():
        raise MemoryError("boom")

    eng.engine.step = broken
    eng.start()
    stream = eng.submit([3, 4, 5], SamplingParams(max_tokens=4))
    with pytest.raises(RuntimeError) as info:
        list(stream)
    assert isinstance(info.value.__cause__, MemoryError)
    with pytest.raises(RuntimeError):
        eng.submit([3, 4])
    eng.close()


def test_engine_abort_of_unknown_or_finished_requests(model):
    engine = Engine(model, EngineConfig(num_blocks=16, block_size=4))
    assert not engine.abort(99)
    [done] = engine.generate([[3, 4]], SamplingParams(max_tokens=2))
    assert not engine.abort(0)
    assert done.finish_reason == "length"
