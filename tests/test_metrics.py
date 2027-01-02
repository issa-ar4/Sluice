"""Latency histograms, token rates and the /metrics endpoint."""

import re

import pytest

from sluice.engine import Engine, EngineConfig, EngineMetrics, StreamingEngine
from sluice.engine.metrics import Histogram
from sluice.sampling import SamplingParams


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_histogram_buckets_by_hand():
    h = Histogram([0.1, 0.5, 1.0])
    for v in (0.05, 0.1, 0.3, 2.0):
        h.observe(v)
    # Prometheus buckets count values at or below their bound.
    assert h.cumulative() == [("0.1", 2), ("0.5", 3), ("1.0", 3), ("+Inf", 4)]
    assert h.count == 4 and h.sum == pytest.approx(2.45)


def test_time_to_first_token_and_between_tokens_by_hand():
    clock = Clock()
    m = EngineMetrics(clock)
    m.submitted(1)
    clock.now += 0.4
    m.submitted(2)
    clock.now += 0.1  # 0.5 s after request 1, 0.1 s after request 2
    m.tokens_out([1, 2])
    clock.now += 0.02
    m.tokens_out([1, 2])
    clock.now += 0.03
    m.tokens_out([1])
    m.ended(1, "length")
    m.ended(2, "stop")
    assert m.ttft.count == 2 and m.ttft.sum == pytest.approx(0.6)
    assert m.tbt.count == 3 and m.tbt.sum == pytest.approx(0.02 + 0.02 + 0.03)
    assert m.tokens == 5 and m.finished == {"length": 1, "stop": 1}


def test_tokens_per_second_covers_the_last_ten_seconds():
    clock = Clock()
    m = EngineMetrics(clock)
    assert m.tokens_per_second() == 0
    m.tokens_out([1] * 10)
    clock.now += 2
    m.tokens_out([1] * 10)
    # 20 tokens in the 2 s since the first.
    assert m.tokens_per_second() == pytest.approx(10)
    clock.now += 9  # the first step is now 11 s old and drops out
    assert m.tokens_per_second() == pytest.approx(1)


LINE = re.compile(
    r'^[a-z_]+(\{[a-z]+="[^"]*"\})? -?[0-9.e+]+$|^[a-z_]+_bucket\{le="\+Inf"\} [0-9]+$'
)


def parse(text):
    samples = {}
    for line in text.strip().split("\n"):
        if line.startswith("#"):
            assert re.match(r"^# (HELP|TYPE) [a-z_]+ .+$", line), line
            continue
        assert LINE.match(line), line
        name, value = line.rsplit(" ", 1)
        samples[name] = float(value)
    return samples


def test_rendered_text_is_valid_prometheus():
    clock = Clock()
    m = EngineMetrics(clock)
    m.submitted(1)
    clock.now += 0.2
    m.tokens_out([1])
    clock.now += 0.004
    m.tokens_out([1])
    m.ended(1, "stop")
    s = parse(m.render({"sluice_kv_blocks_used": ("help", 3)}, {"sluice_steps_total": ("help", 2)}))
    assert s["sluice_kv_blocks_used"] == 3 and s["sluice_steps_total"] == 2
    assert s['sluice_requests_finished_total{reason="stop"}'] == 1
    buckets = [v for k, v in s.items() if k.startswith("sluice_time_to_first_token_seconds_bucket")]
    assert (
        buckets == sorted(buckets)
        and buckets[-1] == s["sluice_time_to_first_token_seconds_count"] == 1
    )
    assert s['sluice_time_between_tokens_seconds_bucket{le="0.0025"}'] == 0
    assert s['sluice_time_between_tokens_seconds_bucket{le="0.005"}'] == 1


fastapi = pytest.importorskip("fastapi")

from conftest import TINY_CONFIG  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from test_server import EOS, Codec, letters, model  # noqa: E402, F401

from sluice.server import create_app  # noqa: E402
from sluice.server.app import ServerConfig, render_metrics  # noqa: E402


def engine_for(model, **cfg):  # noqa: F811
    cfg = {"num_blocks": 64, "block_size": 4, "max_num_seqs": 8} | cfg
    return StreamingEngine(Engine(model, EngineConfig(**cfg), eos_token_id=EOS, decode=letters))


def test_metrics_endpoint_counts_what_the_requests_did(model):  # noqa: F811
    engine = engine_for(model).start()
    try:
        client = TestClient(create_app(engine, Codec(), ServerConfig("tiny", max_model_len=64)))
        made = 0
        for prompt in ("one", "two", "three"):
            r = client.post(
                "/v1/completions", json={"prompt": prompt, "max_tokens": 6, "temperature": 0}
            )
            made += r.json()["usage"]["completion_tokens"]
        r = client.get("/metrics")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
        s = parse(r.text)
    finally:
        engine.close()
    assert s["sluice_generated_tokens_total"] == made
    assert sum(v for k, v in s.items() if k.startswith("sluice_requests_finished_total")) == 3
    assert s["sluice_time_to_first_token_seconds_count"] == 3
    assert s["sluice_time_between_tokens_seconds_count"] == made - 3
    assert s["sluice_kv_blocks_total"] == 64 and s["sluice_kv_blocks_used"] == 0
    assert s["sluice_requests_waiting"] == s["sluice_requests_running"] == 0
    assert s["sluice_prefill_tokens_total"] == len("one") + len("two") + len("three")
    assert s["sluice_tokens_per_second"] > 0


def test_queue_depth_and_blocks_while_requests_wait_and_run(model):  # noqa: F811
    engine = engine_for(model, max_num_seqs=1)  # not started: steps run by hand
    params = SamplingParams(temperature=0, max_tokens=20)
    streams = [engine.submit([5, 6, 7, 8, 9], params) for _ in range(3)]
    s = parse(render_metrics(engine))
    assert s["sluice_requests_waiting"] == 3 and s["sluice_kv_blocks_used"] == 0
    engine.engine.step()  # one request admitted: its 5 prompt tokens take 2 blocks of 4
    s = parse(render_metrics(engine))
    assert s["sluice_requests_waiting"] == 2 and s["sluice_requests_running"] == 1
    assert s["sluice_kv_blocks_used"] == 2
    engine.close()
    assert all(st.finish_reason == "abort" for st in streams)
    assert TINY_CONFIG["vocab_size"] == 64
