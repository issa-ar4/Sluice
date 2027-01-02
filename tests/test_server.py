"""The OpenAI-compatible completions endpoint, with and without streaming."""

import asyncio
import json

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from conftest import TINY_CONFIG, random_state_dict  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from sluice.engine import Engine, EngineConfig, StreamingEngine  # noqa: E402
from sluice.generate import complete  # noqa: E402
from sluice.model.config import ModelConfig  # noqa: E402
from sluice.model.llama import Llama  # noqa: E402
from sluice.model.weights import build_weights  # noqa: E402
from sluice.sampling import SamplingParams  # noqa: E402
from sluice.server import create_app  # noqa: E402
from sluice.server.app import ServerConfig, stream_events  # noqa: E402

CFG = ModelConfig.from_dict(TINY_CONFIG)
EOS = TINY_CONFIG["eos_token_id"]


def letters(tokens):
    return "".join(chr(97 + t % 26) for t in tokens)


class Codec:
    """Each letter is one token: a-z are ids 3..28."""

    def encode(self, text, add_special_tokens=True):
        return [3 + (ord(c) - 97) % 26 for c in text.lower() if c.isalpha()]

    def decode(self, ids):
        return letters(ids)


@pytest.fixture(scope="module")
def model() -> Llama:
    sd = {k: v * 25.0 if v.dim() == 2 else v for k, v in random_state_dict(TINY_CONFIG).items()}
    return Llama(CFG, build_weights(sd, CFG))


@pytest.fixture
def server(model):
    engine = StreamingEngine(
        Engine(
            model,
            EngineConfig(num_blocks=64, block_size=4, max_num_seqs=8),
            eos_token_id=EOS,
            decode=letters,
        )
    ).start()
    app = create_app(engine, Codec(), ServerConfig("tiny", default_max_tokens=8, max_model_len=64))
    with TestClient(app) as client:
        yield client, engine
    engine.close()


def want(model, prompt_ids, **params):
    p = SamplingParams(**({"temperature": 0, "max_tokens": 8} | params))
    return complete(model, prompt_ids, p, eos_token_id=EOS, decode=letters)


def test_completion_matches_running_the_model_directly(server, model):
    client, _ = server
    r = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 10, "temperature": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    ref = want(model, Codec().encode("hello"), max_tokens=10)
    choice = body["choices"][0]
    assert choice["text"] == ref.text and choice["finish_reason"] == ref.finish_reason
    assert body["object"] == "text_completion" and body["model"] == "tiny"
    assert body["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": len(ref.tokens),
        "total_tokens": 5 + len(ref.tokens),
    }
    # Token ids work as a prompt too, and the default max_tokens applies.
    r = client.post("/v1/completions", json={"prompt": [5, 6, 7], "temperature": 0})
    assert r.json()["choices"][0]["text"] == want(model, [5, 6, 7]).text


def sse_chunks(text):
    events = [line[len("data: ") :] for line in text.split("\n") if line.startswith("data: ")]
    assert events[-1] == "[DONE]", events
    return [json.loads(e) for e in events[:-1]]


def test_streamed_pieces_add_up_to_the_whole_answer(server, model):
    client, _ = server
    body = {"prompt": "stream me", "max_tokens": 12, "temperature": 0}
    whole = client.post("/v1/completions", json=body).json()["choices"][0]
    with client.stream("POST", "/v1/completions", json=body | {"stream": True}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        chunks = sse_chunks(r.read().decode())
    assert len(chunks) > 1, "the answer came in one piece"
    assert "".join(c["choices"][0]["text"] for c in chunks) == whole["text"]
    assert [c["choices"][0]["finish_reason"] for c in chunks][:-1] == [None] * (len(chunks) - 1)
    assert chunks[-1]["choices"][0]["finish_reason"] == whole["finish_reason"]
    assert len({c["id"] for c in chunks}) == 1


def test_stop_strings_cut_the_text_in_both_modes(server, model):
    client, _ = server
    free = want(model, Codec().encode("abc"), max_tokens=12)
    stop = free.text[3:5]  # two letters from the middle of the free answer
    ref = want(model, Codec().encode("abc"), max_tokens=12, stop=(stop,))
    body = {"prompt": "abc", "max_tokens": 12, "temperature": 0, "stop": stop}
    got = client.post("/v1/completions", json=body).json()["choices"][0]
    assert got["text"] == ref.text and stop not in got["text"] and got["finish_reason"] == "stop"
    with client.stream("POST", "/v1/completions", json=body | {"stream": True}) as r:
        chunks = sse_chunks(r.read().decode())
    assert "".join(c["choices"][0]["text"] for c in chunks) == ref.text


@pytest.mark.parametrize(
    ("body", "status", "param"),
    [
        ({"prompt": "hi", "n": 2}, 400, "n"),
        ({"prompt": "hi", "logprobs": 3}, 400, "logprobs"),
        ({"prompt": "hi", "best_of": 2}, 400, "best_of"),
        ({"prompt": "hi", "temperature": -1}, 400, "temperature"),
        ({"prompt": "hi", "stop": ["a", "b", "c", "d", "e"]}, 400, "stop"),
        ({"prompt": "hi", "model": "gpt-4"}, 404, "model"),
        ({"prompt": ""}, 400, "prompt"),
        ({"prompt": "a" * 64}, 400, "prompt"),
        ({"prompt": "hi", "max_tokens": 63}, 400, "max_tokens"),
        ({}, 400, "prompt"),
    ],
)
def test_bad_requests_get_openai_style_errors(server, body, status, param):
    client, _ = server
    r = client.post("/v1/completions", json=body)
    assert r.status_code == status, r.text
    err = r.json()["error"]
    assert err["param"] == param and err["message"] and err["type"] == "invalid_request_error"


def test_models_lists_the_one_model(server):
    client, _ = server
    assert client.get("/v1/models").json()["data"][0]["id"] == "tiny"


def test_concurrent_requests_share_the_batch(server, model):
    _, engine = server
    app = create_app(engine, Codec(), ServerConfig("tiny", default_max_tokens=8, max_model_len=64))
    prompts = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]

    async def run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://sluice") as c:
            replies = await asyncio.gather(
                *[
                    c.post(
                        "/v1/completions", json={"prompt": p, "max_tokens": 10, "temperature": 0}
                    )
                    for p in prompts
                ]
            )
        return [r.json()["choices"][0]["text"] for r in replies]

    before = len(engine.engine.stats.batch_sizes)
    got = asyncio.run(run())
    assert got == [want(model, Codec().encode(p), max_tokens=10).text for p in prompts]
    assert max(engine.engine.stats.batch_sizes[before:]) > 1, "the requests ran one at a time"


def test_a_client_that_leaves_cancels_its_request(server):
    _, engine = server
    stream = engine.submit([5, 6, 7], SamplingParams(temperature=0, max_tokens=60))

    def chunk(text, finish):
        return {"choices": [{"text": text, "finish_reason": finish}]}

    async def read_one_then_leave():
        events = stream_events(stream, chunk)
        first = await events.__anext__()
        await events.aclose()  # what Starlette does when the client disconnects
        return first

    assert asyncio.run(read_one_then_leave()).startswith(b"data: ")
    assert stream.result(timeout=5).finish_reason != "length"
    assert stream.finish_reason == "abort"


def test_a_model_directory_serves_end_to_end(tiny_checkpoint, model):
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {w: i for i, w in enumerate(["<unk>", "<s>", "</s>"] + [f"w{i}" for i in range(61)])}
    tok = HFTokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tiny_checkpoint / "tokenizer.json"))

    from sluice.server.__main__ import build

    app, engine = build(tiny_checkpoint, EngineConfig(num_blocks=32, block_size=4), name="tiny")
    try:
        with TestClient(app) as client:
            r = client.post(
                "/v1/completions", json={"prompt": "w1 w2 w3", "max_tokens": 5, "temperature": 0}
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["model"] == "tiny" and body["usage"]["prompt_tokens"] == 3
            assert body["usage"]["completion_tokens"] >= 1
    finally:
        engine.close()
