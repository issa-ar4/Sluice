"""Chat completions: the model's chat template, end-of-turn tokens and the chat reply shapes."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from fastapi.testclient import TestClient  # noqa: E402
from test_server import EOS, Codec, letters, model, want  # noqa: E402, F401

from sluice.engine import Engine, EngineConfig, StreamingEngine  # noqa: E402
from sluice.server import create_app  # noqa: E402
from sluice.server.app import ServerConfig  # noqa: E402
from sluice.server.chat import ChatTemplate, ChatTemplateError  # noqa: E402

# A ChatML layout, as many instruct models use, written for these tests.
CHATML = (
    "{% for m in messages %}"
    "{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def test_chatml_renders_with_the_generation_prompt():
    t = ChatTemplate(CHATML, eos_token="<|im_end|>")
    got = t.render([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
    assert got == (
        "<|im_start|>system\nBe brief.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_templates_see_bos_eos_and_can_refuse():
    t = ChatTemplate(
        "{{ bos_token }}{% if messages[0]['role'] != 'user' %}"
        "{{ raise_exception('the first message must be the user') }}{% endif %}"
        "{{ messages[0]['content'] | tojson }}{{ eos_token }}",
        bos_token="<s>",
        eos_token="</s>",
    )
    assert t.render([{"role": "user", "content": 'say "hi"'}]) == '<s>"say \\"hi\\""</s>'
    with pytest.raises(ChatTemplateError, match="first message"):
        t.render([{"role": "assistant", "content": "x"}])


def test_a_template_cannot_escape_the_sandbox():
    t = ChatTemplate("{{ ''.__class__.__mro__[1].__subclasses__() }}")
    with pytest.raises(ChatTemplateError):
        t.render([{"role": "user", "content": "x"}])
    with pytest.raises(ChatTemplateError, match="parse"):
        ChatTemplate("{% for %}")


def test_templates_load_from_tokenizer_config(tmp_path):
    def write(cfg):
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(cfg))
        return ChatTemplate.from_pretrained(tmp_path)

    assert ChatTemplate.from_pretrained(tmp_path) is None  # no file
    assert write({"eos_token": "</s>"}) is None  # a base model
    t = write({"chat_template": CHATML, "eos_token": {"content": "<|im_end|>", "special": True}})
    assert t.eos_token == "<|im_end|>"
    named = write(
        {
            "chat_template": [
                {"name": "tool_use", "template": "x"},
                {"name": "default", "template": CHATML},
            ]
        }
    )
    assert named.source == CHATML


@pytest.fixture
def chat_server(model):  # noqa: F811
    engine = StreamingEngine(
        Engine(
            model,
            EngineConfig(num_blocks=64, block_size=4, max_num_seqs=8),
            eos_token_id=EOS,
            decode=letters,
        )
    ).start()
    # A layout the letter codec can read: the role names and contents run together.
    template = ChatTemplate(
        "{% for m in messages %}{{ m['role'] }}{{ m['content'] }}{% endfor %}assistant"
    )
    apps = {}

    def make(stop_ids=(), with_template=True):
        key = (tuple(stop_ids), with_template)
        if key not in apps:
            apps[key] = create_app(
                engine,
                Codec(),
                ServerConfig("tiny", default_max_tokens=8, max_model_len=64),
                chat=template if with_template else None,
                chat_stop_ids=stop_ids,
            )
        return TestClient(apps[key])

    yield make, template
    engine.close()


MESSAGES = [{"role": "system", "content": "be kind"}, {"role": "user", "content": "hello there"}]


def test_chat_reply_matches_running_the_rendered_prompt(chat_server, model):  # noqa: F811
    make, template = chat_server
    prompt = Codec().encode(template.render(MESSAGES))
    r = make().post(
        "/v1/chat/completions", json={"messages": MESSAGES, "max_tokens": 10, "temperature": 0}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    ref = want(model, prompt, max_tokens=10)
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": ref.text}
    assert body["choices"][0]["finish_reason"] == ref.finish_reason
    assert body["usage"]["prompt_tokens"] == len(prompt)


def test_chat_stops_at_the_end_of_turn_token(chat_server, model):  # noqa: F811
    make, template = chat_server
    prompt = Codec().encode(template.render(MESSAGES))
    free = want(model, prompt, max_tokens=12)
    end = free.tokens[3]  # pretend this token is the model's <|im_end|>
    ref = want(model, prompt, max_tokens=12, stop_token_ids=(end,))
    r = make(stop_ids=[end]).post(
        "/v1/chat/completions", json={"messages": MESSAGES, "max_tokens": 12, "temperature": 0}
    )
    got = r.json()["choices"][0]
    assert got["message"]["content"] == ref.text and got["finish_reason"] == "stop"
    assert len(ref.tokens) <= 4


def test_streamed_chat_opens_with_the_role_and_adds_up(chat_server):
    make, _ = chat_server
    client = make()
    body = {"messages": MESSAGES, "max_tokens": 12, "temperature": 0}
    whole = client.post("/v1/chat/completions", json=body).json()["choices"][0]
    with client.stream("POST", "/v1/chat/completions", json=body | {"stream": True}) as r:
        lines = [x[6:] for x in r.read().decode().split("\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(x) for x in lines[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[1:])
    assert content == whole["message"]["content"]
    assert chunks[-1]["choices"][0]["finish_reason"] == whole["finish_reason"]


@pytest.mark.parametrize(
    "body",
    [
        {"messages": []},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
        {"messages": [{"role": "user", "content": "x", "name": "bob"}]},
        {"messages": MESSAGES, "n": 3},
    ],
)
def test_bad_chat_requests(chat_server, body):
    make, _ = chat_server
    r = make().post("/v1/chat/completions", json=body)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_a_base_model_refuses_chat(chat_server):
    make, _ = chat_server
    r = make(with_template=False).post("/v1/chat/completions", json={"messages": MESSAGES})
    assert r.status_code == 400 and "no chat template" in r.json()["error"]["message"]


def test_a_model_directory_with_a_template_serves_chat(tiny_checkpoint):
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {w: i for i, w in enumerate(["<unk>", "<s>", "</s>"] + [f"w{i}" for i in range(61)])}
    tok = HFTokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tiny_checkpoint / "tokenizer.json"))
    (tiny_checkpoint / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}",
                "eos_token": "</s>",
            }
        )
    )
    from sluice.server.__main__ import build

    app, engine = build(tiny_checkpoint, EngineConfig(num_blocks=32, block_size=4), name="tiny")
    try:
        client = TestClient(app)
        r = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "w1 w2"}],
                "max_tokens": 4,
                "temperature": 0,
            },
        )
        assert r.status_code == 200, r.text
        assert r.json()["usage"]["prompt_tokens"] == 2
    finally:
        engine.close()
