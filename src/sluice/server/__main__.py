"""Serve a model directory over HTTP.

    python -m sluice.server --model path/to/model --port 8000

The directory is a Hugging Face download: config.json, the safetensors
weights and tokenizer.json. Requests go through one engine on its own
thread, so however many clients connect, they share the running batch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sluice.engine import Engine, EngineConfig, StreamingEngine
from sluice.model.llama import Llama
from sluice.server.app import ServerConfig, create_app
from sluice.server.chat import ChatTemplate
from sluice.tokenizer import Tokenizer


class TokenizerCodec:
    """Prompts get the model's special tokens, such as BOS; output text
    leaves them out."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(list(ids))


def build(model_dir: str | Path, config: EngineConfig | None = None, name: str | None = None):
    """The app and its started engine for a model directory."""
    config = config or EngineConfig()
    model = Llama.from_pretrained(model_dir)
    tok = Tokenizer.from_pretrained(model_dir)
    codec = TokenizerCodec(tok)
    engine = StreamingEngine(
        Engine(model, config, eos_token_id=model.cfg.eos_token_id, decode=codec.decode)
    ).start()
    server = ServerConfig(
        model_name=name or Path(model_dir).name,
        max_model_len=model.cfg.max_position_embeddings,
    )
    chat = ChatTemplate.from_pretrained(model_dir)
    stop_ids = []
    if chat is not None and chat.eos_token:
        end = tok.inner.token_to_id(chat.eos_token)
        if end is not None:
            stop_ids.append(end)
    return create_app(engine, codec, server, chat=chat, chat_stop_ids=stop_ids), engine


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m sluice.server", description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="model directory")
    p.add_argument("--name", help="model name clients use; the directory's name by default")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--num-blocks", type=int, default=EngineConfig.num_blocks)
    p.add_argument("--max-num-seqs", type=int, default=EngineConfig.max_num_seqs)
    a = p.parse_args(argv)
    import uvicorn  # only needed to serve, not to build the app

    app, engine = build(
        a.model, EngineConfig(num_blocks=a.num_blocks, max_num_seqs=a.max_num_seqs), a.name
    )
    try:
        uvicorn.run(app, host=a.host, port=a.port)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
