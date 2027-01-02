"""Turning a list of chat messages into the prompt the model was trained on.

Instruct models are fine-tuned on conversations laid out with their own
markers, such as ChatML's ``<|im_start|>user`` ... ``<|im_end|>``, and answer
badly to any other layout. Each model ships its layout as a Jinja template
in ``tokenizer_config.json``, so Sluice renders that template, as
``transformers`` does, instead of hard-coding a format: with the messages,
``add_generation_prompt=True`` so the prompt ends where the assistant's turn
begins, and the tokenizer's BOS and EOS strings. The template runs in
Jinja's sandbox because it comes from a downloaded file.

The rendered text already holds every special token the model expects, so
it is tokenized without adding any more. Generation stops at the model's
EOS and at the template's own end-of-turn token, which for ChatML models is
``<|im_end|>``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment


class ChatTemplateError(ValueError):
    """The messages can't be rendered: the template refused them or broke."""


def _raise(message: str) -> None:
    raise ChatTemplateError(message)


def _token_text(value: object) -> str | None:
    # tokenizer_config.json writes special tokens as a string or as
    # {"content": "...", ...}.
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) else None


@dataclass
class ChatTemplate:
    source: str
    bos_token: str | None = None
    eos_token: str | None = None

    def __post_init__(self) -> None:
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        env.filters["tojson"] = lambda x, indent=None: json.dumps(
            x, ensure_ascii=False, indent=indent
        )
        try:
            self._template = env.from_string(self.source)
        except TemplateError as exc:
            raise ChatTemplateError(f"the chat template doesn't parse: {exc}") from exc

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> ChatTemplate | None:
        """The template in a model directory's tokenizer_config.json, or None
        if it has none (a base model)."""
        path = Path(model_dir) / "tokenizer_config.json"
        if not path.exists():
            return None
        cfg = json.loads(path.read_text())
        source = cfg.get("chat_template")
        if isinstance(source, list):  # several named templates; use "default"
            named = {t.get("name"): t.get("template") for t in source if isinstance(t, dict)}
            source = named.get("default")
        if not isinstance(source, str) or not source.strip():
            return None
        return cls(source, _token_text(cfg.get("bos_token")), _token_text(cfg.get("eos_token")))

    def render(self, messages: list[dict[str, str]]) -> str:
        try:
            return self._template.render(
                messages=messages,
                add_generation_prompt=True,
                bos_token=self.bos_token or "",
                eos_token=self.eos_token or "",
            )
        except ChatTemplateError:
            raise
        except TemplateError as exc:
            raise ChatTemplateError(f"the chat template failed: {exc}") from exc
