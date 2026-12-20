"""Text to token ids and back, with Hugging Face's ``tokenizers`` library.

Tokenization is not something Sluice rebuilds: the spec lists ``tokenizers``
as a dependency. This wrapper loads a model's ``tokenizer.json`` and fixes
the two choices callers would otherwise repeat: prompts get the model's
special tokens (such as a beginning-of-sequence token) added, and output text
leaves special tokens out.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer


class Tokenizer:
    def __init__(self, inner: HFTokenizer) -> None:
        self.inner = inner

    @classmethod
    def from_pretrained(cls, model_dir: str | Path) -> Tokenizer:
        path = Path(model_dir) / "tokenizer.json"
        if not path.exists():
            raise FileNotFoundError(f"no tokenizer.json in {model_dir}")
        return cls(HFTokenizer.from_file(str(path)))

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.inner.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.inner.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return self.inner.get_vocab_size()
