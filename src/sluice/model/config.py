"""Model configuration read from a Hugging Face ``config.json``.

Only Llama-style decoder models are supported: RMSNorm, rotary position
embeddings, grouped-query attention and a gated SiLU MLP.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_ARCHITECTURES = frozenset({"LlamaForCausalLM"})

DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}


class ConfigError(ValueError):
    """Raised when a config is missing fields or describes an unsupported model."""


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = False
    bos_token_id: int | None = None
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_layers",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "max_position_embeddings",
        ):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)}")
        if self.num_heads % self.num_kv_heads:
            raise ConfigError(
                f"num_heads ({self.num_heads}) must be a multiple of "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        if self.head_dim % 2:
            raise ConfigError(f"head_dim must be even for rotary embeddings, got {self.head_dim}")

    @property
    def queries_per_kv(self) -> int:
        """How many query heads share each key/value head."""
        return self.num_heads // self.num_kv_heads

    def kv_bytes_per_token(self, dtype: str = "float16") -> int:
        """Memory one token's keys and values take across all layers."""
        if dtype not in DTYPE_BYTES:
            raise ConfigError(f"unknown dtype {dtype!r}")
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * DTYPE_BYTES[dtype]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        archs = raw.get("architectures") or []
        if archs and not SUPPORTED_ARCHITECTURES.intersection(archs):
            raise ConfigError(f"unsupported architecture {archs}")
        if raw.get("rope_scaling"):
            raise ConfigError("rope_scaling is not supported yet")

        def need(key: str) -> Any:
            if key not in raw:
                raise ConfigError(f"config is missing {key!r}")
            return raw[key]

        hidden = need("hidden_size")
        heads = need("num_attention_heads")
        if "head_dim" in raw:
            head_dim = raw["head_dim"]
        elif hidden % heads:
            raise ConfigError(f"hidden_size ({hidden}) is not divisible by num_attention_heads")
        else:
            head_dim = hidden // heads
        eos = raw.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0] if eos else None
        return cls(
            vocab_size=need("vocab_size"),
            hidden_size=hidden,
            intermediate_size=need("intermediate_size"),
            num_layers=need("num_hidden_layers"),
            num_heads=heads,
            num_kv_heads=raw.get("num_key_value_heads") or heads,
            head_dim=head_dim,
            rms_norm_eps=raw.get("rms_norm_eps", 1e-5),
            rope_theta=raw.get("rope_theta", 10000.0),
            max_position_embeddings=raw.get("max_position_embeddings", 2048),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            bos_token_id=raw.get("bos_token_id"),
            eos_token_id=eos,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> ModelConfig:
        """Read a ``config.json`` file, or the one inside a model directory."""
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        with path.open() as f:
            return cls.from_dict(json.load(f))
