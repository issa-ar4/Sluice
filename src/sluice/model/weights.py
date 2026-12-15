"""Load a Llama-style checkpoint from Hugging Face safetensors files.

Hugging Face names tensors after its own module tree
(``model.layers.3.self_attn.q_proj.weight``). Sluice's layers take plain
tensors, so loading maps each name to a field of :class:`ModelWeights`, checks
every shape against the config, and fails loudly on anything missing or
unexpected rather than running with a half-loaded model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors import safe_open

from sluice.model.config import ModelConfig

SINGLE_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"


class WeightError(ValueError):
    """Raised when a checkpoint does not match the config."""


@dataclass
class LayerWeights:
    """Weights of one decoder layer. Linear weights are (out, in), as in PyTorch."""

    attn_norm: torch.Tensor
    wq: torch.Tensor
    wk: torch.Tensor
    wv: torch.Tensor
    wo: torch.Tensor
    mlp_norm: torch.Tensor
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor


@dataclass
class ModelWeights:
    embed: torch.Tensor
    layers: list[LayerWeights]
    norm: torch.Tensor
    # The output projection. With tied embeddings this is the same tensor
    # object as ``embed``, not a copy.
    lm_head: torch.Tensor


# Hugging Face layer tensor suffix -> LayerWeights field.
_LAYER_NAMES = {
    "input_layernorm.weight": "attn_norm",
    "self_attn.q_proj.weight": "wq",
    "self_attn.k_proj.weight": "wk",
    "self_attn.v_proj.weight": "wv",
    "self_attn.o_proj.weight": "wo",
    "post_attention_layernorm.weight": "mlp_norm",
    "mlp.gate_proj.weight": "w_gate",
    "mlp.up_proj.weight": "w_up",
    "mlp.down_proj.weight": "w_down",
}
_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
# Buffers some exporters save that the model recomputes; safe to skip.
_IGNORED_RE = re.compile(r"^model\.layers\.\d+\.self_attn\.rotary_emb\.inv_freq$")


def expected_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Shape of each LayerWeights field for this config."""
    h, i = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim
    return {
        "attn_norm": (h,),
        "wq": (q, h),
        "wk": (kv, h),
        "wv": (kv, h),
        "wo": (h, q),
        "mlp_norm": (h,),
        "w_gate": (i, h),
        "w_up": (i, h),
        "w_down": (h, i),
    }


def checkpoint_files(model_dir: str | Path) -> list[Path]:
    """The safetensors files of a model directory, single-file or sharded."""
    model_dir = Path(model_dir)
    index = model_dir / INDEX_FILE
    if index.exists():
        with index.open() as f:
            weight_map = json.load(f).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise WeightError(f"{index} has no weight_map")
        return [model_dir / name for name in sorted(set(weight_map.values()))]
    single = model_dir / SINGLE_FILE
    if single.exists():
        return [single]
    raise WeightError(f"no {SINGLE_FILE} or {INDEX_FILE} in {model_dir}")


def iter_tensors(files: list[Path]) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield (name, tensor) from each file, reading one tensor at a time."""
    seen: set[str] = set()
    for path in files:
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                if name in seen:
                    raise WeightError(f"tensor {name} appears in more than one file")
                seen.add(name)
                yield name, f.get_tensor(name)


def load_weights(
    model_dir: str | Path, cfg: ModelConfig, dtype: torch.dtype = torch.float32
) -> ModelWeights:
    """Load and check every weight in a model directory."""
    return build_weights(iter_tensors(checkpoint_files(model_dir)), cfg, dtype)


def build_weights(
    tensors: Iterator[tuple[str, torch.Tensor]] | Mapping[str, torch.Tensor],
    cfg: ModelConfig,
    dtype: torch.dtype = torch.float32,
) -> ModelWeights:
    """Map Hugging Face tensor names onto :class:`ModelWeights` and validate."""
    items = tensors.items() if isinstance(tensors, Mapping) else tensors
    shapes = expected_shapes(cfg)
    layers: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg.num_layers)]
    top: dict[str, torch.Tensor] = {}

    def check(name: str, t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        if tuple(t.shape) != shape:
            raise WeightError(f"{name} has shape {tuple(t.shape)}, expected {shape}")
        return t.to(dtype)

    for name, t in items:
        if _IGNORED_RE.match(name):
            continue
        if m := _LAYER_RE.match(name):
            idx, suffix = int(m.group(1)), m.group(2)
            field = _LAYER_NAMES.get(suffix)
            if field is None:
                raise WeightError(f"unexpected tensor {name}")
            if idx >= cfg.num_layers:
                raise WeightError(f"{name} is beyond the config's {cfg.num_layers} layers")
            layers[idx][field] = check(name, t, shapes[field])
        elif name == "model.embed_tokens.weight":
            top["embed"] = check(name, t, (cfg.vocab_size, cfg.hidden_size))
        elif name == "model.norm.weight":
            top["norm"] = check(name, t, (cfg.hidden_size,))
        elif name == "lm_head.weight":
            top["lm_head"] = check(name, t, (cfg.vocab_size, cfg.hidden_size))
        else:
            raise WeightError(f"unexpected tensor {name}")

    for key, hf in (("embed", "model.embed_tokens.weight"), ("norm", "model.norm.weight")):
        if key not in top:
            raise WeightError(f"checkpoint is missing {hf}")
    if "lm_head" not in top:
        if not cfg.tie_word_embeddings:
            raise WeightError("checkpoint is missing lm_head.weight and embeddings are not tied")
        top["lm_head"] = top["embed"]

    field_names = [f.name for f in fields(LayerWeights)]
    built = []
    for idx, got in enumerate(layers):
        missing = [f for f in field_names if f not in got]
        if missing:
            hf = {v: k for k, v in _LAYER_NAMES.items()}
            names = ", ".join(f"model.layers.{idx}.{hf[f]}" for f in missing)
            raise WeightError(f"checkpoint is missing {names}")
        built.append(LayerWeights(**got))
    return ModelWeights(embed=top["embed"], layers=built, norm=top["norm"], lm_head=top["lm_head"])


def num_parameters(w: ModelWeights) -> int:
    """Parameter count, counting tied embeddings once."""
    tensors = [w.embed, w.norm] + [getattr(lw, f.name) for lw in w.layers for f in fields(lw)]
    total = sum(t.numel() for t in tensors)
    if w.lm_head is not w.embed:
        total += w.lm_head.numel()
    return total
