"""Shared fixtures: a tiny random Llama checkpoint written in Hugging Face's layout."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

TINY_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def random_state_dict(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Tensors named and shaped exactly as transformers' LlamaForCausalLM saves them."""
    g = torch.Generator().manual_seed(seed)
    h, i, v = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    heads, kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = h // heads

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * 0.02

    sd = {"model.embed_tokens.weight": rand(v, h), "model.norm.weight": torch.ones(h)}
    for layer in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        sd |= {
            p + "input_layernorm.weight": torch.ones(h),
            p + "self_attn.q_proj.weight": rand(heads * d, h),
            p + "self_attn.k_proj.weight": rand(kv * d, h),
            p + "self_attn.v_proj.weight": rand(kv * d, h),
            p + "self_attn.o_proj.weight": rand(h, heads * d),
            p + "post_attention_layernorm.weight": torch.ones(h),
            p + "mlp.gate_proj.weight": rand(i, h),
            p + "mlp.up_proj.weight": rand(i, h),
            p + "mlp.down_proj.weight": rand(h, i),
        }
    if not cfg["tie_word_embeddings"]:
        sd["lm_head.weight"] = rand(v, h)
    return sd


def write_checkpoint(
    model_dir: Path, cfg: dict, sd: dict[str, torch.Tensor], shards: int = 1
) -> Path:
    """Write config.json plus one safetensors file, or several with an index."""
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg))
    if shards == 1:
        save_file(sd, str(model_dir / "model.safetensors"))
        return model_dir
    names = sorted(sd)
    weight_map = {}
    for s in range(shards):
        fname = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        part = {n: sd[n].contiguous() for n in names[s::shards]}
        save_file(part, str(model_dir / fname))
        weight_map |= dict.fromkeys(part, fname)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    return model_dir


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    """A directory holding a tiny random model, as downloaded from the Hub."""
    return write_checkpoint(tmp_path / "tiny", TINY_CONFIG, random_state_dict(TINY_CONFIG))
