import json

import pytest

from sluice.model.config import ConfigError, ModelConfig

TINY = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 128,
    "hidden_size": 64,
    "intermediate_size": 160,
    "num_hidden_layers": 2,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "rope_theta": 100000.0,
    "max_position_embeddings": 256,
    "tie_word_embeddings": True,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def test_parses_llama_config():
    cfg = ModelConfig.from_dict(TINY)
    assert cfg.num_layers == 2
    assert cfg.head_dim == 8
    assert cfg.queries_per_kv == 4
    assert cfg.tie_word_embeddings
    assert cfg.rope_theta == 100000.0


def test_defaults_when_optional_fields_missing():
    raw = {k: v for k, v in TINY.items() if k not in {"num_key_value_heads", "rope_theta"}}
    cfg = ModelConfig.from_dict(raw)
    assert cfg.num_kv_heads == cfg.num_heads  # plain multi-head attention
    assert cfg.rope_theta == 10000.0


def test_explicit_head_dim_wins():
    cfg = ModelConfig.from_dict({**TINY, "head_dim": 16})
    assert cfg.head_dim == 16


def test_eos_list_takes_first():
    cfg = ModelConfig.from_dict({**TINY, "eos_token_id": [2, 7]})
    assert cfg.eos_token_id == 2


def test_kv_bytes_per_token():
    cfg = ModelConfig.from_dict(TINY)
    # keys + values, 2 layers, 2 kv heads, head_dim 8, 2 bytes each
    assert cfg.kv_bytes_per_token("float16") == 2 * 2 * 2 * 8 * 2
    assert cfg.kv_bytes_per_token("float32") == 2 * cfg.kv_bytes_per_token("float16")
    with pytest.raises(ConfigError):
        cfg.kv_bytes_per_token("float8")


@pytest.mark.parametrize(
    "change, message",
    [
        ({"num_key_value_heads": 3}, "multiple"),
        ({"hidden_size": 65}, "divisible"),
        ({"num_hidden_layers": 0}, "positive"),
        ({"architectures": ["GPT2LMHeadModel"]}, "unsupported"),
        ({"rope_scaling": {"type": "linear", "factor": 2.0}}, "rope_scaling"),
        ({"head_dim": 7}, "even"),
    ],
)
def test_rejects_bad_configs(change, message):
    with pytest.raises(ConfigError, match=message):
        ModelConfig.from_dict({**TINY, **change})


def test_missing_required_field():
    raw = dict(TINY)
    del raw["vocab_size"]
    with pytest.raises(ConfigError, match="vocab_size"):
        ModelConfig.from_dict(raw)


def test_from_file_and_directory(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(TINY))
    assert ModelConfig.from_file(tmp_path) == ModelConfig.from_file(tmp_path / "config.json")
