import json

import pytest
import torch
from conftest import TINY_CONFIG, random_state_dict, write_checkpoint

from sluice.model.config import ModelConfig
from sluice.model.weights import (
    WeightError,
    build_weights,
    checkpoint_files,
    expected_shapes,
    load_weights,
    num_parameters,
)


def cfg_of(raw: dict) -> ModelConfig:
    return ModelConfig.from_dict(raw)


def test_loads_every_tensor_unchanged(tiny_checkpoint):
    cfg = ModelConfig.from_file(tiny_checkpoint)
    w = load_weights(tiny_checkpoint, cfg)
    sd = random_state_dict(TINY_CONFIG)
    assert torch.equal(w.embed, sd["model.embed_tokens.weight"])
    assert torch.equal(w.lm_head, sd["lm_head.weight"])
    assert torch.equal(w.norm, sd["model.norm.weight"])
    assert len(w.layers) == 2
    assert torch.equal(w.layers[1].wk, sd["model.layers.1.self_attn.k_proj.weight"])
    assert torch.equal(w.layers[0].w_down, sd["model.layers.0.mlp.down_proj.weight"])


def test_shapes_follow_grouped_query_attention():
    shapes = expected_shapes(cfg_of(TINY_CONFIG))
    # 4 query heads of size 8, but only 2 key/value heads.
    assert shapes["wq"] == (32, 32)
    assert shapes["wk"] == shapes["wv"] == (16, 32)
    assert shapes["w_down"] == (32, 48)


def test_sharded_checkpoint_matches_single_file(tmp_path):
    sd = random_state_dict(TINY_CONFIG)
    cfg = cfg_of(TINY_CONFIG)
    one = load_weights(write_checkpoint(tmp_path / "one", TINY_CONFIG, sd), cfg)
    sharded_dir = write_checkpoint(tmp_path / "three", TINY_CONFIG, sd, shards=3)
    assert len(checkpoint_files(sharded_dir)) == 3
    three = load_weights(sharded_dir, cfg)
    assert torch.equal(one.embed, three.embed)
    for a, b in zip(one.layers, three.layers, strict=True):
        assert torch.equal(a.wq, b.wq) and torch.equal(a.w_up, b.w_up)


def test_tied_embeddings_share_one_tensor(tmp_path):
    raw = TINY_CONFIG | {"tie_word_embeddings": True}
    d = write_checkpoint(tmp_path / "tied", raw, random_state_dict(raw))
    w = load_weights(d, cfg_of(raw))
    assert w.lm_head is w.embed


def test_missing_lm_head_without_tying_is_an_error(tmp_path):
    sd = random_state_dict(TINY_CONFIG)
    del sd["lm_head.weight"]
    with pytest.raises(WeightError, match="lm_head"):
        build_weights(sd, cfg_of(TINY_CONFIG))


def test_missing_layer_tensor_is_named():
    sd = random_state_dict(TINY_CONFIG)
    del sd["model.layers.1.mlp.up_proj.weight"]
    with pytest.raises(WeightError, match=r"model\.layers\.1\.mlp\.up_proj\.weight"):
        build_weights(sd, cfg_of(TINY_CONFIG))


def test_wrong_shape_is_an_error():
    sd = random_state_dict(TINY_CONFIG)
    sd["model.layers.0.self_attn.k_proj.weight"] = torch.zeros(32, 32)
    with pytest.raises(WeightError, match="k_proj.*shape"):
        build_weights(sd, cfg_of(TINY_CONFIG))


def test_unexpected_tensor_is_an_error():
    sd = random_state_dict(TINY_CONFIG)
    sd["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(32)
    with pytest.raises(WeightError, match="unexpected"):
        build_weights(sd, cfg_of(TINY_CONFIG))


def test_extra_layer_is_an_error():
    sd = random_state_dict(TINY_CONFIG)
    sd["model.layers.2.input_layernorm.weight"] = torch.ones(32)
    with pytest.raises(WeightError, match="beyond"):
        build_weights(sd, cfg_of(TINY_CONFIG))


def test_rotary_inv_freq_buffer_is_skipped():
    sd = random_state_dict(TINY_CONFIG)
    sd["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.ones(4)
    build_weights(sd, cfg_of(TINY_CONFIG))


def test_converts_dtype(tmp_path):
    sd = {k: v.to(torch.bfloat16) for k, v in random_state_dict(TINY_CONFIG).items()}
    d = write_checkpoint(tmp_path / "bf16", TINY_CONFIG, sd)
    w = load_weights(d, cfg_of(TINY_CONFIG), dtype=torch.float32)
    assert w.embed.dtype == torch.float32
    assert w.layers[0].wq.dtype == torch.float32


def test_no_checkpoint_files(tmp_path):
    with pytest.raises(WeightError, match="no model.safetensors"):
        checkpoint_files(tmp_path)


def test_index_without_weight_map(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}}))
    with pytest.raises(WeightError, match="weight_map"):
        checkpoint_files(tmp_path)


def test_num_parameters_counts_tied_embeddings_once(tmp_path):
    untied = build_weights(random_state_dict(TINY_CONFIG), cfg_of(TINY_CONFIG))
    raw = TINY_CONFIG | {"tie_word_embeddings": True}
    tied = build_weights(random_state_dict(raw), cfg_of(raw))
    assert num_parameters(untied) - num_parameters(tied) == 64 * 32
    expected = sum(t.numel() for t in random_state_dict(TINY_CONFIG).values())
    assert num_parameters(untied) == expected
