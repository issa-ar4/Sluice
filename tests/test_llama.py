"""The forward pass checked against transformers' own Llama implementation.

transformers is used here only as the reference; Sluice's code never imports it.
"""

import pytest
import torch
from conftest import TINY_CONFIG, random_state_dict, write_checkpoint
from transformers import LlamaConfig, LlamaForCausalLM

from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights


def reference(cfg: dict, sd: dict[str, torch.Tensor]) -> LlamaForCausalLM:
    hf_cfg = {k: v for k, v in cfg.items() if k != "architectures"}
    model = LlamaForCausalLM(LlamaConfig(**hf_cfg, attn_implementation="eager"))
    result = model.load_state_dict(sd, strict=False)
    # A tied checkpoint has no lm_head.weight; the model shares the embedding.
    allowed = {"lm_head.weight"} if cfg["tie_word_embeddings"] else set()
    assert set(result.missing_keys) <= allowed and not result.unexpected_keys
    if cfg["tie_word_embeddings"]:
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return model.eval()


def noisy_norms(sd: dict[str, torch.Tensor], seed: int = 0) -> dict[str, torch.Tensor]:
    """Norm weights of exactly one would hide a norm that ignores its weight."""
    g = torch.Generator().manual_seed(seed)
    return {
        name: t + 0.1 * torch.randn(t.shape, generator=g) if name.endswith("norm.weight") else t
        for name, t in sd.items()
    }


def compare(cfg: dict, tokens: list[int], seed: int = 0, atol: float = 1e-5) -> None:
    sd = noisy_norms(random_state_dict(cfg, seed), seed)
    ours = Llama(ModelConfig.from_dict(cfg), build_weights(sd, ModelConfig.from_dict(cfg)))
    ids = torch.tensor(tokens)
    got = ours(ids)
    with torch.no_grad():
        want = reference(cfg, sd)(ids.unsqueeze(0)).logits[0]
    assert got.shape == want.shape == (len(tokens), cfg["vocab_size"])
    torch.testing.assert_close(got, want, atol=atol, rtol=1e-4)


def variant(**changes) -> dict:
    return TINY_CONFIG | changes


SEQUENCE = [1, 17, 5, 42, 9, 63, 0, 8, 8, 30, 2, 11]


def test_matches_reference_tiny_gqa():
    compare(TINY_CONFIG, SEQUENCE)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_key_value_heads": 4},  # plain multi-head attention
        {"num_key_value_heads": 1},  # multi-query attention
        {"num_attention_heads": 8, "num_key_value_heads": 2, "hidden_size": 64},
        {"tie_word_embeddings": True},
        {"num_hidden_layers": 4, "rope_theta": 500000.0, "rms_norm_eps": 1e-6},
    ],
    ids=["mha", "mqa", "8-heads-2-kv", "tied", "deeper-theta"],
)
def test_matches_reference_variants(changes):
    compare(variant(**changes), SEQUENCE, seed=1)


def test_matches_reference_single_token():
    compare(TINY_CONFIG, [7])


def test_matches_reference_full_context():
    g = torch.Generator().manual_seed(5)
    tokens = torch.randint(0, TINY_CONFIG["vocab_size"], (128,), generator=g).tolist()
    compare(TINY_CONFIG, tokens)


def test_matches_reference_with_large_weights():
    # Small random weights give near-uniform logits that are easy to match by
    # accident. Scaling them up makes every layer matter.
    cfg = TINY_CONFIG
    sd = {k: v * 25 if v.dim() == 2 else v for k, v in random_state_dict(cfg, 3).items()}
    ours = Llama(ModelConfig.from_dict(cfg), build_weights(sd, ModelConfig.from_dict(cfg)))
    ids = torch.tensor(SEQUENCE)
    got = ours(ids)
    with torch.no_grad():
        want = reference(cfg, sd)(ids.unsqueeze(0)).logits[0]
    assert want.std() > 1.0  # the test really does produce spread-out logits
    torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-4)


def test_bfloat16_close_to_reference():
    cfg = TINY_CONFIG
    sd = noisy_norms(random_state_dict(cfg))
    mc = ModelConfig.from_dict(cfg)
    ours = Llama(mc, build_weights(sd, mc, dtype=torch.bfloat16))
    ids = torch.tensor(SEQUENCE)
    got = ours(ids)
    assert got.dtype == torch.bfloat16
    with torch.no_grad():
        want = reference(cfg, sd)(ids.unsqueeze(0)).logits[0]
    torch.testing.assert_close(got.float(), want, atol=2e-2, rtol=5e-2)


def test_from_pretrained_directory(tmp_path):
    sd = noisy_norms(random_state_dict(TINY_CONFIG, 2), 2)
    model_dir = write_checkpoint(tmp_path / "m", TINY_CONFIG, sd, shards=2)
    ours = Llama.from_pretrained(model_dir)
    ids = torch.tensor(SEQUENCE)
    with torch.no_grad():
        want = reference(TINY_CONFIG, sd)(ids.unsqueeze(0)).logits[0]
    torch.testing.assert_close(ours(ids), want, atol=1e-5, rtol=1e-4)


def test_prefix_logits_do_not_depend_on_later_tokens(tiny_checkpoint):
    model = Llama.from_pretrained(tiny_checkpoint)
    full = model(torch.tensor(SEQUENCE))
    prefix = model(torch.tensor(SEQUENCE[:5]))
    torch.testing.assert_close(full[:5], prefix)


@pytest.mark.parametrize(
    "tokens,err",
    [
        (torch.tensor([[1, 2]]), ValueError),
        (torch.tensor([], dtype=torch.long), ValueError),
        (torch.zeros(129, dtype=torch.long), ValueError),
        (torch.tensor([64]), IndexError),
    ],
    ids=["2-d", "empty", "too-long", "bad-id"],
)
def test_rejects_bad_input(tiny_checkpoint, tokens, err):
    with pytest.raises(err):
        Llama.from_pretrained(tiny_checkpoint)(tokens)
