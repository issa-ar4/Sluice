"""Greedy decoding checked token for token against transformers' generate()."""

import pytest
import torch
from conftest import TINY_CONFIG, random_state_dict
from test_llama import reference

from sluice.generate import greedy_generate
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights

PROMPT = [1, 17, 5, 42, 9, 63, 0, 8]


def models(cfg: dict, seed: int = 0, scale: float = 25.0):
    """Sluice and the reference on the same weights.

    Tiny random weights give near-uniform logits, where the argmax can flip on
    rounding noise. Scaling the matrices up gives each step a clear winner.
    """
    sd = {k: v * scale if v.dim() == 2 else v for k, v in random_state_dict(cfg, seed).items()}
    mc = ModelConfig.from_dict(cfg)
    return Llama(mc, build_weights(sd, mc)), reference(cfg, sd)


def reference_greedy(ref, prompt: list[int], max_new_tokens: int, eos: int) -> list[int]:
    ids = torch.tensor([prompt])
    with torch.no_grad():
        # The prompt contains token 0, the pad id here. Without an explicit
        # mask, generate() would treat it as padding and mask it out.
        out = ref.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=0,
        )
    return out[0, len(prompt) :].tolist()


def recompute_greedy(model: Llama, prompt: list[int], max_new_tokens: int) -> list[int]:
    """Greedy decoding with no cache: rerun the whole sequence every step."""
    seq = list(prompt)
    for _ in range(max_new_tokens):
        seq.append(int(torch.argmax(model(torch.tensor(seq))[-1])))
    return seq[len(prompt) :]


@pytest.mark.parametrize(
    "changes",
    [{}, {"num_key_value_heads": 1}, {"num_key_value_heads": 4}, {"tie_word_embeddings": True}],
    ids=["gqa", "mqa", "mha", "tied"],
)
def test_matches_reference_generate(changes):
    cfg = TINY_CONFIG | changes
    # Seed 4 runs all 24 steps with no end-of-sequence token in every layout.
    ours, ref = models(cfg, seed=4)
    want = reference_greedy(ref, PROMPT, 24, eos=cfg["eos_token_id"])
    got = greedy_generate(ours, PROMPT, 24, eos_token_id=cfg["eos_token_id"])
    assert got == want
    assert len(got) == 24 and len(set(got)) > 1  # not a degenerate run of one token


def test_matches_recompute_without_cache():
    ours, _ = models(TINY_CONFIG, seed=2)
    assert greedy_generate(ours, PROMPT, 40) == recompute_greedy(ours, PROMPT, 40)


def test_stops_after_eos_like_the_reference():
    ours, ref = models(TINY_CONFIG, seed=3)
    free_run = greedy_generate(ours, PROMPT, 16)
    eos = free_run[5]
    cut = free_run.index(eos) + 1
    got = greedy_generate(ours, PROMPT, 16, eos_token_id=eos)
    assert got == free_run[:cut] and got[-1] == eos
    assert got == reference_greedy(ref, PROMPT, 16, eos=eos)


def test_single_token_prompt_and_tensor_prompt():
    ours, ref = models(TINY_CONFIG, seed=4)
    eos = TINY_CONFIG["eos_token_id"]
    assert greedy_generate(ours, [1], 10, eos) == reference_greedy(ref, [1], 10, eos)
    assert greedy_generate(ours, torch.tensor(PROMPT), 6) == greedy_generate(ours, PROMPT, 6)


def test_stops_at_the_last_position():
    ours, _ = models(TINY_CONFIG, seed=5)
    limit = TINY_CONFIG["max_position_embeddings"]
    prompt = (PROMPT * 20)[: limit - 8]
    got = greedy_generate(ours, prompt, 50)
    # The prompt fills positions 0..119; tokens fed back take 120..127, and the
    # logits at 127 give one last token.
    assert len(got) == 9
    assert got == recompute_greedy(ours, prompt, 9)


def test_zero_and_bad_arguments():
    ours, _ = models(TINY_CONFIG)
    assert greedy_generate(ours, PROMPT, 0) == []
    with pytest.raises(ValueError):
        greedy_generate(ours, PROMPT, -1)
    with pytest.raises(ValueError):
        greedy_generate(ours, [], 4)
    with pytest.raises(ValueError):
        greedy_generate(ours, [[1, 2]], 4)
    with pytest.raises(ValueError):
        greedy_generate(ours, [1] * 129, 4)
