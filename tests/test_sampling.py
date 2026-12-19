"""Sampling options, checked against transformers' logits processors.

The processors are used here only as the reference; Sluice's own sampler is in
``sluice.sampling``.
"""

import math

import pytest
import torch
from conftest import TINY_CONFIG
from test_generate import PROMPT, models
from transformers.generation.logits_process import (
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from sluice.generate import generate, greedy_generate
from sluice.sampling import Sampler, SamplingParams, filter_logits

INF = float("-inf")


def reference_filter(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    scores = logits.float().unsqueeze(0)
    ids = torch.zeros(1, 1, dtype=torch.long)
    scores = TemperatureLogitsWarper(p.temperature)(ids, scores)
    if p.top_k:
        scores = TopKLogitsWarper(p.top_k)(ids, scores)
    if p.top_p < 1:
        scores = TopPLogitsWarper(p.top_p)(ids, scores)
    return scores[0]


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(temperature=1.0),
        SamplingParams(temperature=0.3),
        SamplingParams(temperature=1.7),
        SamplingParams(top_k=5),
        SamplingParams(top_k=200),
        SamplingParams(top_p=0.9),
        SamplingParams(top_p=0.05),
        SamplingParams(temperature=0.7, top_k=20, top_p=0.8),
        SamplingParams(temperature=1.3, top_k=3, top_p=0.5),
    ],
    ids=lambda p: f"t{p.temperature}-k{p.top_k}-p{p.top_p}",
)
def test_filter_matches_transformers(params):
    g = torch.Generator().manual_seed(0)
    for trial in range(20):
        logits = torch.randn(100, generator=g) * (0.5 + trial / 4)
        got = filter_logits(logits, params)
        want = reference_filter(logits, params)
        assert torch.equal(got.isinf(), want.isinf()), f"trial {trial}: different tokens kept"
        torch.testing.assert_close(got[~got.isinf()], want[~want.isinf()])


def test_filter_by_hand():
    logits = torch.log(torch.tensor([0.5, 0.25, 0.15, 0.1]))
    kept = lambda **kw: (~filter_logits(logits, SamplingParams(**kw)).isinf()).tolist()  # noqa: E731
    assert kept(top_k=2) == [True, True, False, False]
    assert kept(top_p=0.5) == [True, False, False, False]
    assert kept(top_p=0.6) == [True, True, False, False]
    assert kept(top_p=0.75) == [True, True, False, False]
    assert kept(top_p=0.8) == [True, True, True, False]
    assert kept(top_p=0.01) == [True, False, False, False]  # the top token always stays


def test_top_k_keeps_ties():
    logits = torch.tensor([3.0, 2.0, 2.0, 1.0])
    out = filter_logits(logits, SamplingParams(top_k=2))
    assert out.isinf().tolist() == [False, False, False, True]


def test_temperature_shapes_the_distribution():
    logits = torch.tensor([2.0, 1.0, 0.0])
    entropy = []
    for t in (0.25, 1.0, 4.0):
        p = torch.softmax(filter_logits(logits, SamplingParams(temperature=t)), -1)
        entropy.append(-(p * p.log()).sum().item())
    assert entropy[0] < entropy[1] < entropy[2]


def test_sample_frequencies_match_probabilities():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    sampler = Sampler(SamplingParams(seed=123))
    n = 20000
    counts = torch.zeros(4)
    for _ in range(n):
        counts[sampler(probs.log())] += 1
    # Each count is binomial; allow five standard deviations.
    for i, p in enumerate(probs.tolist()):
        assert abs(counts[i] - n * p) < 5 * math.sqrt(n * p * (1 - p)), (i, counts.tolist())


def test_filtered_tokens_are_never_drawn():
    logits = torch.randn(50, generator=torch.Generator().manual_seed(4))
    params = SamplingParams(temperature=1.5, top_k=10, top_p=0.7, seed=9)
    allowed = set((~filter_logits(logits, params).isinf()).nonzero().flatten().tolist())
    sampler = Sampler(params)
    drawn = {sampler(logits) for _ in range(2000)}
    assert drawn <= allowed
    assert len(drawn) > 1


def test_greedy_settings_take_the_argmax():
    logits = torch.tensor([0.1, 3.0, 3.0, -1.0])
    for params in (SamplingParams(temperature=0), SamplingParams(top_k=1, seed=5)):
        assert Sampler(params)(logits) == 1  # lowest id among the tied best


@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"top_k": -1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"seed": -1},
        {"seed": 2**63},
    ],
)
def test_bad_params_are_refused(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_filter_refuses_temperature_zero_and_batches():
    with pytest.raises(ValueError):
        filter_logits(torch.zeros(4), SamplingParams(temperature=0))
    with pytest.raises(ValueError):
        filter_logits(torch.zeros(2, 4), SamplingParams())


def test_bfloat16_logits_are_sampled_in_float32():
    out = filter_logits(torch.tensor([1.0, 2.0], dtype=torch.bfloat16), SamplingParams())
    assert out.dtype == torch.float32


# --- Generation with sampling. ---


@pytest.fixture(scope="module")
def model():
    ours, _ = models(TINY_CONFIG, seed=2, scale=3.0)
    return ours


def test_same_seed_same_tokens(model):
    params = SamplingParams(temperature=0.9, top_p=0.95, seed=42)
    first = generate(model, PROMPT, 40, params)
    assert generate(model, PROMPT, 40, params) == first
    assert len(first) == 40


def test_different_seeds_differ(model):
    runs = {tuple(generate(model, PROMPT, 30, SamplingParams(seed=s))) for s in range(5)}
    assert len(runs) > 1


def test_no_seed_draws_a_fresh_one(model):
    a, b = Sampler(SamplingParams()), Sampler(SamplingParams())
    assert a.seed != b.seed
    runs = {tuple(generate(model, PROMPT, 30, SamplingParams())) for _ in range(5)}
    assert len(runs) > 1


@pytest.mark.parametrize(
    "params", [SamplingParams(temperature=0), SamplingParams(top_k=1, temperature=2.0, seed=1)]
)
def test_greedy_settings_match_greedy_generate(model, params):
    assert generate(model, PROMPT, 30, params) == greedy_generate(model, PROMPT, 30)


def test_tiny_top_p_is_greedy(model):
    # With p this small only the single most likely token survives each step.
    params = SamplingParams(top_p=1e-6, seed=3)
    assert generate(model, PROMPT, 30, params) == greedy_generate(model, PROMPT, 30)


def test_sampling_stops_at_eos(model):
    params = SamplingParams(temperature=1.0, seed=8)
    free = generate(model, PROMPT, 60, params)
    eos = free[10]
    stopped = generate(model, PROMPT, 60, params, eos_token_id=eos)
    assert stopped == free[: free.index(eos) + 1]


def test_sampled_tokens_follow_the_model(model):
    """Each sampled token must be one the filters allowed at that step."""
    params = SamplingParams(temperature=0.8, top_k=4, seed=11)
    out = generate(model, PROMPT, 25, params)
    seq = list(PROMPT)
    for token in out:
        logits = model(torch.tensor(seq))[-1]
        allowed = ~filter_logits(logits, params).isinf()
        assert allowed[token], f"token {token} was filtered out at step {len(seq) - len(PROMPT)}"
        seq.append(token)
