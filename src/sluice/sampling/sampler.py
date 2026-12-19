"""Temperature, top-k and top-p sampling, with seeds for reproducible output.

Each option reshapes the model's next-token distribution before one token is
drawn from it. They run in the order ``transformers`` uses, so a test can
check every step against it:

1. **Temperature** divides the logits. Below 1 the distribution sharpens
   toward the likeliest tokens; above 1 it flattens. A temperature of 0 means
   greedy decoding: always the single most likely token.
2. **Top-k** keeps the ``k`` highest logits and drops the rest.
3. **Top-p** (nucleus sampling) keeps the smallest set of tokens whose
   probabilities add up to at least ``p``, so the cut adapts: a confident
   model keeps a handful of tokens, an unsure one keeps many.

Dropped tokens get a logit of minus infinity, so they have probability zero.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingParams:
    """How to pick tokens for one request.

    ``top_k = 0`` and ``top_p = 1.0`` turn those filters off. ``seed`` makes a
    request's output repeatable; without one, each request draws a fresh
    random seed.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.temperature >= 0:  # also rejects NaN
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.seed is not None and not 0 <= self.seed < 2**63:
            raise ValueError(f"seed must be in [0, 2**63), got {self.seed}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0 or self.top_k == 1


GREEDY = SamplingParams(temperature=0.0)


def filter_logits(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """Apply temperature, then top-k, then top-p to one row of logits.

    Returns float32 logits with every dropped token set to minus infinity.
    At least one token always survives. Not used for greedy decoding, where
    temperature 0 would divide by zero; take the argmax instead.
    """
    if logits.dim() != 1:
        raise ValueError(f"expected one row of logits, got shape {tuple(logits.shape)}")
    if params.temperature == 0:
        raise ValueError("temperature 0 is greedy decoding; take the argmax instead")
    out = logits.float() / params.temperature

    k = params.top_k
    if 0 < k < out.numel():
        # Everything below the k-th largest logit goes. Ties with the k-th
        # are kept, as in transformers.
        kth = torch.topk(out, k).values[-1]
        out = out.masked_fill(out < kth, float("-inf"))

    if params.top_p < 1.0:
        # Sort from least to most likely and drop tokens while the mass of
        # everything dropped stays within 1 - p. What remains holds at least
        # p of the probability. The most likely token is never dropped.
        sorted_logits, order = torch.sort(out, descending=False)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        drop_sorted = cumulative <= 1 - params.top_p
        drop_sorted[-1] = False
        drop = torch.zeros_like(drop_sorted).scatter(0, order, drop_sorted)
        out = out.masked_fill(drop, float("-inf"))
    return out


class Sampler:
    """Draws tokens for one request with its own random generator.

    Every request gets a separate ``torch.Generator``, so its output depends
    only on its own seed, not on what other requests in the same batch did.
    """

    def __init__(self, params: SamplingParams = GREEDY) -> None:
        self.params = params
        self.seed = params.seed if params.seed is not None else secrets.randbits(63)
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed)

    def __call__(self, logits: torch.Tensor) -> int:
        """The next token id, given the last position's logits."""
        if self.params.greedy:
            # argmax picks the lowest id among equal logits, as transformers does.
            return int(torch.argmax(logits))
        probs = torch.softmax(filter_logits(logits, self.params), dim=-1)
        # Sampling runs on the CPU so a seed gives the same tokens on any
        # device.
        return int(torch.multinomial(probs.cpu(), 1, generator=self.generator))
