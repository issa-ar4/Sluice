"""Single-sequence generation with a contiguous KV cache.

Generation has two phases. Prefill runs the whole prompt through the model
in one pass, filling the cache and giving the logits for the first new token.
Decode then feeds back one token at a time: each step computes keys and
values for that token only and reads the rest from the cache, so a step costs
the same however long the sequence has grown, instead of rerunning every
earlier position.
"""

from __future__ import annotations

import torch

from sluice.model.llama import Llama
from sluice.sampling import Sampler, SamplingParams
from sluice.sampling.sampler import GREEDY


def greedy_generate(
    model: Llama,
    prompt: list[int] | torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """Continue ``prompt`` by always taking the highest-scoring token.

    Returns only the new tokens. Generation stops after ``max_new_tokens``,
    after emitting ``eos_token_id`` (which is included in the result, as the
    ``transformers`` reference does), or when the model runs out of positions.
    Ties between equal logits go to the lowest token id.
    """
    return generate(model, prompt, max_new_tokens, GREEDY, eos_token_id)


@torch.inference_mode()
def generate(
    model: Llama,
    prompt: list[int] | torch.Tensor,
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    eos_token_id: int | None = None,
) -> list[int]:
    """Continue ``prompt``, choosing each token as ``params`` says.

    Stops as ``greedy_generate`` does. With the same seed and the same
    parameters the output is the same on every run.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    device = model.weights.embed.device
    prompt = torch.as_tensor(prompt, dtype=torch.long, device=device)
    if prompt.dim() != 1 or prompt.numel() == 0:
        raise ValueError("prompt must be a non-empty 1-D sequence of token ids")
    limit = model.cfg.max_position_embeddings
    if prompt.numel() > limit:
        raise ValueError(f"prompt of {prompt.numel()} tokens exceeds {limit} positions")
    if max_new_tokens == 0:
        return []

    # The last new token is never fed back, so the cache needs one row less.
    cache = model.new_cache(min(limit, prompt.numel() + max(max_new_tokens - 1, 1)))
    sample = Sampler(params)
    out: list[int] = []
    logits = model(prompt, cache)[-1]
    while len(out) < max_new_tokens:
        token = sample(logits)
        out.append(token)
        if token == eos_token_id or len(out) == max_new_tokens or len(cache) == cache.capacity:
            break
        logits = model(torch.tensor([token], device=device), cache)[-1]
    return out
