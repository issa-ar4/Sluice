"""Single-sequence generation with a contiguous KV cache.

Generation has two phases. Prefill runs the whole prompt through the model
in one pass, filling the cache and giving the logits for the first new token.
Decode then feeds back one token at a time: each step computes keys and
values for that token only and reads the rest from the cache, so a step costs
the same however long the sequence has grown, instead of rerunning every
earlier position.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from sluice.model.llama import Llama
from sluice.sampling import GREEDY, Sampler, SamplingParams, StopChecker


@dataclass
class Completion:
    """What one request produced.

    ``finish_reason`` is ``"stop"`` when the end-of-sequence token, a stop
    token or a stop string ended it, and ``"length"`` when it hit
    ``max_tokens`` or the model's last position. ``stopped_by`` says which
    token id or stop string it was. ``text`` is the decoded output with any
    stop string cut off, or None when no decoder was given.
    """

    tokens: list[int]
    finish_reason: str
    stopped_by: int | str | None = None
    text: str | None = None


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


def generate(
    model: Llama,
    prompt: list[int] | torch.Tensor,
    max_new_tokens: int,
    params: SamplingParams = GREEDY,
    eos_token_id: int | None = None,
) -> list[int]:
    """Continue ``prompt``, choosing each token as ``params`` says.

    ``max_new_tokens`` overrides ``params.max_tokens``. Stops as
    ``greedy_generate`` does, and also at ``params.stop_token_ids``. With the
    same seed and the same parameters the output is the same on every run.
    """
    if params.stop:
        raise ValueError("stop strings need a decoder; use complete()")
    params = replace(params, max_tokens=max_new_tokens)
    return complete(model, prompt, params, eos_token_id=eos_token_id).tokens


@torch.inference_mode()
def complete(
    model: Llama,
    prompt: list[int] | torch.Tensor,
    params: SamplingParams = GREEDY,
    *,
    eos_token_id: int | None = None,
    decode: Callable[[list[int]], str] | None = None,
    on_token: Callable[[int], None] | None = None,
) -> Completion:
    """Run one request to the end and say why it stopped.

    ``decode`` turns output tokens into text; it is needed for stop strings
    and fills in ``Completion.text``. ``on_token`` is called with each token
    as soon as it is chosen, which is how a server streams and how the
    benchmarks time each token.
    """
    if params.stop and decode is None:
        raise ValueError("stop strings need a decoder")
    device = model.weights.embed.device
    prompt = torch.as_tensor(prompt, dtype=torch.long, device=device)
    if prompt.dim() != 1 or prompt.numel() == 0:
        raise ValueError("prompt must be a non-empty 1-D sequence of token ids")
    limit = model.cfg.max_position_embeddings
    if prompt.numel() > limit:
        raise ValueError(f"prompt of {prompt.numel()} tokens exceeds {limit} positions")
    max_tokens = params.max_tokens
    if max_tokens == 0:
        return Completion([], "length", text="" if decode else None)

    stop_ids = set(params.stop_token_ids)
    if eos_token_id is not None:
        stop_ids.add(eos_token_id)
    checker = StopChecker(params.stop, decode) if decode is not None else None
    # The last new token is never fed back, so the cache needs one row less.
    cache = model.new_cache(min(limit, prompt.numel() + max(max_tokens - 1, 1)))
    sample = Sampler(params)
    penalize = params.repetition_penalty != 1.0
    seen = prompt.clone() if penalize else None
    out: list[int] = []
    logits = model(prompt, cache)[-1]
    while True:
        token = sample(logits, seen)
        out.append(token)
        if on_token is not None:
            on_token(token)
        if penalize:
            seen = torch.cat([seen, torch.tensor([token], device=device)])
        stop_string = checker.check(out) if checker is not None else None
        if token in stop_ids:
            done = Completion(out, "stop", token)
        elif stop_string is not None:
            done = Completion(out, "stop", stop_string)
        elif len(out) == max_tokens or len(cache) == cache.capacity:
            done = Completion(out, "length")
        else:
            logits = model(torch.tensor([token], device=device), cache)[-1]
            continue
        if checker is not None:
            done.text = checker.text
        return done
