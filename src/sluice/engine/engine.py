"""The engine: one call to ``step`` is one forward pass over every running request.

Each step:

1. The scheduler picks the batch: a decode for each running request, then
   the next chunk of prefills under way, then prefills for newly admitted
   ones. When decodes don't fit in memory it preempts the newest requests
   first.
2. The engine runs one batched forward pass. A decoding request feeds the
   token it sampled last step; a request being admitted feeds its prompt, or,
   if it was preempted, its prompt plus everything it has generated, which
   rebuilds the cache it lost. That is preemption by recompute.
3. Each request's last logits are sampled with its own sampler, and the
   request finishes on its end-of-sequence or stop tokens, a stop string,
   ``max_tokens``, or the model's last position.

A request's output doesn't depend on what else is in the batch or on how
often it was preempted: recomputing feeds the same tokens and only the next
token is sampled, from the request's own random generator, so a preempted
request continues exactly where it stopped. The tests check every request
against generating it alone.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from sluice.generate import Completion
from sluice.model.llama import Llama
from sluice.sampling import GREEDY, Sampler, SamplingParams, StopChecker
from sluice.scheduler import Scheduler, SchedulerConfig, SeqStatus
from sluice.scheduler import Sequence as SchedSeq


@dataclass(frozen=True)
class EngineConfig:
    num_blocks: int = 256
    block_size: int | None = None  # None means the cache's default
    max_num_seqs: int = 16
    max_num_batched_tokens: int = 2048
    watermark_blocks: int = 1
    # Share cached blocks between prompts that start the same way, and skip
    # their prefill.
    prefix_caching: bool = True
    # Run batches start to end instead of admitting requests as others
    # finish: the static-batching baseline.
    static_batching: bool = False
    # Split long prompts across steps so they don't stall decoding.
    chunked_prefill: bool = True


@dataclass
class RequestOutput:
    """What one request did in one step: the token it got, and whether it's done."""

    request_id: int
    token: int | None  # None when the request finished without a new token
    finished: bool = False
    finish_reason: str | None = None
    stopped_by: int | str | None = None


@dataclass
class _Request:
    seq: SchedSeq
    params: SamplingParams
    sampler: Sampler
    stop_ids: set[int]
    checker: StopChecker | None
    stopped_by: int | str | None = None
    text: str | None = None


@dataclass
class EngineStats:
    steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    recomputed_tokens: int = 0  # prefill tokens spent rebuilding preempted caches
    cached_tokens: int = 0  # prompt tokens found in the prefix cache instead of prefilled
    prefill_chunks: int = 0  # prefill pieces that weren't the last of their prompt
    preemptions: int = 0
    aborted: int = 0  # requests cancelled before they finished
    batch_sizes: list[int] = field(default_factory=list)
    step_tokens: list[int] = field(default_factory=list)  # tokens fed in each forward pass


class Engine:
    def __init__(
        self,
        model: Llama,
        config: EngineConfig = EngineConfig(),
        *,
        eos_token_id: int | None = None,
        decode: Callable[[list[int]], str] | None = None,
    ) -> None:
        self.model = model
        self.config = config
        self.cache = model.new_paged_cache(
            config.num_blocks, config.block_size, prefix_caching=config.prefix_caching
        )
        self.scheduler = Scheduler(
            self.cache,
            SchedulerConfig(
                max_num_seqs=config.max_num_seqs,
                max_num_batched_tokens=config.max_num_batched_tokens,
                watermark_blocks=config.watermark_blocks,
                max_model_len=model.cfg.max_position_embeddings,
                admit_only_when_idle=config.static_batching,
                chunked_prefill=config.chunked_prefill,
            ),
        )
        self.eos_token_id = eos_token_id
        self.decode = decode
        self.requests: dict[int, _Request] = {}
        self.stats = EngineStats()
        self._ids = itertools.count()

    def add_request(self, prompt: Sequence[int], params: SamplingParams = GREEDY) -> int:
        """Queue a request and return its id. It starts running on a later step."""
        prompt = [int(t) for t in prompt]
        if params.stop and self.decode is None:
            raise ValueError("stop strings need the engine's decode function")
        request_id = next(self._ids)
        seq = SchedSeq(request_id, prompt, max(params.max_tokens, 1))
        stop_ids = set(params.stop_token_ids)
        if self.eos_token_id is not None:
            stop_ids.add(self.eos_token_id)
        checker = StopChecker(params.stop, self.decode) if self.decode else None
        self.requests[request_id] = _Request(seq, params, Sampler(params), stop_ids, checker)
        if params.max_tokens == 0:
            # Nothing to generate: done before it starts, like complete().
            seq.status = SeqStatus.FINISHED
            seq.finish_reason = "length"
            return request_id
        self.scheduler.add(seq)
        return request_id

    def abort(self, request_id: int) -> bool:
        """Stop a request wherever it is, waiting, prefilling, decoding or
        preempted, and give its blocks back at once. Its result keeps the
        tokens it produced, with finish reason "abort". Returns False if the
        request is unknown or already finished."""
        req = self.requests.get(request_id)
        if req is None or req.seq.done:
            return False
        self.scheduler.finish(req.seq, "abort")
        self.stats.aborted += 1
        return True

    def text(self, request_id: int) -> str | None:
        """The request's decoded text so far, cut before a stop string that
        ended it; None if the engine has no decode function."""
        return self.requests[request_id].text

    def stop_strings(self, request_id: int) -> tuple[str, ...]:
        return tuple(self.requests[request_id].params.stop)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_work()

    @torch.inference_mode()
    def step(self) -> list[RequestOutput]:
        out = self.scheduler.schedule()
        self.stats.steps += 1
        self.stats.preemptions += len(out.preempted)
        results = [RequestOutput(seq.seq_id, None, True, seq.finish_reason) for seq in out.rejected]
        if out.empty:
            return results
        device = self.model.weights.embed.device
        tokens, views = [], []
        for item in out.scheduled:
            seq = item.seq
            end = item.start + item.num_tokens
            feed = seq.tokens[item.start : end]
            if item.prefill:
                self.stats.prefill_tokens += len(feed)
                self.stats.cached_tokens += item.cached
                self.stats.prefill_chunks += not item.sample
                # Output tokens fed again after a preemption, beyond the prompt.
                self.stats.recomputed_tokens += max(0, end - max(item.start, len(seq.prompt)))
            else:
                self.stats.decode_tokens += 1
            if len(feed) != item.num_tokens:
                raise AssertionError(
                    f"request {seq.seq_id}: {len(feed)} tokens, planned {item.num_tokens}"
                )
            tokens.append(torch.tensor(feed, dtype=torch.long, device=device))
            views.append(self.cache.sequence(seq.seq_id))
        self.stats.batch_sizes.append(len(tokens))
        self.stats.step_tokens.append(out.num_tokens)
        logits = self.model.forward_batch(tokens, views)
        for item, rows in zip(out.scheduled, logits, strict=True):
            if item.sample:  # a prefill chunk before the last has nothing to sample
                results.append(self._advance(item.seq, rows[-1]))
        return results

    def _advance(self, seq: SchedSeq, logits: torch.Tensor) -> RequestOutput:
        req = self.requests[seq.seq_id]
        previous = None
        if req.params.repetition_penalty != 1.0:
            previous = torch.tensor(seq.tokens, device=logits.device)
        token = req.sampler(logits, previous)
        seq.output.append(token)
        reason, by = None, None
        stop_string = req.checker.check(seq.output) if req.checker is not None else None
        if req.checker is not None:
            req.text = req.checker.text
        if token in req.stop_ids:
            reason, by = "stop", token
        elif stop_string is not None:
            reason, by = "stop", stop_string
        elif len(seq.output) >= req.params.max_tokens:
            reason = "length"
        elif len(seq.tokens) > self.model.cfg.max_position_embeddings:
            # The token just sampled would be fed at position len - 1, past the last.
            reason = "length"
        if reason is None:
            return RequestOutput(seq.seq_id, token)
        req.stopped_by = by
        self.scheduler.finish(seq, reason)
        return RequestOutput(seq.seq_id, token, True, reason, by)

    def result(self, request_id: int) -> Completion:
        """What a finished request produced, in the same form as ``complete``."""
        req = self.requests[request_id]
        if not req.seq.done:
            raise ValueError(f"request {request_id} hasn't finished")
        return Completion(list(req.seq.output), req.seq.finish_reason, req.stopped_by, req.text)

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        params: SamplingParams | Sequence[SamplingParams] = GREEDY,
    ) -> list[Completion]:
        """Run every prompt to the end, batched, and return them in order."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, params, strict=True)]
        while self.has_unfinished():
            self.step()
        return [self.result(i) for i in ids]
