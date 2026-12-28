"""The scheduler: three queues and the rules for moving sequences between them.

Every step the engine asks the scheduler which sequences to run and how many
tokens each brings. A decoding sequence brings one token. A newly admitted
one brings its prompt (prefill), or, if it was preempted earlier, its prompt
plus everything it had generated, since its KV cache was thrown away and
must be recomputed. Each sequence counts the tokens whose keys and values
are in the cache (``num_computed``), and a step feeds the tokens after them.

With chunked prefill on, a prefill may be split across steps: each step it
takes as many of its remaining tokens as the step's token budget has left,
and only the step that feeds the last of them samples a token. A long prompt
then shares every step with the decodes already running, instead of filling
one step on its own while they wait.

The order of decisions in a step:

1. Running sequences decode first, oldest first; they already hold memory
   and the users behind them are waiting on the next token. When the next
   token of one would need a block the cache doesn't have, the most recently
   admitted running sequence is preempted, giving its blocks back, and so on
   until the token fits. If the sequence that needs the block is itself the
   newest, it is the one preempted. Preempting the newest costs the least
   work to redo and never starves the oldest requests.
2. If nobody was preempted this step, prefills already under way get their
   next chunk, oldest first, as much as the budget and free memory allow.
   Each one also sets aside the blocks its whole remaining prompt needs
   before anything new is admitted. A chunk takes all the budget the decodes
   leave unless it is the prompt's last, so in practice a new request joins
   in the step that finishes the prompt ahead of it.
3. Then new work is admitted, preempted sequences before waiting ones, each
   queue first come first served. Admission stops at the first sequence that
   doesn't fit, so a long prompt at the head of the queue isn't overtaken
   forever by short ones behind it.

A sequence fits if the batch has a slot (``max_num_seqs`` running at once),
the step's token budget covers its prefill (``max_num_batched_tokens``; with
chunked prefill, any tokens left in the budget will do), and the blocks for
its whole prompt fit in the free memory while leaving ``watermark_blocks``
spare, so the sequences already running can keep growing for a while without
being preempted. A request that could never fit, even into an empty cache,
is rejected instead of waiting forever.

The scheduler only decides. It checks free blocks but doesn't take them: the
forward pass takes them when it writes the tokens, which it can always do
because the scheduler left room.

The one exception is prefix caching. When it admits a sequence whose prompt
starts with blocks already in the cache, it attaches those blocks to the
sequence there and then, and schedules only the tokens after them. The
blocks a hit needs are the ones it doesn't find, plus any found block that
was waiting to be evicted, since taking it back uses up a free block.
"""

from __future__ import annotations

import enum
import itertools
from collections import deque
from dataclasses import dataclass, field

from sluice.kvcache.blocks import blocks_for
from sluice.kvcache.paged import PagedKVCache


class SeqStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED = "finished"


@dataclass
class Sequence:
    """One request's progress. ``seq_id`` names its slot in the paged cache."""

    seq_id: int
    prompt: list[int]
    max_tokens: int
    output: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    finish_reason: str | None = None
    arrival: int = 0  # admission order breaks ties; set by the scheduler
    preemptions: int = 0
    num_computed: int = 0  # tokens whose keys and values are in the cache
    prefilling: bool = False  # admitted, with prompt tokens still to feed

    @property
    def tokens(self) -> list[int]:
        """Everything the model has to have seen: the prompt and the output so far."""
        return self.prompt + self.output

    @property
    def done(self) -> bool:
        return self.status is SeqStatus.FINISHED


@dataclass(frozen=True)
class SchedulerConfig:
    max_num_seqs: int = 64  # sequences in one batch
    max_num_batched_tokens: int = 2048  # tokens in one forward pass
    watermark_blocks: int = 1  # free blocks to leave when admitting
    max_model_len: int | None = None  # longest prompt allowed; None means no limit
    # Static batching: admit new requests only once every running one has
    # finished, so a batch runs start to end together. The baseline that
    # continuous batching is measured against.
    admit_only_when_idle: bool = False
    # Split prefills across steps to fit the token budget, instead of
    # requiring a whole prompt to fit in one step.
    chunked_prefill: bool = False

    def __post_init__(self) -> None:
        if self.max_num_seqs <= 0 or self.watermark_blocks < 0:
            raise ValueError(f"bad scheduler settings: {self}")
        if self.max_num_batched_tokens < self.max_num_seqs:
            # Otherwise a full batch of decodes wouldn't fit in one step.
            raise ValueError("max_num_batched_tokens must be at least max_num_seqs")


@dataclass(frozen=True)
class Scheduled:
    seq: Sequence
    num_tokens: int  # new tokens this step: a prefill or a chunk of one, or 1 to decode
    prefill: bool
    cached: int = 0  # prompt tokens found in the prefix cache, not fed again
    start: int = 0  # position of the first token fed: seq.tokens[start : start + num_tokens]
    sample: bool = True  # False for a prefill chunk that isn't the last


@dataclass
class SchedulerOutput:
    scheduled: list[Scheduled] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)  # gave their blocks back this step
    rejected: list[Sequence] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return sum(s.num_tokens for s in self.scheduled)

    @property
    def empty(self) -> bool:
        return not self.scheduled


class Scheduler:
    def __init__(self, cache: PagedKVCache, config: SchedulerConfig = SchedulerConfig()) -> None:
        self.cache = cache
        self.config = config
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in admission order, oldest first
        self.preempted: list[Sequence] = []  # oldest arrival first
        self._arrivals = itertools.count()

    # Queue bookkeeping -------------------------------------------------

    def add(self, seq: Sequence) -> None:
        """Queue a new request behind everything already waiting."""
        if seq.status is not SeqStatus.WAITING or seq.seq_id in self._ids():
            raise ValueError(f"sequence {seq.seq_id} is already scheduled or not new")
        if seq.max_tokens <= 0 or not seq.prompt:
            raise ValueError("a request needs a prompt and room for at least one token")
        seq.arrival = next(self._arrivals)
        self.waiting.append(seq)

    def finish(self, seq: Sequence, reason: str) -> None:
        """Take a sequence out of whatever queue holds it and free its blocks."""
        if seq.done:
            return
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.preempted:
            self.preempted.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        self._release(seq)
        seq.status, seq.finish_reason = SeqStatus.FINISHED, reason

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.preempted)

    def _ids(self) -> set[int]:
        return {s.seq_id for s in itertools.chain(self.waiting, self.running, self.preempted)}

    def _release(self, seq: Sequence) -> None:
        if seq.seq_id in self.cache:
            self.cache.free(seq.seq_id)

    # Capacity ----------------------------------------------------------

    @property
    def _block_size(self) -> int:
        return self.cache.block_size

    def _new_blocks(self, seq: Sequence, n: int) -> int:
        """Blocks a sequence needs to take ``n`` more tokens."""
        table = self.cache.manager.tables.get(seq.seq_id)
        if table is None:
            return blocks_for(n, self._block_size)
        # Counting the private copy a shared, partly filled last block needs.
        return table.blocks_needed(n, self.cache.manager.allocator)

    def _held_alone(self, seq: Sequence) -> int:
        """Blocks that freeing ``seq`` gives back: those no other sequence shares."""
        table = self.cache.manager.tables.get(seq.seq_id)
        if table is None:
            return 0
        allocator = self.cache.manager.allocator
        return sum(1 for b in table.blocks if allocator.refcount(b) == 1)

    def _can_ever_fit(self, seq: Sequence) -> str | None:
        """Why a sequence could never run, or None if it could."""
        need = len(seq.tokens)
        limit = self.config.max_model_len
        # A prompt longer than the model allows can't run at all. One that
        # fits runs; generation stops at the last position, as it does alone.
        if limit is not None and len(seq.prompt) > limit:
            return "too_long"
        if need > self.config.max_num_batched_tokens and not self.config.chunked_prefill:
            return "prompt_over_budget"
        usable = self.cache.manager.allocator.num_blocks - self.config.watermark_blocks
        if blocks_for(need + 1, self._block_size) > usable:
            return "over_memory"
        return None

    # The step ----------------------------------------------------------

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        free = self.cache.num_free_blocks
        budget = self.config.max_num_batched_tokens

        # 1. Decodes, oldest first, preempting the newest when memory runs out.
        for seq in list(self.running):
            if seq.status is not SeqStatus.RUNNING or seq.prefilling:
                continue  # preempted earlier in this loop, or still prefilling
            need = self._new_blocks(seq, 1)
            while need > free and self.running[-1] is not seq:
                victim = self.running[-1]
                free += self._held_alone(victim)
                self.preempt(victim)
                out.preempted.append(victim)
            if need > free:
                self.preempt(seq)  # the newest, and still no room
                out.preempted.append(seq)
                continue
            out.scheduled.append(Scheduled(seq, 1, prefill=False, start=seq.num_computed))
            seq.num_computed += 1
            free -= need
            budget -= 1
        if out.preempted:
            return out

        # 2. Prefills already under way take their next chunk.
        for seq in list(self.running):
            if not seq.prefilling:
                continue
            remaining = len(seq.tokens) - seq.num_computed
            reserve = self._new_blocks(seq, remaining)
            n = self._fitting(seq, min(remaining, budget), free)
            if n > 0:
                self._schedule_prefill(out, seq, n)
                budget -= n
            free -= reserve

        if self.config.admit_only_when_idle and self.running:
            return out

        # 3. Admission: preempted first, then waiting, in arrival order.
        for queue in (self.preempted, self.waiting):
            while queue:
                seq = queue[0]
                reason = self._can_ever_fit(seq)
                if reason is not None:
                    self._pop(queue)
                    self._release(seq)
                    seq.status, seq.finish_reason = SeqStatus.FINISHED, reason
                    out.rejected.append(seq)
                    continue
                tokens = seq.tokens
                hit = self.cache.cached_prefix(tokens)
                allocator = self.cache.manager.allocator
                cached = len(hit) * self._block_size
                remaining = len(tokens) - cached
                n = min(remaining, budget) if self.config.chunked_prefill else remaining
                blocks = blocks_for(len(tokens), self._block_size) - len(hit)
                blocks += sum(1 for b in hit if allocator.refcount(b) == 0)
                fits = (
                    len(self.running) < self.config.max_num_seqs
                    and 0 < n <= budget
                    and blocks + self.config.watermark_blocks <= free
                )
                if not fits:
                    return out  # first come, first served: nobody overtakes the head
                self._pop(queue)
                if hit:
                    self.cache.attach_prefix(seq.seq_id, tokens, hit)
                seq.status = SeqStatus.RUNNING
                seq.num_computed = cached
                self.running.append(seq)
                self._schedule_prefill(out, seq, n, cached)
                free -= blocks
                budget -= n
        return out

    def _schedule_prefill(
        self, out: SchedulerOutput, seq: Sequence, n: int, cached: int = 0
    ) -> None:
        """Feed the next ``n`` of a sequence's uncomputed tokens; sample if they are the last."""
        last = seq.num_computed + n == len(seq.tokens)
        out.scheduled.append(
            Scheduled(seq, n, prefill=True, cached=cached, start=seq.num_computed, sample=last)
        )
        seq.num_computed += n
        seq.prefilling = not last

    def _fitting(self, seq: Sequence, n: int, free: int) -> int:
        """The most of the next ``n`` tokens whose blocks fit in ``free``."""
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._new_blocks(seq, mid) <= free:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _pop(self, queue: deque[Sequence] | list[Sequence]) -> None:
        if isinstance(queue, deque):
            queue.popleft()
        else:
            queue.pop(0)

    def preempt(self, seq: Sequence) -> None:
        """Stop a running sequence and throw away its cache. It waits in the
        preempted queue, ahead of new requests, and when admitted again it
        prefills its prompt and its output so far, recomputing the cache.
        Recomputing costs one prefill; the alternative, copying the blocks to
        CPU memory and back, costs transfers and CPU memory that a recompute
        doesn't."""
        if seq.status is not SeqStatus.RUNNING:
            raise ValueError(f"sequence {seq.seq_id} is not running")
        self.running.remove(seq)
        self._release(seq)
        seq.num_computed, seq.prefilling = 0, False
        seq.status = SeqStatus.PREEMPTED
        seq.preemptions += 1
        self.preempted.append(seq)
        self.preempted.sort(key=lambda s: s.arrival)
