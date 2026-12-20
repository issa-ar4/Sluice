"""The naive server: one request at a time, start to finish.

Each request waits until the one before it has finished, then runs alone
with its own KV cache. Nothing is shared and nothing overlaps, so the
hardware sits mostly idle during decode, when each step is a single token.
This is the baseline the continuous-batching engine has to beat, and it
records the same numbers the benchmarks report: time to first token, time
between tokens, and overall throughput.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from sluice.generate import Completion, complete
from sluice.model.llama import Llama
from sluice.sampling import SamplingParams


@dataclass
class Request:
    prompt: list[int]
    params: SamplingParams = field(default_factory=SamplingParams)
    arrival: float = 0.0  # seconds after the run starts


@dataclass
class RequestStats:
    """Times are seconds from the request's arrival."""

    completion: Completion
    arrival: float  # seconds after the run started
    queued: float  # how long it waited before the server started on it
    token_times: list[float]  # when each token came out

    @property
    def time_to_first_token(self) -> float:
        return self.token_times[0] if self.token_times else float("nan")

    @property
    def inter_token(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:], strict=False)]

    @property
    def latency(self) -> float:
        return self.token_times[-1] if self.token_times else 0.0


class NaiveServer:
    def __init__(
        self,
        model: Llama,
        eos_token_id: int | None = None,
        decode: Callable[[list[int]], str] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.eos_token_id = eos_token_id
        self.decode = decode
        self.clock = clock
        self.sleep = sleep

    def run(self, requests: Sequence[Request]) -> list[RequestStats]:
        """Serve ``requests`` in arrival order, one at a time.

        Returns their stats in the order given.
        """
        order = sorted(range(len(requests)), key=lambda i: (requests[i].arrival, i))
        results: list[RequestStats | None] = [None] * len(requests)
        t0 = self.clock()
        for i in order:
            req = requests[i]
            now = self.clock() - t0
            if now < req.arrival:
                self.sleep(req.arrival - now)
            started = self.clock() - t0
            times: list[float] = []

            def stamp(_: int, arrival: float = req.arrival, times: list[float] = times) -> None:
                times.append(self.clock() - t0 - arrival)

            done = complete(
                self.model,
                req.prompt,
                req.params,
                eos_token_id=self.eos_token_id,
                decode=self.decode,
                on_token=stamp,
            )
            results[i] = RequestStats(done, req.arrival, started - req.arrival, times)
        return [r for r in results if r is not None]


def throughput(stats: Sequence[RequestStats]) -> float:
    """Output tokens per second over the whole run."""
    tokens = sum(len(s.completion.tokens) for s in stats)
    end = max((s.arrival + s.latency for s in stats), default=0.0)
    start = min((s.arrival for s in stats), default=0.0)
    return tokens / (end - start) if end > start else float("nan")
