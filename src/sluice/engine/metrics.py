"""Counters and latency histograms for a running engine, in Prometheus's text format.

The streaming engine reports each request's submission, every token it
produces and how it ended; this class turns those into the numbers an
operator watches:

- time to first token: from submission to the first generated token, so it
  includes time spent waiting in the queue, which is what a user feels;
- time between tokens: the gap between consecutive tokens of one request;
- tokens per second over the last ten seconds, and tokens in total;
- requests finished, by reason.

The queue depths and KV blocks in use are read from the engine when the
metrics are scraped rather than tracked here, so they are always current.
Updates come from the engine's thread and scrapes from the server's, so
everything here is under one lock; each update is a few additions.
"""

from __future__ import annotations

import bisect
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence

TTFT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TBT_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
RATE_WINDOW = 10.0  # seconds that tokens per second is averaged over


class Histogram:
    """Observations counted into fixed buckets, as Prometheus stores them."""

    def __init__(self, bounds: Sequence[float]) -> None:
        self.bounds = tuple(sorted(bounds))
        self.counts = [0] * (len(self.bounds) + 1)  # the last is above every bound
        self.sum = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.sum += value
        self.count += 1

    def cumulative(self) -> list[tuple[str, int]]:
        """(le, count of observations at or below it), ending with +Inf."""
        out, running = [], 0
        for bound, n in zip(self.bounds, self.counts, strict=False):
            running += n
            out.append((_number(bound), running))
        out.append(("+Inf", self.count))
        return out


def _number(x: float) -> str:
    return repr(float(x))


class EngineMetrics:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._started: dict[int, float] = {}  # request -> when it was submitted
        self._last: dict[int, float] = {}  # request -> when its last token came out
        self.ttft = Histogram(TTFT_BUCKETS)
        self.tbt = Histogram(TBT_BUCKETS)
        self.tokens = 0
        self.finished: dict[str, int] = {}
        self._recent: deque[tuple[float, int]] = deque()  # (time, tokens) per step
        self._first: float | None = None  # when the first token ever came out

    # Engine side ---------------------------------------------------------

    def submitted(self, request_id: int) -> None:
        with self._lock:
            self._started[request_id] = self.clock()

    def tokens_out(self, request_ids: Sequence[int]) -> None:
        """One step's tokens, one per request listed, all at the same moment."""
        now = self.clock()
        with self._lock:
            for rid in request_ids:
                last = self._last.get(rid)
                if last is None:
                    start = self._started.get(rid)
                    if start is not None:
                        self.ttft.observe(now - start)
                else:
                    self.tbt.observe(now - last)
                self._last[rid] = now
            self.tokens += len(request_ids)
            if self._first is None:
                self._first = now
            self._recent.append((now, len(request_ids)))
            self._trim(now)

    def ended(self, request_id: int, reason: str | None) -> None:
        with self._lock:
            self._started.pop(request_id, None)
            self._last.pop(request_id, None)
            key = reason or "unknown"
            self.finished[key] = self.finished.get(key, 0) + 1

    # Reader side ---------------------------------------------------------

    def _trim(self, now: float) -> None:
        while self._recent and self._recent[0][0] < now - RATE_WINDOW:
            self._recent.popleft()

    def tokens_per_second(self) -> float:
        """Tokens over the last RATE_WINDOW seconds, per second. Before the
        engine has been producing for that long, over the time since its
        first token."""
        with self._lock:
            now = self.clock()
            self._trim(now)
            if self._first is None or now <= self._first:
                return 0.0
            return sum(n for _, n in self._recent) / min(RATE_WINDOW, now - self._first)

    def render(
        self, gauges: dict[str, tuple[str, float]], counters: dict[str, tuple[str, float]]
    ) -> str:
        """The Prometheus text exposition. ``gauges`` and ``counters`` are
        read from the engine by the caller: name -> (help, value)."""
        rate = self.tokens_per_second()
        with self._lock:
            lines: list[str] = []

            def metric(name: str, kind: str, help_: str, samples: list[tuple[str, float]]) -> None:
                lines.append(f"# HELP {name} {help_}")
                lines.append(f"# TYPE {name} {kind}")
                for suffix, value in samples:
                    lines.append(f"{name}{suffix} {_value(value)}")

            for name, (help_, value) in gauges.items():
                metric(name, "gauge", help_, [("", value)])
            metric(
                "sluice_tokens_per_second",
                "gauge",
                f"Generated tokens per second over the last {RATE_WINDOW:g} s.",
                [("", rate)],
            )
            metric(
                "sluice_generated_tokens_total", "counter", "Tokens generated.", [("", self.tokens)]
            )
            for name, (help_, value) in counters.items():
                metric(name, "counter", help_, [("", value)])
            metric(
                "sluice_requests_finished_total",
                "counter",
                "Requests that ended, by reason.",
                [(f'{{reason="{r}"}}', n) for r, n in sorted(self.finished.items())],
            )
            for name, help_, h in (
                (
                    "sluice_time_to_first_token_seconds",
                    "From submission to the first generated token.",
                    self.ttft,
                ),
                (
                    "sluice_time_between_tokens_seconds",
                    "Gap between consecutive tokens of one request.",
                    self.tbt,
                ),
            ):
                samples = [(f'_bucket{{le="{le}"}}', n) for le, n in h.cumulative()]
                samples += [("_sum", h.sum), ("_count", h.count)]
                metric(name, "histogram", help_, samples)
            return "\n".join(lines) + "\n"


def _value(v: float) -> str:
    if isinstance(v, int) or float(v).is_integer():
        return str(int(v))
    return repr(float(v))
