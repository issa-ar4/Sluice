"""Serve timed requests through an engine and record when each token came out.

The same loop serves continuous batching and the static-batching baseline
(an engine built with ``static_batching=True``), so the two differ only in
when the scheduler admits requests. Requests arrive at their ``arrival``
times; whenever the engine has work it takes one step, and every token the
step produced is stamped with the time the step finished. The results use
the same ``RequestStats`` as the naive server, so all three strategies are
measured the same way.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from sluice.baselines.naive import Request, RequestStats
from sluice.engine.engine import Engine


def serve(
    engine: Engine,
    requests: Sequence[Request],
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> list[RequestStats]:
    """Run every request to the end and return their stats in the order given."""
    order = sorted(range(len(requests)), key=lambda i: (requests[i].arrival, i))
    request_of: dict[int, int] = {}  # engine request id -> index in requests
    times: list[list[float]] = [[] for _ in requests]
    queued: list[float | None] = [None] * len(requests)
    t0 = clock()
    pending = 0
    while pending < len(order) or engine.has_unfinished():
        now = clock() - t0
        while pending < len(order) and requests[order[pending]].arrival <= now:
            i = order[pending]
            request_of[engine.add_request(requests[i].prompt, requests[i].params)] = i
            pending += 1
        if not engine.has_unfinished():
            if pending < len(order):
                sleep(max(requests[order[pending]].arrival - now, 0.0))
            continue
        started = clock() - t0
        outputs = engine.step()
        finished = clock() - t0
        for out in outputs:
            i = request_of[out.request_id]
            if queued[i] is None:
                queued[i] = max(started - requests[i].arrival, 0.0)
            if out.token is not None:
                times[i].append(finished - requests[i].arrival)
    stats = []
    for rid, i in sorted(request_of.items(), key=lambda kv: kv[1]):
        stats.append(
            RequestStats(engine.result(rid), requests[i].arrival, queued[i] or 0.0, times[i])
        )
    return stats
