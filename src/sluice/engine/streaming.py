"""Run the engine on its own thread and stream each request's output as it comes.

:class:`StreamingEngine` owns an :class:`Engine` and a background thread
that steps it whenever there is work. Any thread can ``submit`` a request
and gets a :class:`RequestStream` back, which yields one :class:`StreamEvent`
per token, in order, as soon as the step that produced it finishes, and a
last event that says why the request ended. A stream can be read with a
plain ``for`` loop or ``async for``, so a web server's event loop can wait
on it without blocking.

``cancel`` stops a request mid-generation: wherever it is, waiting,
prefilling, decoding or preempted, the engine drops it between steps and its
cache blocks are free for the next step. Leaving a ``with`` block around a
stream cancels it too, which is how a server stops generating for a client
that has gone away.

Only the loop's thread touches the engine. ``submit`` and ``cancel`` hand
their work to it through an inbox that it empties before every step, and
wait for the answer, so they wait at most one forward pass and bad requests
still raise in the caller's thread. (A shared lock looked simpler, but the
loop releases and retakes it between steps faster than another thread can
get it, so a cancel could wait for the whole generation; the tests caught
that.)
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import TypeVar

from sluice.engine.engine import Engine
from sluice.engine.metrics import EngineMetrics
from sluice.generate import Completion
from sluice.sampling import GREEDY, SamplingParams

T = TypeVar("T")


@dataclass(frozen=True)
class StreamEvent:
    """One step's output for one request.

    ``token`` is the token generated, or None for an event that only ends
    the stream. A cancelled stream ends with reason "abort" and releases no
    held-back text. ``text`` is the text that became final with this event, when
    the engine has a decode function: it can be empty while characters are
    held back (an incomplete character, or what might be the start of a stop
    string), and the pieces of a stream add up to the request's final text.
    """

    token: int | None
    text: str | None = None
    finished: bool = False
    finish_reason: str | None = None


class TextStreamer:
    """Turns a request's growing decoded text into pieces that never need
    taking back.

    Two things can change after they are decoded. A character whose bytes
    are split across tokens decodes as U+FFFD until the rest arrive, and the
    start of a stop string looks like ordinary text until the whole string
    appears, at which point the engine cuts it off. So the end of the text
    that could still change is held back until the next token settles it,
    and everything is released when the request finishes.
    """

    def __init__(self, stop: Sequence[str] = ()) -> None:
        self.stop = tuple(stop)
        self.sent = ""

    def piece(self, text: str, finished: bool) -> str:
        end = len(text)
        if not finished:
            while end > 0 and text[end - 1] == "\ufffd":
                end -= 1
            hold = 0
            for s in self.stop:
                for n in range(min(len(s) - 1, end), 0, -1):
                    if text.endswith(s[:n], 0, end):
                        hold = max(hold, n)
                        break
            end -= hold
        if end <= len(self.sent) or not text.startswith(self.sent):
            # Nothing new is final yet, or text already sent changed under a
            # later token; never take back what was sent.
            return ""
        out = text[len(self.sent) : end]
        self.sent = text[:end]
        return out


class RequestStream:
    """The events of one request, readable from any thread or event loop."""

    def __init__(self, request_id: int, owner: StreamingEngine) -> None:
        self.request_id = request_id
        self._owner = owner
        self._cond = threading.Condition()
        self._events: deque[StreamEvent] = deque()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._ended = False  # the last event has been pushed
        self._done = False  # the last event has been read
        self._error: BaseException | None = None
        self._result: Completion | None = None
        self.finish_reason: str | None = None

    # Engine side ---------------------------------------------------------

    def _push(
        self,
        event: StreamEvent,
        result: Completion | None = None,
        error: BaseException | None = None,
    ) -> None:
        with self._cond:
            if self._ended:
                return
            self._events.append(event)
            if event.finished:
                self._ended = True
                self.finish_reason = event.finish_reason
                self._result, self._error = result, error
            self._cond.notify_all()
            waiters, self._waiters = self._waiters, []
        for loop, ready in waiters:
            loop.call_soon_threadsafe(ready.set)

    # Reader side ---------------------------------------------------------

    @property
    def finished(self) -> bool:
        return self._ended

    def cancel(self) -> bool:
        """Stop generating. Returns False if the request had already ended."""
        if self._ended:
            return False
        return self._owner.cancel(self.request_id)

    def _take(self) -> StreamEvent:
        event = self._events.popleft()
        if event.finished:
            self._done = True
            if self._error is not None:
                raise RuntimeError("the engine failed while running this request") from self._error
        return event

    def get(self, timeout: float | None = None) -> StreamEvent:
        """The next event, waiting up to ``timeout`` seconds for it."""
        with self._cond:
            if self._done:
                raise EOFError(f"request {self.request_id}'s stream has ended")
            if not self._cond.wait_for(lambda: bool(self._events), timeout):
                raise TimeoutError(f"no output from request {self.request_id} in {timeout}s")
            return self._take()

    def __iter__(self) -> RequestStream:
        return self

    def __next__(self) -> StreamEvent:
        try:
            return self.get()
        except EOFError:
            raise StopIteration from None

    def __aiter__(self) -> RequestStream:
        return self

    async def __anext__(self) -> StreamEvent:
        loop = asyncio.get_running_loop()
        while True:
            with self._cond:
                if self._done:
                    raise StopAsyncIteration
                if self._events:
                    return self._take()
                ready = asyncio.Event()
                self._waiters.append((loop, ready))
            await ready.wait()

    def __enter__(self) -> RequestStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.cancel()

    def result(self, timeout: float | None = None) -> Completion:
        """Wait for the request to end and return what it produced."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._ended, timeout):
                raise TimeoutError(f"request {self.request_id} hasn't finished in {timeout}s")
            if self._result is None:
                raise RuntimeError("the engine failed while running this request") from self._error
            return self._result


class StreamingEngine:
    """An engine stepping on a background thread, with a stream per request."""

    def __init__(self, engine: Engine, metrics: EngineMetrics | None = None) -> None:
        self.engine = engine
        self.metrics = metrics or EngineMetrics()
        self._cond = threading.Condition()  # guards the inbox and the flags
        self._inbox: list[tuple[Callable[[], object], Future]] = []
        self._streams: dict[int, RequestStream] = {}  # loop thread only
        self._texts: dict[int, TextStreamer] = {}
        self._thread: threading.Thread | None = None
        self._stopping = False
        self._error: BaseException | None = None

    def start(self) -> StreamingEngine:
        with self._cond:
            if self._thread is not None:
                raise RuntimeError("already started")
            self._thread = threading.Thread(target=self._loop, name="sluice-engine", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        """Stop the loop. Requests still running end with reason "abort"."""
        with self._cond:
            self._stopping = True
            pending, self._inbox = self._inbox, []
            self._cond.notify_all()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join()
        for _, fut in pending:
            fut.set_exception(RuntimeError("the engine is stopped"))
        for request_id in list(self._streams):
            self._abort(request_id)

    def __enter__(self) -> StreamingEngine:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def submit(self, prompt: Sequence[int], params: SamplingParams = GREEDY) -> RequestStream:
        """Queue a request and return its stream. Bad parameters raise here,
        in the caller's thread."""
        return self._call(lambda: self._add(prompt, params))

    def cancel(self, request_id: int) -> bool:
        """Stop a request before the next step; its stream ends with reason
        "abort". Returns False if it had already ended."""
        try:
            return self._call(lambda: self._abort(request_id))
        except RuntimeError:
            return False  # stopped: close() has ended every stream

    def _call(self, fn: Callable[[], T]) -> T:
        """Run fn on the loop's thread, between steps, and return its result.
        Before the loop starts, the caller is the only one using the engine,
        so fn runs right away."""
        with self._cond:
            if self._stopping or self._error is not None:
                raise RuntimeError("the engine is stopped")
            if self._thread is None:
                return fn()
            fut: Future = Future()
            self._inbox.append((fn, fut))
            self._cond.notify_all()
        return fut.result()

    # Loop thread ----------------------------------------------------------

    def _add(self, prompt: Sequence[int], params: SamplingParams) -> RequestStream:
        request_id = self.engine.add_request(prompt, params)
        self.metrics.submitted(request_id)
        stream = RequestStream(request_id, self)
        self._streams[request_id] = stream
        self._texts[request_id] = TextStreamer(params.stop)
        seq = self.engine.requests[request_id].seq
        if seq.done:  # nothing to generate
            event = StreamEvent(None, self._text_piece(request_id, True), True, seq.finish_reason)
            self._finish(request_id, event)
        return stream

    def _abort(self, request_id: int) -> bool:
        if request_id not in self._streams:
            return False
        self.engine.abort(request_id)
        self._finish(request_id, StreamEvent(None, "", True, "abort"))
        return True

    def _finish(self, request_id: int, event: StreamEvent) -> None:
        self.metrics.ended(request_id, event.finish_reason)
        stream = self._streams.pop(request_id)
        self._texts.pop(request_id, None)
        stream._push(event, self.engine.result(request_id))

    def _text_piece(self, request_id: int, finished: bool) -> str | None:
        text = self.engine.text(request_id)
        if text is None:
            return None
        return self._texts[request_id].piece(text, finished)

    def _loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: self._stopping or self._inbox or self.engine.has_unfinished()
                )
                if self._stopping:
                    return
                inbox, self._inbox = self._inbox, []
            for fn, fut in inbox:
                try:
                    fut.set_result(fn())
                except Exception as exc:  # noqa: BLE001 - raised again in the caller
                    fut.set_exception(exc)
            if not self.engine.has_unfinished():
                continue
            try:
                outputs = self.engine.step()
            except BaseException as exc:  # noqa: BLE001 - handed to every reader
                with self._cond:
                    self._error = exc
                    pending, self._inbox = self._inbox, []
                for _, fut in pending:
                    fut.set_exception(RuntimeError("the engine is stopped"))
                for request_id in list(self._streams):
                    self.metrics.ended(request_id, "error")
                    self._streams.pop(request_id)._push(
                        StreamEvent(None, None, True, "error"), None, exc
                    )
                return
            self.metrics.tokens_out(
                [
                    o.request_id
                    for o in outputs
                    if o.token is not None and o.request_id in self._streams
                ]
            )
            for out in outputs:
                if out.request_id not in self._streams:
                    continue
                text = self._text_piece(out.request_id, out.finished)
                event = StreamEvent(out.token, text, out.finished, out.finish_reason)
                if out.finished:
                    self._finish(out.request_id, event)
                else:
                    self._streams[out.request_id]._push(event)
