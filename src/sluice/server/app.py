"""OpenAI-compatible endpoints over a :class:`StreamingEngine`.

``create_app`` builds a FastAPI app around an engine that is already
running on its own thread, a tokenizer to turn text into token ids and
back, and the model's name. Each request is handed to the engine as soon as
it arrives and joins the running batch at the next step, however many other
HTTP requests are in flight: the event loop only waits on streams, never on
the model.

With ``"stream": true`` the reply is server-sent events in OpenAI's format,
one ``data:`` line per piece of text as the engine produces it and a final
``data: [DONE]``. If the client goes away mid-stream the request is
cancelled and its KV cache blocks are freed at the next step, so a closed
browser tab doesn't keep the model busy.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from sluice.engine import RequestStream, StreamingEngine
from sluice.sampling import SamplingParams
from sluice.server.chat import ChatTemplate, ChatTemplateError
from sluice.server.protocol import APIError, ChatRequest, CompletionRequest, SamplingFields


class Codec(Protocol):
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


@dataclass
class ServerConfig:
    model_name: str
    # Used when a request gives no max_tokens.
    default_max_tokens: int = 256
    # The longest prompt plus output a request may ask for; the model's
    # context length by default.
    max_model_len: int = 2048


def sampling_params(
    body: SamplingFields, prompt_len: int, cfg: ServerConfig, stop_ids=()
) -> SamplingParams:
    room = cfg.max_model_len - prompt_len
    if room <= 0:
        raise APIError(
            400,
            f"the prompt is {prompt_len} tokens; the model takes at most {cfg.max_model_len - 1}",
            "prompt",
        )
    max_tokens = (
        body.max_tokens if body.max_tokens is not None else min(cfg.default_max_tokens, room)
    )
    if max_tokens > room:
        raise APIError(
            400,
            f"the prompt is {prompt_len} tokens and max_tokens {max_tokens}; "
            f"together they must fit in {cfg.max_model_len}",
            "max_tokens",
        )
    try:
        return SamplingParams(
            temperature=body.temperature,
            top_k=body.top_k,
            top_p=body.top_p,
            seed=body.seed,
            repetition_penalty=body.repetition_penalty,
            max_tokens=max_tokens,
            stop=body.stop_strings(),
            stop_token_ids=tuple(stop_ids),
        )
    except ValueError as exc:
        raise APIError(400, str(exc)) from exc


def sse(payload: dict | str) -> bytes:
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {data}\n\n".encode()


def create_app(
    engine: StreamingEngine,
    codec: Codec,
    config: ServerConfig,
    clock: Callable[[], float] = time.time,
    chat: ChatTemplate | None = None,
    chat_stop_ids: Sequence[int] = (),
) -> FastAPI:
    """``chat`` is the model's chat template; without one the chat endpoint
    answers 400. ``chat_stop_ids`` are the end-of-turn tokens chat replies
    stop at, besides the engine's EOS."""
    app = FastAPI(title="Sluice", docs_url=None, redoc_url=None)
    ids = itertools.count(1)
    app.state.engine, app.state.codec, app.state.config = engine, codec, config

    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(exc.body(), status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _bad_body(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = [str(p) for p in first.get("loc", ()) if p != "body"]
        msg = first.get("msg", "invalid request")
        err = APIError(400, f"{'.'.join(loc) + ': ' if loc else ''}{msg}", ".".join(loc) or None)
        return JSONResponse(err.body(), status_code=400)

    def check_model(body: SamplingFields) -> None:
        if body.model is not None and body.model != config.model_name:
            raise APIError(
                404, f"this server runs {config.model_name!r}, not {body.model!r}", "model"
            )

    def submit(prompt: Sequence[int], params: SamplingParams) -> RequestStream:
        try:
            return engine.submit(prompt, params)
        except ValueError as exc:
            raise APIError(400, str(exc), "prompt") from exc
        except RuntimeError as exc:
            raise APIError(503, str(exc)) from exc

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(render_metrics(engine), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": config.model_name, "object": "model", "owned_by": "sluice"}],
        }

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        check_model(body)
        if isinstance(body.prompt, str):
            prompt = codec.encode(body.prompt)
        else:
            prompt = list(body.prompt)
        if not prompt:
            raise APIError(400, "the prompt is empty", "prompt")
        params = sampling_params(body, len(prompt), config)
        stream = submit(prompt, params)
        rid = f"cmpl-{next(ids)}"
        created = int(clock())

        def chunk(text: str, finish: str | None) -> dict:
            return {
                "id": rid,
                "object": "text_completion",
                "created": created,
                "model": config.model_name,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}],
            }

        if body.stream:
            return StreamingResponse(
                stream_events(stream, chunk),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        text, reason, n = await collect(stream, request)
        out = chunk(text, reason)
        out["usage"] = usage(len(prompt), n)
        return out

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatRequest, request: Request):
        check_model(body)
        if chat is None:
            raise APIError(
                400, f"{config.model_name!r} has no chat template; use /v1/completions", "messages"
            )
        try:
            text = chat.render([m.model_dump() for m in body.messages])
        except ChatTemplateError as exc:
            raise APIError(400, str(exc), "messages") from exc
        prompt = codec.encode(text, add_special_tokens=False)
        params = sampling_params(body, len(prompt), config, chat_stop_ids)
        stream = submit(prompt, params)
        rid = f"chatcmpl-{next(ids)}"
        created = int(clock())

        def chunk(delta: dict, finish: str | None) -> dict:
            return {
                "id": rid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": config.model_name,
                "choices": [
                    {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
                ],
            }

        if body.stream:

            async def events() -> AsyncIterator[bytes]:
                # OpenAI's stream opens with the role, then sends content.
                yield sse(chunk({"role": "assistant", "content": ""}, None))
                pieces = stream_events(
                    stream, lambda t, finish: chunk({"content": t} if t else {}, finish)
                )
                async for event in pieces:
                    yield event

            return StreamingResponse(
                events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        answer, reason, n = await collect(stream, request)
        return {
            "id": rid,
            "object": "chat.completion",
            "created": created,
            "model": config.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "logprobs": None,
                    "finish_reason": reason,
                }
            ],
            "usage": usage(len(prompt), n),
        }

    return app


def usage(prompt: int, completion: int) -> dict:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


async def collect(stream: RequestStream, request: Request) -> tuple[str, str | None, int]:
    """Read a stream to the end; cancel it if the client disconnects."""
    parts: list[str] = []
    n = 0
    try:
        async for event in stream:
            if event.token is not None:
                n += 1
            if event.text:
                parts.append(event.text)
            if event.finished:
                return "".join(parts), event.finish_reason, n
            if await request.is_disconnected():
                break
    finally:
        stream.cancel()  # no-op once finished
    raise APIError(499, "the client went away")


async def stream_events(
    stream: RequestStream, chunk: Callable[[str, str | None], dict]
) -> AsyncIterator[bytes]:
    """One SSE event per piece of text, then the finish reason, then [DONE].
    The engine says "stop" and "length" as OpenAI does. Starlette stops this
    generator when the client disconnects, and the ``finally`` cancels the
    engine request."""
    try:
        async for event in stream:
            if event.finished:
                yield sse(chunk(event.text or "", event.finish_reason))
                yield sse("[DONE]")
                return
            if event.text:
                yield sse(chunk(event.text, None))
    finally:
        stream.cancel()


def render_metrics(engine: StreamingEngine) -> str:
    """Prometheus text for the engine. The queue lengths and block counts
    are read without stopping the engine thread: each is one length or
    counter, so a scrape sees a value from just before or just after a step,
    never a torn one."""
    e = engine.engine
    sched, blocks = e.scheduler, e.cache.manager.allocator
    gauges = {
        "sluice_requests_waiting": ("Requests queued, not yet started.", len(sched.waiting)),
        "sluice_requests_running": ("Requests in the running batch.", len(sched.running)),
        "sluice_requests_preempted": (
            "Requests that gave their cache back and wait to resume.",
            len(sched.preempted),
        ),
        "sluice_kv_blocks_used": ("KV cache blocks held by requests.", blocks.num_used),
        "sluice_kv_blocks_total": ("KV cache blocks in all.", blocks.num_blocks),
    }
    st = e.stats
    counters = {
        "sluice_prefill_tokens_total": ("Prompt tokens run through the model.", st.prefill_tokens),
        "sluice_prefix_cache_hit_tokens_total": (
            "Prompt tokens found in the prefix cache.",
            st.cached_tokens,
        ),
        "sluice_preemptions_total": ("Times a request was preempted.", st.preemptions),
        "sluice_steps_total": ("Forward passes.", st.steps),
    }
    return engine.metrics.render(gauges, counters)
