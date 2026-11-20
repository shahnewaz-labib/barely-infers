"""HTTP API: handlers validate and wait; the EngineWorker thread does the work.

Endpoints:
  GET  /health
  POST /v1/generate         complete text in one JSON response
  POST /v1/generate_stream  server-sent events, one per text delta, then `done`

Run: uv run python -m engine.server --device mps
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Callable
import json
import logging
import sys
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .generator import GenerationParams, Generator
from .worker import EngineWorker, Job, QueueFull


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(128, ge=1, le=1024)
    temperature: float = Field(0.7, ge=0, le=2)
    top_k: int | None = Field(None, ge=1)
    top_p: float | None = Field(None, gt=0, le=1)

    def params(self) -> GenerationParams:
        return GenerationParams(
            max_new_tokens=self.max_tokens, temperature=self.temperature,
            top_k=self.top_k, top_p=self.top_p, use_kv_cache=True,
        )


def error_response(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def client_gone() -> JSONResponse:
    # Nobody reads this; 499 just marks the request as abandoned in logs.
    return error_response(499, "client disconnected")


async def next_event(job: Job, request: Request, poll_s: float = 0.1) -> tuple | None:
    """Wait for the job's next event; cancel the job and return None on disconnect."""
    while True:
        if await request.is_disconnected():
            job.cancel.set()
            return None
        try:
            return await asyncio.wait_for(job.out.get(), timeout=poll_s)
        except TimeoutError:
            continue


async def submit_and_wait_first(
    worker: EngineWorker, generator: Generator, request: Request, body: GenerateRequest,
) -> tuple[Job, tuple] | JSONResponse:
    """Queue the job and wait for its first event, so errors become real 4xx/5xx.

    The wait covers any time spent queued behind other requests.
    """
    job = Job(prompt=body.prompt, params=body.params(),
              loop=asyncio.get_running_loop(), out=asyncio.Queue())
    try:
        worker.submit(job)
    except QueueFull:
        return error_response(503, "server busy")
    event = await next_event(job, request)
    if event is None:
        return client_gone()
    if event[0] == "error":
        return error_response(event[1]["status"], event[1]["message"])
    return job, event


class TextStream:
    """Turn token ids into text deltas without splitting multi-token characters.

    Decoding a prefix that ends mid-character yields U+FFFD; that text is held
    back until a later token completes the character.
    """

    def __init__(self, decode: Callable[[list[int]], str]):
        self._decode = decode
        self._ids: list[int] = []
        self._sent = 0

    def push(self, token_id: int) -> str:
        self._ids.append(token_id)
        text = self._decode(self._ids)
        if text.endswith("\ufffd"):
            return ""
        return self._take(text)

    def flush(self) -> str:
        return self._take(self._decode(self._ids)) if self._ids else ""

    def _take(self, text: str) -> str:
        delta, self._sent = text[self._sent:], len(text)
        return delta


def done_payload(done: dict, prompt_tokens: int, started_at: float) -> dict:
    return {
        "finish_reason": done["finish_reason"],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": done["completion_tokens"]},
        "timing": {
            "queue_ms": round(done["queue_ms"], 2),
            "service_ms": round(done["service_ms"], 2),
            "total_ms": round((time.perf_counter() - started_at) * 1000, 2),
        },
    }


def sse(data: dict, event: str | None = None) -> str:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data)}\n\n"


async def stream_events(
    job: Job, request: Request, generator: Generator, first_event: tuple,
    prompt_tokens: int, started_at: float,
) -> AsyncIterator[str]:
    """SSE body. Closing it early (client gone) cancels the job."""
    text = TextStream(generator.decode)
    event = first_event
    try:
        while event[0] == "token":
            if delta := text.push(event[1]):
                yield sse({"text": delta})
            event = await next_event(job, request)
            if event is None:
                return
        if tail := text.flush():
            yield sse({"text": tail})
        if event[0] == "error":
            yield sse({"error": event[1]["message"]}, "error")
        else:
            yield sse(done_payload(event[1], prompt_tokens, started_at), "done")
    finally:
        job.cancel.set()


def create_app(worker: EngineWorker, generator: Generator, *, model_name: str, device: str) -> FastAPI:
    """Build the API around an already-started worker. Callers own its lifecycle."""
    app = FastAPI(title="barely-infers")

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_name, "device": device,
                "queue_depth": worker.queue_depth}

    @app.post("/v1/generate")
    async def generate(body: GenerateRequest, request: Request):
        started_at = time.perf_counter()
        result = await submit_and_wait_first(worker, generator, request, body)
        if isinstance(result, JSONResponse):
            return result
        job, event = result
        text, parts = TextStream(generator.decode), []
        while event[0] == "token":
            parts.append(text.push(event[1]))
            event = await next_event(job, request)
            if event is None:
                return client_gone()
        if event[0] == "error":
            return error_response(event[1]["status"], event[1]["message"])
        parts.append(text.flush())
        prompt_tokens = len(generator.encode(body.prompt))
        return {"text": "".join(parts), **done_payload(event[1], prompt_tokens, started_at)}

    @app.post("/v1/generate_stream")
    async def generate_stream(body: GenerateRequest, request: Request):
        started_at = time.perf_counter()
        result = await submit_and_wait_first(worker, generator, request, body)
        if isinstance(result, JSONResponse):
            return result
        job, first_event = result
        events = stream_events(job, request, generator, first_event,
                               len(generator.encode(body.prompt)), started_at)
        return StreamingResponse(events, media_type="text/event-stream")

    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="barely-infers HTTP server")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-queue", type=int, default=64,
                        help="waiting requests allowed before answering 503")
    return parser


def main() -> None:
    import uvicorn

    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO)
    print(f"loading model on {args.device} ...", file=sys.stderr, flush=True)
    generator = Generator(args.model, device=args.device)
    # Warm up so the first request does not pay one-time device setup costs.
    for _ in generator.generate("Hello", GenerationParams(max_new_tokens=8, temperature=0)):
        pass
    worker = EngineWorker(generator, max_queue=args.max_queue)
    worker.start()
    try:
        app = create_app(worker, generator, model_name=args.model, device=args.device)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
