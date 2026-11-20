"""HTTP API: handlers validate and wait; the EngineWorker thread does the work.

Endpoints:
  GET  /health
  POST /v1/generate         complete text in one JSON response
"""

from __future__ import annotations

import asyncio
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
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


def timing(done: dict, started_at: float) -> dict:
    return {
        "queue_ms": round(done["queue_ms"], 2),
        "service_ms": round(done["service_ms"], 2),
        "total_ms": round((time.perf_counter() - started_at) * 1000, 2),
    }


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
        ids = []
        while event[0] == "token":
            ids.append(event[1])
            event = await next_event(job, request)
            if event is None:
                return client_gone()
        if event[0] == "error":
            return error_response(event[1]["status"], event[1]["message"])
        done = event[1]
        return {
            "text": generator.decode(ids),
            "finish_reason": done["finish_reason"],
            "usage": {"prompt_tokens": len(generator.encode(body.prompt)),
                      "completion_tokens": done["completion_tokens"]},
            "timing": timing(done, started_at),
        }

    return app
