"""One thread owns the generator and serves queued generation jobs in order.

HTTP handlers run on an asyncio event loop and must never block it with
PyTorch work. They submit a Job; this worker runs it and sends events back to
the job's asyncio.Queue through its loop. One sequence runs at a time, so
extra concurrent requests wait in the queue. Milestone 3 grows this loop into
a scheduler that advances many sequences per step.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import queue
import threading
import time

from .generator import GenerationParams, Generator

log = logging.getLogger(__name__)

_STOP = object()


@dataclass
class Job:
    """One generation request, plus the channel its events go back through.

    Events put on `out`:
      ("token", token_id)
      ("done", {"finish_reason", "completion_tokens", "queue_ms", "service_ms"})
      ("error", {"status": 400 | 500, "message": str})
    """

    prompt: str
    params: GenerationParams
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue
    cancel: threading.Event = field(default_factory=threading.Event)
    enqueued_at: float = field(default_factory=time.perf_counter)


class QueueFull(Exception):
    """Raised by submit() when max_queue jobs are already waiting."""


class EngineWorker:
    def __init__(self, generator: Generator, max_queue: int = 64):
        self.generator = generator
        # Counts waiting jobs only: the running job has already been taken off.
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread = threading.Thread(target=self._run, name="engine-worker", daemon=True)

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread.is_alive():
            self._queue.put(_STOP, timeout=timeout)
            self._thread.join(timeout)

    def submit(self, job: Job) -> None:
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            raise QueueFull from None

    def _run(self) -> None:
        while (job := self._queue.get()) is not _STOP:
            self._serve(job)

    def _serve(self, job: Job) -> None:
        def emit(event: tuple) -> None:
            job.loop.call_soon_threadsafe(job.out.put_nowait, event)

        started = time.perf_counter()
        count, finish = 0, "cancelled"
        if not job.cancel.is_set():
            stream = self.generator.generate(job.prompt, job.params)
            try:
                for token_id in stream:
                    if job.cancel.is_set():
                        break
                    emit(("token", token_id))
                    count += 1
                else:
                    finish = "length" if count == job.params.max_new_tokens else "stop"
            except ValueError as exc:
                emit(("error", {"status": 400, "message": str(exc)}))
                return
            except Exception:
                log.exception("generation failed")
                emit(("error", {"status": 500, "message": "internal error"}))
                return
            finally:
                stream.close()  # releases the KV cache when cancelled early
        ended = time.perf_counter()
        emit(("done", {
            "finish_reason": finish,
            "completion_tokens": count,
            "queue_ms": (started - job.enqueued_at) * 1000,
            "service_ms": (ended - started) * 1000,
        }))
