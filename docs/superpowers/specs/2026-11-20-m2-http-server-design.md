# Milestone 2 — HTTP server: design

## Intent

Put the existing single-sequence engine behind an HTTP API and measure how it
behaves under concurrent load. The server serves one request at a time, so
throughput should stay flat while latency grows with concurrency. That
measured ceiling is the "before" number M3 (continuous batching) must beat.

The project is also a portfolio piece. Numbers must be honest and
reproducible, and the code must be explainable line by line.

## Goals

- `GET /health`, `POST /v1/generate` (complete text), `POST /v1/generate_stream` (SSE).
- One engine instance owned by one worker thread, fed by a FIFO queue.
- Clean 4xx errors for bad parameters and context overflow.
- Client disconnect stops generation between tokens.
- Own load tester measuring throughput, TTFT and end-to-end latency
  (p50/p95/p99) at concurrency 1, 2, 4, 8.
- Results written up in `bench/results/M2_SERVER.md`.

## Non-goals

- Batching of any kind (M3).
- OpenAI-compatible API shape, chat templates, auth, multiple models.
- Exposing `use_kv_cache` over HTTP; the server always uses the cache.
- Matplotlib charts (M4 builds the chart pipeline; M2 records tables).

## Anti-goals

- A server design M3 must throw away. The worker loop must be the place
  M3's `scheduler.step()` grows into.
- Blocking the asyncio event loop with PyTorch calls.
- Benchmark numbers that mix in model load or warm-up.

## Constraints

- Python ≥ 3.12, `uv`, PyTorch; MPS default, CPU supported.
- `Generator.generate()` is a blocking sync generator that raises
  `ValueError` on its first `next()` for empty prompts and context overflow.
- New dependencies: `fastapi`, `uvicorn`, `httpx` (load tester and tests).
- Tests stay CPU-only with the tiny deterministic model; no downloads.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. `asyncio.Lock` per request, tokens pulled via `run_in_executor` | ~30 fewer lines; M3 must replace it | Rejected |
| B. One worker thread owns the engine; requests go through a queue; tokens return through per-request channels | Bit more plumbing; worker loop becomes M3's scheduler loop; cancellation is a flag | **Chosen by user** |

## Architecture

```text
HTTP handler (asyncio)                     EngineWorker (thread)
──────────────────────                     ─────────────────────
validate body (pydantic)
job = Job(prompt, params, out, cancel)
submit(job) ───────── queue.Queue ───────► job = queue.get()
                                           if job.cancel set: skip
await out.get() ◄── loop.call_soon_ ────── for token in generate(...):
  token / done / error   threadsafe            if job.cancel set: close, emit done(cancelled)
                                               emit token
on disconnect: job.cancel.set()            emit done(stop|length) or error
```

### `engine/worker.py`

- `Job`: `prompt`, `GenerationParams`, `out: asyncio.Queue`, `loop`,
  `cancel: threading.Event`, `enqueued_at` (perf_counter).
- `EngineWorker(generator, max_queue=64)`: daemon thread, `start()`, `stop()`
  (sentinel), `submit(job)` raises `QueueFull` when the queue is at capacity,
  `queue_depth` property.
- Events pushed to `job.out` via `loop.call_soon_threadsafe(out.put_nowait, ev)`:
  - `("token", token_id)`
  - `("done", {"finish_reason", "completion_tokens", "queue_ms", "service_ms"})`
  - `("error", {"status": 400, "message": msg})` for `ValueError` from
    `generate()`; other exceptions produce
    `("error", {"status": 500, "message": "internal error"})` and are logged;
    the worker keeps running.
- `finish_reason`: `cancelled` if the cancel flag stopped it; `length` if
  `completion_tokens == max_new_tokens`; otherwise `stop` (EOS).
- Cancellation: check `job.cancel` before starting a job and after each token;
  call `.close()` on the generator so its `finally` releases the cache.
- The worker deals in token ids only. Detokenization happens in the handler,
  keeping the worker loop minimal for M3.

### `engine/server.py`

- `create_app(worker, generator)` app factory, so tests inject a tiny model.
- `main()` CLI: `--model`, `--device`, `--host`, `--port`, `--max-queue`. Loads
  the model, runs an 8-token greedy warm-up, starts the worker, runs uvicorn.
  Launch: `uv run python -m engine.server --device mps`.
- Request body (pydantic):

  | Field | Type | Default | Bounds |
  |---|---|---|---|
  | `prompt` | str | required | non-empty |
  | `max_tokens` | int | 128 | 1–1024 |
  | `temperature` | float | 0.7 | 0–2 |
  | `top_k` | int \| null | null | ≥ 1 |
  | `top_p` | float \| null | null | (0, 1] |

  Pydantic failures return FastAPI's default 422.
- Both endpoints submit a job, then await the first event before responding:
  - first event `error` → its status (400 or 500) with `{"error": message}`
  - queue full on submit → 503 `{"error": "server busy"}`
  - otherwise proceed. Response headers therefore go out at first-token time.
  - while waiting for that first event (possibly a long queue wait), poll
    `request.is_disconnected()` and cancel the job on disconnect, so a client
    that gives up while queued never costs GPU time.
  - `max_queue` counts waiting jobs, not the one running.
- `POST /v1/generate` → 200
  `{"text", "finish_reason", "usage": {"prompt_tokens", "completion_tokens"},
  "timing": {"queue_ms", "service_ms", "total_ms"}}`.
  While waiting it polls `request.is_disconnected()` and cancels on disconnect.
- `POST /v1/generate_stream` → `text/event-stream`:
  - `data: {"text": "<delta>"}` per token. Deltas come from cumulative
    decode, as in `engine/cli.py`, so multibyte characters never split.
  - final `event: done` / `data: {finish_reason, usage, timing}`.
  - mid-stream `error` (not expected after the first token) → `event: error`.
  - the response generator's `finally` sets `job.cancel`, covering disconnects.
- `prompt_tokens` comes from `generator.encode(prompt)` in the handler.
- `GET /health` → `{"status": "ok", "model", "device", "queue_depth"}`.

### `bench/load_test.py`

- asyncio + httpx, closed loop: `C` clients each send requests back-to-back to
  `/v1/generate_stream` until `--requests` total complete (default `8 × C`,
  minimum 16).
- Fixed prompt (the one `bench_basic.py` uses), `temperature=0`, `max_tokens=64`.
- One unmeasured warm-up request before timing.
- Per request, client-side: TTFT (send → first `data:` event), end-to-end
  latency, completion tokens; plus server `queue_ms`/`service_ms` from `done`.
- Aggregate: wall time, total output tokens/s, requests/s, p50/p95/p99 of
  latency and TTFT, mean queue_ms.
- `--concurrency 1,2,4,8` runs each level in turn against a running server.
- Output: terminal table plus a text latency histogram per level; JSON at
  `bench/results/m2_server_<device>.json` with per-level summary and raw
  per-request records.

### `bench/results/M2_SERVER.md`

Hardware, command lines, results table per concurrency level, and an
explanation of where throughput flat-lines and why (one sequence at a time:
added clients only add queue wait). Comparison to `bench_basic.py`
single-stream decode speed to show the server's own overhead.

## Tests (`tests/test_server.py`, CPU, tiny model)

- Health reports queue depth.
- Non-streaming happy path: text, `finish_reason`, usage, timing present.
- Streaming: well-formed SSE, deltas concatenate to the non-streaming text
  under greedy decoding, terminates with `done`.
- Validation: empty prompt / out-of-range params → 422; context overflow → 400.
- Queue full → 503 (worker blocked on a gated job, `max_queue=1`).
- Cancellation: setting `job.cancel` mid-generation yields
  `finish_reason: cancelled` with fewer tokens than `max_tokens`, and the
  next job still runs.
- Serialization: two concurrent jobs never interleave inside the worker.

## Left to the builder

- How the tiny test model gets a tokenizer (build a minimal `tokenizers`
  model in the fixture, or patch `encode`/`decode`).
- Logging format; uvicorn settings beyond host/port.
- Exact histogram bucket edges.
- Shared test fixture extraction from `tests/test_kv_cache.py` if useful.

## Calls made by Claude (not discussed with the user)

- `POST` for streaming instead of the roadmap's `GET`.
- Await first event before responding, so validation errors are real 4xx.
- Bounded queue (64) with 503 when full.
- Server-side `queue_ms`/`service_ms` in responses, to split wait from work.
- No charts in M2; tables only.
- Server always uses the KV cache.
