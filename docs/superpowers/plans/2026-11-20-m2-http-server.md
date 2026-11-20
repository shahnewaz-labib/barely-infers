# Milestone 2 — HTTP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve the engine over HTTP (complete + SSE streaming) through one worker thread, and measure it under concurrency 1/2/4/8 with our own load tester.

**Architecture:** `EngineWorker` (thread) owns the `Generator` and pulls `Job`s from a bounded `queue.Queue`; it pushes events back to each request's `asyncio.Queue` with `loop.call_soon_threadsafe`. FastAPI handlers validate, submit, await events, detokenize and respond. `bench/load_test.py` drives the server with closed-loop asyncio clients.

**Tech Stack:** Python ≥3.12, uv, PyTorch, FastAPI, uvicorn, httpx, unittest.

**Spec:** `docs/superpowers/specs/2026-11-20-m2-http-server-design.md`

## Global Constraints

- Tests are CPU-only, use the tiny deterministic model, need no downloads. Run: `uv run python -m unittest discover -s tests -v`.
- Never call PyTorch from the asyncio event loop; only the worker thread touches the `Generator` (except `encode`/`decode`, which are tokenizer-only).
- Request bounds: `prompt` non-empty; `max_tokens` 1–1024 (default 128); `temperature` 0–2 (default 0.7); `top_k` ≥1 or null; `top_p` in (0, 1] or null.
- Error bodies are `{"error": "<message>"}`: 400 for `ValueError` from `generate()`, 503 `"server busy"` for queue full, 500 `"internal error"` for anything else. Pydantic failures keep FastAPI's default 422.
- `max_queue` default 64; it counts waiting jobs, not the running one.
- Server always uses the KV cache.
- Commits: one unit of work each; fold fixes into the commit that introduced the code. End messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Whitespace-only prompt (`"   "`) passes pydantic but encodes to zero tokens → expect 400 `prompt encoded to zero tokens`, not 500 or a hang. *(Task 2 test)*
2. Client gives up while its job is still queued → job is cancelled and skipped, no forward pass runs. *(Task 1 + Task 2 tests)*
3. Model raises a non-`ValueError` mid-generation (e.g. MPS OOM) → 500 `internal error`, and the next request is still served. *(Task 1 + Task 2 tests)*
4. A character split across tokens → no stream delta contains a dangling `�`; concatenated deltas equal the final text. *(Task 3 test)*
5. Two concurrent requests with different prompts → each gets its own correct text. *(Task 2 test)*

---

### Task 1: Engine worker + shared tiny model fixture

**Files:**
- Create: `engine/worker.py`
- Create: `tests/tiny_model.py`
- Modify: `tests/test_kv_cache.py` (use the shared fixture; behavior unchanged)
- Test: `tests/test_worker.py`

**Interfaces:**
- Produces (`tests/tiny_model.py`):
  - `build_tiny_model(directory: str) -> tuple[ModelConfig, Qwen2]` — the exact config/weights currently in `KVCacheTests.setUpClass` (seed 42, ctx 32, fp32 CPU).
  - `make_generator(cfg, model) -> Generator` — the `Generator.__new__` pattern from `test_kv_cache.py`, plus `decode = lambda ids: " ".join(str(i) for i in ids)`; `encode` splits on whitespace into ints; `eos_token_id = -1`.
- Produces (`engine/worker.py`):
  ```python
  @dataclass
  class Job:
      prompt: str
      params: GenerationParams
      loop: asyncio.AbstractEventLoop
      out: asyncio.Queue
      cancel: threading.Event = field(default_factory=threading.Event)
      enqueued_at: float = field(default_factory=time.perf_counter)

  class QueueFull(Exception): ...

  class EngineWorker:
      def __init__(self, generator: Generator, max_queue: int = 64): ...
      def start(self) -> None: ...                 # daemon thread
      def stop(self, timeout: float = 5.0) -> None: ...  # sentinel + join
      def submit(self, job: Job) -> None: ...      # raises QueueFull
      @property
      def queue_depth(self) -> int: ...
  ```
- Events put on `job.out` (as tuples):
  - `("token", int)`
  - `("done", {"finish_reason": "stop"|"length"|"cancelled", "completion_tokens": int, "queue_ms": float, "service_ms": float})`
  - `("error", {"status": 400|500, "message": str})`

- [ ] **Step 1: Extract the fixture.** Move model construction into `tests/tiny_model.py`; make `KVCacheTests.setUpClass` and `make_generator` call it. Run the suite: all existing tests PASS.

- [ ] **Step 2: Write failing tests in `tests/test_worker.py`.** Helper `run_job(worker, prompt, params, cancel_before=False) -> list[tuple]` creates a loop-bound `Job`, submits, and collects events until `done`/`error`. Tests (prompt `"2 7 3"` unless noted):
  - `test_streams_tokens_then_length_done`: `max_new_tokens=5, temperature=0` → token ids equal `list(gen.generate("2 7 3", same params))`; last event `done` with `finish_reason == "length"`, `completion_tokens == 5`, `queue_ms >= 0`, `service_ms >= 0`.
  - `test_eos_gives_stop`: patch `engine.generator.sample` with `side_effect=[3, -1]` → tokens `[3]`, `finish_reason == "stop"`.
  - `test_value_error_is_400_and_worker_survives`: prompt `"   "` → `("error", {"status": 400, "message": "prompt encoded to zero tokens"})`; a following normal job completes.
  - `test_unexpected_exception_is_500_and_worker_survives`: patch `model.forward` with `side_effect=RuntimeError("boom")` for one job → `("error", {"status": 500, "message": "internal error"})`; next job (unpatched) completes.
  - `test_cancel_mid_generation`: `max_new_tokens=20`; patched `sample` sets `job.cancel` on its 2nd call and otherwise delegates → `finish_reason == "cancelled"`, `completion_tokens < 20`.
  - `test_cancelled_while_queued_is_skipped`: gate job A (patched `forward` waits on a `threading.Event`), submit job B with `cancel` already set, release gate → B's only event is `done` with `finish_reason == "cancelled"`, `completion_tokens == 0`, and `forward` saw no calls for B's prompt.
  - `test_queue_full`: `max_queue=1`, gate job A running, submit B (ok, `queue_depth == 1`), submit C → raises `QueueFull`.
  - `test_jobs_never_interleave`: wrap `gen.generate` to append `("start", prompt)`/`("end", prompt)` to a list; submit two jobs together → log is `start A, end A, start B, end B`.

- [ ] **Step 3: Run to verify failure.** `uv run python -m unittest tests.test_worker -v` → FAIL (`ModuleNotFoundError: engine.worker`).

- [ ] **Step 4: Implement `engine/worker.py`.** Worker loop: `get()`; sentinel → exit; if `cancel` set → emit cancelled `done` with 0 tokens; else iterate `generate(job.prompt, job.params)`, checking `cancel` after each token and calling `.close()` on the generator when cancelling. `queue_ms` = start − `enqueued_at`; `service_ms` = end − start. Emit via `job.loop.call_soon_threadsafe(job.out.put_nowait, event)`. Catch `ValueError` → 400 event; any other `Exception` → log with `logging.exception`, 500 event.

- [ ] **Step 5: Run to verify pass.** Full suite → PASS.

- [ ] **Step 6: Commit** `tests/tiny_model.py tests/test_kv_cache.py tests/test_worker.py engine/worker.py` — "Add engine worker thread for serving".

---

### Task 2: FastAPI app — health and complete-text endpoint

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (`uv add fastapi uvicorn httpx`)
- Create: `engine/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `Job`, `EngineWorker`, `QueueFull`, event tuples (Task 1); `make_generator`, `build_tiny_model` (Task 1).
- Produces:
  ```python
  class GenerateRequest(BaseModel): prompt, max_tokens, temperature, top_k, top_p  # bounds per Global Constraints
  def create_app(worker: EngineWorker, generator: Generator, *, model_name: str, device: str) -> FastAPI
  async def submit_and_wait_first(worker, generator, request: Request, body: GenerateRequest) -> tuple[Job, tuple] | JSONResponse
  async def next_event(job: Job, request: Request, poll_s: float = 0.1) -> tuple | None
  ```
  - `next_event` waits on `job.out` in `poll_s` slices, checks `await request.is_disconnected()` between slices; on disconnect sets `job.cancel` and returns `None`.
  - `submit_and_wait_first` returns a `JSONResponse` for 503 (`QueueFull`), for a first event of type `error` (status from the event), or when the client disconnected (status 499, body ignored).
- Response of `POST /v1/generate`: `{"text", "finish_reason", "usage": {"prompt_tokens", "completion_tokens"}, "timing": {"queue_ms", "service_ms", "total_ms"}}`. `prompt_tokens = len(generator.encode(prompt))`; `total_ms` measured in the handler from request receipt to `done`.
- `GET /health` → `{"status": "ok", "model": model_name, "device": device, "queue_depth": int}`.
- The app does not start or stop the worker; callers do.

- [ ] **Step 1: Add dependencies.** `uv add fastapi uvicorn httpx` → `uv.lock` updated, `uv run python -c "import fastapi, uvicorn, httpx"` exits 0.

- [ ] **Step 2: Write failing tests in `tests/test_server.py`.** Fixture: tiny generator, started `EngineWorker`, `TestClient(create_app(...))`; stop worker in teardown.
  - `test_health`: 200, `status == "ok"`, `queue_depth == 0`, model/device echoed.
  - `test_generate_happy_path`: `{"prompt": "2 7 3", "max_tokens": 5, "temperature": 0}` → 200; `text == gen.decode(list(gen.generate("2 7 3", GenerationParams(5, 0))))`; `finish_reason == "length"`; `usage == {"prompt_tokens": 3, "completion_tokens": 5}`; timing keys present and ≥ 0.
  - `test_validation_422`: each of `prompt=""`, `max_tokens=0`, `max_tokens=1025`, `temperature=-0.1`, `temperature=2.1`, `top_k=0`, `top_p=0`, `top_p=1.1` → 422.
  - `test_context_overflow_400`: `prompt="1 2 3", max_tokens=30` → 400, `error` contains `"exceeds 32"`; and `max_tokens=29` → 200 (exact fit).
  - `test_whitespace_prompt_400`: `prompt="   "` → 400, `{"error": "prompt encoded to zero tokens"}`.
  - `test_internal_error_500_then_recovers`: patch `model.forward` to raise `RuntimeError` once → 500 `{"error": "internal error"}`; next request 200.
  - `test_queue_full_503`: worker with `max_queue=1`, gate the model, fire two requests from threads, third → 503 `{"error": "server busy"}`; release gate.
  - `test_concurrent_requests_get_own_text`: two threads, prompts `"2 7 3"` and `"5 1"`, greedy, `max_tokens=4` → each text equals its own sequential expectation.
  - `test_disconnect_while_waiting_cancels`: call `next_event` with a fake request whose `is_disconnected()` returns `True` and an empty `job.out` → returns `None`, `job.cancel.is_set()`.

- [ ] **Step 3: Run to verify failure.** `uv run python -m unittest tests.test_server -v` → FAIL (`ModuleNotFoundError: engine.server`).

- [ ] **Step 4: Implement `engine/server.py`** with the interfaces above. Build `GenerationParams` from the body (`max_new_tokens=max_tokens`, `use_kv_cache=True`).

- [ ] **Step 5: Run to verify pass.** Full suite → PASS.

- [ ] **Step 6: Commit** `pyproject.toml uv.lock engine/server.py tests/test_server.py` — "Add HTTP server with complete-text endpoint".

---

### Task 3: SSE streaming endpoint

**Files:**
- Modify: `engine/server.py`
- Test: `tests/test_server.py`

**Interfaces:**
- Consumes: `submit_and_wait_first`, `next_event` (Task 2).
- Produces:
  ```python
  class TextStream:
      def __init__(self, decode: Callable[[list[int]], str]): ...
      def push(self, token_id: int) -> str: ...  # returns new text, "" while text ends in "�"
      def flush(self) -> str: ...                # any held-back text at the end
  async def stream_events(job, request, generator, first_event, prompt_tokens, started_at) -> AsyncIterator[str]
  ```
  - `POST /v1/generate_stream` returns `StreamingResponse(stream_events(...), media_type="text/event-stream")` after `submit_and_wait_first` succeeds (errors return the same JSONResponses as Task 2).
  - Wire format: `data: {"text": "<delta>"}\n\n` per non-empty delta; final `event: done\ndata: {"finish_reason", "usage", "timing"}\n\n`; a mid-stream error event → `event: error\ndata: {"error": msg}\n\n`.
  - `stream_events` sets `job.cancel` in `finally`.

- [ ] **Step 1: Write failing tests.**
  - `test_stream_matches_complete`: stream `{"prompt": "2 7 3", "max_tokens": 5, "temperature": 0}`; parse lines → every `data` before `done` is `{"text": ...}`, concatenation equals the Task 2 `text` for the same body; last event is `done` with `finish_reason == "length"` and `usage.completion_tokens == 5`.
  - `test_stream_errors_are_plain_json`: overflow body → 400 JSON (not an event stream).
  - `test_text_stream_holds_partial_characters`: `TextStream` with a fake decode mapping `[1] → "a�"`, `[1, 2] → "aé"`, `[1, 2, 3] → "aéb"` → pushes return `""`, `"aé"`, `"b"`; `flush()` → `""`.
  - `test_closing_stream_sets_cancel`: build a `Job`, put one token event on `job.out`, iterate `stream_events` once, `aclose()` it → `job.cancel.is_set()`.

- [ ] **Step 2: Run to verify failure.** `uv run python -m unittest tests.test_server -v` → new tests FAIL.

- [ ] **Step 3: Implement `TextStream`, `stream_events`, and the route.** Use `TextStream` in the Task 2 endpoint too, so both paths share detokenization.

- [ ] **Step 4: Run to verify pass.** Full suite → PASS.

- [ ] **Step 5: Commit** `engine/server.py tests/test_server.py` — "Add SSE streaming endpoint".

---

### Task 4: Server launcher and README

**Files:**
- Modify: `engine/server.py` (add `main()` and `if __name__ == "__main__"`)
- Modify: `README.md` (new "Serve" section after "Run"; add `engine/worker.py`, `engine/server.py` to the file table)
- Test: `tests/test_server.py`

**Interfaces:**
- Produces: `build_parser() -> argparse.ArgumentParser` with `--model` (default `Qwen/Qwen2.5-0.5B-Instruct`), `--device` (`mps`|`cpu`, default `mps`), `--host` (default `127.0.0.1`), `--port` (default `8000`), `--max-queue` (default `64`); `main() -> None` loads the `Generator`, runs an 8-token greedy warm-up, starts the worker, runs `uvicorn.run(app, host=..., port=...)`, stops the worker on exit.

- [ ] **Step 1: Write failing test** `test_parser_defaults`: `build_parser().parse_args([])` has the defaults above.
- [ ] **Step 2: Run to verify failure.** → FAIL (`build_parser` missing).
- [ ] **Step 3: Implement `build_parser` and `main`.**
- [ ] **Step 4: Run to verify pass.** Full suite → PASS.
- [ ] **Step 5: Manual smoke test.** `uv run python -m engine.server --device cpu --port 8001` in the background; then
  `curl -s localhost:8001/health` → `"status":"ok"`;
  `curl -s localhost:8001/v1/generate -H 'content-type: application/json' -d '{"prompt":"Once upon a time","max_tokens":16,"temperature":0}'` → JSON with non-empty `text`;
  `curl -sN localhost:8001/v1/generate_stream -H 'content-type: application/json' -d '{"prompt":"Once upon a time","max_tokens":16}'` → `data:` lines then `event: done`. Stop the server.
- [ ] **Step 6: Write README "Serve" section**: launch command, the three endpoints, request fields with bounds, one `curl` example each, error codes table (400/422/503/500).
- [ ] **Step 7: Commit** `engine/server.py tests/test_server.py README.md` — "Add server launcher and docs".

---

### Task 5: Load tester

**Files:**
- Create: `bench/load_test.py`
- Test: `tests/test_load_test.py`

**Interfaces:**
- Consumes: HTTP contract from Tasks 2–3; `create_app`, tiny fixture (tests only).
- Produces:
  ```python
  def percentile(values: list[float], p: float) -> float | None   # linear interpolation, p in [0, 100]; None if empty
  def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]  # (event name, JSON data); default event "message"
  async def one_request(client: httpx.AsyncClient, url: str, body: dict) -> dict
      # keys: status, ttft_ms, latency_ms, completion_tokens, queue_ms, service_ms, finish_reason
  async def run_level(client, url: str, body: dict, concurrency: int, total_requests: int) -> dict
      # keys: concurrency, requests_ok, errors, wall_s, output_tok_per_s, req_per_s,
      #       latency_ms {p50,p95,p99}, ttft_ms {p50,p95,p99}, mean_queue_ms, requests (raw list)
  def histogram(values: list[float], buckets: int = 10) -> str
  def main() -> None
  ```
  - Closed loop: `concurrency` client tasks pull from a shared remaining-count until `total_requests` have been sent.
  - Non-200 responses count in `errors` and are excluded from percentiles and throughput.
  - CLI: `--url` (default `http://127.0.0.1:8000`), `--concurrency` (default `1,2,4,8`), `--requests` (default `max(16, 8 * C)` per level), `--max-tokens` (default `64`), `--device` (filename label, default `mps`). Body: the `bench_basic.py` prompt, `temperature: 0`. One unmeasured warm-up request first. Writes `bench/results/m2_server_<device>.json` = `{"config": {...}, "levels": [run_level results]}` and prints a summary table plus `histogram(latency)` per level.
  - `httpx.AsyncClient(timeout=None)`: queue waits at C=8 far exceed httpx's 5 s default.

- [ ] **Step 1: Write failing tests.**
  - `test_percentile`: `[1, 2, 3, 4]` → p50 `2.5`, p0 `1`, p100 `4`, p99 `≈3.97`; `[]` → `None`.
  - `test_parse_sse`: lines `['data: {"text": "a"}', '', 'event: done', 'data: {"finish_reason": "length"}', '']` → `[("message", {"text": "a"}), ("done", {"finish_reason": "length"})]`.
  - `test_run_level_against_tiny_app`: `httpx.AsyncClient(transport=httpx.ASGITransport(app))` over the tiny app, body `{"prompt": "2 7 3", "max_tokens": 4, "temperature": 0}`, `concurrency=3, total_requests=7` → `requests_ok == 7`, `errors == 0`, `len(requests) == 7`, each `completion_tokens == 4`, `latency_ms["p50"] >= ttft_ms["p50"]`.
  - `test_errors_counted_not_measured`: body with `max_tokens: 30` (overflow) → `errors == total_requests`, `requests_ok == 0`, percentiles `None`.
- [ ] **Step 2: Run to verify failure.** `uv run python -m unittest tests.test_load_test -v` → FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement `bench/load_test.py`.** Add the repo root to `sys.path` as `bench_basic.py` does.
- [ ] **Step 4: Run to verify pass.** Full suite → PASS.
- [ ] **Step 5: Commit** `bench/load_test.py tests/test_load_test.py` — "Add concurrent load tester".

---

### Task 6: Real benchmark run and write-up

**Files:**
- Create: `bench/results/m2_server_mps.json` (generated)
- Create: `bench/results/M2_SERVER.md`
- Modify: `TODO.md` (tick M2 items done; progress-log M2 row), `README.md` (Status → Milestone 2; benchmark section mentions the load tester)

- [ ] **Step 1: Single-stream reference.** `uv run python bench/bench_basic.py --device mps --max-new-tokens 64 --trials 3` → note median `decode_tok_per_s` and `ttft_ms`.
- [ ] **Step 2: Start server** `uv run python -m engine.server --device mps` (background); wait for `/health` 200.
- [ ] **Step 3: Load test.** `uv run python bench/load_test.py --device mps` → JSON written, four levels, `errors == 0` at every level. Stop the server.
- [ ] **Step 4: Write `bench/results/M2_SERVER.md`**: hardware (`sysctl -n machdep.cpu.brand_string`, macOS version, torch version), exact commands, table per level (req/s, output tok/s, TTFT p50/p95/p99, latency p50/p95/p99, mean queue_ms), the `bench_basic` single-stream numbers for comparison, and a short analysis: output tok/s should stay near single-stream speed while latency and queue time grow roughly linearly with concurrency; state what the measured numbers actually show, including surprises.
- [ ] **Step 5: Update `TODO.md` and `README.md`** as listed. Leave unchecked any roadmap item not delivered (the "plot" in the load-test item: note tables now, charts in M4).
- [ ] **Step 6: Full suite** → PASS.
- [ ] **Step 7: Commit** results, write-up, TODO, README — "Milestone 2: HTTP server".
