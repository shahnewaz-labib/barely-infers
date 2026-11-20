# barely-infers — Roadmap

> Goal: build an LLM inference server from first principles, with measured improvement at every milestone.
> The story arc: naive loop → KV cache → server → continuous batching → published benchmarks.
> Mark each milestone with a checkpoint commit. Gather final performance numbers
> by comparing those checkpoints using a common benchmark harness.

---

## Milestone 0 — Baseline: dumbest working generator

**Target artifact:** CLI that streams generated text · **Metric to capture:** batch=1 tokens/sec (the "before" number)

- [x] Set up environment (`uv`, `torch`, `tokenizers`, `safetensors`)
- [x] Verify device works: MPS on Mac (`torch.backends.mps.is_available()`) or CUDA on rented GPU
- [x] Download Qwen2.5-0.5B-Instruct weights (local CA bundle needed for download; excluded from Git)
- [x] Load weights manually with `safetensors` + config JSON (don't use `AutoModelForCausalLM` for the engine path)
- [x] Run one forward pass by hand: embeddings → layers → logits; sanity-check output shape
- [x] Implement `generate()` — naive loop, re-feed full token sequence every step
- [x] Implement greedy decoding first, then temperature sampling
- [x] Add top-k / top-p sampling
- [x] Wire up tokenizer (HuggingFace `tokenizers` lib is fine — writing BPE is a separate project)
- [x] CLI: `python -m engine "Once upon a time"` streams tokens as they're produced
- [x] Write `bench/bench_basic.py`: initial throughput and prompt-forward timing
- [x] Separate warm-up, prefill, decode, and time-to-first-token measurements
- [x] Run configurable benchmark trials (default: three) and report median metrics
- [ ] Validate forward-pass outputs against a reference implementation
- [x] 📊 Record baseline numbers in `bench/results/BASELINE.md` → **9.7 tok/s naive**

## Milestone 1 — KV cache

**Target artifact:** cached generator · **Metric:** measured speedup over baseline, not a guaranteed target

- [x] Forward pass accepts and updates a per-layer `KVCache`
- [x] Decode path: run ONLY the newest token through the model, attend to cached K/V
- [x] Prefill path: process entire prompt once, populate cache, then switch to decode
- [x] Correctness test: compare cached and naive logits within numerical tolerance and check greedy token agreement
- [x] Handle max context length — reject overflow cleanly
- [x] Quantify K/V payload growth per token; verify tensor byte counts in tests
- [x] Extend bench script with cached/naive modes and separate output files
- [x] Mark checkpoint commit: `Milestone 1: KV cache`
- [ ] Final benchmark study: record speedup versus Milestone 0 using shared methodology

## Milestone 2 — HTTP server

**Target artifact:** FastAPI service with streaming · **Metric to capture:** behavior under concurrent load (expect queuing)

- [x] FastAPI app skeleton with health endpoint
- [x] `POST /v1/generate` — JSON `{prompt, max_tokens, temperature}` → completed text
- [x] `POST /v1/generate_stream` (SSE) — token-by-token streaming events
- [x] Async endpoints; single global engine owned by a worker thread behind a queue
- [x] Request validation + graceful errors (bad params, context overflow)
- [x] Cancellation: client disconnect stops generation (freeing GPU work early)
- [x] Write own concurrent load tester `bench/load_test.py` (threads/asyncio + latency histogram)
- [x] Load test at concurrency = 1, 2, 4, 8 — throughput + p50/p95/p99 latency (tables now; charts in M4)
- [x] 📊 Record results in `bench/results/M2_SERVER.md` → **flat at ~38 tok/s; p50 latency 1.7 s → 13.5 s at 8 clients**

## Milestone 3 — Continuous batching (the core of the project)

**Target artifact:** scheduler serving N requests concurrently · **Metric:** throughput and latency versus M2 under matched load

- [ ] Refactor generate loop into step-based engine: `scheduler.step()` advances ALL running sequences one token
- [ ] Static batching first: pad running batch to longest sequence, measure win
- [ ] Sequence lifecycle states: `QUEUED → PREFILLING → DECODING → FINISHED`
- [ ] Per-sequence finish detection (EOS / max_tokens) inside batched step
- [ ] **Continuous admission:** finished sequence evicted → queued request admitted immediately mid-batch
- [ ] Left-padding / position-id handling so padded rows don't corrupt real ones
- [ ] Backpressure: cap concurrent sequences by KV-cache memory budget, not request count
- [ ] Streaming still works per-request while batched (route correct slices of logits/tokens)
- [ ] Load test same matrix as M2 (concurrency 1–32): throughput + latency curves
- [ ] Profile: find the new bottleneck (likely memory bandwidth or Python overhead) — write down findings
- [ ] 📊 Record results in `bench/results/M3_BATCHING.md`

## Milestone 4 — Polish, publish, compare against vLLM

**Target artifact:** public repo + README deep-dive + deployed endpoint

- [ ] Benchmark suite runs end-to-end with one command, outputs charts (matplotlib PNGs into `bench/results/`)
- [ ] Serve same model via vLLM; run identical load tests; add honest comparison table/graphs
- [ ] README: architecture diagram, design choices, dead ends, bottleneck analysis, numbers story (M0→M3)
- [ ] Config via env vars/model args; clean logging; type hints; basic unit tests for cache + scheduler
- [ ] Deploy somewhere public (HF Space / small cloud box) with a live URL
- [ ] Optional stretch (pick ONE if time remains):
  - [ ] Int8 weight quantization + quality/speed comparison
  - [ ] Prefix caching (shared system prompt reuses KV)
  - [ ] Speculative decoding with a tiny draft model

---

## Progress log

| Date | Milestone | tokens/sec | Notes |
|---|---|---|---|
| 2026-08-25 | M0 baseline | 9.7 (MPS, bf16) | naive full-recompute; prefill 290ms @15 tok |
| | M1 KV cache | | |
| 2026-11-20 | M2 server | 38.4 (MPS, bf16) | flat across 1–8 clients; p50 latency 1.7 s → 13.5 s; server adds ~4 ms TTFT |
| | M3 batching | | |
