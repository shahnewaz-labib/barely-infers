# Milestone 2 — HTTP server under concurrent load

**Measured:** 2026-11-20 · Apple M3 Pro, 36 GB, macOS 27.2 · PyTorch 2.13.0 (MPS, bf16),
FastAPI 0.165.0, uvicorn 0.54.0 · Qwen2.5-0.5B-Instruct · KV cache on.

## Result

Adding clients does not add throughput. It only adds waiting.

```text
output tok/s                          latency p50 (s)
  40 ┤ ●──────●──────●──────●            14 ┤                     ●
  30 ┤                                   10 ┤
  20 ┤                                    7 ┤              ●
  10 ┤                                    3 ┤       ●
   0 ┼──────┬──────┬──────┬──             0 ┼ ●─────┬──────┬──────┬──
     1      2      4      8  clients        1      2      4      8  clients
```

| Clients | Requests | req/s | Output tok/s | TTFT p50 / p95 / p99 (ms) | Latency p50 / p95 / p99 (ms) | Mean queue (ms) | Mean service (ms) | Errors |
|---|---|---|---|---|---|---|---|---|
| 1 | 16 | 0.60 | 38.4 | 35 / 36 / 36 | 1,662 / 1,708 / 1,761 | 0 | 1,665 | 0 |
| 2 | 16 | 0.58 | 36.9 | 1,747 / 1,922 / 1,978 | 3,434 / 3,706 / 3,734 | 1,626 | 1,734 | 0 |
| 4 | 32 | 0.60 | 38.3 | 5,031 / 5,132 / 5,167 | 6,675 / 6,792 / 6,796 | 4,700 | 1,673 | 0 |
| 8 | 64 | 0.59 | 37.5 | 11,883 / 12,166 / 12,252 | 13,540 / 13,846 / 13,917 | 11,185 | 1,707 | 0 |

Every request: the same 15-token prompt, 64 output tokens, greedy decoding.
Raw per-request records are in [`m2_server_mps.json`](m2_server_mps.json).

## Why it flat-lines

```text
time ─────────────────────────────────────────────►
worker   [ req A 1.7s ][ req B 1.7s ][ req C 1.7s ] ...
client B  waiting ─────►[ streaming ]
client C  waiting ──────────────────►[ streaming ]
```

- One worker runs one sequence at a time. The GPU decodes about 38 tokens/s
  whether one client is connected or eight.
- **Service time stays constant** at about 1.7 s per request at every level.
  The work per request never changes.
- **Queue time grows linearly.** With C clients, a new request waits behind
  about C − 1 others: 7 × 1.67 s ≈ 11.7 s at C = 8, against 11.2 s measured.
- **TTFT is mostly queue time.** It goes from 35 ms alone to 11.9 s at 8 clients.
- Latency p95 and p99 sit close to p50 because every request is identical. Real
  traffic with mixed lengths would spread them out.

## Server overhead

Single-stream engine benchmark, same prompt and token count, no HTTP:

```bash
uv run python bench/bench_basic.py --device mps --max-new-tokens 64 --trials 3
```

| | Decode tok/s | TTFT (ms) | 64-token request (ms) |
|---|---|---|---|
| Engine only ([`kv_cache_mps.json`](kv_cache_mps.json)) | 37.7 | 31 | ≈ 31 + 63 × 26.5 = 1,701 |
| Through the server, 1 client | 38.4 (incl. TTFT) | 35 | 1,662 |

HTTP, SSE and the thread hand-off add about 4 ms to the first token and nothing
measurable per token. The bottleneck is the single sequence, not the server.

## What M3 has to beat

- **Throughput:** 38 tok/s, flat from 1 to 8 clients.
- **Latency at 8 clients:** 13.5 s p50, 11.9 s TTFT p50.

Batching runs several sequences in one forward pass. Decoding a 0.5B model at
batch size 1 is limited by memory bandwidth, so more rows per pass should raise
total tok/s and cut queue time. M3 measures how much.

## Reproduce

```bash
uv run python -m engine.server --device mps           # terminal 1
uv run python bench/load_test.py --device mps         # terminal 2
```

Defaults: concurrency `1,2,4,8`, `max(16, 8 × C)` requests per level, 64 tokens,
one unmeasured warm-up request. Charts come in Milestone 4; this milestone
records tables.
