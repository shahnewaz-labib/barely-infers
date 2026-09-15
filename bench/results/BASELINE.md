# Milestone 0 — Baseline: naive full-recompute generation loop

**Date:** 2026-08-25 · **Model:** Qwen2.5-0.5B-Instruct · **Device:** Apple M-series (MPS) · **dtype:** bfloat16

## The "before" picture

| Metric | Value |
|---|---|
| Decode throughput | **9.7 tok/s** |
| Latency per token | 103.2 ms |
| Prefill (15-token prompt) | 290.7 ms |
| Allocated memory | ~997 MB |
| KV cache | ❌ none — full recompute every step |

Raw JSON: `naive_mps.json`

These are exploratory measurements. The field named `decode_tok_per_s`
includes prompt processing in its timing; `prefill_ms` includes a cold forward
pass and tokenization. Warm-up, repeated trials, and separate decode/TTFT
measurements are still needed for a controlled comparison.

## Why it's slow

The naive `generate()` recomputes attention over the ENTIRE sequence for every
new token. This repeats projections and feed-forward work for previous tokens,
as well as computing the full attention matrix again. Full attention itself
has quadratic cost in sequence length per forward pass.

Expected Milestone 1 (KV cache) result: only the newest token is pushed through
the model; cached keys/values are attended to but not recomputed.
Cached attention still reads earlier keys/values as context grows. The actual
speedup depends on hardware and workload and will be measured, not assumed.

## Milestone 1 results (to fill in)

| Metric | Naive | KV cache | Speedup |
|---|---|---|---|
| Decode tok/s | 9.7 | TBD | TBD |
| ms/token | 103 | TBD | TBD |
