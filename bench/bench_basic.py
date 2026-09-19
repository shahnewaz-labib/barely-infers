"""Benchmark harness for the inference engine.

Usage: uv run python bench/bench_basic.py --device mps --max-new-tokens 64 --trials 3

Measures:
  - prefill latency (prompt forward pass only, after warm-up)
  - time to first yielded token (including tokenization and sampling)
  - decode throughput and time per output token after the first token
  - peak stored K/V payload and cached-token count during generation

Loading and warm-up are excluded. Zero yielded tokens gives no TTFT;
fewer than two yielded tokens gives no decode throughput or TPOT.
Loads and warms up once, then reports individual trials and per-metric medians.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engine.generator import GenerationParams, GenerationStats, Generator
from engine.cache import KVCache


def bench(device: str, max_new_tokens: int, trials: int = 3, use_kv_cache: bool = True) -> dict:
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    prompt = "The quick brown fox jumps over the lazy dog. The meaning of life is"
    gen = Generator("Qwen/Qwen2.5-0.5B-Instruct", device=device)

    # Warm up before starting any measurement.
    warmup_params = GenerationParams(max_new_tokens=8, temperature=0, use_kv_cache=use_kv_cache)
    for _ in gen.generate(prompt, warmup_params):
        pass

    if device == "mps":
        torch.mps.synchronize()

    results = [run_trial(gen, prompt, device, max_new_tokens, use_kv_cache) for _ in range(trials)]
    medians = {}
    for metric in (
        "prefill_ms", "ttft_ms", "decode_tok_per_s", "tpot_ms", "allocated_mem_mb",
        "kv_cache_peak_mb", "kv_cache_peak_tokens",
    ):
        values = [result[metric] for result in results if result[metric] is not None]
        precision = 6 if metric == "kv_cache_peak_mb" else 2
        medians[metric] = round(median(values), precision) if values else None

    return {
        "device": device,
        "dtype": str(gen.model.dtype),
        "model": "Qwen2.5-0.5B-Instruct",
        "prompt_tokens": len(gen.encode(prompt)),
        "max_new_tokens": max_new_tokens,
        "temperature": 0,
        "kv_cache": use_kv_cache,
        "kv_cache_bytes_per_token": (
            2 * gen.cfg.num_hidden_layers * gen.cfg.num_key_value_heads * gen.cfg.head_dim
            * gen.model.weights["model.embed_tokens.weight"].element_size()
            if use_kv_cache else 0
        ),
        "num_trials": trials,
        "median": medians,
        "trials": results,
    }


def run_trial(
    gen: Generator, prompt: str, device: str, max_new_tokens: int,
    use_kv_cache: bool = True,
) -> dict:
    # Each generation starts fresh; loading and warm-up happen in bench().
    ids = list(gen.encode(prompt))
    prefill_cache = KVCache(gen.cfg.num_hidden_layers) if use_kv_cache else None
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    gen.model.forward(ids, cache=prefill_cache)  # measured prompt forward pass
    if device == "mps":
        torch.mps.synchronize()
    prefill_s = time.perf_counter() - t0
    del prefill_cache  # Generation owns a separate, fresh cache.

    params = GenerationParams(max_new_tokens=max_new_tokens, temperature=0, use_kv_cache=use_kv_cache)
    stats = GenerationStats()
    n = 0
    first_token_at = None
    last_token_at = None
    started_at = time.perf_counter()
    for _ in gen.generate(prompt, params, stats=stats):
        # Sampling returns a Python int via .item(), so the token is ready.
        arrived_at = time.perf_counter()
        n += 1
        if first_token_at is None:
            first_token_at = arrived_at
        last_token_at = arrived_at

    ttft_ms = None
    decode_tok_per_s = None
    tpot_ms = None
    if first_token_at is not None:
        ttft_ms = round((first_token_at - started_at) * 1000, 1)
    if n > 1:
        # Stop at the last yielded token, excluding any later EOS computation.
        decode_s = last_token_at - first_token_at
        if decode_s > 0:
            decode_tok_per_s = round((n - 1) / decode_s, 2)
            tpot_ms = round(decode_s / (n - 1) * 1000, 1)

    mem_mb = None
    if device == "mps":
        mem_mb = round(torch.mps.current_allocated_memory() / 1e6, 1)

    return {
        "generated_tokens": n,
        "prefill_ms": round(prefill_s * 1000, 1),
        "ttft_ms": ttft_ms,
        "decode_tok_per_s": decode_tok_per_s,
        "tpot_ms": tpot_ms,
        "allocated_mem_mb": mem_mb,
        "kv_cache_peak_mb": round(stats.kv_cache_peak_bytes / 1e6, 6),
        "kv_cache_peak_tokens": stats.kv_cache_peak_tokens,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--trials", type=int, default=3, help="number of measured runs (default: 3)")
    ap.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True,
                    help="reuse attention keys/values (default: enabled)")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be at least 1")
    if args.max_new_tokens < 0:
        ap.error("--max-new-tokens must be non-negative")

    result = bench(args.device, args.max_new_tokens, args.trials, args.kv_cache)
    print(json.dumps(result, indent=2))

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    tag = "kv_cache" if result["kv_cache"] else "naive"
    out_file = out_dir / f"{tag}_{args.device}.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"\nsaved → {out_file}", file=sys.stderr)
