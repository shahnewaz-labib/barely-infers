"""Benchmark harness for the inference engine.

Usage: .venv/bin/python bench/bench_basic.py [--device mps] [--max-new-tokens 64]

Measures:
  - prefill latency (prompt forward pass only, after warm-up)
  - time to first yielded token (including tokenization and sampling)
  - decode throughput and time per output token after the first token

Loading and warm-up are excluded. Zero yielded tokens gives no TTFT;
fewer than two yielded tokens gives no decode throughput or TPOT.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from engine.generator import GenerationParams, Generator


def bench(device: str, max_new_tokens: int) -> dict:
    prompt = "The quick brown fox jumps over the lazy dog. The meaning of life is"
    gen = Generator("Qwen/Qwen2.5-0.5B-Instruct", device=device)

    # Warm up before starting any measurement.
    warmup_params = GenerationParams(max_new_tokens=8, temperature=0)
    for _ in gen.generate(prompt, warmup_params):
        pass

    if device == "mps":
        torch.mps.synchronize()

    ids = list(gen.encode(prompt))
    t0 = time.perf_counter()
    gen.model.forward(ids)  # measured prompt forward pass
    if device == "mps":
        torch.mps.synchronize()
    prefill_s = time.perf_counter() - t0

    params = GenerationParams(max_new_tokens=max_new_tokens, temperature=0)
    n = 0
    first_token_at = None
    last_token_at = None
    started_at = time.perf_counter()
    for _ in gen.generate(prompt, params):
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

    mem_mb = 0.0
    if device == "mps":
        mem_mb = torch.mps.current_allocated_memory() / 1e6

    return {
        "device": device,
        "dtype": str(gen.model.dtype),
        "model": "Qwen2.5-0.5B-Instruct",
        "prompt_tokens": len(ids),
        "generated_tokens": n,
        "prefill_ms": round(prefill_s * 1000, 1),
        "ttft_ms": ttft_ms,
        "decode_tok_per_s": decode_tok_per_s,
        "tpot_ms": tpot_ms,
        "kv_cache": False,
        "allocated_mem_mb": round(mem_mb, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    result = bench(args.device, args.max_new_tokens)
    print(json.dumps(result, indent=2))

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    tag = "kv_cache" if result["kv_cache"] else "naive"
    out_file = out_dir / f"{tag}_{args.device}.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"\nsaved → {out_file}", file=sys.stderr)
