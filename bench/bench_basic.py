"""Benchmark harness for the inference engine.

Usage: .venv/bin/python bench/bench_basic.py [--device mps] [--max-new-tokens 64]

Measures:
  - load time
  - prefill latency (forward pass over the prompt)
  - decode throughput (tokens/sec over a fixed generation window)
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

    t0 = time.perf_counter()
    ids = list(gen.encode(prompt))
    logits = gen.model.forward(ids)[-1]  # measured prompt forward pass
    if device == "mps":
        torch.mps.synchronize()
    prefill_s = time.perf_counter() - t0

    params = GenerationParams(max_new_tokens=max_new_tokens, temperature=0.7)
    n = 0
    t0 = time.perf_counter()
    for _ in gen.generate(prompt, params):
        n += 1
    if device == "mps":
        torch.mps.synchronize()
    decode_s = time.perf_counter() - t0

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
        "decode_tok_per_s": round(n / decode_s, 2),
        "ms_per_token": round(decode_s / max(n, 1) * 1000, 1),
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
