"""Closed-loop load tester for the barely-infers HTTP server.

Usage (server already running):
  uv run python bench/load_test.py --device mps --concurrency 1,2,4,8

For each concurrency level C, C clients send streaming requests back to back
until the level's request count is done. Measured per request (client side):
  - ttft_ms: request sent → first text event
  - latency_ms: request sent → stream closed
plus the server's queue_ms / service_ms from the final `done` event.
Non-200 responses count as errors and are left out of every statistic.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROMPT = "The quick brown fox jumps over the lazy dog. The meaning of life is"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolated percentile, p in [0, 100]; None for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * p / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict]]:
    """Yield (event name, JSON data) pairs; events without a name are "message"."""
    name = "message"
    for line in lines:
        if line.startswith("event: "):
            name = line[len("event: "):]
        elif line.startswith("data: "):
            yield name, json.loads(line[len("data: "):])
            name = "message"


async def one_request(client: httpx.AsyncClient, url: str, body: dict) -> dict:
    record = {"status": None, "ttft_ms": None, "latency_ms": None, "completion_tokens": None,
              "queue_ms": None, "service_ms": None, "finish_reason": None}
    started = time.perf_counter()
    async with client.stream("POST", f"{url}/v1/generate_stream", json=body) as response:
        record["status"] = response.status_code
        if response.status_code != 200:
            await response.aread()
            return record
        lines = []
        async for line in response.aiter_lines():
            if record["ttft_ms"] is None and line.startswith("data: "):
                record["ttft_ms"] = (time.perf_counter() - started) * 1000
            lines.append(line)
    record["latency_ms"] = (time.perf_counter() - started) * 1000
    for name, data in parse_sse(lines):
        if name == "done":
            record["completion_tokens"] = data["usage"]["completion_tokens"]
            record["queue_ms"] = data["timing"]["queue_ms"]
            record["service_ms"] = data["timing"]["service_ms"]
            record["finish_reason"] = data["finish_reason"]
        elif name == "error":
            record["status"] = "stream-error"
    return record


def _spread(values: list[float]) -> dict:
    return {f"p{p}": _round(percentile(values, p)) for p in (50, 95, 99)}


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


async def run_level(client: httpx.AsyncClient, url: str, body: dict,
                    concurrency: int, total_requests: int) -> dict:
    remaining = total_requests
    records: list[dict] = []

    async def client_loop():
        nonlocal remaining
        while remaining > 0:
            remaining -= 1
            records.append(await one_request(client, url, body))

    started = time.perf_counter()
    await asyncio.gather(*(client_loop() for _ in range(concurrency)))
    wall_s = time.perf_counter() - started

    ok = [r for r in records if r["status"] == 200]
    tokens = sum(r["completion_tokens"] or 0 for r in ok)
    queue = [r["queue_ms"] for r in ok]
    return {
        "concurrency": concurrency,
        "requests_ok": len(ok),
        "errors": len(records) - len(ok),
        "wall_s": round(wall_s, 3),
        "output_tok_per_s": round(tokens / wall_s, 2) if ok else None,
        "req_per_s": round(len(ok) / wall_s, 3) if ok else None,
        "latency_ms": _spread([r["latency_ms"] for r in ok]),
        "ttft_ms": _spread([r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]),
        "mean_queue_ms": _round(sum(queue) / len(queue)) if queue else None,
        "requests": records,
    }


def histogram(values: list[float], buckets: int = 10) -> str:
    """Equal-width text histogram, one line per bucket."""
    if not values:
        return "  (no data)"
    low, high = min(values), max(values)
    width = (high - low) / buckets or 1
    counts = [0] * buckets
    for value in values:
        counts[min(int((value - low) / width), buckets - 1)] += 1
    scale = 40 / max(counts)
    return "\n".join(
        f"  {low + i * width:9.1f}–{low + (i + 1) * width:9.1f} ms | "
        f"{'#' * round(count * scale)} {count}"
        for i, count in enumerate(counts)
    )


def print_summary(levels: list[dict]) -> None:
    head = (f"{'C':>3} {'req/s':>7} {'tok/s':>7} {'TTFT p50':>9} {'p95':>8} {'p99':>8} "
            f"{'lat p50':>9} {'p95':>8} {'p99':>8} {'queue':>8} {'err':>4}")
    print(head)
    for lv in levels:
        t, l = lv["ttft_ms"], lv["latency_ms"]
        print(f"{lv['concurrency']:>3} {lv['req_per_s'] or 0:>7.2f} {lv['output_tok_per_s'] or 0:>7.1f} "
              f"{t['p50'] or 0:>9.0f} {t['p95'] or 0:>8.0f} {t['p99'] or 0:>8.0f} "
              f"{l['p50'] or 0:>9.0f} {l['p95'] or 0:>8.0f} {l['p99'] or 0:>8.0f} "
              f"{lv['mean_queue_ms'] or 0:>8.0f} {lv['errors']:>4}")


async def run(args: argparse.Namespace) -> dict:
    body = {"prompt": PROMPT, "max_tokens": args.max_tokens, "temperature": 0}
    levels = []
    # Queue waits at high concurrency far exceed httpx's 5 s default timeout.
    async with httpx.AsyncClient(timeout=None) as client:
        warmup = await one_request(client, args.url, body)
        if warmup["status"] != 200:
            raise SystemExit(f"warm-up request failed with status {warmup['status']}")
        for concurrency in args.concurrency:
            total = args.requests or max(16, 8 * concurrency)
            print(f"concurrency {concurrency}: {total} requests ...", file=sys.stderr, flush=True)
            level = await run_level(client, args.url, body, concurrency, total)
            levels.append(level)
            ok = [r["latency_ms"] for r in level["requests"] if r["status"] == 200]
            print(f"latency histogram, concurrency {concurrency}:\n{histogram(ok)}", file=sys.stderr)
    return {
        "config": {
            "url": args.url, "device": args.device, "prompt": PROMPT,
            "max_tokens": args.max_tokens, "temperature": 0,
            "requests_per_level": args.requests or "max(16, 8 * concurrency)",
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "levels": levels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", default="1,2,4,8",
                    type=lambda s: [int(c) for c in s.split(",")])
    ap.add_argument("--requests", type=int, help="per level (default: max(16, 8 × C))")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--device", default="mps", help="label for the results filename")
    args = ap.parse_args()

    result = asyncio.run(run(args))
    print_summary(result["levels"])
    out = RESULTS_DIR / f"m2_server_{args.device}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nsaved {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
