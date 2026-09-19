"""Streaming CLI: python -m engine "prompt here" """

from __future__ import annotations

import argparse
import sys
import time

from .generator import GenerationParams, Generator


def main() -> None:
    parser = argparse.ArgumentParser(description="barely-infers: minimal LLM inference engine")
    parser.add_argument("prompt", nargs="+", help="prompt text")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="0 = greedy decoding")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="reuse attention keys/values (default: enabled)")
    args = parser.parse_args()

    prompt = " ".join(args.prompt)
    print(f"loading model on {args.device} ...", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    gen = Generator(args.model, device=args.device)
    print(f"loaded in {time.perf_counter() - t0:.1f}s\n", file=sys.stderr)

    params = GenerationParams(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        use_kv_cache=args.kv_cache,
    )

    # stream tokens; cumulative decode avoids printing broken multibyte chars
    n_tokens, t_start = 0, time.perf_counter()
    printed_len, generated_ids = 0, []
    for token_id in gen.generate(prompt, params):
        generated_ids.append(token_id)
        text = gen.decode(generated_ids)
        sys.stdout.write(text[printed_len:])
        sys.stdout.flush()
        printed_len = len(text)
        n_tokens += 1
    elapsed = time.perf_counter() - t_start

    mode = "KV cache" if args.kv_cache else "naive full-recompute loop"
    print(f"\n--- {n_tokens} tokens in {elapsed:.2f}s "
          f"({n_tokens / elapsed:.2f} tok/s, {mode})",
          file=sys.stderr)


if __name__ == "__main__":
    main()
