# barely-infers

A small LLM inference engine built to understand what happens between a prompt
and the next token. It barely infers. We're working on that.

## Status

Milestone 0: a working command-line generator for Qwen2.5-0.5B-Instruct.
The transformer forward pass, sampling, and generation loop are implemented
directly in Python using PyTorch tensor operations. Existing libraries handle
tokenization, model downloads, and safetensors loading.

No training, KV cache, HTTP server, or batching yet. See [TODO.md](TODO.md)
for the roadmap.

## Run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
uv sync
uv run python -m engine "Once upon a time" --max-new-tokens 32 --temperature 0
```

The default device is Apple silicon's MPS backend. For CPU execution:

```bash
uv run python -m engine "Once upon a time" --device cpu --max-new-tokens 16
```

The first run downloads approximately 1 GB of model weights from Hugging Face
into its local cache. Weights are not included in this repository. Use
`--model /path/to/model` to load an existing local model directory.

## How it works

```text
prompt → token IDs → transformer → next-token scores → sampler
              ↑                                          |
              └────────── append token and repeat ────────┘
```

| File | Responsibility |
|---|---|
| `engine/config.py` | Model configuration |
| `engine/model.py` | Weight loading and Qwen2 forward pass |
| `engine/sampler.py` | Greedy, temperature, top-k, and top-p sampling |
| `engine/generator.py` | Tokenization and generation loop |
| `engine/cli.py` | Command-line interface and text streaming |
| `bench/bench_basic.py` | Initial performance measurements |

## Benchmark

```bash
uv run python bench/bench_basic.py --device mps --max-new-tokens 64 --trials 3
```

The benchmark loads the model once, warms up with eight greedy tokens once,
then measures `--trials` greedy runs (default: 3) with the same prompt and token
limit. The JSON includes individual results under `trials` and per-metric
medians under `median`:

| Metric | Meaning |
|---|---|
| `prefill_ms` | Separate prompt forward-pass time, excluding tokenization |
| `ttft_ms` | Time from generation start to first yielded token, including tokenization and sampling |
| `decode_tok_per_s` | `(N - 1) / (last token time - first token time)` |
| `tpot_ms` | Average milliseconds per subsequent output token (inverse of decode throughput) |

`N` counts yielded output tokens, excluding the prompt and EOS. Model loading
and warm-up are outside the timers. No yielded tokens means `ttft_ms` is
`null`; fewer than two means decode throughput and TPOT are `null`.
Decode timing ends at the last yielded token, excluding any later EOS work.
Medians use available (non-null) values and remain `null` if none are available.
Each trial records its actual generated-token count, since EOS can end a run
before the limit. Allocated GPU memory is `null` on CPU, where it is not measured.

The original approximately **9.7 tokens/second** result used a different timing
method that included prompt processing in throughput. It is not directly
comparable to the new decode metric. See [the historical baseline notes](bench/results/BASELINE.md).

## Limitations

- Recomputes the entire sequence for each generated token.
- Has not yet been validated numerically against a reference implementation.
- Uses raw text prompts without applying the model's instruction chat template.
- Intended for learning, not production serving.

Local environments, credentials, certificates, and model weights are excluded
from Git. If your network requires a custom CA bundle, configure your trusted
bundle locally with `SSL_CERT_FILE`; do not disable certificate verification.
