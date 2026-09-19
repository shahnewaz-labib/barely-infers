# barely-infers

A small LLM inference engine built to understand what happens between a prompt
and the next token. It barely infers. We're working on that.

## Status

Milestone 1: a command-line generator with KV caching for Qwen2.5-0.5B-Instruct.
The transformer forward pass, sampling, and generation loop are implemented
directly in Python using PyTorch tensor operations. Existing libraries handle
tokenization, model downloads, and safetensors loading.

Each generation owns a cache of attention keys/values at every layer. The
prompt is processed once, then only the newest token is fed through the model.
HTTP serving and batching are next. See [TODO.md](TODO.md) for the roadmap.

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

KV caching is enabled by default. To run the original full-recompute path:

```bash
uv run python -m engine "Once upon a time" --max-new-tokens 32 --temperature 0 --no-kv-cache
```

Both modes reject prompts whose length plus requested output exceeds the
model's configured context limit. Use a smaller `--max-new-tokens` or prompt.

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
| `engine/cache.py` | Per-sequence, per-layer keys/values and cache byte count |
| `engine/sampler.py` | Greedy, temperature, top-k, and top-p sampling |
| `engine/generator.py` | Tokenization and generation loop |
| `engine/cli.py` | Command-line interface and text streaming |
| `bench/bench_basic.py` | Initial performance measurements |

## Benchmark

```bash
uv run python bench/bench_basic.py --device mps --max-new-tokens 64 --trials 3
```

Add `--no-kv-cache` for the naive path. Results are saved separately to
`bench/results/kv_cache_mps.json` or `bench/results/naive_mps.json` (with `cpu`
in the filename for CPU runs). Final performance comparisons will use milestone
checkpoints and a shared benchmark methodology.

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
| `kv_cache_peak_mb` | Peak stored K/V tensor payload during generation, in decimal MB (1 MB = 1,000,000 bytes) |
| `kv_cache_peak_tokens` | Maximum number of tokens stored in the generation's cache |

`N` counts yielded output tokens, excluding the prompt and EOS. Model loading
and warm-up are outside the timers. No yielded tokens means `ttft_ms` is
`null`; fewer than two means decode throughput and TPOT are `null`.
Decode timing ends at the last yielded token, excluding any later EOS work.
Medians use available (non-null) values and remain `null` if none are available.
Each trial records its actual generated-token count, since EOS can end a run
before the limit. Allocated GPU memory is `null` on CPU, where it is not measured.
This is a post-generation allocation snapshot, not peak memory: the generation's
cache has already been released. `kv_cache_bytes_per_token` reports the exact
K/V tensor payload growth per cached token, excluding allocator overhead and
temporary concatenation buffers.

Cache peaks are recorded from the live cache before it is released, separately
for each measured generation; medians summarize those per-trial peaks. The
current cache only grows, so its final stored payload is its peak. This does
not measure total or peak GPU allocation. Warm-up and the separate prefill
probe are excluded. Both peak fields are zero with `--no-kv-cache` or when
zero output tokens are requested. An immediate EOS can still leave a populated
prompt cache even though no output token was yielded.

The original approximately **9.7 tokens/second** result used a different timing
method that included prompt processing in throughput. It is not directly
comparable to the new decode metric. See [the historical baseline notes](bench/results/BASELINE.md).

## Test

```bash
uv run python -m unittest discover -s tests -v
```

These CPU-only tests use a tiny deterministic model and require no download.
They compare cached/uncached logits and greedy generation, check causal masking
and position offsets, verify cache memory growth and context limits, and check
that separate/interleaved generations do not share cache state.

Cached and uncached calculations can differ slightly due to floating-point
rounding, especially with bfloat16 on MPS. Near-tied scores can consequently
produce different greedy continuations; exact text equality alone is not a
general numerical correctness test.

## Limitations

- The simple cache grows via tensor concatenation; no preallocation or paging.
- Each new token still attends to all prior keys/values.
- Has not yet been validated numerically against a reference implementation.
- Uses raw text prompts without applying the model's instruction chat template.
- Intended for learning, not production serving.

Local environments, credentials, certificates, and model weights are excluded
from Git. If your network requires a custom CA bundle, configure your trusted
bundle locally with `SSL_CERT_FILE`; do not disable certificate verification.
