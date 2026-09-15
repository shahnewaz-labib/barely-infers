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
uv run python bench/bench_basic.py --device mps --max-new-tokens 64
```

An initial run measured approximately **9.7 generated tokens/second** on MPS
with bfloat16 weights. See [the baseline notes](bench/results/BASELINE.md).
This is an exploratory measurement, not a controlled performance comparison:
the generation timing includes prompt processing, and warm-up is not separated
from the reported prefill measurement.

## Limitations

- Recomputes the entire sequence for each generated token.
- Has not yet been validated numerically against a reference implementation.
- Uses raw text prompts without applying the model's instruction chat template.
- Intended for learning, not production serving.

Local environments, credentials, certificates, and model weights are excluded
from Git. If your network requires a custom CA bundle, configure your trusted
bundle locally with `SSL_CERT_FILE`; do not disable certificate verification.
