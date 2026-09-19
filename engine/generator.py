"""Autoregressive generation with optional per-generation KV caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from .config import ModelConfig
from .cache import KVCache
from .model import Qwen2
from .sampler import sample


@dataclass
class GenerationParams:
    max_new_tokens: int = 128
    temperature: float = 0.7      # 0 → greedy
    top_k: int | None = None
    top_p: float | None = None
    use_kv_cache: bool = True


@dataclass
class GenerationStats:
    """Cache payload captured before release, when generation ends or is closed."""

    kv_cache_peak_bytes: int = 0
    kv_cache_peak_tokens: int = 0


def resolve_model_dir(model: str) -> Path:
    """Accept a local directory or a HuggingFace repo id; return a local path."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(model, allow_patterns=["*.json", "*.safetensors"])
    )


def load_eos_token_id(model_dir: Path, tokenizer: Tokenizer) -> int:
    """Prefer generation_config.json's eos_token_id; fall back to <|endoftext|>."""
    import json

    gen_cfg = model_dir / "generation_config.json"
    if gen_cfg.exists():
        raw = json.loads(gen_cfg.read_text()).get("eos_token_id")
        if isinstance(raw, int):
            return raw
        if isinstance(raw, list) and raw:
            return int(raw[0])
    return tokenizer.token_to_id("<|endoftext|>") or 151643


class Generator:
    """Owns the model + tokenizer and turns prompts into token streams."""

    def __init__(self, model_ref: str, device: str = "cpu", dtype=None):
        model_dir = resolve_model_dir(model_ref)
        self.cfg = ModelConfig.from_model_dir(model_dir)
        self.model = Qwen2(self.cfg, device=device, dtype=dtype)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.eos_token_id = load_eos_token_id(model_dir, self.tokenizer)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def generate(
        self, prompt: str, params: GenerationParams | None = None,
        *, stats: GenerationStats | None = None,
    ):
        """Yield generated token ids one at a time (streaming-friendly)."""
        if stats is not None:
            stats.kv_cache_peak_bytes = 0
            stats.kv_cache_peak_tokens = 0
        params = params or GenerationParams()
        tokens = list(self.encode(prompt))
        if not tokens:
            raise ValueError("prompt encoded to zero tokens")
        if params.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        # Reserve room for the entire requested output rather than silently truncating.
        if len(tokens) + params.max_new_tokens > self.cfg.max_position_embeddings:
            raise ValueError(
                f"prompt plus requested output exceeds {self.cfg.max_position_embeddings} tokens"
            )

        cache = KVCache(self.cfg.num_hidden_layers) if params.use_kv_cache else None
        model_input = tokens

        try:
            for _ in range(params.max_new_tokens):
                logits = self.model.forward(model_input, cache=cache)[-1]
                next_id = sample(
                    logits,
                    temperature=params.temperature,
                    top_k=params.top_k,
                    top_p=params.top_p,
                )
                if next_id == self.eos_token_id:
                    break
                tokens.append(next_id)
                model_input = [next_id] if cache is not None else tokens
                yield next_id
        finally:
            if stats is not None and cache is not None:
                # This append-only cache never shrinks, so final size is peak
                # stored payload. Count once, outside token-arrival timing.
                stats.kv_cache_peak_bytes = cache.nbytes
                stats.kv_cache_peak_tokens = cache.length
