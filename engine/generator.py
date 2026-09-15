"""Autoregressive generation loop (naive baseline).

Milestone 0 deliberately recomputes the full forward pass for the entire
sequence at every step, including a quadratic full-attention calculation.
This is the baseline for measuring Milestone 1's KV-cache improvements.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from .config import ModelConfig
from .model import Qwen2
from .sampler import sample


@dataclass
class GenerationParams:
    max_new_tokens: int = 128
    temperature: float = 0.7      # 0 → greedy
    top_k: int | None = None
    top_p: float | None = None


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

    def generate(self, prompt: str, params: GenerationParams | None = None):
        """Yield generated token ids one at a time (streaming-friendly)."""
        params = params or GenerationParams()
        tokens = list(self.encode(prompt))
        if not tokens:
            raise ValueError("prompt encoded to zero tokens")

        for _ in range(params.max_new_tokens):
            logits = self.model.forward(tokens)[-1]          # last position only
            next_id = sample(
                logits,
                temperature=params.temperature,
                top_k=params.top_k,
                top_p=params.top_p,
            )
            if next_id == self.eos_token_id:
                break
            tokens.append(next_id)
            yield next_id
