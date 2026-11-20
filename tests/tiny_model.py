"""Tiny deterministic Qwen2-shaped model shared by CPU-only tests."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from engine.config import ModelConfig
from engine.generator import Generator
from engine.model import Qwen2


def build_tiny_model(directory: str) -> tuple[ModelConfig, Qwen2]:
    """Write seeded weights into `directory` and load them on CPU in fp32."""
    cfg = ModelConfig(
        model_name_or_path=directory, vocab_size=32, hidden_size=16,
        intermediate_size=24, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, rms_norm_eps=1e-6,
        rope_theta=10000.0, tie_word_embeddings=False, max_position_embeddings=32,
    )
    rng = torch.Generator().manual_seed(42)

    def weight(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    weights = {
        "model.embed_tokens.weight": weight(32, 16),
        "lm_head.weight": weight(32, 16),
        "model.norm.weight": torch.ones(16),
    }
    for layer in range(2):
        p = f"model.layers.{layer}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            weights[f"{p}.{norm}.weight"] = torch.ones(16)
        for name, out_size in (("q_proj", 16), ("k_proj", 8), ("v_proj", 8)):
            weights[f"{p}.self_attn.{name}.weight"] = weight(out_size, 16)
            weights[f"{p}.self_attn.{name}.bias"] = weight(out_size)
        weights[f"{p}.self_attn.o_proj.weight"] = weight(16, 16)
        for name in ("gate_proj", "up_proj"):
            weights[f"{p}.mlp.{name}.weight"] = weight(24, 16)
        weights[f"{p}.mlp.down_proj.weight"] = weight(16, 24)
    save_file(weights, str(Path(directory) / "model.safetensors"))
    return cfg, Qwen2(cfg, device="cpu", dtype=torch.float32)


def make_generator(cfg: ModelConfig, model: Qwen2) -> Generator:
    """Reuse the real generation loop without downloading a tokenizer/model.

    Prompts are whitespace-separated token ids; decoding joins ids with spaces.
    EOS is -1, so generation only stops at the token limit unless patched.
    """
    gen = Generator.__new__(Generator)
    gen.cfg, gen.model = cfg, model
    gen.encode = lambda prompt: [int(token) for token in prompt.split()]
    gen.decode = lambda ids: " ".join(str(i) for i in ids)
    gen.eos_token_id = -1
    return gen
