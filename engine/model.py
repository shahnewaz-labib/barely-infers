"""A from-scratch Qwen2 transformer forward pass.

Design notes (Milestone 0):
- Pure tensor math on purpose: no nn.Linear, no nn.Module, no AutoModelForCausalLM.
  Every matmul, norm, and rotation is visible here. This file IS the lesson.
- Weights are loaded directly from safetensors into plain dicts of tensors.
- The forward pass processes the FULL sequence every call (naive mode).
  Milestone 1 adds a KV cache; correctness is defined as producing identical
  tokens to this implementation.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .config import ModelConfig

Tensor = torch.Tensor


# ---------------------------------------------------------------- weights ---


def load_weights(model_dir: Path, device: str, dtype: torch.dtype) -> dict[str, Tensor]:
    """Load all safetensors shards from a HF model directory onto `device`."""
    tensors: dict[str, Tensor] = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        tensors.update(load_file(str(shard)))
    if not tensors:
        raise FileNotFoundError(f"no *.safetensors files found in {model_dir}")
    return {k: v.to(device=device, dtype=dtype) for k, v in tensors.items()}


# ------------------------------------------------------------- primitives ---


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm: scale by reciprocal root-mean-square, then per-channel weight."""
    dtype = x.dtype
    x = x.float()  # accumulate statistics in fp32 for stability
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * weight.float()).to(dtype)


def silu(x: Tensor) -> Tensor:
    """SiLU/Swish activation: x * sigmoid(x), used inside SwiGLU MLPs."""
    return x * torch.sigmoid(x)


def rope_cos_sin(
    positions: Tensor, head_dim: int, theta: float, device: str
) -> tuple[Tensor, Tensor]:
    """Precompute RoPE cos/sin tables for the given positions.

    Rotary embeddings encode absolute position by rotating feature pairs i and
    i + head_dim/2 at a frequency theta^(-2i/head_dim); relative position then
    falls out of the dot product between rotated queries and keys.
    """
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) * 2.0 / head_dim)
    )
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]  # [T, half]
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate [num_heads, T, head_dim] features by position angles.

    Equivalent to HF's `(x * cos) + rotate_half(x) * sin`.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None].to(x.dtype)  # broadcast over heads: [1, T, half]
    s = sin[None].to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def causal_self_attention(
    q: Tensor, k: Tensor, v: Tensor, n_q_heads: int, n_kv_heads: int, head_dim: int
) -> Tensor:
    """Multi-head causal attention with grouped-query attention (GQA).

    Shapes: q [T, H*hd], k/v [T, KV*hd] where H = KV * group_size.
    Returns [T, H*hd].
    """
    T = q.shape[0]
    group_size = n_q_heads // n_kv_heads

    # split heads: [H, T, hd]
    qh = q.view(T, n_q_heads, head_dim).transpose(0, 1)
    kh = k.view(T, n_kv_heads, head_dim).transpose(0, 1)
    vh = v.view(T, n_kv_heads, head_dim).transpose(0, 1)

    # GQA: each kv head is shared by `group_size` consecutive query heads
    kh = kh.repeat_interleave(group_size, dim=0)
    vh = vh.repeat_interleave(group_size, dim=0)

    # scaled dot-product scores [H, T, T]
    scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(head_dim)

    # causal mask: token t may only attend to positions <= t
    mask = torch.ones(T, T, device=q.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))

    attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)  # fp32 softmax
    out = attn @ vh                                            # [H, T, hd]
    return out.transpose(0, 1).reshape(T, n_q_heads * head_dim)


# ------------------------------------------------------------ the model -----


class Qwen2:
    """Minimal Qwen2 decoder stack (same architecture family as Llama-2/3,
    plus attention input biases and optional tied embeddings)."""

    def __init__(self, cfg: ModelConfig, device: str = "cpu", dtype: torch.dtype | None = None):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype or (torch.bfloat16 if device == "mps" else torch.float32)
        self.weights = load_weights(Path(cfg.model_name_or_path), device, self.dtype)
        embed = self.weights["model.embed_tokens.weight"]
        if cfg.vocab_size != embed.shape[0]:
            raise ValueError("config/embedding vocab mismatch")
        self._lm_head_tied = cfg.tie_word_embeddings

    # -- building blocks ----------------------------------------------------

    def _linear(self, x: Tensor, name: str) -> Tensor:
        """y = x W^T + b for weight tensor `name` (bias optional)."""
        w = self.weights[f"{name}.weight"]
        y = x @ w.T
        bias_key = f"{name}.bias"
        if bias_key in self.weights:
            y = y + self.weights[bias_key]
        return y

    def _attention(self, x: Tensor, layer: int, cos: Tensor, sin: Tensor) -> Tensor:
        p = f"model.layers.{layer}.self_attn"
        cfg = self.cfg
        q = apply_rope(
            self._linear(x, f"{p}.q_proj").view(-1, cfg.num_attention_heads, cfg.head_dim)
            .transpose(0, 1),
            cos, sin,
        ).transpose(0, 1).reshape(x.shape[0], -1)
        k = apply_rope(
            self._linear(x, f"{p}.k_proj").view(-1, cfg.num_key_value_heads, cfg.head_dim)
            .transpose(0, 1),
            cos, sin,
        ).transpose(0, 1).reshape(x.shape[0], -1)
        v = self._linear(x, f"{p}.v_proj")
        attn_out = causal_self_attention(q, k, v, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        return self._linear(attn_out, f"{p}.o_proj")

    def _mlp(self, x: Tensor, layer: int) -> Tensor:
        """SwiGLU: down(silu(gate(x)) * up(x))"""
        p = f"model.layers.{layer}.mlp"
        gate = silu(self._linear(x, f"{p}.gate_proj"))
        up = self._linear(x, f"{p}.up_proj")
        return self._linear(gate * up, f"{p}.down_proj")

    def _layer(self, x: Tensor, layer: int, cos: Tensor, sin: Tensor) -> Tensor:
        p = f"model.layers.{layer}"
        h = rms_norm(x, self.weights[f"{p}.input_layernorm.weight"], self.cfg.rms_norm_eps)
        x = x + self._attention(h, layer, cos, sin)          # residual 1
        h = rms_norm(x, self.weights[f"{p}.post_attention_layernorm.weight"], self.cfg.rms_norm_eps)
        return x + self._mlp(h, layer)                        # residual 2

    # -- public API ----------------------------------------------------------

    def forward(self, tokens: list[int]) -> Tensor:
        """Full-sequence forward pass. tokens: [T] ids → logits [T, vocab].

        NAIVE MODE: recomputes everything for every prefix on every call.
        This is the baseline Milestone 1 will optimize with a KV cache.
        """
        T = len(tokens)
        x = self.weights["model.embed_tokens.weight"][tokens]     # [T, H]
        positions = torch.arange(T, device=self.device)
        cos, sin = rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, self.device)

        for layer in range(self.cfg.num_hidden_layers):
            x = self._layer(x, layer, cos, sin)

        x = rms_norm(x, self.weights["model.norm.weight"], self.cfg.rms_norm_eps)

        if self._lm_head_tied:
            logits = x @ self.weights["model.embed_tokens.weight"].T
        else:
            logits = self._linear(x, "lm_head")
        return logits.float()
