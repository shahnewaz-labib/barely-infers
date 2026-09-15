"""Token sampling strategies: greedy, temperature, top-k, nucleus (top-p)."""

from __future__ import annotations

import torch

NEG_INF = float("-inf")


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> int:
    """Sample one token id from a [vocab] logits vector.

    Order of operations matters and mirrors standard practice:
    temperature scaling → top-k truncation → top-p (nucleus) truncation →
    softmax → multinomial draw. Greedy decoding is just temperature=0.
    """
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits.float() / temperature

    # --- top-k: keep only the k highest-logit tokens ------------------------
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.shape[-1])
        kth_value = torch.topk(logits, k, dim=-1).values[-1]
        logits = torch.where(logits < kth_value, torch.full_like(logits, NEG_INF), logits)

    # --- top-p: keep the smallest set of tokens whose mass >= p -------------
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # keep tokens until the running total crosses p; the token that
        # crosses the boundary is always kept so at least one candidate stays
        cutoff_mask = (cumulative - probs) > top_p
        sorted_logits[cutoff_mask] = NEG_INF
        logits = torch.full_like(logits, NEG_INF)
        logits[sorted_idx] = sorted_logits

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())
