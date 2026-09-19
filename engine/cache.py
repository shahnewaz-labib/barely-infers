"""Per-sequence keys and values, stored before grouped-query head expansion."""

from __future__ import annotations

import torch

LayerKV = tuple[torch.Tensor, torch.Tensor]


class KVCache:
    """One entry per layer: rotated keys and values shaped [tokens, KV * head_dim].

    The model replaces all entries after a successful forward pass. This simple
    implementation concatenates tensors as the sequence grows; it is not paged
    or preallocated. Create a fresh cache for each independent generation.
    """

    def __init__(self, num_layers: int):
        self.layers: list[LayerKV | None] = [None] * num_layers
        self.length = 0

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for layer in self.layers if layer is not None
            for tensor in layer
        )
