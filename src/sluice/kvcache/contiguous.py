"""A contiguous KV cache for one sequence.

Every layer gets two preallocated tensors, keys and values, each shaped
``[capacity, kv_heads, head_dim]``. Token ``t``'s keys and values live in row
``t``. A forward pass writes the rows for its new tokens, attends over rows
``0 .. end``, and only then moves ``length`` forward, so a pass that fails
halfway leaves the cache as it was.

This is the simple version the paged cache (milestone 3) is checked against.
It reserves memory for the longest sequence up front, which is exactly the
waste paging removes.
"""

from __future__ import annotations

import torch

from sluice.model.config import ModelConfig


class ContiguousKVCache:
    def __init__(
        self,
        cfg: ModelConfig,
        capacity: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        capacity = cfg.max_position_embeddings if capacity is None else capacity
        if not 0 < capacity <= cfg.max_position_embeddings:
            raise ValueError(
                f"capacity must be in [1, {cfg.max_position_embeddings}], got {capacity}"
            )
        shape = (cfg.num_layers, capacity, cfg.num_kv_heads, cfg.head_dim)
        self.keys = torch.zeros(shape, dtype=dtype, device=device)
        self.values = torch.zeros(shape, dtype=dtype, device=device)
        self.capacity = capacity
        self.length = 0

    def __len__(self) -> int:
        return self.length

    def write(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Store keys and values for the tokens after ``length``; return all of them so far.

        ``k`` and ``v`` are ``[new_tokens, kv_heads, head_dim]``. The returned
        views cover rows ``0 .. length + new_tokens`` of this layer. ``length``
        does not move until :meth:`advance` is called, so every layer of one
        forward pass writes at the same offset.
        """
        end = self.length + k.shape[0]
        if end > self.capacity:
            raise ValueError(
                f"cache holds {self.capacity} tokens; can't add {k.shape[0]} to {self.length}"
            )
        self.keys[layer, self.length : end] = k
        self.values[layer, self.length : end] = v
        return self.keys[layer, :end], self.values[layer, :end]

    def advance(self, new_tokens: int) -> None:
        """Count ``new_tokens`` more tokens as stored, once every layer has written them."""
        if new_tokens < 0 or self.length + new_tokens > self.capacity:
            raise ValueError(f"can't advance {self.length} by {new_tokens}")
        self.length += new_tokens

    def reset(self) -> None:
        """Forget every token. The memory stays allocated for the next sequence."""
        self.length = 0
