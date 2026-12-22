"""What the model needs from a KV cache, whichever layout stores it."""

from __future__ import annotations

from typing import Protocol

import torch


class KVCache(Protocol):
    """One sequence's cached keys and values, seen by the forward pass.

    ``write`` stores the new tokens' keys and values for one layer and returns
    every key and value of the sequence so far, in token order. ``advance``
    then counts the new tokens as stored, once every layer has written them.
    """

    capacity: int

    def __len__(self) -> int: ...

    def write(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def advance(self, new_tokens: int) -> None: ...
