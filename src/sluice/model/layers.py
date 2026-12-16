"""The building blocks of a Llama decoder layer, written as plain tensor functions.

Activations use a ``[tokens, ...]`` layout with no batch dimension: one
sequence is a run of tokens, and a batch of sequences will later be the same
thing with each token's position passed in alongside it. Weights use the
``[out_features, in_features]`` layout that Hugging Face checkpoints store.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def embed(tokens: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up each token's row of the embedding table.

    ``tokens`` is an integer tensor of any shape; the result adds a trailing
    ``hidden_size`` dimension.
    """
    if tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"token ids must be integers, got {tokens.dtype}")
    if tokens.numel() and (tokens.min() < 0 or tokens.max() >= weight.shape[0]):
        raise IndexError(
            f"token ids must be in [0, {weight.shape[0]}), "
            f"got range [{int(tokens.min())}, {int(tokens.max())}]"
        )
    return F.embedding(tokens, weight)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Scale each vector in ``x`` to unit root-mean-square, then by ``weight``.

    The statistics are computed in float32 even for half-precision inputs,
    as the reference does, because squaring float16 values overflows easily.
    """
    dtype = x.dtype
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * x32.to(dtype)


def mlp(
    x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor
) -> torch.Tensor:
    """The gated feed-forward block: ``down(silu(gate(x)) * up(x))``."""
    return F.linear(F.silu(F.linear(x, w_gate)) * F.linear(x, w_up), w_down)


class Rope:
    """Rotary position embeddings with precomputed cos and sin tables.

    Each head vector is split into two halves, and the pair
    ``(x[i], x[i + head_dim/2])`` is rotated by ``position * theta^(-2i/head_dim)``.
    That is the half-split layout Hugging Face's Llama checkpoints are
    converted to; the original Meta weights pair neighbouring elements
    instead, and their query and key weights are permuted on conversion.
    """

    def __init__(self, head_dim: int, max_positions: int, theta: float = 10000.0) -> None:
        if head_dim % 2:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        if max_positions <= 0:
            raise ValueError(f"max_positions must be positive, got {max_positions}")
        self.head_dim = head_dim
        self.max_positions = max_positions
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_positions, dtype=torch.float32), inv_freq)
        angles = torch.cat([angles, angles], dim=-1)  # [positions, head_dim]
        self.cos = angles.cos()
        self.sin = angles.sin()

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate ``x`` of shape ``[tokens, heads, head_dim]`` by each token's position.

        ``positions`` has one entry per token. Positions need not be
        contiguous or sorted, which is what lets a decode step rotate just the
        newest token of each sequence in a batch.
        """
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"expected head_dim {self.head_dim}, got {x.shape[-1]}")
        if positions.shape != x.shape[:1]:
            raise ValueError(f"need one position per token, got {tuple(positions.shape)}")
        if positions.numel() and (positions.min() < 0 or positions.max() >= self.max_positions):
            raise IndexError(f"positions must be in [0, {self.max_positions})")
        cos = self.cos[positions].unsqueeze(1)  # broadcast over heads
        sin = self.sin[positions].unsqueeze(1)
        x32 = x.float()
        return (x32 * cos + rotate_half(x32) * sin).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map ``(a, b)`` halves to ``(-b, a)``: a 90 degree turn of every pair."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)
