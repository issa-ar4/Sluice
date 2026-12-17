"""The full Llama forward pass for one sequence, built from Sluice's own layers."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from sluice.model.attention import causal_attention
from sluice.model.config import ModelConfig
from sluice.model.layers import Rope, embed, mlp, rms_norm
from sluice.model.weights import LayerWeights, ModelWeights, load_weights


class Llama:
    """A Llama-style decoder: weights plus the code that runs them.

    There is no ``nn.Module`` here on purpose. Inference never needs autograd
    or parameter registration, and plain tensors make it obvious where every
    value comes from when the KV cache and batching arrive.
    """

    def __init__(self, cfg: ModelConfig, weights: ModelWeights) -> None:
        if len(weights.layers) != cfg.num_layers:
            raise ValueError(
                f"config has {cfg.num_layers} layers, weights have {len(weights.layers)}"
            )
        self.cfg = cfg
        self.weights = weights
        self.rope = Rope(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)

    @classmethod
    def from_pretrained(cls, model_dir: str | Path, dtype: torch.dtype = torch.float32) -> Llama:
        """Load ``config.json`` and the safetensors weights from a model directory."""
        cfg = ModelConfig.from_file(model_dir)
        return cls(cfg, load_weights(model_dir, cfg, dtype))

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Logits for every position of one sequence.

        ``tokens`` is a 1-D tensor of token ids. Returns ``[tokens, vocab_size]``;
        row ``t`` scores the token that would come after position ``t``.
        """
        if tokens.dim() != 1:
            raise ValueError(
                f"expected a 1-D sequence of token ids, got shape {tuple(tokens.shape)}"
            )
        if tokens.numel() == 0:
            raise ValueError("empty sequence")
        if tokens.numel() > self.cfg.max_position_embeddings:
            raise ValueError(
                f"sequence of {tokens.numel()} tokens is longer than the model's "
                f"{self.cfg.max_position_embeddings} positions"
            )
        positions = torch.arange(tokens.numel(), device=tokens.device)
        x = embed(tokens, self.weights.embed)
        for layer in self.weights.layers:
            x = x + self._attention(
                rms_norm(x, layer.attn_norm, self.cfg.rms_norm_eps), layer, positions
            )
            x = x + mlp(
                rms_norm(x, layer.mlp_norm, self.cfg.rms_norm_eps),
                layer.w_gate,
                layer.w_up,
                layer.w_down,
            )
        x = rms_norm(x, self.weights.norm, self.cfg.rms_norm_eps)
        return F.linear(x, self.weights.lm_head)

    __call__ = forward

    def _attention(self, x: torch.Tensor, w: LayerWeights, positions: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        tokens = x.shape[0]
        q = F.linear(x, w.wq).view(tokens, cfg.num_heads, cfg.head_dim)
        k = F.linear(x, w.wk).view(tokens, cfg.num_kv_heads, cfg.head_dim)
        v = F.linear(x, w.wv).view(tokens, cfg.num_kv_heads, cfg.head_dim)
        q = self.rope.apply(q, positions)
        k = self.rope.apply(k, positions)
        out = causal_attention(q, k, v)
        return F.linear(out.reshape(tokens, cfg.num_heads * cfg.head_dim), w.wo)
