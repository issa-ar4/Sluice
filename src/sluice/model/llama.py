"""The full Llama forward pass, for one sequence or a batch, built from Sluice's own layers."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from sluice.kvcache.batch import plan_batch
from sluice.kvcache.contiguous import ContiguousKVCache
from sluice.kvcache.paged import PagedKVCache, PagedSequence
from sluice.kvcache.protocol import KVCache
from sluice.model.attention import batched_paged_attention, causal_attention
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
    def forward(self, tokens: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Logits for every position of one sequence.

        ``tokens`` is a 1-D tensor of token ids. Returns ``[tokens, vocab_size]``;
        row ``t`` scores the token that would come after position ``t``.

        With a ``cache``, ``tokens`` continue the sequence the cache already
        holds: they take positions ``len(cache) ..``, attend to the cached
        keys and values as well as each other, and are added to the cache.
        Without one, ``tokens`` are the whole sequence from position 0.
        """
        if tokens.dim() != 1:
            raise ValueError(
                f"expected a 1-D sequence of token ids, got shape {tuple(tokens.shape)}"
            )
        if tokens.numel() == 0:
            raise ValueError("empty sequence")
        start = len(cache) if cache is not None else 0
        end = start + tokens.numel()
        if end > self.cfg.max_position_embeddings:
            raise ValueError(
                f"sequence of {end} tokens is longer than the model's "
                f"{self.cfg.max_position_embeddings} positions"
            )
        if cache is not None and end > cache.capacity:
            raise ValueError(f"cache holds {cache.capacity} tokens, sequence needs {end}")
        positions = torch.arange(start, end, device=tokens.device)
        x = embed(tokens, self.weights.embed)
        for i, layer in enumerate(self.weights.layers):
            x = x + self._attention(
                rms_norm(x, layer.attn_norm, self.cfg.rms_norm_eps),
                layer,
                positions,
                cache,
                i,
            )
            x = x + mlp(
                rms_norm(x, layer.mlp_norm, self.cfg.rms_norm_eps),
                layer.w_gate,
                layer.w_up,
                layer.w_down,
            )
        if cache is not None:
            cache.advance(tokens.numel())
        x = rms_norm(x, self.weights.norm, self.cfg.rms_norm_eps)
        return F.linear(x, self.weights.lm_head)

    __call__ = forward

    def new_cache(self, capacity: int | None = None) -> ContiguousKVCache:
        """An empty cache sized for this model, in the weights' dtype and device."""
        return ContiguousKVCache(
            self.cfg, capacity, dtype=self.weights.embed.dtype, device=self.weights.embed.device
        )

    @torch.inference_mode()
    def forward_batch(
        self, tokens: list[torch.Tensor], sequences: list[PagedSequence]
    ) -> list[torch.Tensor]:
        """Logits for several sequences in one pass, each continuing its paged cache.

        ``tokens[b]`` are sequence ``b``'s new token ids: a whole prompt for a
        sequence that is prefilling, one token for one that is decoding, or
        anything between. All sequences share one paged cache. The new tokens
        are packed into one run, so every layer except attention does one
        matrix multiply for the whole batch. Returns ``[len(tokens[b]),
        vocab_size]`` logits per sequence, the same as calling
        :meth:`forward` on each one alone.

        Raises OutOfBlocks, with every sequence left as it was, if the cache
        can't hold the new tokens.
        """
        if not tokens or len(tokens) != len(sequences):
            raise ValueError("need one token tensor per sequence, and at least one")
        if any(t.dim() != 1 or t.numel() == 0 for t in tokens):
            raise ValueError("every sequence needs a non-empty 1-D tensor of new tokens")
        cache = sequences[0].cache
        plan = plan_batch(
            cache, sequences, [t.numel() for t in tokens], [t.tolist() for t in tokens]
        )
        if int(plan.kv_lens.max()) > self.cfg.max_position_embeddings:
            for seq in sequences:
                seq._rollback()
            raise ValueError(f"a sequence would pass {self.cfg.max_position_embeddings} positions")
        x = embed(torch.cat(tokens), self.weights.embed)
        cfg = self.cfg
        for i, w in enumerate(self.weights.layers):
            h = rms_norm(x, w.attn_norm, cfg.rms_norm_eps)
            n = h.shape[0]
            q = F.linear(h, w.wq).view(n, cfg.num_heads, cfg.head_dim)
            k = F.linear(h, w.wk).view(n, cfg.num_kv_heads, cfg.head_dim)
            v = F.linear(h, w.wv).view(n, cfg.num_kv_heads, cfg.head_dim)
            q = self.rope.apply(q, plan.positions)
            k = self.rope.apply(k, plan.positions)
            cache.keys[i][plan.slots] = k
            cache.values[i][plan.slots] = v
            out = batched_paged_attention(
                q,
                cache.keys[i],
                cache.values[i],
                plan.block_tables,
                plan.q_lens,
                plan.kv_lens,
                cache.block_size,
            )
            x = x + F.linear(out.reshape(n, cfg.num_heads * cfg.head_dim), w.wo)
            x = x + mlp(rms_norm(x, w.mlp_norm, cfg.rms_norm_eps), w.w_gate, w.w_up, w.w_down)
        plan.commit()
        x = rms_norm(x, self.weights.norm, cfg.rms_norm_eps)
        logits = F.linear(x, self.weights.lm_head)
        return list(logits.split(plan.new_tokens))

    def new_paged_cache(
        self, num_blocks: int, block_size: int | None = None, prefix_caching: bool = False
    ) -> PagedKVCache:
        """Block storage for many sequences, in the weights' dtype and device."""
        kwargs = {} if block_size is None else {"block_size": block_size}
        return PagedKVCache(
            self.cfg,
            num_blocks,
            dtype=self.weights.embed.dtype,
            device=self.weights.embed.device,
            prefix_caching=prefix_caching,
            **kwargs,
        )

    def _attention(
        self,
        x: torch.Tensor,
        w: LayerWeights,
        positions: torch.Tensor,
        cache: KVCache | None,
        layer: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        tokens = x.shape[0]
        q = F.linear(x, w.wq).view(tokens, cfg.num_heads, cfg.head_dim)
        k = F.linear(x, w.wk).view(tokens, cfg.num_kv_heads, cfg.head_dim)
        v = F.linear(x, w.wv).view(tokens, cfg.num_kv_heads, cfg.head_dim)
        q = self.rope.apply(q, positions)
        k = self.rope.apply(k, positions)
        if cache is not None:
            # Keys are cached after rotation, so each is rotated once, at its own position.
            k, v = cache.write(layer, k, v)
        out = causal_attention(q, k, v)
        return F.linear(out.reshape(tokens, cfg.num_heads * cfg.head_dim), w.wo)
