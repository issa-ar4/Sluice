"""Chunked prefill on and off: do long prompts stall the users already decoding?

    python bench/chunked_prefill.py
    python bench/chunked_prefill.py --record "Chunked prefill, small model on CPU"

Eight chat requests with short prompts start decoding long answers. While
they decode, long prompts arrive one after another. Without chunking, each
long prompt is prefilled in one forward pass, and every chat user waits for
that whole pass before getting their next token. With chunking, a long
prompt is fed a few hundred tokens per step alongside the decodes, so the
chat users' tokens keep coming at an even pace, and the long prompt takes a
few more steps to get its first token.

For each setting it prints the chat users' gaps between tokens (median,
99th percentile and worst), the long prompts' time to first token, the most
tokens fed in one forward pass and the number of passes. Every setting has
to produce the same tokens for every request.

The model is a random Llama with hidden size 256 and 4 layers, big enough
that a 1,500-token prefill costs real time on a CPU, and still small; the
shape of the result is what matters, not the absolute numbers.
"""

from __future__ import annotations

import argparse
import platform
import random
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from compare_batching import pct  # noqa: E402

from sluice.baselines import Request  # noqa: E402
from sluice.engine import Engine, EngineConfig, serve  # noqa: E402
from sluice.model.config import ModelConfig  # noqa: E402
from sluice.model.llama import Llama  # noqa: E402
from sluice.model.weights import build_weights  # noqa: E402
from sluice.sampling import SamplingParams  # noqa: E402

RESULTS = Path(__file__).with_name("RESULTS.md")

SMALL = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 256,
    "hidden_size": 256,
    "intermediate_size": 704,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 2048,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def small_model(seed: int) -> Llama:
    g = torch.Generator().manual_seed(seed)
    cfg = ModelConfig.from_dict(SMALL)
    h, i, v = SMALL["hidden_size"], SMALL["intermediate_size"], SMALL["vocab_size"]
    heads, kv = SMALL["num_attention_heads"], SMALL["num_key_value_heads"]
    d = h // heads

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * (1.0 / shape[-1] ** 0.5) * 3

    sd = {"model.embed_tokens.weight": rand(v, h), "model.norm.weight": torch.ones(h)}
    for layer in range(SMALL["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        sd |= {
            p + "input_layernorm.weight": torch.ones(h),
            p + "self_attn.q_proj.weight": rand(heads * d, h),
            p + "self_attn.k_proj.weight": rand(kv * d, h),
            p + "self_attn.v_proj.weight": rand(kv * d, h),
            p + "self_attn.o_proj.weight": rand(h, heads * d),
            p + "post_attention_layernorm.weight": torch.ones(h),
            p + "mlp.gate_proj.weight": rand(i, h),
            p + "mlp.up_proj.weight": rand(i, h),
            p + "mlp.down_proj.weight": rand(h, i),
        }
    sd["lm_head.weight"] = rand(v, h)
    return Llama(cfg, build_weights(sd, cfg))


def workload(a, seed: int) -> tuple[list[Request], int]:
    """The chat requests first, then the long prompts; returns how many are chat."""
    rng = random.Random(seed)
    vocab = SMALL["vocab_size"]
    out = []
    for i in range(a.chat):
        prompt = [rng.randrange(3, vocab) for _ in range(16)]
        out.append(Request(prompt, SamplingParams(max_tokens=a.chat_tokens, seed=i), arrival=0.0))
    for j in range(a.long):
        prompt = [rng.randrange(3, vocab) for _ in range(a.long_len)]
        params = SamplingParams(max_tokens=4, seed=1000 + j)
        out.append(Request(prompt, params, arrival=a.first_long + j * a.long_gap))
    return out, a.chat


def run(model, requests, n_chat: int, chunk: int | None, a) -> tuple[dict, list]:
    cfg = EngineConfig(
        num_blocks=a.blocks,
        block_size=16,
        max_num_seqs=16,
        max_num_batched_tokens=chunk or 2048,
        chunked_prefill=chunk is not None,
        prefix_caching=False,
    )
    engine = Engine(model, cfg)
    stats = serve(engine, requests)
    gaps = [g for s in stats[:n_chat] for g in s.inter_token]
    ttft = [s.time_to_first_token for s in stats[n_chat:]]
    row = {
        "prefill": f"chunks of {chunk}" if chunk else "whole prompts",
        "chat gap p50 (ms)": 1000 * pct(gaps, 0.5),
        "chat gap p99 (ms)": 1000 * pct(gaps, 0.99),
        "chat gap max (ms)": 1000 * max(gaps),
        "long ttft p50 (ms)": 1000 * pct(ttft, 0.5),
        "biggest pass (tokens)": max(engine.stats.step_tokens),
        "forward passes": engine.stats.steps,
    }
    return row, [s.completion for s in stats]


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--chat", type=int, default=8, help="short requests decoding throughout")
    p.add_argument("--chat-tokens", type=int, default=300, help="tokens each chat request writes")
    p.add_argument("--long", type=int, default=4, help="long prompts arriving during the run")
    p.add_argument("--long-len", type=int, default=1500)
    p.add_argument("--first-long", type=float, default=0.3, help="seconds until the first arrives")
    p.add_argument("--long-gap", type=float, default=0.4, help="seconds between long prompts")
    p.add_argument("--chunks", default="256,64", help="chunk sizes to try, comma-separated")
    p.add_argument("--blocks", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.long_len + 4 > SMALL["max_position_embeddings"]:
        raise SystemExit(f"--long-len {a.long_len} leaves no room in 2048 positions")

    torch.set_num_threads(1)
    model = small_model(a.seed)
    requests, n_chat = workload(a, a.seed)
    sizes = [None] + [int(c) for c in a.chunks.split(",") if c]
    rows, outputs = [], []
    for size in sizes:
        row, out = run(model, requests, n_chat, size, a)
        rows.append(row)
        outputs.append(out)
    if any(o != outputs[0] for o in outputs[1:]):
        raise SystemExit("chunking changed the output")

    cols = list(rows[0])
    lines = [
        f"## {a.record or 'Chunked prefill'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        f"- Machine: {platform.platform()}; cpu {platform.processor() or platform.machine()}; "
        f"python {platform.python_version()}; torch {torch.__version__}; 1 torch thread",
        f"- Command: `{shlex.join(['python', 'bench/chunked_prefill.py', *argv])}`",
        f"- Workload: {a.chat} chat requests (16-token prompts, {a.chat_tokens} tokens out) "
        f"from the start; {a.long} prompts of {a.long_len} tokens (4 out) arriving from "
        f"{a.first_long}s, {a.long_gap}s apart; greedy; blocks of 16 tokens; the token budget "
        "is the chunk size, or 2,048 without chunks",
        "- Model: random Llama, hidden size 256, 4 layers, on CPU",
        "",
        "| " + " | ".join(cols) + " |",
        "|---" * len(cols) + "|",
    ]
    for r in rows:
        cells = [r[cols[0]]] + [f"{r[c]:.1f}" if "ms" in c else f"{r[c]:.0f}" for c in cols[1:]]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    section = "\n".join(lines) + "\n"
    print(section)
    if a.record:
        with Path(a.results).open("a") as f:
            f.write(section)
        print(f"appended to {a.results}")
    return section


if __name__ == "__main__":
    main()
