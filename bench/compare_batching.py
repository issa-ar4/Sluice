"""Naive, static batching and continuous batching on the same requests.

    python bench/compare_batching.py
    python bench/compare_batching.py --requests 200 --gap-ms 2 --record "Tiny model on CPU"

Runs one mixed-length workload three ways and prints, for each: output tokens
per second, time to first token and time between tokens (p50 and p99), and,
for the two engine strategies, how many forward passes they took and how full
the average batch was. Every strategy must produce the same tokens for every
request, or the run stops.

By default the model is the tiny random checkpoint the tests use, on CPU.
At that size Python overhead dominates each step, so the times describe
scheduling, not a real model's speed; the GPU benchmarks are a later step.
With ``--record`` the table is appended to ``bench/RESULTS.md`` with the
date, machine and exact command.
"""

from __future__ import annotations

import argparse
import platform
import random
import shlex
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

from sluice.baselines import NaiveServer, Request
from sluice.baselines.naive import throughput
from sluice.engine import Engine, EngineConfig, serve
from sluice.model.config import ModelConfig
from sluice.model.llama import Llama
from sluice.model.weights import build_weights
from sluice.sampling import SamplingParams

RESULTS = Path(__file__).with_name("RESULTS.md")

TINY = {
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def tiny_model(seed: int) -> Llama:
    """The same shape as the tests' checkpoint, with weights scaled up so each
    step has a clear best token."""
    g = torch.Generator().manual_seed(seed)
    cfg = ModelConfig.from_dict(TINY)
    h, i, v = TINY["hidden_size"], TINY["intermediate_size"], TINY["vocab_size"]
    heads, kv = TINY["num_attention_heads"], TINY["num_key_value_heads"]
    d = h // heads

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g) * 0.5

    sd = {"model.embed_tokens.weight": rand(v, h), "model.norm.weight": torch.ones(h)}
    for layer in range(TINY["num_hidden_layers"]):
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


def workload(n: int, seed: int, gap_ms: float) -> list[Request]:
    """Prompts of 2 to 30 tokens and answers of 1 to 40, mixed."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        prompt = [rng.randrange(3, TINY["vocab_size"]) for _ in range(rng.choice([2, 5, 12, 30]))]
        params = SamplingParams(temperature=0.0, max_tokens=rng.choice([1, 4, 16, 40]), seed=i)
        out.append(Request(prompt, params, arrival=i * gap_ms / 1000))
    return out


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p * len(xs)) - 1))]


def summarize(name: str, stats, engine: Engine | None) -> dict:
    ttft = [s.time_to_first_token for s in stats if s.completion.tokens]
    itl = [d for s in stats for d in s.inter_token]
    row = {
        "strategy": name,
        "tokens/s": throughput(stats),
        "ttft p50 (ms)": 1000 * pct(ttft, 0.5),
        "ttft p99 (ms)": 1000 * pct(ttft, 0.99),
        "between tokens p50 (ms)": 1000 * pct(itl, 0.5),
        "between tokens p99 (ms)": 1000 * pct(itl, 0.99),
        "forward passes": engine.stats.steps
        if engine
        else sum(len(s.completion.tokens) for s in stats),
        "mean batch": statistics.mean(engine.stats.batch_sizes) if engine else 1.0,
    }
    return row


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--gap-ms", type=float, default=0.0, help="time between arrivals")
    p.add_argument("--max-seqs", type=int, default=16, help="batch size for both engine strategies")
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)

    torch.set_num_threads(1)
    model = tiny_model(a.seed)
    eos = TINY["eos_token_id"]
    requests = workload(a.requests, a.seed, a.gap_ms)
    rows, outputs = [], []
    naive = NaiveServer(model, eos_token_id=eos).run(requests)
    rows.append(summarize("naive (one at a time)", naive, None))
    outputs.append([s.completion for s in naive])
    for name, static in [("static batching", True), ("continuous batching", False)]:
        cfg = EngineConfig(
            num_blocks=a.blocks,
            block_size=16,
            max_num_seqs=a.max_seqs,
            max_num_batched_tokens=max(512, a.max_seqs),
            static_batching=static,
        )
        engine = Engine(model, cfg, eos_token_id=eos)
        stats = serve(engine, requests)
        rows.append(summarize(name, stats, engine))
        outputs.append([s.completion for s in stats])
    if any(o != outputs[0] for o in outputs[1:]):
        raise SystemExit("the strategies produced different outputs")

    cols = list(rows[0])
    lines = [
        f"## {a.record or 'Batching strategies'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        f"- Machine: {platform.platform()}; cpu {platform.processor() or platform.machine()}; "
        f"python {platform.python_version()}; torch {torch.__version__}; 1 torch thread",
        f"- Command: `{shlex.join(['python', 'bench/compare_batching.py', *argv])}`",
        f"- Workload: {a.requests} requests, prompts of 2 to 30 tokens, answers of 1 to 40, "
        f"arriving {a.gap_ms:g} ms apart; greedy; batch size {a.max_seqs}",
        "- Model: tiny random Llama (2 layers, hidden size 32) on CPU",
        "",
        "| " + " | ".join(cols) + " |",
        "|---" * len(cols) + "|",
    ]
    for r in rows:
        cells = [r["strategy"]] + [
            f"{r[c]:.0f}" if c in ("tokens/s", "forward passes") else f"{r[c]:.2f}"
            for c in cols[1:]
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    section = "\n".join(lines) + "\n"
    print(section)
    if a.record:
        path = Path(a.results)
        if not path.exists():
            path.write_text(
                "# Results\n\nEvery number here was printed by a script in `bench/`. "
                "Newest runs go at the bottom.\n\n"
            )
        with path.open("a") as f:
            f.write(section)
        print(f"appended to {path}")
    return section


if __name__ == "__main__":
    main()
