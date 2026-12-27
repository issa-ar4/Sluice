"""Prefix caching on and off, on requests that share a long system prompt.

    python bench/prefix_cache.py
    python bench/prefix_cache.py --requests 200 --record "Prefix caching, tiny model on CPU"

Every request starts with the same system prompt and adds a short question
of its own, the shape of most chat and agent traffic. The same requests run
through the engine twice, with prefix caching off and on, and both runs have
to produce the same tokens for every request. For each it prints how many
prompt tokens went through the model, how many came from the cache instead,
time to first token, output tokens per second and the number of forward
passes.

The model is the tiny random checkpoint the other benchmarks use, on CPU,
so times describe the engine's bookkeeping and the share of work skipped,
not a real model's speed.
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
from compare_batching import TINY, pct, tiny_model  # noqa: E402

from sluice.baselines import Request  # noqa: E402
from sluice.baselines.naive import throughput  # noqa: E402
from sluice.engine import Engine, EngineConfig, serve  # noqa: E402
from sluice.sampling import SamplingParams  # noqa: E402

RESULTS = Path(__file__).with_name("RESULTS.md")


def workload(n: int, system_len: int, seed: int) -> list[Request]:
    rng = random.Random(seed)
    vocab = TINY["vocab_size"]
    system = [rng.randrange(3, vocab) for _ in range(system_len)]
    out = []
    for i in range(n):
        question = [rng.randrange(3, vocab) for _ in range(rng.randint(4, 16))]
        params = SamplingParams(temperature=0.0, max_tokens=8, seed=i)
        out.append(Request(system + question, params, arrival=0.0))
    return out


def run(model, requests, cached: bool, a) -> tuple[dict, list]:
    cfg = EngineConfig(
        num_blocks=a.blocks,
        block_size=16,
        max_num_seqs=a.max_seqs,
        max_num_batched_tokens=2048,
        prefix_caching=cached,
    )
    engine = Engine(model, cfg, eos_token_id=TINY["eos_token_id"])
    stats = serve(engine, requests)
    ttft = [s.time_to_first_token for s in stats if s.completion.tokens]
    prompt_tokens = sum(len(r.prompt) for r in requests)
    row = {
        "prefix caching": "on" if cached else "off",
        "prompt tokens computed": engine.stats.prefill_tokens,
        "from the cache": engine.stats.cached_tokens,
        "share skipped": engine.stats.cached_tokens / prompt_tokens,
        "ttft p50 (ms)": 1000 * pct(ttft, 0.5),
        "ttft p99 (ms)": 1000 * pct(ttft, 0.99),
        "tokens/s": throughput(stats),
        "forward passes": engine.stats.steps,
    }
    return row, [s.completion for s in stats]


def main(argv: list[str] | None = None) -> str:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--requests", type=int, default=100)
    p.add_argument("--system-len", type=int, default=96, help="tokens every prompt starts with")
    p.add_argument("--max-seqs", type=int, default=16)
    p.add_argument("--blocks", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--record", metavar="TITLE")
    p.add_argument("--results", default=str(RESULTS), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if a.system_len + 16 + 8 > TINY["max_position_embeddings"]:
        raise SystemExit(f"--system-len {a.system_len} leaves no room in 128 positions")

    torch.set_num_threads(1)
    model = tiny_model(a.seed)
    requests = workload(a.requests, a.system_len, a.seed)
    off, out_off = run(model, requests, False, a)
    on, out_on = run(model, requests, True, a)
    if out_on != out_off:
        raise SystemExit("prefix caching changed the output")
    rows = [off, on]

    cols = list(rows[0])
    lines = [
        f"## {a.record or 'Prefix caching'}",
        "",
        f"- Date: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        f"- Machine: {platform.platform()}; cpu {platform.processor() or platform.machine()}; "
        f"python {platform.python_version()}; torch {torch.__version__}; 1 torch thread",
        f"- Command: `{shlex.join(['python', 'bench/prefix_cache.py', *argv])}`",
        f"- Workload: {a.requests} requests arriving at once, each a {a.system_len}-token system "
        f"prompt plus 4 to 16 tokens of its own, 8 tokens out each; greedy; batch size "
        f"{a.max_seqs}; blocks of 16 tokens",
        "- Model: tiny random Llama (2 layers, hidden size 32) on CPU",
        "",
        "| " + " | ".join(cols) + " |",
        "|---" * len(cols) + "|",
    ]
    for r in rows:
        cells = [r[cols[0]]]
        for c in cols[1:]:
            v = r[c]
            cells.append(
                f"{v:.0%}" if c == "share skipped" else f"{v:.2f}" if "ms" in c else f"{v:.0f}"
            )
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
