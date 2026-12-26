# Results

Every number here was printed by a script in `bench/`. Newest runs go at the bottom.

## Naive, static and continuous batching, tiny model on CPU

- Date: 2026-12-26 23:14 UTC
- Machine: Linux-6.18.44-fc-v5705-x86_64-with-glibc2.39; cpu x86_64; python 3.12.3; torch 2.15.0+cu132; 1 torch thread
- Command: `python bench/compare_batching.py --record 'Naive, static and continuous batching, tiny model on CPU'`
- Workload: 100 requests, prompts of 2 to 30 tokens, answers of 1 to 40, arriving 0 ms apart; greedy; batch size 16
- Model: tiny random Llama (2 layers, hidden size 32) on CPU

| strategy | tokens/s | ttft p50 (ms) | ttft p99 (ms) | between tokens p50 (ms) | between tokens p99 (ms) | forward passes | mean batch |
|---|---|---|---|---|---|---|---|
| naive (one at a time) | 2050 | 366.54 | 779.15 | 0.47 | 0.64 | 1638 | 1.00 |
| static batching | 4658 | 158.46 | 316.08 | 1.33 | 1.71 | 280 | 5.85 |
| continuous batching | 6152 | 78.96 | 218.51 | 2.07 | 3.49 | 130 | 12.60 |

