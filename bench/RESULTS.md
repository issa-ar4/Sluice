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

## Prefix caching on and off, shared system prompt, tiny model on CPU

- Date: 2026-12-27 23:19 UTC
- Machine: Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; cpu x86_64; python 3.12.3; torch 2.15.0+cu132; 1 torch thread
- Command: `python bench/prefix_cache.py --record 'Prefix caching on and off, shared system prompt, tiny model on CPU'`
- Workload: 100 requests arriving at once, each a 96-token system prompt plus 4 to 16 tokens of its own, 8 tokens out each; greedy; batch size 16; blocks of 16 tokens
- Model: tiny random Llama (2 layers, hidden size 32) on CPU

| prefix caching | prompt tokens computed | from the cache | share skipped | ttft p50 (ms) | ttft p99 (ms) | tokens/s | forward passes |
|---|---|---|---|---|---|---|---|
| off | 10630 | 0 | 0% | 127.25 | 217.38 | 3542 | 56 |
| on | 2566 | 8064 | 76% | 73.85 | 129.04 | 5792 | 56 |

## Chunked prefill on and off, small model on CPU

- Date: 2026-12-28 23:20 UTC
- Machine: Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39; cpu x86_64; python 3.12.3; torch 2.15.0+cu132; 1 torch thread
- Command: `python bench/chunked_prefill.py --record 'Chunked prefill on and off, small model on CPU'`
- Workload: 8 chat requests (16-token prompts, 300 tokens out) from the start; 4 prompts of 1500 tokens (4 out) arriving from 0.3s, 0.4s apart; greedy; blocks of 16 tokens; the token budget is the chunk size, or 2,048 without chunks
- Model: random Llama, hidden size 256, 4 layers, on CPU

| prefill | chat gap p50 (ms) | chat gap p99 (ms) | chat gap max (ms) | long ttft p50 (ms) | biggest pass (tokens) | forward passes |
|---|---|---|---|---|---|---|
| whole prompts | 9.9 | 7191.8 | 9958.4 | 16608.8 | 1511 | 300 |
| chunks of 256 | 10.2 | 1254.1 | 1399.2 | 11554.9 | 256 | 300 |
| chunks of 64 | 13.8 | 354.6 | 384.0 | 6989.2 | 64 | 302 |

With whole prompts, every time a 1,500-token prompt arrived the eight chat users got nothing for as long as its prefill took, up to 10 seconds here. Chunks of 256 cut the worst gap to 1.4 seconds and chunks of 64 to 0.4 seconds, at the cost of a slightly slower median gap (13.8 ms against 9.9 ms), since every step now carries prompt tokens. Two things make the stall worse here than it would be in a production engine. Batched attention pads every sequence in a step to the longest query run and the longest key run, so a 1,500-token prompt in a batch with eight decodes costs about nine times what it costs alone (0.8 s alone on this machine). And attention on CPU without a fused kernel grows with the square of the chunk. Both are why the long prompts also got their first token sooner with chunks, the opposite of what chunking costs on a GPU with variable-length attention, where it usually delays the long prompt a little. The direction for the chat users is the point: no single prompt can hold up everyone else for more than one chunk.

