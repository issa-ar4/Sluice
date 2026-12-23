# Sluice roadmap

Milestones from docs/SPEC.md split into 26 steps, each sized for one run. A run does the next unticked step, keeps the tests green, ticks it here, and pushes to `main`. See docs/RULES.md.

`[Run locally]` steps: write the scripts and instructions, test them on a small sample, and stop there.

- [x] Step 1 · M1 · Python package layout, CI (ruff + pytest), README, design notes, and model config parsing with validation and KV-cache sizing
- [x] Step 2 · M1 · safetensors weight loading into PyTorch with name mapping; tests on a tiny random checkpoint
- [x] Step 3 · M1 · Embeddings, RMSNorm, rotary position embeddings and the MLP, with unit tests
- [x] Step 4 · M1 · Grouped-query attention and the full single-sequence forward pass; logits match the `transformers` reference within tolerance
- [x] Step 5 · M2 · Contiguous KV cache and greedy decoding that matches the reference token for token
- [x] Step 6 · M2 · Sampling: temperature, top-k, top-p and seeds
- [x] Step 7 · M2 · Repetition penalty, stop strings, max tokens; naive one-request baseline in `baselines/`
- [x] Step 8 · M3 · Block allocator with free list and reference counts, block tables; tests
- [x] Step 9 · M3 · Attention that reads through block tables; output matches the contiguous cache
- [x] Step 10 · M3 · Batched forward over sequences of different lengths; fragmentation tests
- [ ] Step 11 · M4 · Scheduler queues (waiting, running, preempted) with admission control
- [ ] Step 12 · M4 · Preemption by recompute and the engine step loop
- [ ] Step 13 · M4 · Many concurrent mixed-length request tests; static-batching baseline
- [ ] Step 14 · M5 · Prefix caching with copy-on-write
- [ ] Step 15 · M5 · Chunked prefill
- [ ] Step 16 · M6 · Engine output streams and mid-generation cancellation
- [ ] Step 17 · M6 · FastAPI `/v1/completions` with server-sent-event streaming
- [ ] Step 18 · M6 · `/v1/chat/completions` with the model's chat template
- [ ] Step 19 · M6 · `/metrics`: queue depth, KV blocks in use, tokens/s, time to first token, time between tokens
- [ ] Step 20 · M6 · Load generator replaying realistic prompt and response lengths
- [ ] Step 21 · M7 · int8 weight-only quantization
- [ ] Step 22 · M7 · Sustained load test that checks for leaked KV blocks
- [ ] Step 23 · M7 · Optional extra: speculative decoding with a smaller draft model
- [ ] Step 24 · M8 · [Run locally on a rented GPU] Benchmark scripts vs naive and static baselines, run instructions; tested on CPU with a tiny model
- [ ] Step 25 · -- · Hardening: fix anything the load tests turn up
- [ ] Step 26 · -- · Final pass: README, design notes, results instructions (no invented numbers)
