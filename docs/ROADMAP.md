# Sluice roadmap

Milestones from docs/SPEC.md split into one step per day, 2026-12-14 to 2027-01-08. A run does the earliest unticked step dated today or earlier, keeps the tests green, ticks it here, and pushes to `main`. See docs/RULES.md.

`[Run locally]` steps: write the scripts and instructions, test them on a small sample, and stop there.

- [x] 2026-12-14 · M1 · Python package layout, CI (ruff + pytest), README, design notes, and model config parsing with validation and KV-cache sizing
- [ ] 2026-12-15 · M1 · safetensors weight loading into PyTorch with name mapping; tests on a tiny random checkpoint
- [ ] 2026-12-16 · M1 · Embeddings, RMSNorm, rotary position embeddings and the MLP, with unit tests
- [ ] 2026-12-17 · M1 · Grouped-query attention and the full single-sequence forward pass; logits match the `transformers` reference within tolerance
- [ ] 2026-12-18 · M2 · Contiguous KV cache and greedy decoding that matches the reference token for token
- [ ] 2026-12-19 · M2 · Sampling: temperature, top-k, top-p and seeds
- [ ] 2026-12-20 · M2 · Repetition penalty, stop strings, max tokens; naive one-request baseline in `baselines/`
- [ ] 2026-12-21 · M3 · Block allocator with free list and reference counts, block tables; tests
- [ ] 2026-12-22 · M3 · Attention that reads through block tables; output matches the contiguous cache
- [ ] 2026-12-23 · M3 · Batched forward over sequences of different lengths; fragmentation tests
- [ ] 2026-12-24 · M4 · Scheduler queues (waiting, running, preempted) with admission control
- [ ] 2026-12-25 · M4 · Preemption by recompute and the engine step loop
- [ ] 2026-12-26 · M4 · Many concurrent mixed-length request tests; static-batching baseline
- [ ] 2026-12-27 · M5 · Prefix caching with copy-on-write
- [ ] 2026-12-28 · M5 · Chunked prefill
- [ ] 2026-12-29 · M6 · Engine output streams and mid-generation cancellation
- [ ] 2026-12-30 · M6 · FastAPI `/v1/completions` with server-sent-event streaming
- [ ] 2026-12-31 · M6 · `/v1/chat/completions` with the model's chat template
- [ ] 2027-01-01 · M6 · `/metrics`: queue depth, KV blocks in use, tokens/s, time to first token, time between tokens
- [ ] 2027-01-02 · M6 · Load generator replaying realistic prompt and response lengths
- [ ] 2027-01-03 · M7 · int8 weight-only quantization
- [ ] 2027-01-04 · M7 · Sustained load test that checks for leaked KV blocks
- [ ] 2027-01-05 · M7 · Optional extra: speculative decoding with a smaller draft model
- [ ] 2027-01-06 · M8 · [Run locally on a rented GPU] Benchmark scripts vs naive and static baselines, run instructions; tested on CPU with a tiny model
- [ ] 2027-01-07 · -- · Hardening: fix anything the load tests turn up
- [ ] 2027-01-08 · -- · Final pass: README, design notes, results instructions (no invented numbers)
