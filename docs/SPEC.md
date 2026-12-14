# Sluice spec

Copied from Issa's "Build specs for four resume projects" doc (2026-12-14).

## LLM inference server (Python and PyTorch)

Sluice runs an open-weight language model and serves many users at once without wasting the hardware, like a small version of vLLM. It schedules requests so the model never sits idle (continuous batching), stores each request's attention cache in fixed-size blocks so memory isn't wasted (paged KV cache), and streams tokens back as they're generated.

**Stack.** Python 3.12, PyTorch, FastAPI with uvicorn, `safetensors` for loading weights, and Hugging Face `tokenizers` for tokenization. Triton is optional later, for a custom GPU kernel.

**Build from scratch.** The transformer forward pass (embeddings, RMSNorm, rotary position embeddings, grouped-query attention, the MLP), the KV cache and block manager, the scheduler, sampling and the serving loop. Don't use `transformers`' `generate()`, vLLM, TGI, llama.cpp or anything similar in the main code path. `transformers` is allowed only in tests, as the reference to compare outputs against.

**Model.** One small open-weight decoder model under about 1B parameters, with a permissive license, loaded from Hugging Face safetensors. Development and tests run on CPU. A GPU is only needed for the final benchmarks.

## Architecture

- `model/`: config and weight loading, and the layer implementations. The forward pass takes a batch of sequences of different lengths along with their block tables.
- `kvcache/`: fixed-size blocks of 16 tokens, a block allocator with a free list and reference counts, a block table per sequence, and copy-on-write for shared prefixes.
- `scheduler/`: waiting, running and preempted queues. Each step it chooses which sequences run, admits new requests when memory allows, and preempts (by recomputing or swapping) when memory runs out. Prefill and decode are handled separately, and long prompts are prefilled in chunks so they don't stall other users' decoding.
- `sampling/`: greedy, temperature, top-k, top-p, repetition penalty, stop strings, max tokens and seeds for reproducibility.
- `engine/`: the step loop that ties scheduler, model, sampler and output streams together. Supports cancelling a request mid-generation.
- `server/`: OpenAI-compatible `/v1/completions` and `/v1/chat/completions` endpoints with server-sent-event streaming, plus `/metrics` for queue depth, KV blocks in use, tokens per second, time to first token and time between tokens.
- `baselines/`: naive one-request-at-a-time generation and static batching, kept for comparison.

## Milestones

1. Foundations: repo layout, CI, weight loading, and a single-sequence forward pass whose logits match the `transformers` reference within a set tolerance.
2. Generation: greedy decoding with a simple contiguous KV cache, producing exactly the same tokens as the reference's greedy output. Then the sampling options.
3. Paged KV cache: the block manager and attention that reads through block tables, with tests for allocating, freeing and fragmentation.
4. Continuous batching: the scheduler with admission control and preemption, tested with many concurrent requests of mixed lengths.
5. Prefix caching with copy-on-write, and chunked prefill.
6. Serving: the API server with streaming, cancellation and metrics, plus a load generator that replays realistic prompt and response lengths.
7. Optimizations: int8 weight-only quantization. Optional extras are speculative decoding with a smaller draft model and a Triton paged-attention kernel.
8. Benchmarks **[Run locally on a rented GPU]**: compare against the naive and static-batching baselines on throughput (tokens per second), time to first token and time between tokens at p50 and p99 across request rates, and memory use. Put the results and charts in `bench/RESULTS.md`.

**Done means.** Outputs match the reference model. The server survives a sustained load test without leaking KV blocks. `bench/RESULTS.md` shows measured throughput gains over both baselines.

**Out of scope.** Training, splitting one model across multiple GPUs, serving several models at once, images or audio.
