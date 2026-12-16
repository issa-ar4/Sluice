# Sluice

A small LLM inference server in Python and PyTorch, in the spirit of vLLM. It runs a sub-1B open-weight model and serves many users at once with continuous batching, a paged KV cache and token streaming. The transformer forward pass, cache, scheduler and sampler are written from scratch. The full spec is in [docs/SPEC.md](docs/SPEC.md); the step-by-step plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## What works today

- `sluice.model.config`: reads a Hugging Face `config.json` for a Llama-style model, fills in defaults, rejects configs it can't run (wrong architecture, rope scaling, head counts that don't divide), and works out how many bytes of KV cache one token needs.

- `sluice.model.weights`: loads a Hugging Face safetensors checkpoint (one file or sharded with an index) into plain PyTorch tensors, maps the names onto Sluice's own layer fields, checks every shape against the config, handles tied embeddings, and refuses checkpoints with missing or unexpected tensors.

- `sluice.model.layers`: the pieces of a decoder layer, written from scratch as plain tensor functions: the token embedding lookup, RMSNorm, rotary position embeddings with precomputed tables, and the gated SiLU MLP.

Attention, the full forward pass, generation and serving are not written yet.

## Running the tests

Requires Python 3.12. Tests run on CPU and use tiny random checkpoints, so they never download a model.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

## Progress

- [ ] 1. Foundations: CI, weight loading, single-sequence forward pass matching `transformers`
- [ ] 2. Generation: contiguous KV cache, greedy decoding, sampling options
- [ ] 3. Paged KV cache: block manager and block-table attention
- [ ] 4. Continuous batching: scheduler, admission control, preemption
- [ ] 5. Prefix caching with copy-on-write, chunked prefill
- [ ] 6. Serving: OpenAI-compatible API, streaming, cancellation, metrics, load generator
- [ ] 7. Optimizations: int8 weight-only quantization (speculative decoding optional)
- [ ] 8. Benchmarks against naive and static batching (run on a rented GPU)
