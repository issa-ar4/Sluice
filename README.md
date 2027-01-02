# Sluice

A small LLM inference server in Python and PyTorch, in the spirit of vLLM. It runs a sub-1B open-weight model and serves many users at once with continuous batching, a paged KV cache and token streaming. The transformer forward pass, cache, scheduler and sampler are written from scratch. The full spec is in [docs/SPEC.md](docs/SPEC.md); the step-by-step plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## What works today

- `sluice.model.config`: reads a Hugging Face `config.json` for a Llama-style model, fills in defaults, rejects configs it can't run (wrong architecture, rope scaling, head counts that don't divide), and works out how many bytes of KV cache one token needs.

- `sluice.model.weights`: loads a Hugging Face safetensors checkpoint (one file or sharded with an index) into plain PyTorch tensors, maps the names onto Sluice's own layer fields, checks every shape against the config, handles tied embeddings, and refuses checkpoints with missing or unexpected tensors.

- `sluice.model.layers`: the pieces of a decoder layer, written from scratch as plain tensor functions: the token embedding lookup, RMSNorm, rotary position embeddings with precomputed tables, and the gated SiLU MLP.

- `sluice.model.attention`: causal grouped-query attention, where several query heads share one key/value head.

- `sluice.model.llama`: the full forward pass. `Llama.from_pretrained(model_dir)` loads a checkpoint, and calling the model on a sequence of token ids returns the logits for every position. Tests build the same random models in `transformers` and check the logits agree to within 1e-5 in float32, across plain, grouped and single key/value head layouts, tied embeddings and a full 128-token context.

- `sluice.kvcache`: a contiguous KV cache for one sequence. Each layer keeps a preallocated block of keys and values; a forward pass writes its new tokens' rows and attends over everything stored so far. `model(tokens, cache)` continues the cached sequence, and tests check that running a sequence one token at a time, or in chunks, gives the same logits as one full pass.

- `sluice.generate.greedy_generate(model, prompt, max_new_tokens, eos_token_id)`: greedy decoding with a prefill pass over the prompt and then one cached decode step per token. Tests check it produces the same tokens as `transformers`' `generate(do_sample=False)` across grouped, multi-query, multi-head and tied-embedding models, stops on the end-of-sequence token, and stops at the model's last position.

- `sluice.sampling` and `sluice.generate.generate(model, prompt, max_new_tokens, params)`: temperature, top-k and top-p sampling, each checked against the matching `transformers` logits processor on random logits. A seed makes a request's output the same on every run; without one, each request gets a fresh seed. Temperature 0 or top-k of 1 gives exactly the greedy output.

- `sluice.generate.complete(model, prompt, params, eos_token_id, decode)`: one request run to the end, with a repetition penalty, extra stop tokens, stop strings checked against the decoded text (and cut from it, as in the OpenAI API), and `max_tokens`. It reports why it stopped. Greedy decoding with a repetition penalty gives the same tokens as `transformers`. `sluice.tokenizer` loads a model's `tokenizer.json` with Hugging Face `tokenizers`.

- `sluice.baselines.NaiveServer`: the simplest possible server, one request at a time from start to finish. It records time to first token, time between tokens and throughput, the numbers the batching engine will be compared on.

- `sluice.kvcache.blocks`: the bookkeeping for a paged KV cache. Memory is cut into blocks of 16 token slots, handed out from a free list, and each sequence gets a block table listing its blocks in order, so it takes a new block only when its last one is full and wastes at most one partly filled block. Blocks have reference counts, so sequences that share a prefix can share its blocks. A randomized test runs 3,000 mixed allocate, grow, share and free operations and checks after each one that no block is lost or owned twice.

- `sluice.kvcache.paged`: the paged cache itself. One pair of key and value tensors, cut into blocks, holds every sequence's tokens. Each forward pass takes slots for its new tokens from the block manager, writes keys and values there, and reads the whole sequence back in order through its block table before attending. `model.new_paged_cache(num_blocks).sequence(id)` drops in where the contiguous cache went. Tests check the logits match the contiguous cache exactly for block sizes 1, 4 and 16, and for two sequences decoding in turn whose blocks end up interleaved. Running out of blocks raises `OutOfBlocks` and changes nothing, and a pass that fails halfway is undone at the start of the next one, giving its blocks back.

- `model.forward_batch(tokens, sequences)`: one forward pass over many sequences at different stages, some prefilling whole prompts and some decoding one token. All their new tokens are packed into one run, so the embedding, projections, norms and MLP each do one matrix multiply for the whole batch. Attention pads the sequences to the longest, reads each one's keys and values through its block table, and masks out both the future and the padding. Tests check every sequence's logits match running it alone, for batches of prefills, decodes and a mix of both. If the cache can't hold the batch's new tokens, `OutOfBlocks` leaves every sequence as it was. Fragmentation tests free every other sequence and fit a long one into the scattered holes, and run 30 steps of random arrivals, decodes and departures, checking after each that no block is lost and no sequence holds more than one partly filled block.

- `Scheduler`: the waiting, running and preempted queues and the rules for moving requests between them. Each step running sequences decode first, oldest first. If the cache has no block for one of their next tokens, the most recently admitted request is preempted: it gives its blocks back and waits, ahead of new requests. New requests are admitted only on steps where nobody was preempted, preempted ones before new ones, in arrival order. A request is admitted when the batch has a free slot, the step's token budget covers its prompt, and its blocks fit while leaving a few blocks spare so the running sequences can keep growing. Admission stops at the first request that doesn't fit, so a long prompt is never overtaken forever by short ones. A request that could never fit, even into an empty cache, is rejected with the reason instead of waiting forever. A random load test runs thousands of steps of mixed-length requests and checks that every block the scheduler promised was there, no request sits in two queues, preemption happens, and every block comes back at the end.
- `Engine`: the step loop. Each `step()` asks the scheduler for the batch, runs one forward pass over it, samples each request's next token with that request's own sampler, and finishes requests on their end-of-sequence or stop tokens, stop strings, `max_tokens` or the model's last position. A preempted request comes back by recomputing: its prompt and everything it had generated are prefilled again, which rebuilds the cache it lost, and it carries on from there. Tests run twelve requests through a cache far too small for all of them, greedy and with seeded sampling, and check every request produces exactly what it does when generated alone, however often it was preempted.

```python
from sluice.engine import Engine, EngineConfig

engine = Engine(model, EngineConfig(num_blocks=512), eos_token_id=2)
results = engine.generate([prompt_a, prompt_b, prompt_c], SamplingParams(max_tokens=64))
```

- Static batching and the comparison: `EngineConfig(static_batching=True)` turns the engine into the classic baseline, where a batch runs start to finish and new requests wait for the whole batch to end. `serve()` runs timed requests through either and records when every token came out, in the same form as the naive one-at-a-time server. Tests send 40 concurrent requests with mixed prompt and answer lengths through a cache tight enough to force preemptions and check that every one matches generating it alone. On a 60-request mixed workload, counted in engine steps so the result is exact, continuous batching finishes in 136 steps against static batching's 324, with batches 6.2 full on average against 2.6. `bench/compare_batching.py` runs all three strategies on the same requests and checks they produce the same tokens:

```sh
python bench/compare_batching.py
```

On the tiny test model on CPU, with 100 requests sent at once, continuous batching produced 6,152 tokens per second against static batching's 4,658 and the naive server's 2,050, and halved the median time to first token compared with static batching (79 ms against 158 ms). Time between tokens is longer with batching, because each step does more work. These CPU numbers measure scheduling, not a real model's speed; the GPU benchmarks come at the end. See [bench/RESULTS.md](bench/RESULTS.md).

- Prefix caching with copy-on-write: once a block of 16 tokens is full and its keys and values are written, it is registered under a key that hashes its tokens together with the key of the block before it, so a key stands for the whole prefix up to that point. A new request looks its prompt up block by block, shares every block it finds, and prefills only the rest. Nothing has to be computed twice for a system prompt that every request repeats. A cached block nobody holds any more waits in an eviction list instead of being freed, and the oldest is reused only when the free list runs dry, so a prompt that comes back soon, or a preempted request coming back, finds its blocks still there. A sequence that would write into a block someone else also holds, such as a forked one with a shared, half-full last block, first takes a private copy (copy-on-write), so sharing never changes another sequence's cache. It is on by default (`EngineConfig(prefix_caching=False)` turns it off). Tests check that a cached prefix gives the same logits as prefilling it, that forked sequences writing into a shared block stay apart, that a 3,000-step random workload with shared prefixes never loses a block or miscounts an owner, and that every request's output is the same with caching on, off, or generated alone, preemptions included.

```sh
python bench/prefix_cache.py
```

With 100 requests that share a 96-token system prompt, caching skipped 76% of the prompt tokens: 2,566 went through the model instead of 10,630. The first batch of 16 still prefilled the system prompt, since none of it was cached yet; the other 84 found it. On the tiny CPU model the median time to first token fell from 127 ms to 74 ms. That is only the bookkeeping saved on a model this small, and the timings vary by tens of percent between runs; on a real model, where a prefill token costs real compute, the skipped share is what matters.

- Chunked prefill: a long prompt no longer has to fit in one forward pass. The scheduler gives it as many tokens per step as the step's token budget (`max_num_batched_tokens`) has left after the decodes, and only the step that feeds the last of them samples a token. A prompt longer than the budget, which used to be rejected, now runs in pieces, and the users already decoding get a token every step while it does. Each sequence counts the tokens whose keys and values are already cached, so prefix-cache hits, recomputes after a preemption and chunks are all the same thing: feed the tokens after that count. It is on by default (`EngineConfig(chunked_prefill=False)` turns it off). Tests check prompts five times the budget split and sample exactly once, decodes running every step beside a prefill, a short request joining in the step that finishes the prompt ahead of it, a preempted half-done prefill starting over, a random load of long prompts in a small cache that never goes over budget or loses a block, and every request matching what it produces alone with a 12-token budget, preemptions included.

```sh
python bench/chunked_prefill.py
```

With eight users decoding and 1,500-token prompts arriving, prefilling each prompt whole left the eight users waiting up to 10 seconds for their next token on a small random model on CPU. Chunks of 256 cut the worst wait to 1.4 seconds and chunks of 64 to 0.4 seconds; the median wait went from 9.9 ms to 13.8 ms. Part of the 10 seconds comes from this engine's batched attention, which pads every sequence in a step to the longest one, so these numbers exaggerate the stall a production engine would see. [bench/RESULTS.md](bench/RESULTS.md) has the full table and why.

- Streaming and cancellation: `StreamingEngine` runs the engine on its own thread, stepping whenever there is work. Any thread can `submit` a request and gets a stream back that yields each token as soon as the step that made it finishes, with the new text when the engine has a decode function, then a last event saying why it ended. Streams work with `for` and with `async for`, so a web server can wait on one without blocking its event loop. `cancel()`, or leaving a `with` block around the stream, stops the request wherever it is (queued, halfway through a chunked prefill, decoding or preempted) and frees its cache blocks before the next step. Streamed text is held back where it could still change: a character whose bytes haven't all arrived, or the start of what might turn out to be a stop string, so a client never receives text it later has to take back. Tests stream ten requests from ten threads and check each against generating it alone, cancel one mid-answer while three others finish unaffected, cancel one request in the queue and one mid-prefill and check every block comes back, check streamed text adds up to the final text and never shows any of a stop string, and check that an engine failure reaches every reader.

```python
from sluice.engine import Engine, StreamingEngine

with StreamingEngine(Engine(model, decode=tokenizer.decode)) as engine:
    with engine.submit(prompt_ids, SamplingParams(max_tokens=200)) as stream:
        for event in stream:
            print(event.text, end="", flush=True)
```

- OpenAI-compatible completions: `python -m sluice.server --model DIR` loads a Hugging Face model directory and serves `POST /v1/completions` and `GET /v1/models` with FastAPI. A request's prompt is text or token ids; it takes `max_tokens`, `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed` and up to four `stop` strings, and answers with OpenAI's response shape and token counts. With `"stream": true` the answer comes as server-sent events, one `data:` line per piece of text as the engine produces it, the finish reason on the last, then `data: [DONE]`. Every request goes to the one engine thread as it arrives and joins the running batch at the next step, and a client that disconnects mid-stream has its request cancelled and its cache blocks freed. Anything Sluice can't honour, such as `n` above 1, `logprobs`, `best_of` or an unknown model name, gets an OpenAI-style error rather than being ignored, and so do prompts that don't fit the model's context. Tests check the answer matches running the model directly, streamed pieces add up to the whole answer, stop strings cut the text in both modes, every bad request gets the right status and names the field, six concurrent requests share the batch and each gets its own right answer, a client that leaves cancels its request, and a model directory with a real tokenizer serves end to end.

```sh
pip install -e ".[serve]"
python -m sluice.server --model models/SmolLM2-360M-Instruct --port 8000
curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 20, "stream": true}'
```

- Chat completions: `POST /v1/chat/completions` takes a list of system, user and assistant messages and lays them out the way the model was fine-tuned to read them, by rendering the chat template from the model's `tokenizer_config.json` with Jinja, as `transformers` does, in Jinja's sandbox since the template comes from a download. The prompt ends where the assistant's turn starts, is tokenized without adding special tokens (the template already has them), and the reply stops at the template's end-of-turn token, `<|im_end|>` for SmolLM2, as well as at EOS. Replies and streamed chunks have OpenAI's chat shapes: the stream opens with the assistant's role, then sends content. A model with no chat template answers chat requests with a 400. Tests render a ChatML layout exactly, check templates see the BOS and EOS strings and can refuse a conversation, can't reach Python internals through the sandbox, load from every form `tokenizer_config.json` uses, and that a chat reply matches running the rendered prompt, stops at the end-of-turn token, streams pieces that add up to it, and that bad messages are refused.

```sh
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Name three rivers in Africa."}], "max_tokens": 60}'
```

- Metrics: `GET /metrics` serves Prometheus's text format. Gauges give the requests waiting, running and preempted and the KV cache blocks in use out of the total, read from the engine at scrape time; a histogram gives time to first token, measured from submission so it includes queueing, and another the time between consecutive tokens of a request; and there are tokens per second over the last ten seconds, tokens generated, requests finished by reason, prompt tokens run and found in the prefix cache, preemptions and forward passes. The streaming engine records each submission, token and ending as it happens, under one lock. Tests work the histograms and the token rate out by hand with a fake clock, check the text is valid Prometheus with cumulative buckets, check the endpoint's counts against three requests' token counts, and watch the queue and block gauges while one request runs and two wait.

## Running the tests

Requires Python 3.12. Tests run on CPU and use tiny random checkpoints, so they never download a model. `transformers` is installed with the dev extras as the reference to compare against.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
```

## Progress

- [x] 1. Foundations: CI, weight loading, single-sequence forward pass matching `transformers`
- [x] 2. Generation: contiguous KV cache, greedy decoding, sampling options
- [x] 3. Paged KV cache: block manager and block-table attention
- [x] 4. Continuous batching: scheduler, admission control, preemption
- [x] 5. Prefix caching with copy-on-write, chunked prefill
- [ ] 6. Serving: OpenAI-compatible API, streaming, cancellation, metrics, load generator
- [ ] 7. Optimizations: int8 weight-only quantization (speculative decoding optional)
- [ ] 8. Benchmarks against naive and static batching (run on a rented GPU)
