# Sluice design notes

Plain-language reasons for the main decisions. Each entry is updated in the same commit as the change it explains.

## Which model

The target is HuggingFaceTB/SmolLM2-360M-Instruct: Apache 2.0, well under 1B parameters, and a plain Llama architecture (RMSNorm, rotary embeddings, grouped-query attention, gated SiLU MLP, no attention biases). Small enough that the forward pass and tests run on a CPU. The code reads every size from the model's own `config.json` rather than hard-coding them, so another Llama-style model of similar size should load unchanged. Tests use tiny random configs so CI never downloads weights.

## Config parsing (`model/config.py`)

**Fail early on what we can't run.** Rope scaling, other architectures, and head counts where the query heads don't split evenly across key/value heads all raise `ConfigError` at load time. A silently wrong forward pass is much harder to debug than a refusal.

**Frozen dataclass.** The config is shared by every layer, the cache and the scheduler. Making it immutable means nothing can change a size halfway through a run.

**KV bytes per token lives on the config.** The block manager needs it to decide how many 16-token blocks fit in memory. It is 2 (keys and values) × layers × KV heads × head size × bytes per number. Grouped-query attention is why this is small: only the KV heads are cached, not every query head.

## Weight loading (`model/weights.py`)

**Plain tensors, not `nn.Module`s.** Sluice's forward pass will take a batch of sequences with their block tables, which doesn't fit the shape of Hugging Face's modules. So loading produces a `ModelWeights` dataclass of tensors with short names (`wq`, `w_gate`, `attn_norm`) and the layers are written as functions over them. The name map from Hugging Face's `model.layers.N.self_attn.q_proj.weight` style lives in one table.

**Strict loading.** Every tensor in the file must map to a field, every field must be filled, and every shape must match what the config implies. A missing tensor or a stray bias means the checkpoint is not the model we think it is, and the error names the exact tensor. The one exception is `rotary_emb.inv_freq`, a buffer some exporters save even though it is computed from `rope_theta`.

**Tied embeddings stay tied.** Small models often reuse the input embedding matrix as the output projection. When the config says so and the file has no `lm_head.weight`, `lm_head` is the same tensor object as `embed`, so memory is not spent twice and the parameter count counts it once.

**Sharded checkpoints.** Larger models split weights across several files listed in `model.safetensors.index.json`. The loader reads that index, opens each file, and reads one tensor at a time, so it never needs more memory than the weights themselves. A tensor appearing in two files is an error.

**Weights are converted to one dtype at load time.** Checkpoints are often stored in bfloat16. Tests and CPU runs use float32 so results can be compared tightly with the reference; GPU runs will use bfloat16 or float16.

**Tests write their own checkpoints.** A fixture builds a tiny random model with exactly the names and shapes that `transformers` saves, writes it with `safetensors`, and loads it back. CI never downloads a real model.

## Layers (`model/layers.py`)

The layers are plain functions over tensors rather than `nn.Module`s. The weights already live in `ModelWeights`, and the forward pass will pass them in explicitly, which keeps the code close to the math and leaves nothing hidden in module state.

Activations are laid out as `[tokens, ...]` with no batch dimension. A batch in the server is a flat list of tokens from many sequences, each with its own position, so every function here works on a run of tokens and takes positions as an argument where they matter.

RMSNorm computes its statistics in float32 and casts back, the same as the reference. In float16, squaring a value above about 256 overflows, so a norm done entirely in half precision breaks on real activations. A test feeds it 300s to check.

Rotary embeddings precompute cos and sin for every position up to the model's limit, then index them by each token's position, so positions can arrive in any order. The layout pairs element `i` with element `i + head_dim/2` (Hugging Face's "rotate half"), not neighbouring elements as in Meta's original code. Using the wrong one gives a model that loads fine and produces garbage, so the tests pin the layout against an explicit complex-number rotation. Another test checks the property RoPE exists for: a query-key score depends only on the distance between the two tokens. The angle math runs in float32 whatever the input dtype.

The MLP is `down(silu(gate(x)) * up(x))`, with weights in the `[out, in]` layout checkpoints store, applied with `F.linear`.

## Attention and the forward pass (`model/attention.py`, `model/llama.py`)

- **Grouped-query attention.** Each key/value head is repeated so every query head has one to read, with neighbouring query heads sharing a head (query head `h` reads key/value head `h // queries_per_kv`), which is the grouping Hugging Face checkpoints use. Repeating is a copy for now. Once keys and values live in the KV cache, attention will read the shared heads in place instead, since saving that memory is the point of GQA.
- **Precision.** Attention scores and the softmax run in float32 whatever the weights are, as RMSNorm and rotary embeddings already do. In bfloat16 the logits stay within a few hundredths of the float32 reference.
- **Causal mask.** Future positions get a score of minus infinity before the softmax, so each token only sees itself and earlier tokens. A test checks that the logits for a prefix don't change when more tokens are added after it, which is the property the KV cache in the next step relies on.
- **No `nn.Module`.** The model is a plain class holding the config, the weights and the rotary tables, and `forward` runs under `torch.inference_mode()`. Nothing here needs autograd, and plain tensors make it clear what the cache and the scheduler will touch.
- **Checking against `transformers`.** Tests load the same random weights into `transformers`' `LlamaForCausalLM` (eager attention) and compare logits: within 1e-5 in float32, and within 1e-3 when the weights are scaled up so the logits are far from uniform. Norm weights are randomized too, so a norm that ignored its weight would fail. The cloud build machine can't download real checkpoints, so the same comparison on a real model such as SmolLM2-135M is for a local run.

## Contiguous KV cache and greedy decoding (`kvcache/contiguous.py`, `generate.py`)

- **Why cache at all.** Without a cache, every new token reruns the whole sequence, so generating n tokens costs roughly n² token passes. The keys and values of earlier tokens never change once computed (the causal mask guarantees it), so the cache keeps them and each decode step computes only the newest token's.
- **One preallocated block per layer.** Keys and values live in `[layers, capacity, kv_heads, head_dim]` tensors allocated up front. Writing is a slice assignment and reading is a view, with no copying or concatenation per step. The cost is that memory for the longest possible sequence is reserved whether it's used or not; the paged cache in milestone 3 exists to remove exactly that waste, and this version stays as the reference it is checked against.
- **Keys are stored after rotary embeddings.** Each key is rotated once, at its own position, when it is written. Later steps read it as is, so rotary tables are only indexed for the new tokens.
- **Only key/value heads are cached.** With grouped-query attention the cache stores `num_kv_heads`, not `num_heads`, which is where GQA's memory saving comes from.
- **Length moves only after the whole pass.** Every layer writes the new rows at the same offset, and `length` advances once the last layer is done. A forward pass that would overflow the cache is rejected before anything is written, so a failed step leaves the cache usable.
- **Attention with queries at the end.** `causal_attention` now takes more keys than queries: the queries are the last tokens of the key run, and the mask is shifted so query `i` sees keys up to its own position. The same function handles a full pass, a single decode token and a prefill chunk.
- **Greedy decoding.** Prefill runs the prompt in one pass; then each step takes the argmax of the last logits and feeds that one token back. Ties go to the lowest token id. The end-of-sequence token is included in the output, as `transformers` does. The cache is sized to `prompt + max_new_tokens - 1`, since the final token is never fed back.
- **Checking it.** Tests scale the random weights up so each step has a clear winner (near-uniform logits could flip on rounding noise) and compare token for token with `transformers`' `generate(do_sample=False)`. A second check compares against a no-cache loop that reruns the full sequence each step, which is the property the cache must preserve.

## Sampling (`sampling/sampler.py`)

- **Order of the filters.** Temperature divides the logits, top-k keeps the `k` largest, and top-p keeps the smallest set of tokens holding at least `p` of the probability. That is the order `transformers` applies them in, and tests compare the surviving tokens and their logits with its `TemperatureLogitsWarper`, `TopKLogitsWarper` and `TopPLogitsWarper` on random logits, alone and combined.
- **Edge rules.** Top-k keeps every token tied with the k-th, and top-p never drops the most likely token, both as `transformers` does. Temperature 0, or top-k of 1, means greedy: the sampler takes the argmax (lowest id on a tie) without drawing, so it gives exactly `greedy_generate`'s tokens.
- **Seeds.** Every request gets its own `torch.Generator`, seeded from its parameters or, without a seed, from 63 random bits. A request's tokens then depend only on its own seed, which matters once batching puts several requests through one forward pass. Draws run on the CPU in float32, so a seed gives the same tokens whatever device or dtype the model uses.
- **Checking the draw itself.** Besides matching the filters, tests draw 20,000 tokens from a known distribution and require every count to fall within five standard deviations of what it should be, check that a filtered-out token is never drawn, and replay a sampled sequence step by step to confirm each token was allowed by the filters at that step.

## Stopping, repetition penalty and the naive baseline (`generate.py`, `sampling/`, `baselines/naive.py`)

- **Repetition penalty.** Every token already in the prompt or the output has its logit divided by the penalty if positive and multiplied by it if negative, once per token however often it appeared. It runs before temperature and the filters and applies to greedy decoding too, which is what `transformers` does. Tests compare it with `RepetitionPenaltyLogitsProcessor` on random logits and compare greedy generation with a penalty against `transformers`' `generate(repetition_penalty=...)` token for token.
- **Why a request stopped.** `complete` returns the tokens, `finish_reason` (`stop` for the end-of-sequence token, a stop token or a stop string; `length` for `max_tokens` or the model's last position) and which token or string stopped it. The API will pass these straight through.
- **Stop strings.** A stop string is text, and it can span several tokens or end inside one, so after each token the output is decoded and searched. Only the tail can hold a new match, so the search starts just far enough back to catch a string the newest token completed (with a small margin, since decoding more bytes can change the last few characters). On a match the text is cut before the stop string; the token that completed it stays in the token list. Decoding the whole output each step costs more as replies grow; incremental detokenization can replace it once serving shows it matters.
- **Tokenizer.** Tokenization isn't rebuilt: the spec names Hugging Face `tokenizers`. `sluice.tokenizer.Tokenizer` loads `tokenizer.json`, adds the model's special tokens to prompts and leaves them out of output text.
- **Naive baseline.** `NaiveServer` serves requests strictly one at a time in arrival order, each with its own cache. It timestamps every token through `complete`'s `on_token` hook and reports queueing time, time to first token, time between tokens and overall throughput. The clock and sleep are injectable, so tests check the timings exactly with a fake clock. This is what the batching engine is measured against in milestone 8.

## Paged KV cache bookkeeping (`kvcache/blocks.py`)

- **Why pages.** The contiguous cache reserves room for a sequence's longest possible reply before it starts. Most replies stop well short, and the unused room can't be lent to anyone else, so far fewer requests fit than the memory could hold. Paging, as in vLLM, cuts the cache into blocks of 16 token slots and gives a sequence one more block only when its last block fills. A sequence wastes at most 15 slots. A test with 100 sequences of random length up to 2,048 tokens checks the waste stays under one block each and the total is well under what contiguous reservations would take.
- **Allocator.** A free list of block ids, used as a stack so the block freed most recently, whose memory is likeliest to still be in cache, is reused first. Every block has a reference count. Allocation is all or nothing: asking for more blocks than are free raises `OutOfBlocks` and takes none, so the scheduler can preempt a sequence and retry. Freeing a block that isn't in use is an error, which catches double frees.
- **Block tables.** A sequence's table lists its blocks in order. Token `i` lives at slot `blocks[i // 16] * 16 + i % 16`, its row in a cache tensor shaped `[num_blocks * 16, ...]`. `append(n)` takes the blocks it needs and returns the new tokens' slots, or changes nothing if they don't fit.
- **Sharing.** `fork` gives a second sequence a table over the same blocks and adds an owner to each, which is how a shared prompt prefix will avoid being stored twice. A block returns to the free list only when its last owner frees it. Writing into a shared block will need a private copy first; that copy-on-write step comes with prefix caching in milestone 5.
- **Sizing.** `blocks_that_fit` turns a memory budget into a block count using the model's bytes per token for keys and values.
- **Checked under load.** Besides hand-worked cases, a randomized test runs 3,000 operations (new sequences, growth, forks, frees, and appends that are refused for lack of space) and checks after every one that each block's reference count equals the number of tables holding it, that the free list holds exactly the unowned blocks with no repeats, and that every table holds exactly the blocks its length needs. At the end everything is freed and every block is back.
- **Next.** The tensors that hold keys and values by slot, and attention that gathers them through a block table and matches the contiguous cache, are step 9.

## Reading through block tables (`kvcache/paged.py`)

- **One storage tensor for everyone.** Keys and values for all sequences live in `[layers, num_blocks * block_size, kv_heads, head_dim]` tensors. A block is `block_size` consecutive rows, so a slot number from a block table is directly a row index, and writing a pass's new tokens is one indexed assignment per layer.
- **Gather, then attend.** Attention needs a sequence's keys in token order. Viewing the storage as `[num_blocks, block_size, ...]` and indexing it with the block table pulls whole blocks at once, and trimming the last block's unused rows gives exactly the rows the contiguous cache would hold. The existing causal attention then runs unchanged. On a GPU, vLLM's kernel reads blocks inside the attention loop instead of copying them first; on CPU, gathering keeps one attention implementation and makes the equivalence with the contiguous cache easy to test. Batched attention over many sequences is described below.
- **Same interface as the contiguous cache.** `PagedSequence` has `write`, `advance`, `len` and `capacity`, described by a small `KVCache` protocol, so `Llama.forward` doesn't know which layout it has. That is what lets the tests compare logits between the two directly.
- **Slots are taken once per pass.** Layer 0 asks the block manager for the new tokens' slots; the other layers reuse them. If there aren't enough blocks, `OutOfBlocks` is raised before anything is written, so the scheduler can preempt a sequence and retry.
- **Failed passes are undone.** The block table counts tokens as soon as slots are taken, but the sequence's length moves only on `advance`. If a pass dies between the two, the next pass truncates the table back to the real length first, giving back any block taken only for the lost tokens, so a crash in the middle of a forward pass can't leak blocks.

## Batched forward over sequences of different lengths (`model/llama.py`, `model/attention.py`, `kvcache/batch.py`)

- **Pack, don't pad, wherever tokens are independent.** A batch mixes sequences that are prefilling hundreds of tokens with sequences decoding one. Padding them all to the longest would multiply the work. Instead the new tokens of every sequence are laid end to end in one `[total_tokens, hidden]` tensor, as vLLM does. Embedding, the Q/K/V and output projections, the norms and the MLP treat every token on its own, so they run once over the packed tensor with no waste. RoPE takes each token's own position, so packing needs nothing special there either.
- **Only attention sees the sequence boundaries.** It needs each sequence's earlier keys, which live in that sequence's blocks. A batch plan carries, per sequence, the number of new tokens, the total length once they are stored and the block table, padded into one `[batch, max_blocks]` tensor. Attention gathers keys and values through the tables, pads queries to the longest in the batch, and uses one mask for both causality (a query at position p sees keys up to p) and padding (keys past the sequence's length). That keeps it one batched matrix multiply. The padded work is bounded by the longest sequence; a GPU kernel such as FlashAttention's variable-length mode avoids even that, which can come with the benchmark milestone.
- **All or nothing.** Planning a batch takes slots for every sequence's new tokens before any layer runs. If the cache runs out part way, the sequences already given slots are rolled back and `OutOfBlocks` is raised, so the scheduler sees the cache exactly as before and can preempt someone and retry. A refused batch (a sequence twice, a sequence from another cache) is rolled back the same way.
- **New keys are written before attention reads them.** Each layer writes the batch's new keys and values into their slots with one indexed assignment, then attention reads every sequence's full history, new tokens included, through the block tables.
- **What fragmentation means here.** A paged cache has no external fragmentation: a sequence's blocks don't have to be next to each other, so any free block is usable. A test frees every other sequence and fits a long one into the scattered holes. Internal fragmentation is at most one partly filled block per sequence, and a random churn test checks that bound and that no block leaks after every step. Against the contiguous cache, which reserves the length limit for every sequence, the same memory holds many more short requests; that is the gain the scheduler in milestone 4 turns into throughput.
