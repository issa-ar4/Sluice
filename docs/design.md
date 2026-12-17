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
