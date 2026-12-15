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
