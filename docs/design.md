# Sluice design notes

Plain-language reasons for the main decisions. Each entry is updated in the same commit as the change it explains.

## Which model

The target is HuggingFaceTB/SmolLM2-360M-Instruct: Apache 2.0, well under 1B parameters, and a plain Llama architecture (RMSNorm, rotary embeddings, grouped-query attention, gated SiLU MLP, no attention biases). Small enough that the forward pass and tests run on a CPU. The code reads every size from the model's own `config.json` rather than hard-coding them, so another Llama-style model of similar size should load unchanged. Tests use tiny random configs so CI never downloads weights.

## Config parsing (`model/config.py`)

**Fail early on what we can't run.** Rope scaling, other architectures, and head counts where the query heads don't split evenly across key/value heads all raise `ConfigError` at load time. A silently wrong forward pass is much harder to debug than a refusal.

**Frozen dataclass.** The config is shared by every layer, the cache and the scheduler. Making it immutable means nothing can change a size halfway through a run.

**KV bytes per token lives on the config.** The block manager needs it to decide how many 16-token blocks fit in memory. It is 2 (keys and values) × layers × KV heads × head size × bytes per number. Grouped-query attention is why this is small: only the KV heads are cached, not every query head.
