## Why

M1 proved the per-layer producer and structural gate on a dense Qwen2.5-1.5B, but ds4's next TPU target is the public Qwen3.6-35B-A3B hybrid MoE (`model_type=qwen3_5_moe`): 40 layers with a 3:1 linear/full-attention pattern, 256 routed experts (top-8), a shared expert, MRoPE, MTP weights, and native 256K context. The M1 adapter is wired to the generic dense `LlmConverter` path and does not construct `Qwen3_5Converter`, does not understand linear-attention state nets or per-layer `block_kv`, and its dense memory/net-plan assumptions are wrong for MoE. Without this change the project cannot produce or validate a 35B bmodel at 8K/32K/256K with history KV.

## What Changes

- Add a Qwen3.5/3.6 MoE adapter route that selects upstream `llm.Qwen3_5Converter.Qwen3_5Converter` for `model_type=qwen3_5_moe` (and `qwen3_5`), constructs its full argument surface, and keeps the M1 per-layer barrier. It never calls `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`.
- Extend model-info parsing and the planner for hybrid MoE configs: nested `text_config`, missing dense `intermediate_size` (use `shared_expert_intermediate_size`), `num_experts`/`num_experts_per_tok`/`moe_intermediate_size`/shared expert size, `layer_types`, linear-attention dimensions, `mtp_num_hidden_layers`, `partial_rotary_factor`, MRoPE sections, and top-level `model_type`.
- Implement the compiler-accurate Qwen3.6 net set by layer type. Full-attention layers (10): `block_{i}`, `block_kv_{i}` when history KV is on, `block_cache_{i}`. Linear-attention layers (30): `block_{i}` (with `conv_states` when history KV is on) and `block_cache_{i}` (conv/recurrent state), with **no** `block_kv_{i}`. Prefill uses `chunk`; decode uses length 1 with KV capacity `ctx`; full-attention prefill uses the upstream small static causal mask instead of an `attention_mask` input; `position_ids` is the MRoPE `[3, ...]` tensor; decode uses the runtime `[1,1,1,ctx+1]` mask.
- Add a Qwen3.6 target policy for chip `cv84x6` (4-core, the only publicly published 35B target), source-driven mixed quantization (GPTQ/AutoRound int4 group 128 for the routed experts; block linears compiled w4bf16; embedding/lm_head bf16), history KV on, bounded `workers=1`, and per-layer streaming. `bm1684x` remains the M1 dense target; a 35B `bm1684x` build is not claimed and is budget-checked before compile.
- Prefer a pre-quantized source of the exact finetune (`Sociopacific/...-GPTQ-Int4`, ~22.7 GB) over the 72 GB BF16 checkpoint. Record the source quantization, group size, symmetric flag, and mixed-precision layers in the manifest. AutoRound and exact-finetune GGUF Q4_K_M are explicit fallbacks; the BF16 source is last.
- Add a staged acceptance matrix: 8K first, then 32K, then 256K. Each stage is a separate output directory and has a host-memory/disk/device-memory budget, a bounded compile attempt, and a stop/report path. A stage that cannot be compiled or stored is recorded as `not_attempted`/`failed` with the reason and is never claimed as produced.
- Add a reference/quality policy for the public Qwen3.6 bmodel. The public 35B bmodels are `cv84x6` only and are base-model builds at 2048 and 131072 contexts; no bm1684x 35B or 256K reference exists. Structural comparison is therefore **architecture parity** when the reference context differs (net set, layer types, hidden/KV/head dims, dtypes, head mode), with capacity mismatch recorded, not a failure. Exact capacity remains enforced when a same-context reference is supplied. Token smoke uses an existing Sophgo runtime only; KLD is only possible if the runtime exposes full logits, so it is optional and honestly skipped otherwise.
- Synthesize an architecture-aware compact tokenizer GGUF for `qwen35moe` (Qwen3.6 metadata, MoE expert fields, tokenizer, chat template), still metadata-only (`n_tensors=0`). Record the expected ds4 rejection and keep the `config/` fallback; a ds4 metadata-only mode remains a follow-up.
- Defer MTP. Upstream v1 rejects `--mtp` together with `--use_history_kv`, and M2 requires history KV. The MTP head is recorded as declared/deferred (with `weights_present` from the source index), not silently dropped.

## Capabilities

### New Capabilities

None. The work extends the existing `bmodel-tools` contract.

### Modified Capabilities

- `bmodel-tools`: conversion gains a Qwen3.5/3.6 MoE route, hybrid linear/full layer-aware net planning and scheduling, history-KV state nets, source-driven mixed int4 quantization, a staged 8K/32K/256K acceptance matrix with explicit skip/stop reporting, architecture-scoped reference comparison, architecture-aware compact tokenizer metadata, and an explicit MTP deferral.

## Impact

- Affects `bmodel-tools/` only: model-info/planning (`info.py`), policy/defaults, memory estimates, the compiler adapter/recipe/deploy builders, conversion orchestration, comparison, manifest, GGUF writer, tests, and docs. The public CLI keeps exactly three modes; no new mode is added.
- Adds chip `cv84x6` (4-core) as a supported target for the 35B route while keeping `bm1684x` for M1. The 35B route requires Python 3.10 plus `tpu_mlir==1.31`; host `--info`/`--download` stay compiler-free.
- Adds source/reference downloads of 20–23 GB and bmodel artifacts of roughly 20–22 GB per context. The design defines the disk, host-memory, device-memory, and time budgets and a stop/report path; no weight redistribution is added.
- `ds4.c`, `tpu/`, and `reference/` remain unchanged. The compact GGUF is metadata-only and is not a weight source; ds4 runtime weight support is not claimed.
- Non-goals: Qwen4-specific HC/PLE/QSA (M3), HF publication (M4), vision, TP/PP, SSD streaming, MTP execution, and ds4 runtime execution.
