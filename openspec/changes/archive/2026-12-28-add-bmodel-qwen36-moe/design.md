## Context

M1 delivered a real, reproducible per-layer producer for `Qwen/Qwen2.5-1.5B-Instruct` on `bm1684x` and a structural gate against a public reference. The M1 adapter deliberately wraps the generic dense `llm.LlmConverter.LlmConverter`, calls individual `gen_*` methods, and owns the deploy runner. That design is correct for dense Qwen2 but incomplete for the next target.

The M2 target is `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled`, a finetune of `Qwen/Qwen3.6-35B-A3B`. Its resolved config is:

| Field | Value |
|---|---|
| architecture / model type | `Qwen3_5MoeForConditionalGeneration` / `qwen3_5_moe` |
| layers | 40 |
| hidden size | 2048 |
| attention heads | 16 |
| KV heads | 2 |
| head dim | 256 |
| routed experts | 256, top-8 |
| MoE intermediate | 512 |
| shared-expert intermediate | 512 |
| linear attention | 16 key heads, 32 value heads, key/value head dim 128, conv kernel 4 |
| layer pattern | linear, linear, linear, full, repeated (30 linear / 10 full) |
| vocabulary | 248320 |
| max positions | 262144 |
| RoPE | theta 10000000, MRoPE sections [11,11,10], partial rotary 0.25 |
| MTP | 1 layer (`mtp_num_hidden_layers=1`) |
| tied embeddings | false |
| BF16 checkpoint | ~72 GB total file size (HF index/metadata); ~59.5 GB of tensor payload is a reasonable lower estimate |

Upstream `llm_convert.py` dispatches both `qwen3_5` and `qwen3_5_moe` to `llm.Qwen3_5Converter.Qwen3_5Converter`. That converter already implements linear attention (gated delta rule), full attention (gated q, q/k norm, MRoPE), MoE and shared experts, MTP, the small prefill mask, `max_input_length`, `chunk_length`, history KV, dynamic compilation, and per-layer gen/compile methods. It is the correct graph owner. The M1 adapter must be extended to construct it and to plan/compile the hybrid net set; it must not fall back to `gen_all_mlir()`/`compile_all()`.

Key upstream facts that drive the design (verified in the cached upstream sources):

- `Qwen3_5Converter.use_small_mask()` always returns true. Full-attention prefill/history-prefill therefore have **no `attention_mask` input**; they reference an `attention_mask.weight` of `MASK_SIZE x MASK_SIZE`, where `MASK_SIZE = npu_num * 8`. For `cv84x6`, `npu_num=16` and `MASK_SIZE=128`; for `bm1684x`, `npu_num=64` and `MASK_SIZE=512`.
- `position_shape` for batch 1 is `[3, max_input_length]`; per-net prefill is `[3, chunk]` and decode is `[3, 1]` (MRoPE axes, no leading batch dimension).
- Full-attention `block_{i}` outputs new K/V of `[1, chunk, 2, 256]`, not `[1, ctx+chunk, ...]`; `block_kv_{i}` also returns only the new chunk K/V. The runtime concatenates into the history buffers.
- Full-attention `block_kv_{i}` exists only for full-attention layers. Linear-attention prefill uses `block_{i}` with a `conv_states` input when history KV is on, and returns `output_states` plus `conv_state`; there is no `block_kv_{i}` for linear layers. `compile_block_kv()` is a no-op for linear layers.
- Full-attention `block_cache_{i}` inputs are `input_states`, `position_ids`, `attention_mask [1,1,1,ctx+1]`, `history_k [1,ctx,2,256]`, `history_v`; outputs are `output_states` and new K/V `[1,1,2,256]`.
- Linear-attention `block_cache_{i}` inputs are `input_states [1,1,2048]`, `conv_state [1,8192,4]`, `recurrent_state [1,32,128,128]`; outputs are `output_states` and `conv_state`, with `--same_addr 0:0,1:1` and `io_alone`. The recurrent state is updated in place.
- `LlmLoad.read()` upcasts bf16/fp16 to float32. MoE expert concatenation then holds per-expert arrays and a concatenated/transposed copy, so a BF16 per-layer source is substantially heavier than a pre-quantized source.
- Upstream v1 `--mtp` rejects `--use_history_kv`, `--do_sample`, `--chunk_length`, `--batch > 1`, and `--num_device > 1`. M2 requires history KV, so MTP cannot be combined with the M2 history-KV matrix.

The public Qwen3.6 references available at design time are `cv84x6` 4-core builds from the Sophgo demo tree: a 2048-context history build and a 131072-context history build. There is no bm1684x 35B build and no 256K build. Both public builds are base-model builds (`Qwen/Qwen3.6-35B-A3B`), not the Hesamation finetune; the architecture is identical, the weights are not.

Constraints:

- Only `bmodel-tools/` and OpenSpec artifacts change. `ds4.c`, `tpu/`, and `reference/` are read-only for this milestone.
- Host `--info`/`--download` stay Python 3.11+ and compiler-free. Conversion stays Python 3.10 plus `tpu_mlir==1.31`.
- No user-authored JSON plan; `manifest.json` and `comparison.json` are outputs.
- The public CLI keeps exactly three modes.
- The tool must not download weights or probe hardware at image-build time.
- No home-grown bmodel execution/session runtime.

## Goals / Non-Goals

**Goals:**

- Convert the pinned Qwen3.6-35B-A3B finetune on `cv84x6` (4 cores) at 8K, then 32K, then 256K, with history KV enabled.
- Use a pre-quantized source of the exact finetune by default, reducing download/disk/host memory versus the 72 GB BF16 checkpoint.
- Plan and compile the hybrid net set correctly: 40 `block`, 40 `block_cache`, and exactly 10 `block_kv` (full-attention only), with the small mask and MRoPE positions.
- Keep per-layer streaming, `workers=1`, bounded host/disk/device memory, and a two-level combine to keep disk peak below the M2 budget.
- Produce `model.bmodel`, compact `tokenizer.gguf`, real `manifest.json`, `config/`, `state.json`, and `comparison.json` per completed context.
- Treat the public `cv84x6` bmodels as an architecture-scoped structural reference when the context differs, and record the scope honestly.
- Run token smoke only through an existing runtime; record KLD as skipped when no logits path exists.
- Record source quantization, MoE/hybrid dimensions, stage outcomes, MTP deferral, and ds4 rejection in machine-readable form.

**Non-Goals:**

- MTP compilation/execution with history KV. Upstream v1 rejects the combination; defer it.
- Qwen4-specific HC/PLE/QSA (M3), HF publication (M4), vision, TP/PP, SSD streaming, and ds4 runtime execution.
- A bm1684x 35B build. The device budget cannot hold the int4 weights plus the requested KV; a request is budget-checked and rejected before compile.
- A home-grown bmodel execution/session, a home-grown KLD harness, or a full-logits runtime.
- Exact structural parity against a different-context or base-model reference.
- Silent substitution of the base model, a different quantization, or the BF16 checkpoint for the pinned finetune.

## Decisions

### D1. A family-selecting adapter around `Qwen3_5Converter`

Extend `compiler/adapter.py` so `initialize()` selects the converter by the resolved model type:

| Resolved model type | Upstream class | Notes |
|---|---|---|
| `qwen2`, `qwen3`, `llama`, `minicpm`, `qwen2_moe` | `llm.LlmConverter.LlmConverter` | M1 dense path |
| `qwen3_5`, `qwen3_5_moe` | `llm.Qwen3_5Converter.Qwen3_5Converter` | M2 hybrid path |

The adapter SHALL probe the selected class and the methods it uses (`gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `use_small_mask`, `llm_config.layer_types`) and fail with a typed `CompilerAdapterError` naming the missing surface. It continues to import only `tpu_mlir` and `llm.*` inside the compiler subpackage.

Source-handle selection is separate from converter selection:

| Source | Handle / config | Notes |
|---|---|---|
| HF safetensors directory | `llm.ModelHandle.SafetensorsModelHandle` + `transformers`/`llm.transformers_compat.load_auto_config` | Primary GPTQ/AutoRound/BF16 path |
| Local `.gguf` | `llm.ModelHandle.GGUFModelHandle` + `llm.ModelHandle.create_gguf_config` | GGUF fallback; `llm_only=True`, no mmproj; architecture maps `qwen35moe` -> `qwen3_5_moe` |

For a GGUF VLM source the adapter sets `llm_only=True` and does not load an mmproj; text-only conversion is the M2 scope. If the installed wheel cannot create a Qwen3.6 GGUF config or handle, the adapter fails with a typed error and the operator uses the HF pre-quantized fallback.

`build_args()` gains the full Qwen3.5 surface. For the 35B target:

```text
model_path        <source dir>
seq_length        ctx
max_input_length  chunk
chunk_length      0            # one decode net per layer, no decode chunk variants
quantize          w4bf16       # upstream resolves from the source config
q_group_size      source group size (128 for the GPTQ source)
chip              cv84x6
num_core          0            # upstream resolves 4
num_device        1
batch             1
symmetric         source symmetry (true for the GPTQ source)
use_history_kv    true
dynamic           true         # history KV + chunk < ctx
do_sample         false        # start modern top-k; switch only on reference evidence
mtp               false        # deferred; also incompatible with history KV upstream
mtp_draft_len     1
mtp_vocab_size    0
llm_only          true         # skip the vision tower for text-only work
max_pixels        768*768      # multiple of 32*32; unused when llm_only
max_shape         [768,768]
embedding_disk    false
debug             false
gen_test_input    false
only_mlir         false
again             false
```

`dynamic=true` matches upstream `llm_convert.py`, which forces dynamic when history KV is enabled. `chunk_length=0` is a deliberate M2 choice: the public model name says `_history_dynamic` but does not prove decode chunking. If reference inspection shows `block_cache_{i}_{stage}` nets, the recipe may switch to `chunk_length=ctx//4` as an evidence-based fallback; the default matrix uses one decode net per layer.

`ConverterAdapter.generate_top()` calls `gen_embedding_lmhead_mlir()` and, when the reference requires legacy full logits, `gen_sample_head_mlir()`. `generate_layer(i)` calls `gen_block_mlir(i)` once and returns the nets for that layer type:

```text
full_attention:  block_i, block_kv_i (if history), block_cache_i
linear_attention: block_i, block_cache_i
```

`cleanup_npz()` deletes every `*.npz` after the layer's per-layer combine, then `gc.collect()`.

Alternatives considered:

- **Run `llm_convert.py` as a black box.** Rejected: it owns `--use_history_kv` chunk defaults, all-layer materialization, GNU `parallel`, and full-context test-input behavior. The adapter must own scheduling and budgets.
- **Subclass `LlmConverter` and override `compile_all`.** Rejected: the Qwen3.5 graph methods are on `Qwen3_5Converter`; subclassing the generic class would inherit dense `_gen_block_mlir_impl` and dense `mlp` paths.
- **Use the generic `LlmConverter` for Qwen3.5.** Rejected: it has no linear-attention state ops, MRoPE, gated q, or MoE expert packing.

### D2. Hybrid net plan and compiler-accurate shapes

Extend `ModelInfo` and `info.build_net_plan()` rather than creating a second planner. Add optional fields:

- `moe: {num_experts, num_experts_per_tok, moe_intermediate_size, shared_expert_intermediate_size}`
- `layer_types: tuple[str, ...]`
- `linear_attention: {num_key_heads, num_value_heads, key_head_dim, value_head_dim, conv_kernel_dim}`
- `mtp_num_hidden_layers`
- `partial_rotary_factor`, `mrope_section`
- `tie_word_embeddings`

Config parsing changes:

- `_normalized_config_mapping()` merges nested `text_config` but preserves the **top-level** `model_type` and `architectures`.
- If `intermediate_size` is absent, use `shared_expert_intermediate_size` (the upstream converter does this in `init_config`).
- Parse `rope_parameters.rope_theta`, `mrope_section`, `partial_rotary_factor`, and `layer_types`; if `layer_types` is absent, derive it from `full_attention_interval` (full every 4th layer).
- Do not infer MoE from `intermediate_size`; use `num_experts`/`moe_intermediate_size` explicitly.

Net plan for `ctx`, `chunk`, history on:

| Net | Role | Stage | Inputs | Outputs |
|---|---|---|---|---|
| `embedding` | prefill_embedding | prefill | `input_ids [1,chunk] int32` | `embedding [1,chunk,2048] bf16` |
| `embedding_cache` | decode_embedding | decode | `input_ids [1,1] int32` | `embedding_cache [1,1,2048] bf16` |
| `block_i` full | prefill_block | prefill | `input_states [1,chunk,2048]`, `position_ids [3,chunk]` | `output_states [1,chunk,2048]`, `k_cache [1,chunk,2,256]`, `v_cache [1,chunk,2,256]`; small mask weight |
| `block_kv_i` full | prefill_history_block | prefill | `input_states`, `position_ids [3,chunk]`, `history_k [1,ctx,2,256]`, `history_v` | `output_states [1,chunk,2048]`, new K/V `[1,chunk,2,256]`; small mask weight |
| `block_cache_i` full | decode_block | decode | `input_states [1,1,2048]`, `position_ids [3,1]`, `attention_mask [1,1,1,ctx+1]`, `history_k/v [1,ctx,2,256]` | `output_states [1,1,2048]`, new K/V `[1,1,2,256]` |
| `block_i` linear | prefill_block | prefill | `input_states [1,chunk,2048]`, `recurrent_states [1,32,128,128]`, `conv_states [1,8192,4]` when history | `output_states [1,chunk,2048]`, `conv_state [1,8192,4]` |
| `block_cache_i` linear | decode_block | decode | `input_states [1,1,2048]`, `conv_state [1,8192,4]`, `recurrent_state [1,32,128,128]` | `output_states [1,1,2048]`, `conv_state [1,8192,4]` |
| `lm_head` | lm_head | output | `hidden_states [1,2048]` | `token_id [1,1] int32` (modern top-k default) |

`NetSpec` gains an optional `weights` tuple for compiler-side weight operands such as `attention_mask.weight`; it is additive to the plan/manifest schema. The full/linear layer split is recorded in `ModelInfo.layer_types` and in the manifest.

The net count with history on is 93: 2 top + 1 lm_head + 40 block + 40 block_cache + 10 block_kv. If the reference requires legacy full logits, add `lm_head` full logits plus `greedy_head`/`sample_head`; the comparison normalizes by semantics.

The context-dependent shapes are:

| Tensor | 8K | 32K | 256K |
|---|---|---|---|
| full `block_kv` `history_k/v` input | `[1,8192,2,256]` | `[1,32768,2,256]` | `[1,262144,2,256]` |
| full `block_cache` `attention_mask` | `[1,1,1,8193]` | `[1,1,1,32769]` | `[1,1,1,262145]` |
| full `block_cache` `history_k/v` input | `[1,8192,2,256]` | `[1,32768,2,256]` | `[1,262144,2,256]` |
| full prefill/`block_kv` new K/V output | `[1,2048,2,256]` | `[1,2048,2,256]` | `[1,2048,2,256]` |
| full decode new K/V output | `[1,1,2,256]` | `[1,1,2,256]` | `[1,1,2,256]` |
| linear state shapes | `[1,32,128,128]`, `[1,8192,4]` | same | same |
| prefill `input_states` / decode `input_states` | `[1,2048,2048]` / `[1,1,2048]` | same | same |

Only the full-attention history/mask tensors and the KV accounting change with `ctx`; the chunked prefill and linear state shapes do not.

### D3. Source choice: pre-quantized exact finetune, GPTQ first

The BF16 checkpoint is ~72 GB on disk and `LlmLoad.read()` upcasts one layer's bf16 experts to float32 before concatenation. That is unnecessary and hostile to a 3-stage matrix. The tool therefore prefers a pre-quantized source of the exact finetune:

| Priority | Source | Size | Why |
|---|---|---|---|
| 1 | `Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4` | ~22.7 GB, 6 shards | Exact finetune; GPTQ is read natively by `Qwen3_5Converter._set_moe_expert_weights`; group 128, symmetric; source attention/shared-expert/embedding/lm_head are dynamic (BF16) |
| 2 | `LeaderboardModel1/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-AutoRound-W4A16-RTN` | ~20.9 GB, 5 shards | Exact finetune; AutoRound is upstream-supported; fallback if GPTQ packing is rejected |
| 3 | `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GGUF` (`Q4_K_M`) | ~21.2 GB | Exact finetune; GGUF `qwen35moe` path; different quantization lineage |
| 4 | `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled` BF16 | ~72 GB | Last resort; requires explicit override and a disk/RAM budget check |

The source quantization config drives `q_group_size`, `quant_bits`, `symmetric`, and unquantized/dynamic layers. For the GPTQ source the **source** is mixed: int4 group-128 symmetric routed experts, with BF16 attention/linear/shared-expert/embedding/lm_head tensors. The compiled **block** nets use `w4bf16` group 128 for their linears, while the separate `embedding`/`embedding_cache`/`lm_head` nets stay bf16; the routed experts are loaded from the source quantization rather than re-quantized from BF16. The tool MUST NOT hard-code group 64 or claim a uniform group-64 recipe. AWQ (`quant_method=awq`, gemm) is supported by the pinned wheel, but no exact-finetune AWQ source was identified at design time; an operator may pass one explicitly, otherwise it is not in the default order.

`init_quantization` in the pinned wheel sets `conv.quantize`/`conv.q_group_size`/`conv.quant_bits` from the config, but does not set `conv.symmetric` from `quantization_config["sym"]`. The adapter/recipe must pass the source symmetry through to `--q_symmetric` for block deploys. If the installed wheel's GPTQ MoE packing rejects the source layout, the adapter fails with a typed error and the operator selects the AutoRound or GGUF fallback explicitly; it never silently re-quantizes the BF16 model.

The manifest records `source.kind`, repo id, revision, `source.quantization` (`method`, `bits`, `group_size`, `symmetric`, `dynamic_patterns`), and shard hashes/sizes.

### D4. Per-layer scheduling, two-level combine, and memory budget

The pipeline remains a per-layer barrier:

```text
resolve source + policy + stage
  -> probe compiler + stage preflight (RAM/disk/device/output estimate)
  -> resolve reference and inspect it (or record none)
  -> write tokenizer.gguf + config/
  -> instantiate Qwen3_5Converter
  -> generate + compile top nets (embedding, embedding_cache, lm_head)
  -> combine top nets -> top.bmodel; delete top per-net files
  -> for layer i in 0..39:
       gen_block_mlir(i)
       compile block_i (+ block_kv_i if full/history) + block_cache_i
       combine this layer's nets -> layer_i.bmodel (if model_tool accepts)
       verify layer_i.bmodel; delete per-net bmodels and npz; gc.collect()
  -> combine top.bmodel + layer_*.bmodel -> model.bmodel (atomic)
  -> inspect model.bmodel -> manifest -> structural compare -> optional token smoke
```

The two-level combine is required for disk: without it, the 35B per-net sum is roughly 3 variants x 40 layers x ~0.5 GB ≈ 45–60 GB per context before the final combine. With a per-layer combine, the peak is roughly one layer's variants plus the combined layer (~1–2 GB), the source (~23 GB), and the growing final (~21 GB). The final combine itself needs roughly the sum of the input layer bmodels plus the output, so the last stage peaks at roughly twice the final artifact size; if the free disk cannot hold inputs plus output, the stage must stop or a previous artifact must be removed with explicit operator approval. If `model_tool --combine` does not accept an already-combined input, the tool falls back to the M1 one-shot combine and records that the 256K stage may be skipped for disk; it never deletes a per-net bmodel before the final combine in that mode.

Memory budget table (per stage, pre-quantized GPTQ source; bf16 source peaks are roughly 3–4x for the expert layer):

| Item | 8K | 32K | 256K |
|---|---|---|---|
| int4 routed experts, all layers | ~16.1 GB on disk | same | same |
| non-expert bf16 weights | ~5–6 GB | same | same |
| combined bmodel | ~20–22 GB | ~20–22 GB | ~20–22 GB |
| full-attention KV (10 layers, 2048 B/token/layer) | 160 MiB | 640 MiB | 5 GiB |
| linear state (30 layers, recurrent + conv) | ~64 MiB | ~64 MiB | ~64 MiB |
| decode mask / workspace | small | small | ~1 MiB mask + workspace |
| estimated device total | ~21 GB | ~21.5 GB | ~26 GB |
| host peak per layer (GPTQ) | ~1.5–3 GB | same | same |
| host peak per layer (BF16) | ~6–9 GB | same | same |
| source on disk | ~23 GB | ~23 GB | ~23 GB |
| artifact + temp on disk | ~25 GB | ~25 GB | ~25 GB |

#### D4a. Bounded-memory final combine

`model_tool --combine` builds the output in a `bmodel::ModelGen` whose reserve
argument is a 32-bit value and whose `binary_` is a `std::vector<uint8_t>`; a
~20 GiB output cannot be preallocated and geometric growth keeps old and new
buffers resident.  The converter therefore exposes `--combine-mode
auto|stock|tree` (default `auto`) and resolves it from the estimated final size,
available RAM, and free disk.  `tree` folds distinct inputs in a balanced tree
under `native/file_backed_malloc.cpp` (an `LD_PRELOAD` shim that maps large
allocations to an unlinked sparse file), preserving inputs by hard link until
the final artifact is inspected.  `stock` keeps the existing incremental fold.
A stock OOM is retried with the tree/shim from preserved inputs; a missing shim
or a failed tree falls back to stock with a warning.  The manifest records the
requested/resolved mode, estimate, `shim_used`, and measured peak RSS.  This is
an implementation detail, not a fourth public CLI mode.

The `cv84x6` 4-core board is the target because it is the only public 35B target; the 64 GB board variant has room for the 256K KV, but the 32 GB variant is tight and the 16 GB bm1684x is not viable at ~21 GB of weights alone. The tool therefore budget-checks bm1684x and rejects the 35B target before compile.

Host controls:

- `torch.set_num_threads(1)`, `LLM_GEN_MLIR_WORKERS=1`, `workers=1`.
- Generate one layer, compile, per-layer combine, delete npz, `gc.collect()`.
- Do not call `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`.
- Do not pass `--gen_test_input`; no full-context test input.

Stage caps are configurable, for example:

| Variable | Meaning |
|---|---|
| `BMODEL_TOOLS_MIN_FREE_DISK_GB` | abort a stage before download/compile |
| `BMODEL_TOOLS_STAGE_TIME_LIMIT_S` | wall-clock cap per stage; a timeout records `failed`/`not_attempted` |
| `BMODEL_TOOLS_MAX_HOST_RSS_GB` | optional preflight cap |
| `BMODEL_TOOLS_STAGE_CTXS` | `8192,32768,262144` matrix override |
| `BMODEL_TOOLS_ALLOW_STAGE_SKIP=1` | allow a later stage to be `not_attempted` without failing the earlier stages |

The 256K stage starts with a single full-attention `block_kv`/`block_cache` compile probe at `ctx=262144`. If the probe exceeds the time/disk cap, the stage is `not_attempted` with the measured reason. The 8K and 32K artifacts and reports remain valid.

### D5. Deploy argv for hybrid layers

Extend the M1 `DeployTask` builder. The fixed prefix remains `model_deploy.py --mlir ... --chip ... --model ... --addr_mode ... --num_core ...`; `--num_core` resolves to 4 for cv84x6.

Quant/validation/address policy:

| Net | Quantize | Flags |
|---|---|---|
| `embedding`, `embedding_cache` | `bf16` | `--quant_input --quant_output --skip_validation` |
| `lm_head` | `bf16` | `--quant_input --skip_validation` |
| `block_i` full/linear | profile quant, profile group, profile symmetry | `--quant_input --quant_output --skip_validation --high_precision --disable_gdma_check`; `--dynamic` when `recipe.dynamic` |
| `block_kv_i` full | same as block | same; only emitted for full layers |
| `block_cache_i` full | same as block | same quant + `--addr_mode io_alone`; no `--dynamic` by default (upstream `compile_block_cache` does not pass it) |
| `block_cache_i` linear | same as block | same + `--addr_mode io_alone` + `--same_addr 0:0,1:1`; no `--dynamic` by default |
| `greedy_head`/`sample_head` | none | `io_alone`; `--dynamic` for sample head |

`--high_precision` is emitted because the pinned `tpu_mlir==1.31` `_deploy_common_flags` always emits it; it is not asserted as a model requirement. `--disable_layer_group` is added only when reference inspection or a per-layer smoke proves it is required. `--dynamic` is on because history KV and `chunk < ctx`. `--gen_test_input` is forbidden by the task constructor. For a legacy full-logits reference, the target switches to `do_sample=true`, full `lm_head`, and greedy/sample heads; the comparison records the mode.

The deploy builder uses `profile.quant_group_size` and `profile.quant_symmetric` rather than hard-coded 64/false. It also carries `--same_addr` only for linear-attention cache nets.

### D6. Structural comparison with explicit scope

Extend `compiler/inspect.py`, `compiler/recipe.py`, and `compare/structural.py` to normalize hybrid nets:

1. Infer layer type from the signature: a `block_cache` with `history_k`/`history_v`/`attention_mask` is full; one with `conv_state`/`recurrent_state` is linear. `block_kv` is full-only.
2. Required inventory: 1 embedding, 1 embedding_cache, 1 lm_head, 40 `block`, 40 primary `block_cache`, and exactly 10 `block_kv` when history is on. Linear layers must not have `block_kv`. Reference-only `block_cache_{i}_{stage}` decode-chunk variants are recorded as `reference_only` and do not fail the target; the recipe may enable `chunk_length=ctx//4` if runtime compatibility or reference evidence requires staged decode.
3. Compare architecture dims: hidden 2048, 16 heads, 2 KV heads, head dim 256, dtype, layer-type pattern, and the linear state shapes. Normalize the MRoPE position tensor by its last two dimensions so a leading batch-1 dimension is accepted. Compare `lm_head` by semantics. A reference-only `vit` (vision tower) is ignored for the LLM-only target and recorded as `reference_only=["vit"]`; the target MUST NOT be failed for omitting vision. Linear-state output naming/order may differ across converter versions; accept `conv_state`/`conv_states` and `recurrent_state`/`recurrent_states` aliases, compare by semantic role (`output_states`, conv state, optional recurrent state), and record name differences as warnings.
4. Capacity policy:
   - Same context: enforce exact KV capacity and state shapes; `capacity_checked=true`.
   - Different context: compare architecture and record `capacity_checked=false`, `reference.scope="architecture"`, and both contexts; capacity differences are warnings, not failures.
5. Reference identity: record the public bmodel URL/path, SHA-256, size, context, and whether it is a base-model build. No reference bmodel means `structural.status="skipped"`; never invent one.
6. Memory comparison is exact-context only. Cross-context memory differences are reported but not gated.
7. Context mismatch is auto-scoped when a reference is supplied and its context differs; the mismatch is recorded, never silent. `--require-exact-reference` is an opt-in hard failure for operators who demand same-context parity.

The public 2048-context and 131072-context history bmodels are the only known references. The 8K/32K targets compare against them architecture-scoped; the 256K target has no reference and records `reference=null` or architecture-scope from the 131072 build.

Known public reference artifacts (download explicitly with `python -m dfss`; never implicit):

| Context | Artifact |
|---|---|
| 2048, history | `open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_history_dynamic_20261217_164000.bmodel` |
| 131072, history | `open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq131072_cv84x6_4core_history_dynamic_20261211_144754.bmodel` |
| 2048, no history | `open@sophgo.com:/sophon-demo/Qwen3_5/qwen3.6-35b-a3b-int4-mixed-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261217_134152.bmodel` |

These are `qwen3.6-35b-a3b` base-model builds, not the Hesamation finetune, and they are `cv84x6` only. No bm1684x 35B and no 256K public build exists at design time.

### D7. Token smoke and KLD boundaries

M1's numeric path accepts an existing command via `BMODEL_TOOLS_NUMERIC_COMMAND` with `{target}`, `{reference}`, `{prompt}`. M2 keeps that boundary:

- If an existing Sophgo runtime/device path is available (for example the public `python_demo/pipeline.py` path), run a fixed short prompt and record the generated token ids/text, the bmodel/reference identities, and the runner's own status. This is token smoke.
- KLD requires logits. The default `lm_head` is modern top-k `token_id`; it exposes no logits. Unless the runtime exposes logits (or the target is compiled with full-logits head and the runner can read them), KLD is recorded as `skipped` with the reason `top-k lm_head exposes no logits` or `no logits path`.
- No device/simulator -> `numeric.status="skipped"` with the exact missing prerequisite. Structural comparison still runs. `--require-numeric` remains an opt-in hard failure.
- If the 35B reference or device is unavailable, a public smaller Qwen3.5 `cv84x6`/`bm1684x` history bmodel plus its matching HF/AutoRound source MAY be used as a **converter-path smoke** for the linear/full attention, history-KV, and small-mask route. It is not a 35B reference and does not validate MoE; the report must say so.
- No home-grown bmodel execution. A CPU/CUDA reference may be used to produce tokens for comparison if an existing runner accepts it; a 35B BF16 reference on CPU is not a requirement and may be too slow.

The M2 acceptance is therefore: structural architecture parity for each completed stage, plus token smoke when a device/runtime exists. KLD is a bonus only with a logits path; it is never claimed from token ids.

### D8. Compact tokenizer GGUF for Qwen3.6

Generalize `synthesize_hf_tokenizer_gguf()` to select metadata by architecture:

- `qwen2` -> existing M1 records.
- `qwen3_5_moe` -> `general.architecture="qwen35moe"`, prefix `qwen35moe.`, tokenizer pre `qwen2` (the Qwen3.6 tokenizer is Qwen2-style), and Qwen3.6 shape/MoE records:
  - `block_count=40`, `embedding_length=2048`, `attention.head_count=16`, `attention.head_count_kv=2`, `attention.key_length=256`, `context_length=ctx`, `vocab_size=248320`, `rope.freq_base=10000000`, `rms_norm_eps=1e-6`.
  - `expert_count=256`, `expert_used_count=8`, `expert_feed_forward_length=512`, `expert_shared_feed_forward_length=512`.
  - linear-attention dimensions, `mtp_num_hidden_layers=1`, and layer-type records when the converter/GGUF convention supports them. Unknown keys are omitted rather than invented.
- `qwen3_5` -> analogous dense Qwen3.5 metadata.

The writer still emits `n_tensors=0` and no payload. The chat template is read from `tokenizer_config.json` first, then from a standalone `chat_template.jinja`/`chat_template.json` when the config does not embed it; a missing template is warned and omitted, never invented. `config/` is copied separately and includes the chat-template file. The ds4 inspect result is recorded; `qwen35moe` is expected to be rejected by the current `config_validate_model()` dispatcher, so the tool sets `ds4_metadata_mode_required=true` and keeps the `config/` fallback. The metadata-only ds4 inspect mode remains a separate follow-up.

### D9. Manifest, stage report, and CLI

Keep `manifest_version: 1`. Add validated optional sections:

```text
model.moe: {num_experts, num_experts_per_tok, moe_intermediate_size, shared_expert_intermediate_size}
model.layer_types: ["linear_attention", ...]
model.linear_attention: {num_key_heads, num_value_heads, key_head_dim, value_head_dim, conv_kernel_dim}
model.mtp: {declared, weights_present, deferred, reason}
quant: {bits, group_size, symmetric, source_method, mixed_precision}
kv: {full_attention_layers, linear_attention_layers, bytes_per_token_per_layer, full_kv_bytes, linear_state_bytes, total_bytes}
stages: {"8192": {status, bmodel_bytes, bmodel_sha256, inspection, comparison, reason}, ...}
reference: {source, scope, target_ctx, reference_ctx, capacity_checked, base_model}
```

`comparison.json` adds `capacity_checked`, `reference_scope`, `reference_ctx`, `target_ctx`, `layer_types`, and `moe` metadata. The stage runner writes a top-level `stages` summary in the parent output directory or a documented `matrix.json` so a reader can see which contexts completed; per-stage manifests remain self-contained.

CLI additions (no new mode):

- `--stages 8192,32768,262144` on conversion; mutually exclusive with `--ctx`.
- `--require-stage 262144` optional hard failure if a requested stage is not complete.
- `--source-quant auto|gptq|autoround|gguf|bf16` optional source preference; `auto` uses the D3 order.
- `--require-exact-reference` optional; when set, a reference-context mismatch is a hard failure. Without it, a supplied different-context reference is architecture-scoped and recorded, because the only public 35B references are 2048/131072-context builds.

The default for the Qwen3.6 target is `--stages 8192` (safe first stage); the M2 acceptance explicitly runs the full matrix. The M1 Qwen2 behavior is unchanged.

### D10. Testing and integration gating

Unit tests (network/device/compiler-free):

- Synthetic `qwen3_5_moe` config fixture with the exact dimensions, nested `text_config`, no dense `intermediate_size`, `layer_types`, linear dims, MTP, and tie false.
- `ModelInfo`/net plan assertions: 93 nets, 10 `block_kv`, linear/full shapes, `position_ids` `[3, ...]`, small mask `128x128` for cv84x6 and `512x512` for bm1684x, decode mask `ctx+1`.
- Adapter selection with fake `LlmConverter` and `Qwen3_5Converter`; arg assertions (`use_history_kv`, `dynamic`, `mtp=False`, `llm_only=True`, group/symmetry); per-layer calls; no `gen_all_mlir`/`compile_all`.
- Deploy argv: `block_kv` only full, linear cache `--same_addr 0:0,1:1`, `io_alone`, group 128/symmetric, no `--gen_test_input`.
- Memory: MoE weights, full KV vs linear state, 8K/32K/256K table, per-worker reduction, bm1684x rejection.
- Source selection: GPTQ primary, AutoRound/GGUF/BF16 fallbacks, unsupported quant error, manifest provenance.
- Tokenizer: `qwen35moe` metadata, MoE keys, vocab 248320, chat template, `n_tensors=0`, no payload.
- Comparison: hybrid normalization, linear/full roles, cross-context architecture scope, same-context exact capacity, missing reference, top-k/legacy head.
- Stage gating: 8K first, 32K after 8K, 256K preflight/not_attempted, no claim for skipped stages.
- MTP deferral: `mtp.declared=true`/`mtp.weights_present` per source index/`mtp.deferred=true`, no MTP nets.

Integration (gated):

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_RUN_INTEGRATION=1` | opt in |
| `BMODEL_TOOLS_SOURCE_DIR` | local exact-finetune source (GPTQ preferred) |
| `BMODEL_TOOLS_REFERENCE_BMODEL` | public cv84x6 2048/131072 history bmodel |
| `BMODEL_TOOLS_STAGE_CTXS` | matrix override |
| `BMODEL_TOOLS_NUMERIC_BACKEND` | `auto`, `bmrt`, `sim`, `none` |
| `BMODEL_TOOLS_NUMERIC_COMMAND` | existing runner command with `{target}`, `{reference}`, `{prompt}` |
| `BMODEL_TOOLS_KEEP_INTERMEDIATES=1` | keep MLIR/npz/logs |
| `HF_HOME` | HF cache |

The integration suite skips with a named reason when Python 3.10, `tpu_mlir==1.31`, the source, the reference, the `cv84x6` target, or a device is absent. It never fakes artifacts or numeric parity. If the full 35B matrix is not feasible, the 8K stage is the minimum acceptance and the later stages are recorded as `not_attempted` with the budget reason.

### D11. Documentation and follow-ups

Update `docs/ARCHITECTURE.md`, `docs/MEMORY.md`, `docs/ARTIFACTS.md`, `docs/ENVIRONMENT.md`, and `README.md` with:

- the Qwen3.6 hybrid route and `cv84x6` target;
- the source priority and exact-finetune warning;
- the 93-net hybrid set and the small-mask/MRoPE signatures;
- the 8K/32K/256K memory table and stage caps;
- the architecture-scoped reference policy and base-model reference caveat;
- the token-smoke/KLD boundary;
- the MTP deferral;
- the ds4 `qwen35moe` rejection and metadata-only follow-up;
- the bm1684x 35B non-goal.

Follow-ups (not in M2): MTP with history KV (upstream limitation), a device KLD harness with logits, a ds4 metadata-only inspect mode, and a bm1684x 35B feasibility study if a smaller/quantized variant and a larger device appear.

## Risks / Trade-offs

- **The GPTQ exact-finetune source may use a packing layout the pinned wheel rejects.** → The adapter probes and fails with a typed error; the operator selects the AutoRound or GGUF fallback explicitly. Test one layer before the full matrix.
- **`model_tool --combine` may not accept a combined per-layer bmodel, or may not deduplicate the shared layer weights.** → Test the two-level combine on a small two-layer fixture and check that the per-layer combined size is close to one layer's weights. If either check fails, fall back to the M1 one-shot combine, record the disk increase, and likely skip 256K.
- **The public reference is base-model and only `cv84x6`; there is no bm1684x or 256K reference.** → Use architecture-scoped comparison with `capacity_checked=false`; record the base-model caveat; never claim exact parity. The 256K stage has no reference and reports that.
- **256K may exceed host disk, compile time, or device memory.** → Stage 8K → 32K → 256K; preflight and single-layer probe; stop and record `not_attempted`/`failed`; do not claim a 256K artifact.
- **The 35B int4 weights are ~20–22 GB, so bm1684x 16 GB cannot hold them.** → The target is `cv84x6` 4-core; a bm1684x request is budget-checked and rejected before compile.
- **BF16 `LlmLoad.read()` upcast and MoE concatenation can peak at 6–9 GB per layer.** → Prefer the pre-quantized source; `workers=1`; one layer at a time; delete npz after the per-layer combine.
- **MTP and history KV are mutually exclusive in upstream v1.** → Defer MTP; record `declared`, `weights_present`, and `deferred`; do not generate MTP/verify nets.
- **Top-k `lm_head` exposes no logits, so KLD is impossible without a logits path.** → Token smoke only; KLD `skipped` with the exact reason; no parity claim.
- **`position_ids` is `[3, ...]`, not `[1, ...]`, and full prefill has no mask input.** → Update the planner/comparison and unit tests; do not reuse M1 dense signatures.
- **Current ds4 rejects `qwen35moe` compact GGUF.** → Record the exact rejection, keep `config/`, set `ds4_metadata_mode_required=true`, and leave the metadata-only inspect mode as a follow-up.
- **No device in the apply environment.** → Structural architecture parity is the hard gate; token/KLD skipped; the change may be accepted with integration skipped only when the mock coverage and the skip are recorded.

## Migration Plan

This is additive to M1. The public CLI keeps three modes. `--ctx` continues to work for a single stage; `--stages` is a new conversion option. The Qwen2 dense target and its tests remain unchanged. The new `cv84x6` chip is additive; `bm1684x` remains the default for Qwen2. The manifest stays v1 with validated optional sections.

Rollback is reverting `bmodel-tools/`; no runtime source depends on the new artifacts. `ds4.c`, `tpu/`, and `reference/` remain untouched. Generated `bmodel-tools/out/` artifacts are gitignored. If the 35B environment is unavailable, implement and unit-test every mockable path, record the missing prerequisite, and skip integration explicitly; do not fake a conversion, bmodel, or numeric result.

## Open Questions

1. Does the installed `tpu_mlir==1.31` `Qwen3_5Converter` accept the exact-finetune GPTQ-Int4 layout (including qzeros/scales and dynamic layers)? A one-layer smoke resolves this before the matrix.
2. Does `model_tool --combine` accept a combined per-layer bmodel as an input, and does it deduplicate the shared weights of `block`/`block_kv`/`block_cache`? If either answer is no, the two-level combine falls back and 256K may be skipped for disk.
3. Which public reference should be primary for 8K/32K: the 2048-context history build for the net-set baseline, or the 131072-context history build for long-context shapes? The design prefers the 131072 build for architecture scope and records both if available.
4. Is a `cv84x6` device or simulator available in the apply environment for token smoke? If not, numeric is skipped and structural architecture parity is the acceptance.
5. Can the 256K stage fit and compile on the available host/device within the caps? The single-layer probe and preflight decide; it is not assumed.
6. Should the 256K artifact be kept if 8K/32K are also kept? The disk budget allows roughly 3 artifacts + source on a 111 GB host, but if free disk is lower the tool records the previous stage and removes it only with explicit operator approval.
