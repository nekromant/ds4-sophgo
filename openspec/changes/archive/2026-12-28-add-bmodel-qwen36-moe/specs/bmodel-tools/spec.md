## ADDED Requirements

### Requirement: The Qwen3.6-35B-A3B hybrid MoE target is supported

The tool SHALL support a second pinned conversion target, `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled` (`model_type=qwen3_5_moe`), on chip `cv84x6` with 4 cores, quantization `w4bf16`, source-driven int4 group size and symmetry, history KV enabled, `chunk=2048`, `batch=1`, `num_device=1`, and one decode net per layer at KV capacity `ctx`. The resolved dimensions SHALL be 40 layers, hidden size 2048, 16 attention heads, 2 KV heads, head dim 256, 256 routed experts with top-8 routing, MoE intermediate size 512, shared-expert intermediate size 512, vocabulary 248320, max positions 262144, RoPE theta 10000000, partial rotary factor 0.25, and the 3:1 linear/full layer pattern with full attention at layers 3, 7, ..., 39. The target SHALL NOT claim a bm1684x 35B build; a bm1684x request SHALL be budget-checked and rejected before compile when the estimated weights plus KV exceed the device budget. MTP SHALL be recorded as declared/deferred (with `weights_present` when the source index has `mtp.*`) because upstream v1 rejects MTP together with history KV.

#### Scenario: Target policy is resolved deterministically

- **WHEN** conversion is requested for the pinned Qwen3.6 finetune with `--chip cv84x6 --ctx 8192 --chunk 2048`
- **THEN** the resolved policy has 40 layers, 30 linear-attention layers, 10 full-attention layers, hidden size 2048, 16 attention heads, 2 KV heads, head dim 256, 256 experts, top-8 routing, MoE intermediate 512, shared-expert intermediate 512, vocabulary 248320, and history KV enabled
- **AND** history KV is enabled because `ctx` is greater than 4096
- **AND** the 4-core `cv84x6` device is selected and `workers=1`

#### Scenario: The 35B target does not silently use bm1684x

- **WHEN** a user requests the 35B target on `bm1684x`
- **THEN** the memory estimate reports that the int4 weights plus the requested KV state exceed the bm1684x device budget
- **AND** the tool fails before compile with an actionable message naming `cv84x6` or a lower context
- **AND** it does not produce or claim a bm1684x 35B artifact

#### Scenario: MTP is deferred rather than combined with history KV

- **WHEN** the source config declares `mtp_num_hidden_layers >= 1` and history KV is requested
- **THEN** the plan records `mtp.declared=true`, `mtp.weights_present=<source index result>`, and `mtp.deferred=true` with the reason that upstream v1 rejects `--mtp` together with `--use_history_kv`
- **AND** no `mtp_block`, `mtp_block_cache`, `mtp_lm_head`, or `block_verify_i` net is planned or compiled
- **AND** the deferred MTP scope is recorded in the manifest and README

#### Scenario: The target is not confused with the base model

- **WHEN** the target source is the pinned finetune and a public reference was built from the base `Qwen/Qwen3.6-35B-A3B`
- **THEN** the reference record names the base-model difference
- **AND** structural comparison is limited to architecture parity, not weight identity
- **AND** no quality or numeric claim is made from the reference weights

### Requirement: Hybrid MoE model info and net planning are layer-type aware

The tool SHALL parse `qwen3_5_moe` and `qwen3_5` configs, including nested `text_config`, a missing dense `intermediate_size` (falling back to `shared_expert_intermediate_size`), `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`, `layer_types`, `full_attention_interval`, linear-attention head dimensions and convolution width, `mtp_num_hidden_layers`, `partial_rotary_factor`, and MRoPE sections. The top-level `model_type` SHALL remain `qwen3_5_moe` rather than being replaced by the nested text-config model type. The net plan SHALL be generated per layer type: full-attention layers get `block_{i}`, `block_kv_{i}` only when history KV is on, and `block_cache_{i}`; linear-attention layers get `block_{i}` (including `conv_states` when history KV is on) and `block_cache_{i}`, with no `block_kv_{i}`. Prefill SHALL use `chunk`; decode SHALL use length 1 with KV capacity `ctx`. Full-attention prefill and history-prefill SHALL use the upstream small static causal mask weight rather than an `attention_mask` input, and `position_ids` SHALL be the MRoPE `[3, seq]` tensor. The decode full-attention mask SHALL have length `ctx + 1`. The linear-attention state inputs and outputs SHALL use the upstream conv and recurrent shapes.

#### Scenario: MoE config is parsed without a dense intermediate size

- **WHEN** `--info` reads the pinned Qwen3.6 config
- **THEN** it reports `model_type=qwen3_5_moe`, 40 layers, 256 experts, top-8 routing, MoE intermediate 512, shared-expert intermediate 512, 30 linear and 10 full layers, MTP 1 layer, vocabulary 248320, max positions 262144, RoPE theta 10000000, and tied embeddings false
- **AND** it does not fail because the dense `intermediate_size` key is absent

#### Scenario: The net count matches the hybrid layer pattern

- **WHEN** the plan is built for `ctx=8192`, `chunk=2048`, and history KV enabled
- **THEN** it contains one `embedding`, one `embedding_cache`, one `lm_head`, 40 `block_{i}`, 40 `block_cache_{i}`, and exactly 10 `block_kv_{i}` for the full-attention layers
- **AND** it contains no `block_kv_{i}` for the 30 linear-attention layers
- **AND** the total is 93 nets before optional sample heads or MTP

#### Scenario: Full-attention prefill uses the small mask and MRoPE positions

- **WHEN** a full-attention `block_{i}` signature is reported for `cv84x6`
- **THEN** its inputs are `input_states` `[1,chunk,2048]` and `position_ids` `[3,chunk]`
- **AND** it has no `attention_mask` input and instead references the `attention_mask.weight` small mask of `MASK_SIZE x MASK_SIZE`, where `MASK_SIZE = npu_num * 8` (128 for cv84x6, 512 for bm1684x)
- **AND** its outputs are `output_states` `[1,chunk,2048]`, `k_cache` `[1,chunk,2,256]`, and `v_cache` `[1,chunk,2,256]`

#### Scenario: History prefill is emitted only for full-attention layers

- **WHEN** a full-attention `block_kv_{i}` signature is reported for `ctx=8192` and `chunk=2048`
- **THEN** its inputs are `input_states` `[1,chunk,2048]`, `position_ids` `[3,chunk]`, `history_k` `[1,8192,2,256]`, and `history_v` `[1,8192,2,256]`
- **AND** it has no `attention_mask` input
- **AND** its outputs are `output_states` `[1,chunk,2048]`, new `k_cache` `[1,chunk,2,256]`, and new `v_cache` `[1,chunk,2,256]`

#### Scenario: Full-attention decode uses the runtime mask and history KV

- **WHEN** a full-attention `block_cache_{i}` signature is reported for `ctx=8192`
- **THEN** its inputs are `input_states` `[1,1,2048]`, `position_ids` `[3,1]`, `attention_mask` `[1,1,1,8193]`, `history_k` `[1,8192,2,256]`, and `history_v` `[1,8192,2,256]`
- **AND** its outputs are `output_states` `[1,1,2048]`, `k_cache` `[1,1,2,256]`, and `v_cache` `[1,1,2,256]`

#### Scenario: Linear-attention prefill and decode use conv/recurrent state

- **WHEN** a linear-attention `block_{i}` and `block_cache_{i}` signature is reported for `ctx=8192`, `chunk=2048`, and history KV enabled
- **THEN** `block_{i}` inputs are `input_states` `[1,2048,2048]`, `recurrent_states` `[1,32,128,128]`, and `conv_states` `[1,8192,4]`
- **AND** `block_{i}` outputs are `output_states` `[1,2048,2048]` and `conv_state` `[1,8192,4]`
- **AND** `block_cache_{i}` inputs are `input_states` `[1,1,2048]`, `conv_state` `[1,8192,4]`, and `recurrent_state` `[1,32,128,128]`
- **AND** `block_cache_{i}` outputs are `output_states` `[1,1,2048]` and `conv_state` `[1,8192,4]`
- **AND** neither net has `position_ids`, `attention_mask`, `history_k`, `history_v`, `k_cache`, or `v_cache`

### Requirement: Qwen3.6 conversion uses a bounded memory budget and a staged acceptance matrix

The tool SHALL convert the Qwen3.6 target in three staged cases: 8K first, then 32K, then 256K. Each stage SHALL be a separate output directory with its own resume state and structural report. The tool SHALL preflight host RAM, host disk, device memory, and output-size estimates before each stage. It SHALL stream one layer at a time, keep at most one layer's weight npz, use `workers=1`, combine each layer's `block`, optional `block_kv`, and `block_cache` into a per-layer bmodel before advancing when `model_tool --combine` accepts already-combined inputs, and delete temporary weights and per-net files after they are no longer needed. It MUST NOT materialize all 40 layers or a whole-model graph. If a stage cannot be compiled or stored within the recorded budget, the tool SHALL stop that stage, preserve the previous stage, and record `not_attempted` or `failed` with the exact reason. It MUST NOT claim a stage that was skipped or failed.

The planning budgets SHALL include at least: int4 routed-expert weights of roughly 0.38–0.45 GB per layer, per-layer host peak of roughly 2–3 GB for a pre-quantized source and roughly 6–8 GB for a BF16 source, full-attention KV of 2048 bytes per token per layer for 10 layers (about 160 MiB at 8K, 640 MiB at 32K, and 5 GiB at 256K), linear-attention state of about 2.2 MiB per layer (about 66 MiB for 30 layers), a combined bmodel of roughly 20–22 GB per context, and source downloads of about 20–23 GB pre-quantized or about 72 GB BF16.

#### Scenario: 8K is the first required stage

- **WHEN** the matrix starts
- **THEN** the 8K stage is compiled and validated first
- **AND** it produces `model.bmodel`, `tokenizer.gguf`, `manifest.json`, `config/`, `state.json`, and `comparison.json` in its own output directory
- **AND** later stages do not start until the 8K stage has a recorded outcome

#### Scenario: 32K follows only after 8K

- **WHEN** the 8K stage is complete and its budget preflight passes
- **THEN** the 32K stage is compiled with the same net set and `ctx=32768`
- **AND** the stage records its own KV capacity, sizes, and comparison scope

#### Scenario: 256K is attempted only with an explicit budget and stop path

- **WHEN** the 8K and 32K stages are complete
- **THEN** the tool preflights host RAM, disk, device memory, and a single full-attention `block_kv`/`block_cache` compile-time probe before the 256K full matrix
- **AND** if the probe or preflight exceeds the configured time, disk, or memory cap, it stops and records `256K=not_attempted` or `failed` with the measured reason
- **AND** it does not claim a 256K artifact unless the full artifact exists and was inspected

#### Scenario: Host memory is bounded per layer

- **WHEN** a layer is generated and compiled
- **THEN** only that layer's weight npz and per-net intermediates are present
- **AND** the worker count is 1 for the 35B target
- **AND** the tool does not call `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`
- **AND** it does not write a whole-model ONNX graph

#### Scenario: Disk pressure is reported, not hidden

- **WHEN** the free disk is below the estimated source plus artifact plus intermediate requirement
- **THEN** the stage fails before downloading or compiling more data
- **AND** the error names the required and available bytes
- **AND** a previous completed stage is left intact

#### Scenario: A skipped stage is never claimed

- **WHEN** a stage is recorded as `not_attempted` or `failed`
- **THEN** the manifest and README distinguish it from a completed stage
- **AND** no bmodel, hash, or numeric result is fabricated for it

### Requirement: The final combine uses a bounded-memory strategy selected from the host budget

The converter SHALL select the final-combine strategy from `auto`, `stock`, and `tree` (conversion option `--combine-mode`, environment override allowed; `auto` is the default) without adding a fourth public CLI mode.  `auto` SHALL estimate the final size from the top and layer bmodels (or the per-net sizes) and SHALL choose the tree path when the stock `model_tool --combine` path is likely to exceed the available host RAM or disk budget, or when a stock attempt fails with an OOM/signal.  The tree path SHALL fold distinct inputs in a balanced tree and SHALL build or reuse the small file-backed allocator shim from `bmodel-tools/native` (requiring `g++`) to keep the large output buffer pageable; it SHALL preserve inputs until the final artifact is verified and write the final output atomically.  If the shim cannot be built or the tree fold fails, the converter SHALL fall back to the stock path with a clear warning and SHALL record the limitation; it MUST NOT fake success.  The manifest/compile metadata SHALL record the requested and resolved strategy, the estimated size, `shim_used`, and the measured combine peak RSS (when available).

#### Scenario: Auto chooses the bounded-memory path for the 35B final

- **WHEN** the final estimated size is about 21.6 GB and the available host RAM is about 12.8 GB
- **THEN** `--combine-mode auto` resolves to `tree`
- **AND** the combine runs a balanced tree over the top and layer bmodels under the file-backed allocator shim
- **AND** the manifest records `combine_mode=two_level_tree`, `combine_strategy.mode=tree`, and `shim_used=true`

#### Scenario: Explicit stock and tree modes are honored

- **WHEN** the operator passes `--combine-mode stock` or `--combine-mode tree`
- **THEN** that strategy is used instead of the automatic choice
- **AND** the resolved mode and reason are recorded in the compile metadata

#### Scenario: A stock OOM falls back and is recorded

- **WHEN** the stock fold fails with an OOM/signal and the preserved inputs are complete
- **THEN** the converter retries with the tree/shim path
- **AND** it records both the failure and the successful fallback
- **AND** no artifact is claimed if the fallback also fails

#### Scenario: A missing shim does not fake success

- **WHEN** `g++` or the native shim source is unavailable
- **THEN** the converter falls back to the stock path with a warning
- **AND** the manifest records `shim_used=false` and the limitation
- **AND** a subsequent stock OOM is reported as a failure

#### Scenario: The public CLI still has three modes

- **WHEN** the CLI is inspected after this change
- **THEN** the only mutually exclusive modes remain `--info`, `--download`, and conversion
- **AND** `--combine-mode` is a conversion option, rejected for `--info`/`--download`

### Requirement: Qwen3.6 source selection is pre-quantized-first and manifest-recorded

The tool SHALL accept a pre-quantized HF checkpoint for the Qwen3.6 target and SHALL prefer the exact finetune GPTQ-Int4 source over the BF16 checkpoint. The primary source SHALL be `Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4`; the fallback order SHALL be the exact-finetune AutoRound W4A16 source, the exact-finetune GGUF Q4_K_M source, and only then the BF16 safetensors source. The tool SHALL derive the quant group size, bits, symmetry, and unquantized dynamic layers from the source quantization config, not from a hard-coded 64/group-64 assumption. It SHALL record the source kind, repo id, revision, quantization method, bits, group size, symmetry, dynamic-layer patterns, and shard hashes/sizes in the manifest. If the source quantization method or layout is unsupported, the tool SHALL fail with a typed error naming the surface; it MUST NOT silently re-quantize a different checkpoint.

#### Scenario: GPTQ source drives the recipe

- **WHEN** the pinned GPTQ-Int4 source is used
- **THEN** the resolved recipe uses 4-bit group-128 symmetric weights for the block linears (including the pre-quantized routed experts) and bf16 for the embedding and lm_head nets
- **AND** it records that the source is mixed: the GPTQ routed experts are int4, while the source attention, linear, shared-expert, embedding, and lm_head tensors are dynamic/unquantized BF16 before block compilation
- **AND** the manifest records the GPTQ method, group 128, symmetric true, and the source's dynamic patterns
- **AND** the tool does not claim that all linears are group-64 w4bf16

#### Scenario: A pre-quantized source is preferred over BF16

- **WHEN** both a supported pre-quantized source and the BF16 source are available
- **THEN** the tool selects the pre-quantized source by default
- **AND** the BF16 source is used only with an explicit override or when no supported pre-quantized source can be resolved

#### Scenario: An unsupported quantization fails honestly

- **WHEN** the source declares a quantization method or packing layout the installed `tpu_mlir==1.31` converter cannot read
- **THEN** conversion fails with a typed adapter error naming the method and the source
- **AND** it does not fall back to a different checkpoint or silently compile a BF16 bmodel

#### Scenario: The source identity is reproducible

- **WHEN** a manifest is written
- **THEN** it includes the source kind, resolved revision, quantization metadata, and SHA-256 hashes and sizes for every shard actually read
- **AND** the artifact can be reproduced from the recorded source and recipe

### Requirement: The compact Qwen3.6 tokenizer GGUF is architecture-aware and metadata-only

The compact tokenizer GGUF SHALL be synthesized for `qwen3_5_moe` with `general.architecture=qwen35moe`, Qwen3.6 tokenizer records, the chat template when present, and Qwen3.6 shape/MoE metadata including block count, embedding length, attention head counts, key length, context length, vocabulary, RoPE base, RMS norm epsilon, expert count, expert-used count, expert feed-forward length, shared-expert feed-forward length, layer types, linear-attention dimensions, and MTP layer count. It SHALL remain metadata-only with `n_tensors=0` and MUST NOT copy tensor payloads or be used as a weight source. The tool SHALL record the exact `ds4 --inspect --tpu` result and SHALL treat a rejection as a known metadata-only limitation, emit the `config/` fallback, and not claim ds4 runtime weight support.

#### Scenario: Qwen3.6 metadata is emitted

- **WHEN** the writer is given the pinned Qwen3.6 HF directory and `ModelInfo`
- **THEN** the output contains `general.architecture=qwen35moe`, the tokenizer arrays, the chat template when present, and the Qwen3.6 block/attention/MoE/linear/MTP metadata
- **AND** `n_tensors=0` and no tensor payload is present
- **AND** the vocabulary has no id beyond 248320

#### Scenario: ds4 rejection is recorded

- **WHEN** the compact GGUF is presented to `ds4 --inspect --tpu`
- **THEN** the exact stdout/stderr and accepted/rejected state are recorded
- **AND** a rejection is reported as the known metadata-only limitation, with the `config/` fallback
- **AND** the manifest sets `ds4_metadata_mode_required=true`
- **AND** no ds4 runtime weight support is claimed

#### Scenario: The compact artifact is never a weight source

- **WHEN** the compiler, comparison harness, or plan resolves the compact GGUF
- **THEN** it is treated as tokenizer/metadata only
- **AND** it is never passed to the compiler as a weight file

#### Scenario: M2 does not change runtime sources

- **WHEN** M2 implementation is complete
- **THEN** `ds4.c`, `tpu/`, and `reference/` are unchanged
- **AND** no M2 claim depends on ds4 runtime weight support

### Requirement: Qwen3.6 reference comparison is architecture-scoped when contexts differ

The tool SHALL use the public Qwen3.6 `cv84x6` bmodels as the structural reference when they are available, including the 2048-context history build and the 131072-context history build. It SHALL record that these public references are base-model `cv84x6` builds and that no bm1684x 35B or 256K reference exists. When the reference context equals the target `ctx`, the structural gate SHALL enforce exact per-role capacity. When the reference context differs, the gate SHALL compare architecture parity: net names/roles, layer-type pattern, hidden size, attention heads, KV heads, head dim, MoE net shape categories, dtypes, `lm_head` mode, and the required linear/full state signatures; it SHALL record `capacity_checked=false` and the reference/target contexts as a known difference rather than a failure. The tool SHALL NOT invent a reference or claim exact structural parity across different contexts. Token smoke SHALL use an existing Sophgo runtime only. KLD SHALL be attempted only when the runtime exposes logits; with a top-k `lm_head` and no logit path it SHALL be recorded as `skipped` with the exact reason.

#### Scenario: A same-context reference is exact

- **WHEN** the target and reference use the same `ctx`
- **THEN** the structural gate checks exact KV capacity and full/linear state shapes
- **AND** `comparison.json` records `capacity_checked=true`

#### Scenario: Reference-only decode-chunk variants are recorded

- **WHEN** the public history reference contains `block_cache_{i}_{stage}` stage nets and the target has one decode net per layer
- **THEN** the comparison records them as `reference_only` and does not fail the target for omitting staged decode
- **AND** it records whether `chunk_length=0` or `ctx//4` was chosen

#### Scenario: A reference-only vision tower is ignored

- **WHEN** the public reference contains a `vit` net and the target is compiled LLM-only
- **THEN** the comparison records `reference_only=["vit"]` and does not fail the target for omitting vision
- **AND** the report states that vision is a non-goal

#### Scenario: A different-context public reference is architecture-scoped

- **WHEN** the 8K, 32K, or 256K target is compared with the public 2048 or 131072 reference
- **THEN** the gate compares the net set, layer-type pattern, hidden/KV/head dimensions, dtypes, and output-head mode
- **AND** it records the context difference, `capacity_checked=false`, and `reference.scope="architecture"`
- **AND** it does not fail solely because the KV capacity differs
- **AND** it does not claim exact structural parity

#### Scenario: Missing reference is honest

- **WHEN** no public Qwen3.6 reference can be obtained
- **THEN** the structural result is `skipped` with the missing prerequisite
- **AND** the artifact set is still produced
- **AND** no replacement reference is invented

#### Scenario: Token smoke does not become KLD proof

- **WHEN** an existing device runtime can generate tokens but does not expose logits
- **THEN** the numeric result is a token/text smoke check with the fixed prompts and token ids recorded
- **AND** KLD is recorded as `skipped` because the top-k head exposes no logits
- **AND** no numeric parity or KLD claim is made

#### Scenario: A smaller Qwen3.5 smoke is not a 35B reference

- **WHEN** the 35B reference or device is unavailable and a public smaller Qwen3.5 history bmodel is used
- **THEN** the result is recorded as a converter-path smoke for the linear/full attention, history-KV, and small-mask route
- **AND** it is not treated as a 35B structural reference or a MoE quality result

#### Scenario: No device is not a structural skip

- **WHEN** no device or simulator is available
- **THEN** the structural comparison still runs
- **AND** `numeric.status="skipped"` records the exact missing prerequisite
- **AND** `--require-numeric` remains an opt-in hard failure

### Requirement: Qwen3.6 manifest and comparison records expose MoE, hybrid, source, and stage metadata

The manifest v1 SHALL remain backward compatible while adding validated optional sections for the Qwen3.6 target: `model.moe` (expert count, top-k, expert and shared-expert intermediate sizes), `model.layer_types`, `model.linear_attention` (key/value heads, key/value head dims, conv kernel), `model.mtp` (declared, weights present, deferred, and reason), `quant` (bits, group size, symmetry, source method, mixed precision), `kv` (full-attention layer count and bytes, linear-state bytes, total bytes), `stages` (per-context status, sizes, hashes, and skip/failure reason), and `reference` (source, scope, contexts, `capacity_checked`, base/finetune identity). Required M0/M1 sections SHALL remain unchanged, and the manifest SHALL remain output-only.

#### Scenario: MoE dimensions are recorded

- **WHEN** a Qwen3.6 manifest is written
- **THEN** it records 256 experts, top-8 routing, MoE intermediate 512, shared-expert intermediate 512, 30 linear and 10 full layers, and MTP declared/deferred with its weights-present status
- **AND** it records the linear-attention key/value head counts, head dimensions, and convolution kernel width

#### Scenario: Hybrid KV accounting is separated

- **WHEN** a Qwen3.6 manifest is written for `ctx=32768`
- **THEN** the `kv` section reports full-attention KV bytes for 10 layers, linear-attention state bytes for 30 layers, and a total
- **AND** the numbers are consistent with the model-info estimate for the same inputs

#### Scenario: Stage outcomes are machine-readable

- **WHEN** the staged matrix finishes
- **THEN** `stages` records 8K/32K/256K with `complete`, `not_attempted`, or `failed`, plus artifact sizes/hashes and the reason for any non-complete stage
- **AND** no stage is marked complete without its artifacts and inspection result

#### Scenario: Cross-context reference scope is explicit

- **WHEN** the reference context differs from the target
- **THEN** the manifest records `reference.scope="architecture"`, both contexts, and `capacity_checked=false`
- **AND** it records that the public reference is a base-model build if applicable

### Requirement: Qwen3.6 tests are network-free, mockable, and integration-gated

The test suite SHALL cover the Qwen3.6 route without network, device, `tpu_mlir`, or a multi-GB model. Unit tests SHALL use a synthetic `qwen3_5_moe` config fixture, fake upstream `llm.Qwen3_5Converter`/`LlmConverter` modules, fake safetensors quant metadata, captured `model_tool` text, and a mocked subprocess runner. Integration tests SHALL skip with an explicit reason when Python 3.10, `tpu_mlir==1.31`, the source, the reference, the `cv84x6` target, or a device is absent, and SHALL never fake a conversion, bmodel, or numeric result.

#### Scenario: MoE config and net plan are unit-tested

- **WHEN** the unit suite runs on a host without `tpu_mlir`
- **THEN** it parses the synthetic Qwen3.6 config and asserts the MoE/hybrid dimensions, 93-net plan, 10 `block_kv` nets, linear state shapes, small-mask and MRoPE position shapes, and `ctx+1` decode mask
- **AND** it asserts `block_kv` is absent for linear-attention layers

#### Scenario: Adapter selection is unit-tested with fakes

- **WHEN** the fake upstream modules expose both `LlmConverter` and `Qwen3_5Converter`
- **THEN** the adapter selects `Qwen3_5Converter` for `model_type=qwen3_5_moe`
- **AND** it passes `use_history_kv=True`, `dynamic=True`, `mtp=False`, `llm_only=True`, and the resolved source/quant args
- **AND** it calls `gen_block_mlir` per layer and never `gen_all_mlir`, `compile_all`, `execute_tasks`, or `run`

#### Scenario: Deploy argv is unit-tested

- **WHEN** deploy tasks are built for full and linear layers
- **THEN** full-attention `block_kv` tasks exist only for the 10 full layers, linear cache tasks carry the upstream `--same_addr 0:0,1:1`, and `block_cache` uses `io_alone`
- **AND** the block quant args use the source group size and symmetry rather than a hard-coded group 64
- **AND** `--gen_test_input` is never emitted

#### Scenario: Integration prerequisites are explicit

- **WHEN** the integration suite runs without the 35B source, public reference, `cv84x6` target, or device
- **THEN** each integration test is skipped with a reason naming the missing prerequisite
- **AND** no network download or device probe is attempted by the unit suite
- **AND** the skip is recorded in the change and README

## MODIFIED Requirements

### Requirement: The Python 3.10 compiler boundary is enforced honestly

`--info` and `--download` SHALL run on the host Python without `tpu_mlir`. Conversion SHALL require Python 3.10 and `tpu_mlir==1.31`. The compiler adapter SHALL import `tpu_mlir` only inside the compiler subpackage, probe the required upstream classes and binaries, and fail with an actionable message when the interpreter, wheel, class, or binary is absent. The adapter SHALL select the upstream converter for the resolved model family: `llm.LlmConverter.LlmConverter` for the Qwen2 dense target and `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`. The documented first-cut environment SHALL be the `sophgo/tpuc_dev:latest` Docker image, and the compiler environment SHALL install `psutil`, `torch`, and `safetensors` alongside the wheel.

#### Scenario: Info runs without the compiler

- **WHEN** `--info` runs under a host Python that does not have `tpu_mlir` installed
- **THEN** the command succeeds
- **AND** it does not import `tpu_mlir`

#### Scenario: Download runs without the compiler

- **WHEN** `--download` runs under a host Python that does not have `tpu_mlir` installed
- **THEN** the command succeeds
- **AND** it does not import `tpu_mlir`

#### Scenario: Convert fails honestly without the compiler

- **WHEN** `--convert` runs on a Python other than 3.10 or without `tpu_mlir`
- **THEN** the tool exits nonzero with a message naming the Python 3.10 and `tpu_mlir==1.31` requirement
- **AND** it does not attempt a partial or fake conversion

#### Scenario: Ready environment invokes the resolved converter

- **WHEN** `--convert` runs under Python 3.10 with `tpu_mlir==1.31` and the required binaries
- **THEN** the adapter constructs `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe` and `llm.LlmConverter.LlmConverter` for the Qwen2 target
- **AND** it proceeds with per-layer generation and deployment
- **AND** it records the resolved upstream and binary versions

#### Scenario: Missing upstream surface fails precisely

- **WHEN** the installed wheel lacks a required converter class, method, or compiler binary
- **THEN** conversion fails with a typed adapter error naming the missing surface
- **AND** it does not silently fall back to a different graph or an untracked shell command

#### Scenario: Docker is the documented compiler environment

- **WHEN** the user follows the environment documentation
- **THEN** the first-cut compiler environment is `sophgo/tpuc_dev:latest`
- **AND** `psutil` is installed alongside `tpu_mlir` because the upstream shell helper imports it
- **AND** image build performs no model download, compiler run, or hardware probe

### Requirement: Reference comparison is a structural gate with an optional numeric smoke check

The tool SHALL compare the produced bmodel against a reference bmodel structurally and SHALL treat that structural comparison as the hard gate. Structural comparison SHALL use `model_tool --print`/`--info` net inventory, shapes, and memory. When the reference context equals the target context, the gate SHALL enforce exact per-role KV capacity and state shapes. When the reference context differs and the difference is recorded, the gate SHALL enforce architecture parity (net names/roles, layer-type pattern, hidden/KV/head dimensions, dtypes, and output-head mode) and SHALL record `capacity_checked=false`; it MUST NOT fail solely on the expected capacity difference and MUST NOT claim exact parity. If an existing Sophgo device or upstream simulator/`model_runner.py` path is available, the tool MAY run a small fixed-prompt numeric smoke check through that existing path and record its status/metrics; KLD is attempted only when the path exposes logits. The tool SHALL NOT implement a home-grown bmodel execution/session implementation. The tool SHALL write `comparison.json` with structural status and optional numeric status (`pass`, `fail`, `skipped`, or `error`) plus the reason. `--require-numeric` SHALL be an opt-in hard failure when the user explicitly demands numeric proof.

#### Scenario: Structural comparison passes

- **WHEN** the target and reference contain the required embedding, per-layer prefill/decode, and output-head nets with matching hidden, KV-head, head-dim, layer-type, and (when contexts match) KV-capacity dimensions
- **THEN** `comparison.json` records `structural.status = "pass"`
- **AND** conversion may succeed when numeric is `pass` or `skipped`

#### Scenario: Structural mismatch fails

- **WHEN** a required net is missing, a layer count differs, a layer-type pattern differs, a required input/output is absent, or a KV-capacity dimension differs in a same-context comparison
- **THEN** `comparison.json` records `structural.status = "fail"` with the named issues
- **AND** conversion exits nonzero even if the numeric smoke check was skipped

#### Scenario: Cross-context reference is architecture-scoped

- **WHEN** the reference context differs from the target context and the difference is recorded
- **THEN** the gate compares architecture parity and records `capacity_checked=false` and the two contexts
- **AND** a capacity difference alone is a recorded warning, not a failure
- **AND** the report does not claim exact structural parity

#### Scenario: Legacy and modern output heads are normalized

- **WHEN** the reference exposes full logits plus a greedy head while the target exposes a top-k token id, or the reverse
- **THEN** the structural check compares `lm_head` by role and semantics rather than by exact output shape
- **AND** the report records which output-head mode each model uses

#### Scenario: Numeric smoke uses an existing path only

- **WHEN** an existing device or upstream simulator/`model_runner.py` path is available
- **THEN** the tool runs a small fixed-prompt smoke check through that path and records the prompt, token ids, and whatever status/metrics the existing runner exposes
- **AND** KLD is recorded only when the path exposes logits
- **AND** M2 does not add a custom bmodel execution/session implementation

#### Scenario: No numeric backend is reported honestly

- **WHEN** no working device or simulator path is available
- **THEN** `comparison.json` records `numeric.status = "skipped"` and the exact missing prerequisite
- **AND** the artifact set is still produced and structural comparison still runs
- **AND** `--require-numeric` makes the skipped state a conversion failure

#### Scenario: Numeric parity is not claimed without a smoke result

- **WHEN** `comparison.json` has `numeric.status = "skipped"` or `"error"`
- **THEN** the manifest and CLI report structural verification only
- **AND** they do not claim numeric parity or KLD
