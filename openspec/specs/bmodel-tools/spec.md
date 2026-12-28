# bmodel-tools Specification

## Purpose

Define the standalone bmodel-tools source-resolution, model-info, net-plan, manifest, compact tokenizer GGUF, CLI, and Python 3.10 compiler-boundary contract used to produce ds4 TPU artifacts.

## Requirements

### Requirement: The public CLI exposes exactly three modes

`bmodel-tools` SHALL provide exactly three user-facing modes: `--info <source>`, `--download <source>`, and default conversion (`--convert` or a bare `<source>`). The modes SHALL be mutually exclusive. The tool MUST NOT accept a user-authored JSON plan; `manifest.json` is an output only. A separate `bmodel-compare` helper entry point MAY exist for re-running the comparison library, but it SHALL NOT add a fourth mode to `bmodel-tools`.

#### Scenario: Info mode is selected explicitly

- **WHEN** the user runs `bmodel-tools --info <source>`
- **THEN** the tool performs source resolution and model inspection only
- **AND** it does not download weights, invoke the compiler, or write a bmodel

#### Scenario: Download mode is selected explicitly

- **WHEN** the user runs `bmodel-tools --download <source>`
- **THEN** the tool fetches the files required by the selected source and mode into the configured cache
- **AND** it does not compile or write a bmodel

#### Scenario: Bare source defaults to conversion

- **WHEN** the user runs `bmodel-tools <source>` or `bmodel-tools --convert <source>`
- **THEN** the tool selects conversion mode
- **AND** in a ready Python 3.10/`tpu_mlir` environment it proceeds to the real per-layer conversion pipeline
- **AND** when the compiler environment is missing it fails honestly without writing a fake bmodel

#### Scenario: Conflicting modes are rejected

- **WHEN** the user supplies more than one of `--info`, `--download`, and `--convert`
- **THEN** argument parsing fails with a clear diagnostic
- **AND** no network, cache, or output mutation occurs

### Requirement: Sane defaults are resolved deterministically

The tool SHALL apply these defaults unless the user overrides them: chip `bm1684x`, quantization `w4bf16`, `ctx = min(config.max_position_embeddings, 8192)`, `chunk = min(2048, ctx)`, history KV enabled when `ctx > 4096`, compile workers `min(2, cpu_count)`, output directory `./out/<slug>_<quant>_<chip>`, validation disabled, and resume enabled.

#### Scenario: Defaults derive from model config

- **WHEN** `--info` reads a model whose `max_position_embeddings` is 32768
- **THEN** the reported `ctx` is 8192
- **AND** `chunk` is 2048
- **AND** history KV is enabled
- **AND** chip and quantization are `bm1684x` and `w4bf16`

#### Scenario: Short-context model is not upscaled

- **WHEN** a model declares `max_position_embeddings` of 2048
- **THEN** `ctx` is 2048
- **AND** `chunk` is 2048
- **AND** history KV is disabled

#### Scenario: Context below the chunk default clamps the chunk

- **WHEN** a model declares `max_position_embeddings` of 1024
- **THEN** `ctx` is 1024
- **AND** `chunk` is 1024

#### Scenario: Worker count is bounded

- **WHEN** the host reports more than two CPUs
- **THEN** the default compile worker count is 2
- **AND** it is further reduced by the memory-aware scheduler when the estimate exceeds available memory

#### Scenario: Explicit overrides win

- **WHEN** the user supplies explicit values for chip, quantization, context, chunk, workers, output directory, validation, or resume
- **THEN** those values are used instead of the defaults
- **AND** the resolved values are still validated against model and hardware constraints

### Requirement: Sources resolve from HF repo ids, local HF directories, and local GGUF files

The tool SHALL accept an HF repo id, a local HF model directory, or a local GGUF file. For HF repos it SHALL use `huggingface_hub.snapshot_download` with `allow_patterns`, honor `HF_HOME`, and support `--revision`. For a GGUF-in-repo source it SHALL require or infer `--file`. Local paths MUST NOT trigger network access.

#### Scenario: HF repo id resolves config and tokenizer for info

- **WHEN** `--info Qwen/Qwen2.5-1.5B-Instruct` is run
- **THEN** the tool downloads only the config and tokenizer allow-pattern files
- **AND** it does not download safetensors weights

#### Scenario: Download mode prefetches conversion inputs

- **WHEN** `--download Qwen/Qwen2.5-1.5B-Instruct` is run
- **THEN** the tool resolves the conversion allow-pattern set, including safetensors weights and the weight index
- **AND** it populates the HF cache without invoking the compiler or writing a bmodel
- **AND** it records the resolved revision and file hashes for a later conversion

#### Scenario: Conversion reuses or fetches the weight set

- **WHEN** conversion is requested for an HF repo id and the weight files are not already cached
- **THEN** the tool resolves the same conversion allow-pattern set used by `--download`
- **AND** it records the resolved revision and file hashes in the manifest

#### Scenario: Local HF directory is used in place

- **WHEN** the source argument is a directory containing `config.json`
- **THEN** the tool reads configuration and tokenizer files from that directory
- **AND** it performs no network access

#### Scenario: Local GGUF file is used in place

- **WHEN** the source argument is an existing `.gguf` file
- **THEN** the tool reads its metadata directly
- **AND** it performs no network access

#### Scenario: GGUF selection in a repo is explicit

- **WHEN** the source is an HF repo id and `--file` names a `.gguf`
- **THEN** the tool resolves that file within the snapshot
- **AND** `--revision` applies to the same snapshot

#### Scenario: Missing or ambiguous source fails clearly

- **WHEN** a path does not exist, a repo has multiple GGUF files and `--file` is omitted, or `--file` names a missing file
- **THEN** the tool exits nonzero with an actionable message
- **AND** it does not guess a different file

### Requirement: Model info reports dimensions, defaults, net plan, and memory estimate

`--info` SHALL parse HF `config.json` via `transformers` or GGUF metadata directly and print a human-readable summary containing architecture, layer and dimension counts, vocabulary and context limits, resolved defaults, the planned net set with compiler-accurate input/output signatures, and an estimated memory breakdown. It MUST NOT read weight tensors or run conversion. For the first target the plan SHALL report the actual `embedding`, `embedding_cache`, `block_{i}`, `block_cache_{i}`, and `lm_head` signatures, including `position_ids`, `attention_mask`, and K/V outputs, and SHALL state the `lm_head` output mode.

#### Scenario: HF config produces a summary

- **WHEN** `--info` runs on a local HF directory
- **THEN** the output includes architecture, `n_layers`, `hidden_size`, attention head counts, `head_dim`, `intermediate_size`, `vocab_size`, `max_position_embeddings`, and RoPE settings
- **AND** it includes the resolved chip, quantization, `ctx`, `chunk`, history-KV choice, worker count, output path, validation, and resume state

#### Scenario: GGUF metadata produces a summary

- **WHEN** `--info` runs on a `.gguf` file
- **THEN** the output is derived from GGUF key/value metadata rather than an HF config
- **AND** the same dimension and policy fields are reported

#### Scenario: Info does not touch weights

- **WHEN** `--info` runs against a source whose weight files are absent
- **THEN** it still succeeds using config or GGUF metadata alone
- **AND** it does not create an output directory or write a bmodel

#### Scenario: Planned nets are listed with roles

- **WHEN** `--info` reports the net plan
- **THEN** it lists the embedding, embedding-cache, and output-head roles, plus `block_{i}` with role `prefill_block` at `chunk` and `block_cache_{i}` with role `decode_block` at sequence length 1
- **AND** when history KV is enabled it also lists `block_kv_{i}` with role `prefill_history_block` at `chunk`
- **AND** when history KV is disabled it does not list `block_kv_{i}`
- **AND** it identifies which nets use the prefill chunk length and which use decode length 1

#### Scenario: Planned block signatures are compiler-accurate

- **WHEN** `--info` reports `block_{i}` and `block_cache_{i}`
- **THEN** it lists `input_states`, `position_ids`, and `attention_mask` as inputs
- **AND** it lists `output_states` plus new key/value cache outputs
- **AND** `block_cache_{i}` also lists `history_k` and `history_v` inputs with KV capacity `ctx`
- **AND** the decode attention-mask length reflects the upstream `ctx + 1` convention

#### Scenario: Output-head mode is explicit

- **WHEN** `--info` reports `lm_head`
- **THEN** it states whether the net emits a greedy token id or full logits
- **AND** it lists any required or optional greedy/sample head consistently with that mode

#### Scenario: Memory estimate separates prefill and decode

- **WHEN** `--info` estimates memory
- **THEN** it reports weights, KV cache at `ctx`, prefill activation at `chunk`, decode workspace, and a total
- **AND** the prefill estimate scales with `chunk`, not with `ctx`

### Requirement: The conversion plan uses a bounded prefill chunk and per-layer streaming

The M1 conversion SHALL compile prefill nets at `chunk` and decode nets at sequence length 1 with KV capacity `ctx`, process layers with bounded per-layer streaming, cap compile workers, avoid a whole-model ONNX export, and avoid `--gen_test_input` at full context. It SHALL generate one layer's MLIR and weights, compile that layer's prefill and decode nets with at most the configured worker count, record the result, delete temporary weights, and only then advance. It SHALL NOT materialize all layers or a whole-model ONNX graph. The net plan SHALL always include `block_{i}` (`prefill_block`) and `block_cache_{i}` (`decode_block`); it SHALL add `block_kv_{i}` (`prefill_history_block`) at `chunk` only when history KV is enabled. Resume SHALL be on by default and SHALL skip only nets whose recorded recipe and artifact hashes still match.

#### Scenario: Prefill and decode lengths differ

- **WHEN** the plan is reported for a model with `ctx = 8192` and `chunk = 2048`
- **THEN** prefill embedding, `block_{i}`, and (when history KV is on) `block_kv_{i}` use sequence length 2048
- **AND** `embedding_cache` and `block_cache_{i}` use sequence length 1
- **AND** the KV cache is sized for 8192 positions

#### Scenario: History KV adds block_kv nets

- **WHEN** the plan is reported with history KV enabled
- **THEN** every layer has a `block_kv_{i}` net with role `prefill_history_block` at `chunk`
- **AND** `block_{i}` remains present as the no-history prefill net

#### Scenario: History-KV-off keeps only block and block_cache

- **WHEN** the plan is reported with history KV disabled
- **THEN** no `block_kv_{i}` nets are planned
- **AND** `block_{i}` and `block_cache_{i}` are still planned for every layer

#### Scenario: Layer streaming is bounded

- **WHEN** conversion runs for a model with many layers
- **THEN** at most the configured worker count is active
- **AND** layer N+1 generation does not start before layer N's compile tasks finish
- **AND** only one layer's temporary weight npz is present at a time
- **AND** the tool does not materialize all layers or a whole-model ONNX graph at once

#### Scenario: Full-context validation is off by default

- **WHEN** validation is not explicitly requested
- **THEN** no full-context test-input generation or full-context validation is planned
- **AND** `--gen_test_input` is never passed for a full-context prefill block

#### Scenario: Resume skips only valid completed nets

- **WHEN** a previous run left a completed per-net bmodel and matching `state.json` entry
- **THEN** the net is skipped only when its recipe hash and artifact hash still match
- **AND** `--no-resume` rebuilds it
- **AND** a failed net does not invalidate the previously combined `model.bmodel`

### Requirement: Compact tokenizer GGUF is a small, metadata-only artifact

The tool SHALL synthesize a compact tokenizer/metadata GGUF for HF safetensors sources from the resolved HF config and tokenizer files, and SHALL retain the compact copy path for GGUF sources. The synthesized artifact SHALL include vocab, merges, special-token ids and types, the chat template when present, and Qwen2 shape metadata. It SHALL never copy tensor payloads. Because GGUF stores no per-tensor data-length field, the writer MUST either omit the tensor directory (`n_tensors = 0`) or emit zero-element entries whose derived byte count is zero. It MUST NOT emit real-shape tensor entries with a missing payload. The artifact SHALL be metadata-only and MUST NOT be treated as a weight source. M1 MUST NOT modify `ds4.c`, `tpu/`, or `reference/`; any ds4 metadata-only support is a separate follow-up.

#### Scenario: HF tokenizer is synthesized deterministically

- **WHEN** the writer is given an HF directory and `ModelInfo` with `vocab_size = 151936`
- **THEN** the output contains a token string array indexed by token id, with no id beyond `vocab_size`
- **AND** it contains the merges, special-token ids, chat template, and Qwen2 block/attention/RoPE metadata
- **AND** unused ids below `vocab_size` are filled deterministically rather than silently truncated

#### Scenario: HF fixture round-trips

- **WHEN** the unit test builds a synthetic HF tokenizer fixture and runs synthesis
- **THEN** the output parses as GGUF
- **AND** token ids, merges, special-token ids, and chat template match the fixture
- **AND** `n_tensors = 0` or every remaining tensor has zero derived byte count
- **AND** no tensor payload is present
- **AND** the output is small relative to the model

#### Scenario: Out-of-range token id is rejected

- **WHEN** a tokenizer file maps a token to an id greater than or equal to the model vocabulary
- **THEN** synthesis fails with a message naming the file and id
- **AND** it does not write a truncated or misleading GGUF

#### Scenario: Missing chat template is reported

- **WHEN** the tokenizer configuration has no chat template
- **THEN** synthesis still writes the tokenizer and shape metadata
- **AND** it warns that the chat template is absent rather than inventing one

#### Scenario: GGUF source still produces a compact artifact

- **WHEN** the writer is given a GGUF source and an output path
- **THEN** the output contains the source metadata and tokenizer records
- **AND** the tensor directory is either absent with `n_tensors = 0` or contains only zero-element entries
- **AND** no tensor payload is copied

#### Scenario: ds4 inspect result is recorded

- **WHEN** the compact GGUF is presented to `ds4 --inspect --tpu`
- **THEN** the tool records the exact stdout/stderr and whether it was accepted
- **AND** a rejection is recorded as a known metadata-only limitation, not hidden
- **AND** the tool emits the config fallback and does not claim ds4 runtime weight support
- **AND** the metadata-only ds4 inspect mode is written as a separate follow-up proposal, not implemented in M1

#### Scenario: M1 does not change runtime sources

- **WHEN** M1 implementation is complete
- **THEN** `ds4.c`, `tpu/`, and `reference/` are unchanged
- **AND** no M1 claim depends on ds4 runtime weight support

#### Scenario: Compact artifact is never a weight source

- **WHEN** a compact GGUF is written or used by the comparison harness
- **THEN** it is treated as metadata/tokenizer input only
- **AND** it is never used as a weight file for model execution

### Requirement: manifest.json is a versioned machine contract for ds4

The tool SHALL write `manifest.json` as a versioned machine-readable artifact for ds4. It MUST include the tool version, source identity and hashes, model dimensions, resolved policy, quantization recipe, chip, actual net roles and compiler signatures, KV layout, compile metadata, comparison outcome, and produced artifact paths. It MUST NOT be accepted as a user input. Required v1 sections SHALL remain compatible with M0; M1 MAY add validated optional sections for shard provenance, compile details, and comparison.

#### Scenario: Manifest describes a completed conversion

- **WHEN** a manifest is written for a completed conversion
- **THEN** it includes `manifest_version`, tool identity, source kind/id/revision/hashes, model dimensions, resolved policy, quant recipe, chip, net entries, KV layout, and artifact paths
- **AND** every net entry has a name, role, stage, sequence length, and actual input/output shape descriptions from the compiled bmodel

#### Scenario: Manifest records actual nets, not just the plan

- **WHEN** the combined bmodel contains `embedding`, `embedding_cache`, `block_{i}`, `block_cache_{i}`, and `lm_head`
- **THEN** the manifest net list matches those names and roles
- **AND** each net records the compiler-produced input/output signatures, including the decode attention-mask length and cache outputs
- **AND** the manifest records each per-net bmodel size and hash

#### Scenario: Manifest distinguishes prefill, history-prefill, and decode blocks

- **WHEN** a manifest is written with history KV enabled
- **THEN** it contains `block_{i}` with role `prefill_block`, `block_kv_{i}` with role `prefill_history_block`, and `block_cache_{i}` with role `decode_block`
- **AND** each entry records its stage and sequence length
- **AND** when history KV is disabled the `block_kv_{i}` entries are absent

#### Scenario: Manifest records KV layout and size

- **WHEN** a manifest is written
- **THEN** it records per-layer KV dtype, head count, head dimension, context length, bytes per token per layer, and total KV bytes
- **AND** the total matches the model-info estimate for the same inputs

#### Scenario: Manifest records source provenance

- **WHEN** the source is an HF repo or local directory
- **THEN** the manifest includes the resolved revision when available and SHA-256 hashes of the config, tokenizer, and weight index
- **AND** it records SHA-256 hashes and sizes for every safetensors shard actually read
- **AND** the hashes are computed from the actual resolved files

#### Scenario: Manifest records compile and comparison metadata

- **WHEN** the conversion used the compiler and ran the comparison harness
- **THEN** the manifest records the Python and `tpu_mlir` versions, compiler binaries, worker count, inspected reference profile, chosen `lm_head`/dynamic/layer-group/address-mode flags, per-net and combined bmodel sizes
- **AND** it records the structural comparison status, optional numeric smoke status, and the `comparison.json` path

#### Scenario: Artifact paths are portable

- **WHEN** a manifest is written for an output directory
- **THEN** `artifacts` values are relative to the manifest/artifact directory (for example `model.bmodel`, `tokenizer.gguf`, `config/`, `logs/model_tool_info.txt`)
- **AND** `policy.output_dir` preserves a relative user-supplied path or uses the output directory basename for an absolute path
- **AND** the manifest does not require a container-absolute artifact or output path

#### Scenario: Invalid manifest is rejected

- **WHEN** a manifest is missing a required top-level section or a net entry lacks a role
- **THEN** schema validation fails with the offending field named
- **AND** no partially valid manifest is treated as complete

#### Scenario: Missing artifacts are rejected

- **WHEN** the manifest writer is asked to write a completed manifest whose bmodel or tokenizer artifact does not exist
- **THEN** it refuses by default
- **AND** only an explicit test-only override may bypass the check

#### Scenario: Manifest is not a plan input

- **WHEN** the user attempts to pass a manifest or other JSON plan to the CLI
- **THEN** the tool rejects it as an unsupported input
- **AND** the only accepted inputs remain model sources and explicit CLI options

### Requirement: The Python 3.10 compiler boundary is enforced honestly

`--info` and `--download` SHALL run on the host Python without `tpu_mlir`. Conversion SHALL require Python 3.10 and `tpu_mlir==1.31`. The compiler adapter SHALL import `tpu_mlir` only inside the compiler subpackage, probe the required upstream classes and binaries, and fail with an actionable message when the interpreter, wheel, class, or binary is absent. The adapter SHALL select the upstream converter for the resolved model family: `llm.LlmConverter.LlmConverter` for the Qwen2 dense target and `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`. For `qwen4_moe`/`qwen4exp`, the adapter SHALL select a local Qwen4 graph builder that imports only `tpu_mlir` top ops and the pinned wheel's helper modules, probes `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `gen_ple_mlir`, and `use_small_mask`, and fails with a typed error naming any missing surface. The local builder SHALL NOT call `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`. The documented first-cut environment SHALL be the `sophgo/tpuc_dev:latest` Docker image, and the compiler environment SHALL install `psutil`, `torch`, and `safetensors` alongside the wheel.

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
- **THEN** the adapter constructs `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`, `llm.LlmConverter.LlmConverter` for the Qwen2 target, and the local Qwen4 graph builder for `qwen4_moe`/`qwen4exp`
- **AND** it proceeds with per-layer generation and deployment
- **AND** it records the resolved upstream and binary versions

#### Scenario: Qwen4 uses the local graph builder

- **WHEN** the resolved model type is `qwen4_moe` and the compiler environment is ready
- **THEN** the adapter selects the local Qwen4 graph builder and probes its HC/PLE/block surface
- **AND** it does not select `Qwen3_5Converter` or fall back to a Qwen3.6-shaped graph
- **AND** a missing local surface fails with a typed adapter error naming it

#### Scenario: Missing upstream surface fails precisely

- **WHEN** the installed wheel lacks a required converter class, method, or compiler binary
- **THEN** conversion fails with a typed adapter error naming the missing surface
- **AND** it does not silently fall back to a different graph or an untracked shell command

#### Scenario: Docker is the documented compiler environment

- **WHEN** the user follows the environment documentation
- **THEN** the first-cut compiler environment is `sophgo/tpuc_dev:latest`
- **AND** `psutil` is installed alongside `tpu_mlir` because the upstream shell helper imports it
- **AND** image build performs no model download, compiler run, or hardware probe
### Requirement: The scaffold is testable without network or a device

The project SHALL include network-free unit tests covering CLI parsing and defaults, model-info calculations, compiler recipe and deploy argv construction, scheduler ordering and worker bounds, resume state, manifest schema and writer, GGUF writer and HF tokenizer synthesis, structural comparison normalization, and numeric skip/require gating. Tests MUST NOT require a Sophgo device, `tpu_mlir`, or large model downloads. Integration tests that need the compiler, source model, or reference bmodel SHALL skip with an explicit reason when prerequisites are absent; a missing optional numeric backend SHALL be recorded as `skipped` in the comparison report rather than skipping the structural integration. If the full integration environment is unavailable, the adapter and structural/comparison paths SHALL still be covered by unit tests and the skip SHALL be recorded in the change and README; the tool MUST NOT fake a conversion, bmodel, or numeric parity.

#### Scenario: Test suite runs on a host-only environment

- **WHEN** the unit test suite runs on a host with no device, no `tpu_mlir`, and no network
- **THEN** all tests pass or skip with an explicit reason
- **AND** no multi-gigabyte model is downloaded

#### Scenario: Source resolution is tested with mocks

- **WHEN** source-resolution tests exercise HF repo ids, revisions, `--file`, and `HF_HOME`
- **THEN** `snapshot_download` is mocked
- **AND** the tests assert the requested allow patterns and resolved paths

#### Scenario: Compiler recipe is tested without the compiler

- **WHEN** the recipe and deploy tests run without `tpu_mlir`
- **THEN** they assert the exact `model_deploy.py` argv, the absence of `--gen_test_input`, the `io_alone` cache mode, and the conditional dynamic/layer-group flags
- **AND** the subprocess runner is mocked

#### Scenario: Scheduler ordering is tested without compiling

- **WHEN** the scheduler test uses a fake adapter
- **THEN** it asserts that layer N+1 generation waits for layer N compilation
- **AND** it asserts that active compile tasks never exceed the configured worker count

#### Scenario: Integration tests gate cleanly

- **WHEN** the integration suite runs without Python 3.10, `tpu_mlir`, the source model, or the reference bmodel
- **THEN** each integration test is skipped with a reason naming the missing prerequisite
- **AND** a missing numeric backend still runs the structural integration and records `numeric.status="skipped"`
- **AND** no network download or device probe is attempted by the unit suite

#### Scenario: Constrained environment accepts mock coverage

- **WHEN** the apply environment lacks Python 3.10, Docker network access, `tpu_mlir`, the source model, or the reference bmodel
- **THEN** the compiler adapter and structural/comparison paths are covered by unit tests with mocks
- **AND** the missing prerequisite and integration skip are recorded in the change and README
- **AND** no fake conversion, bmodel, or numeric parity is produced

### Requirement: The first bmodel target is Qwen2.5-1.5B-Instruct on bm1684x

The tool SHALL implement one pinned first conversion target: `Qwen/Qwen2.5-1.5B-Instruct` to chip `bm1684x`, quantization `w4bf16`, `ctx = 2048`, `chunk = 2048`, and history KV disabled. The target SHALL use the upstream `tpu_mlir==1.31` Qwen2 dense converter path. The primary reference SHALL be `qwen2.5-1.5b_int4_seq2048_1dev.bmodel`; the local `qwen2-7b_int4_seq512_1dev.bmodel` with `Qwen/Qwen2-7B-Instruct` SHALL be used only when the primary reference cannot be obtained, and the substitution SHALL be recorded.

#### Scenario: Target policy is resolved deterministically

- **WHEN** conversion is requested for `Qwen/Qwen2.5-1.5B-Instruct` with `--chip bm1684x --quant w4bf16 --ctx 2048 --chunk 2048`
- **THEN** the resolved policy has 28 layers, hidden size 1536, 12 attention heads, 2 KV heads, head dim 128, intermediate size 8960, vocabulary 151936, and RoPE theta 1000000.0
- **AND** history KV is disabled because `ctx` is not greater than 4096

#### Scenario: Reference inspection chooses the recipe

- **WHEN** conversion starts for the first target
- **THEN** it runs `model_tool --info`/`--print` on the reference before compiling
- **AND** it chooses the `lm_head` mode, `--disable_layer_group`, `--dynamic`, and address modes from that evidence
- **AND** it does not assert `--high_precision` as a fixed requirement

#### Scenario: Net set matches the first target

- **WHEN** the target plan is reported or compiled
- **THEN** it contains `embedding`, `embedding_cache`, `block_{i}` for every layer, `block_cache_{i}` for every layer, and `lm_head`
- **AND** it contains no `block_kv_{i}` nets
- **AND** prefill nets use sequence length 2048 and decode nets use sequence length 1 with KV capacity 2048

#### Scenario: Target net signatures are compiler-accurate

- **WHEN** the target net plan is reported
- **THEN** `block_{i}` declares `input_states`, `position_ids`, and `attention_mask` inputs and `output_states`, new `key_cache`, and new `value_cache` outputs
- **AND** `block_cache_{i}` declares `input_states`, `position_ids`, `attention_mask`, `history_k`, and `history_v` inputs and `output_states`, new `key_cache`, and new `value_cache` outputs
- **AND** `lm_head` declares whether it emits a greedy token id or full logits

#### Scenario: Layer-group disabling is conditional

- **WHEN** the reference profile does not require disabled layer grouping
- **THEN** `block_{i}` is compiled without `--disable_layer_group`
- **AND** the flag is enabled only when a recorded structural difference requires it

#### Scenario: Fallback is explicit

- **WHEN** the primary reference bmodel cannot be obtained
- **THEN** the tool may use the local Qwen2-7B reference only with its matching source and adjusted `ctx = 512`
- **AND** the manifest and comparison report record that the primary target was not used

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

### Requirement: The Qwen4-35B-A3B target is supported

The tool SHALL support the Qwen4-35B-A3B architecture (`model_type=qwen4_moe`, GGUF `general.architecture=qwen4exp`) with 40 trunk layers plus one deferred MTP layer, hidden size 2048, 16 attention heads, 2 KV heads, head dim 256, 256 routed experts with top-8 routing, MoE intermediate size 512, shared-expert intermediate size 512, vocabulary 248320, maximum positions 1048576, 30 linear-attention and 10 full-attention layers with full attention at trunk layers 3, 7, ..., 39, 4 hyper-connection streams with low-rank 256, PLE at HF layer 2 / trunk index 1 with 16 heads of dim 128 and a base vocabulary of 10,000,000, and a QSA indexer with 4 query heads, 1 KV head, head dim 128, budget 2048, and compress ratio 4. The preferred source SHALL be the exact finetune `ukisai/Swift-Qwen4-35B-A3B`; the base `Qwen/Qwen4-35B-A3B` or a pre-quantized Qwen4 source SHALL be accepted only when passed explicitly and SHALL be recorded as a weight-identity mismatch. MTP SHALL be recorded as declared/deferred with `weights_present`, and no MTP or verify net SHALL be planned or compiled. The target SHALL NOT claim a bm1684x 35B build; a bm1684x request SHALL be budget-checked and rejected before compile.

#### Scenario: Target policy is resolved deterministically

- **WHEN** `--info` reads the public Qwen4 HF config or a `qwen4exp` GGUF metadata file
- **THEN** it reports 40 trunk layers, 1 MTP layer, 30 linear and 10 full-attention layers, hidden 2048, 16 heads, 2 KV heads, head dim 256, 256 experts, top-8 routing, MoE/shared intermediate 512, vocabulary 248320, maximum positions 1048576, HC 4/256, PLE 16 heads x 128 at trunk index 1, and QSA 4/1/128/2048/4
- **AND** the GGUF `block_count=41` is trimmed by `nextn_predict_layers=1` rather than reported as 41 trunk layers

#### Scenario: MTP is deferred rather than claimed

- **WHEN** the source config declares `mtp_num_hidden_layers=1` or the GGUF declares `nextn_predict_layers=1`
- **THEN** the plan records `mtp.declared=true`, `mtp.weights_present=<source index or GGUF result>`, and `mtp.deferred=true` with the reason that the M3 Qwen4 graph does not implement MTP and history KV is required
- **AND** no `mtp_block`, `mtp_block_cache`, `mtp_lm_head`, or `block_verify_i` net is planned or compiled
- **AND** a reference-only layer-40 or `mtp.*` net is recorded as `reference_only`, not failed

#### Scenario: The base or pre-quantized source is not confused with the finetune

- **WHEN** the operator passes `Qwen/Qwen4-35B-A3B` or a Qwen4 GPTQ/AutoRound repo instead of the Swift finetune
- **THEN** the manifest records `source.weight_identity="base_or_other"` and `source.exact_finetune=false`
- **AND** no quality or numeric claim is made from that source
- **AND** the tool does not silently substitute the base model when the Swift finetune is requested

### Requirement: Qwen4 model info and the 95-net plan are HC/PLE aware

The tool SHALL parse the Qwen4 HF config (nested `text_config`, `hc_count`, `hc_lowrank`, `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`, `ngram_size`, `ngram_vocab_size_base`, `heads_per_ngram`, `ple_layer_ids`, `ple_conv_kernel_size`, `ple_embed_dim`, `layer_types`, `mtp_num_hidden_layers`, `partial_rotary_factor`, and MRoPE sections) and the corresponding `qwen4exp` GGUF metadata (including `attention.recurrent_layers`, `attention.compress_ratios`, `hyper_connection.*`, `ple.*`, `attention.indexer.*`, and `nextn_predict_layers`). The plan for `ctx`, `chunk`, and history KV on SHALL contain exactly two top nets, two PLE nets at trunk layer 1, 40 `block` nets, 40 `block_cache` nets, exactly 10 `block_kv` nets on the full-attention layers, and one `lm_head` net, for a total of 95 nets. The block residual SHALL be the 4-stream `[1,T,8192]` contract; `position_ids` SHALL be `[4,T]`; the PLE nets SHALL consume `ple_emb` and a 9-row PLE history; and `lm_head` SHALL consume the final 4-stream state and apply the output HC mixer internally.

#### Scenario: The 95-net plan matches the Qwen4 layer pattern

- **WHEN** the plan is built for `ctx=8192`, `chunk=2048`, and history KV enabled
- **THEN** it contains `embedding`, `embedding_cache`, `ple_1`, `ple_cache_1`, `block_0..39`, `block_cache_0..39`, exactly 10 `block_kv` nets for layers 3, 7, ..., 39, and `lm_head`
- **AND** there are no `block_kv` nets for the 30 linear-attention layers and no MTP/verify nets
- **AND** the total is 95 nets

#### Scenario: Qwen4 block signatures use the 4-stream contract

- **WHEN** a full-attention `block_i` and `block_cache_i` signature is reported for `ctx=8192` and `chunk=2048`
- **THEN** `block_i` inputs are `input_states [1,2048,8192]` and `position_ids [4,2048]`, with the small mask weight, and outputs are `output_states [1,2048,8192]`, `k_cache [1,2048,2,256]`, and `v_cache [1,2048,2,256]`
- **AND** `block_cache_i` inputs are `input_states [1,1,8192]`, `position_ids [4,1]`, `attention_mask [1,1,1,8193]`, `history_k [1,8192,2,256]`, and `history_v [1,8192,2,256]`, and outputs are `output_states [1,1,8192]`, `k_cache [1,1,2,256]`, and `v_cache [1,1,2,256]`
- **AND** a linear-attention block keeps `recurrent_states [1,32,128,128]` and `conv_states [1,8192,4]`, and has no K/V cache or attention mask

#### Scenario: PLE nets are planned only at trunk layer 1

- **WHEN** the plan is built for `ctx=8192` and `chunk=2048`
- **THEN** `ple_1` has inputs `input_states [1,2048,8192]`, `ple_emb [1,2048,2048]`, and `ple_history [1,9,8192]`, and outputs `output_states [1,2048,8192]` and `ple_history [1,9,8192]`
- **AND** `ple_cache_1` has the same inputs and outputs at sequence length 1
- **AND** no other layer has a PLE net

### Requirement: Qwen4 hyper-connections are lowered with existing top ops

The tool SHALL represent the Qwen4 per-layer hyper-connection residual as four streams of 2048 values (`hc_dim=8192`) and SHALL implement both the attention and FFN mixers with the ds4 semantics: grouped RMS over the four streams, a low-rank-256 down projection followed by SiLU(`x/4`), a low-rank-256 up projection used as a sigmoid gate, a mean over the four gated streams to form the mixed 2048-wide input, and an inject projection of four values passed through `2*sigmoid(x/4)`. The HC residual combine SHALL add `inject_s * out` to each of the four streams. The final output mixer SHALL be applied inside `lm_head` without an inject gate. The lowering SHALL use only top ops already used by the pinned wheel's Qwen2/Qwen3.6 converters (for example `MatMul`, `RMSNorm`/`Reduce`/`Rsqrt`, `Slice`, `Reshape`, `Sigmoid`, `SiLU`, `Mul`, `Add`) and SHALL NOT require a new custom op. The manifest SHALL record the streams, low rank, dimension, mixer form, and the 8192-wide block contract.

#### Scenario: HC is present in every Qwen4 block

- **WHEN** a Qwen4 block MLIR is generated
- **THEN** it contains the attention HC mixer, the attention result combine, the FFN HC mixer, and the FFN result combine
- **AND** the block input and output tensors are 8192-wide
- **AND** the attention and MoE cores operate on the mixed 2048-wide tensor

#### Scenario: HC weights are mapped without the table

- **WHEN** the HF `attn_hyper_connection` and `mlp_hyper_connection` weights are loaded
- **THEN** the converter reads `hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`, and `block_inject_weight` for both mixers and the output mixer
- **AND** the public GGUF fused `(8192,260)` down+inject tensor is split at column 256 if the GGUF path is used
- **AND** no PLE table shard is read as part of the HC mapping

#### Scenario: A missing HC surface fails precisely

- **WHEN** the selected wheel or weight layout lacks a required HC norm/down/up/inject tensor
- **THEN** conversion fails with a typed error naming the missing tensor or surface
- **AND** it does not silently drop HC or fall back to a single-stream residual

### Requirement: Qwen4 PLE is a host-gather branch and the 41 GB table stays out of the bmodel

The tool SHALL keep the Qwen4 PLE n-gram table out of the bmodel. The bmodel SHALL consume `ple_emb` rows gathered by the host and SHALL implement only the PLE key/value projections, grouped norms, gate, depthwise dilated conv, and residual update. The manifest SHALL record the PLE layer, n-gram size, heads per n-gram, head count and dim, convolution kernel, EOS id, head offsets and vocabulary sizes, layer multipliers, the table row count, head dim, dtype, byte size, HF shard pattern, GGUF tensor name, and `included=false`. The tool SHALL NOT copy, load, or hash the table payload by default. If the table is absent, conversion SHALL still produce a structurally complete PLE branch and SHALL record `table.present=false` and `runtime_gather_required=true`; it SHALL NOT claim that the bmodel can execute without the host table.

#### Scenario: The table is not in any bmodel net

- **WHEN** a Qwen4 bmodel is inspected
- **THEN** no tensor with the `ple_embedding.ngram_embedding` or `per_layer_token_embd` name is present
- **AND** the PLE nets consume only `ple_emb [1,T,2048]`, the PLE branch weights, and the 9-row history
- **AND** the manifest reports the external table bytes (about 40,960,917,504 bytes) and `included=false`

#### Scenario: The host-gather contract is explicit

- **WHEN** the manifest is written
- **THEN** it contains the n-gram size 3, 8 heads per n-gram, 16 heads of dim 128, EOS 248044, the 16 head offsets and vocabulary sizes, and the 3 layer multipliers
- **AND** it states that the host computes the 16 row ids from the token history and supplies 16 x 128 values per token as `ple_emb`
- **AND** it does not claim that ds4 already implements the gather

#### Scenario: A metadata-only fixture still produces a structurally complete PLE branch

- **WHEN** the source has the PLE branch weights but the 41 GB table is absent
- **THEN** conversion compiles `ple_1`/`ple_cache_1` from the branch weights and records `table.present=false`
- **AND** no numeric or runtime claim is made
- **AND** the plan self-check still verifies the PLE signatures

### Requirement: Qwen4 QSA is a recorded dense-prefix approximation in M3

The tool SHALL implement Qwen4 full attention as dense gated GQA over history in M3 and SHALL NOT claim exact QSA. The manifest and comparison SHALL record `qsa.mode="dense_fallback"`, `qsa.exact=false`, the 2048-token budget, the compress ratio 4, the indexer head counts and dimension, whether indexer weights are included, and the limitation that dense attention is exact only up to the QSA budget. The indexer q/k/norm weights MAY be omitted from the dense bmodel; if omitted, `indexer_weights_included=false`. The tool SHALL NOT use a Qwen3.6 bmodel or a different architecture as a Qwen4 reference. Exact QSA (block score, top-k block selection, and per-query gathered sparse attention) SHALL be a follow-up and SHALL NOT be claimed until a custom op or a host two-pass contract exists.

#### Scenario: The dense approximation is recorded

- **WHEN** a Qwen4 full-attention block is planned or compiled
- **THEN** it uses the main q/k/v and output projections with dense history attention
- **AND** the manifest records `qsa.mode="dense_fallback"`, `qsa.exact=false`, `budget=2048`, and the reason
- **AND** no report claims exact QSA or Qwen4 parity beyond 2048 tokens

#### Scenario: Indexer weights are not silently required

- **WHEN** the dense bmodel omits the indexer q/k/norm weights
- **THEN** the manifest records `indexer_weights_included=false`
- **AND** the plan self-check does not fail for omitting them
- **AND** a later exact-QSA build can set `qsa.exact=true` and include them without changing the dense artifact's claim

#### Scenario: A dense token smoke is not a parity result

- **WHEN** a device/runtime produces tokens for the dense-QSA bmodel
- **THEN** the comparison records a dense-prefix token smoke with the fixed prompts and token ids
- **AND** it records `qsa.approximation=true`
- **AND** KLD and Qwen4 parity remain `skipped` or unclaimed

### Requirement: Qwen4 source resolution records the table and weight identity

The tool SHALL resolve the Qwen4 exact finetune `ukisai/Swift-Qwen4-35B-A3B` as the preferred HF source, SHALL accept the base or a pre-quantized Qwen4 source only explicitly, and SHALL accept the public GGUF `antirez/qwen4-35b-a3b-gguf` as the metadata/tokenizer/table source. `auto` for the Swift finetune SHALL select BF16 because no exact-finetune Qwen4 GPTQ/AutoRound HF repo is pinned. `auto` for the public GGUF SHALL use its metadata/tokenizer path and SHALL fail conversion with a typed error that the `qwen4exp` GGUF weight path is not implemented in M3; it SHALL NOT silently use the GGUF, the base model, or a different quantization as a weight source. The manifest SHALL record the source kind, repo id, revision, quantization metadata, shards actually read, table identity, and `weight_identity`/`exact_finetune`. The 41 GB table SHALL NOT be hashed or downloaded as a side effect of metadata inspection.

#### Scenario: The Swift finetune resolves to BF16

- **WHEN** `--info` or conversion is requested for `ukisai/Swift-Qwen4-35B-A3B` with `--source-quant auto`
- **THEN** the resolved source is the Swift BF16 HF checkpoint
- **AND** the manifest records `weight_identity="exact_finetune"` and `exact_finetune=true`
- **AND** the tool does not substitute a base or pre-quantized repo

#### Scenario: The public GGUF is a metadata/table source, not a weight source

- **WHEN** conversion is requested directly from the public Qwen4 GGUF in M3
- **THEN** the tool can read its metadata and tokenizer and record the external table
- **AND** conversion fails with a typed error naming the unimplemented `qwen4exp` GGUF weight reader
- **AND** it does not produce a fake bmodel or silently use the GGUF's quantized weights

#### Scenario: The table is recorded without copying it

- **WHEN** the source index contains 128 `ple_embedding.ngram_embedding.shard_*.weight` tensors
- **THEN** the manifest records the shard pattern, shard count, rows, head dim, dtype, and bytes
- **AND** the converter does not request, copy, or hash those tensors by default
- **AND** `table.included=false`

### Requirement: The Qwen4 compact tokenizer GGUF is qwen4exp and metadata-only

The tool SHALL emit a compact `tokenizer.gguf` for Qwen4 with `general.architecture="qwen4exp"`, the `qwen4exp.` prefix, `tokenizer.ggml.pre="qwen4"`, the tokenizer arrays, special-token ids, the chat template when present, and the Qwen4 shape/HC/PLE/QSA/MTP metadata. It SHALL be metadata-only with `n_tensors=0` and SHALL NOT copy the 41 GB table or any tensor payload. When a `qwen4exp` GGUF is available, the tool SHALL copy its metadata/tokenizer records via the compact-GGUF writer; when only an HF directory is available, it SHALL synthesize the records from the HF config and tokenizer files. A missing or unsupported HF tokenizer SHALL fail with a typed error that tells the operator to pass the GGUF tokenizer source; it SHALL NOT invent token ids. The exact `ds4 --inspect --tpu` result SHALL be recorded; a rejection SHALL be a known metadata-only limitation with the `config/` fallback and `ds4_metadata_mode_required=true`.

#### Scenario: Qwen4 metadata is emitted

- **WHEN** the writer is given a Qwen4 HF directory or a `qwen4exp` GGUF
- **THEN** the output contains `general.architecture="qwen4exp"`, the tokenizer arrays, the chat template when present, and the Qwen4 HC/PLE/QSA/MTP metadata
- **AND** `n_tensors=0` and no tensor payload is present
- **AND** the vocabulary has no id beyond 248320

#### Scenario: The table is absent from the compact GGUF

- **WHEN** the compact Qwen4 GGUF is inspected
- **THEN** it contains no `ple_embedding.ngram_embedding`, `per_layer_token_embd`, or table payload
- **AND** the PLE metadata (offsets/vocab sizes/multipliers) is present
- **AND** the artifact is never used as a weight source

#### Scenario: ds4 rejection is recorded honestly

- **WHEN** the compact GGUF is presented to `ds4 --inspect --tpu`
- **THEN** the exact stdout/stderr and accepted/rejected state are recorded
- **AND** a rejection is reported as the known metadata-only limitation, with the `config/` fallback
- **AND** no ds4 runtime weight support is claimed

### Requirement: Qwen4 manifests, plan self-check, and comparison are explicit

The manifest v1 SHALL remain backward compatible and SHALL add validated optional Qwen4 sections for `model.hyper_connection` (count, low rank, dim, mixer), `model.ple` (layer ids/index, n-gram/head/conv/EOS/offsets/vocab/multipliers, and the external table), `model.qsa` (mode, exact, budget, compress ratio, head counts/dim, indexer weights included, reason), `model.mtp` (declared, layers, weights present, deferred, reason), `source.weight_identity`/`exact_finetune`, `kv.ple_state_bytes`/`ple_history_shape`, `stages`, and `comparison.self_check`. The plan self-check SHALL be the hard structural gate when no Qwen4 bmodel reference exists: it SHALL compare the inspected inventory and shapes against the resolved 95-net plan, the layer-type pattern, the 8192-wide block contract, the PLE nets at layer 1, the 10 `block_kv` nets, the KV/state shapes, the table exclusion, and the QSA approximation. A mismatch SHALL fail the conversion. If a Qwen4 bmodel reference is supplied, the structural comparison SHALL use architecture scope when contexts differ and SHALL NOT use a Qwen3.6 or other-architecture reference. Numeric SHALL be `skipped` without a device/runner; a token smoke SHALL not become a KLD or parity claim.

#### Scenario: The plan self-check passes without a reference

- **WHEN** a Qwen4 mini or full artifact is inspected and no Qwen4 bmodel reference exists
- **THEN** `comparison.structural.status="skipped"` with the exact missing-reference reason
- **AND** `comparison.self_check.status="pass"` with the 95-net inventory, 10 `block_kv`, 2 PLE at layer 1, the 8192-wide block contract, and the table exclusion
- **AND** the conversion may complete

#### Scenario: A wrong net set fails the self-check

- **WHEN** the inspected artifact is missing a PLE net, has a `block_kv` on a linear layer, has a single-stream 2048-wide block, or includes a table tensor
- **THEN** the plan self-check fails with the named issue
- **AND** the conversion exits nonzero even if numeric is skipped

#### Scenario: The dense-QSA limitation is machine-readable

- **WHEN** a Qwen4 manifest or comparison is written
- **THEN** it records `qsa.mode="dense_fallback"`, `qsa.exact=false`, the budget 2048, and the reason
- **AND** it does not claim Qwen4 parity or exact QSA

### Requirement: Qwen4 acceptance is staged and integration is gated

The tool SHALL accept the Qwen4 change only after the host-only metadata/tokenizer/GGUF and plan self-check tests pass, **and** a real mini/toy Qwen4 end-to-end conversion compiles and passes the plan self-check when the compiler environment is available. A missing compiler prerequisite is a named skip; an op/shape lowering failure is a hard failure, not a skip. The full 8K attempt SHALL be opt-in and gated by the exact source, the compiler environment, at least the recorded free-disk budget (about 160 GB for the HF BF16 path, including source, per-layer artifacts, and the tree combine), the host RAM budget, and optionally a device. If the source, disk, RAM, compiler, or device is absent, the stage SHALL be recorded `not_attempted` or `failed` with the measured reason; the tool MUST NOT fabricate a bmodel, hash, numeric result, or completed stage. The 256K/1M stages SHALL NOT be claimed in M3.

#### Scenario: Host-only acceptance is complete without the full source

- **WHEN** the apply environment has no Python 3.10 compiler or no 113 GB Qwen4 source
- **THEN** the Qwen4 config/GGUF parsing, 95-net plan, HC/PLE/QSA/MTP manifest, external table identity, tokenizer synthesis/copy, and plan self-check unit tests pass
- **AND** the full 8K stage is recorded `not_attempted` with the missing prerequisite
- **AND** no bmodel or numeric result is faked

#### Scenario: The mini conversion proves the graph

- **WHEN** the compiler is available and the mini Qwen4 fixture is supplied
- **THEN** the real pinned-wheel local converter produces a mini bmodel with the proportional net role set (2 embedding, 2 PLE at layer 1, 4 block, 4 block_cache, 1 block_kv, 1 lm_head), inspects it, and passes the plan self-check at `ctx=128`, `chunk=64`
- **AND** the mini bmodel is a real artifact with `model_tool` inventory; a lowering failure is reported with the exact op/shape rather than skipped or faked
- **AND** the result is recorded as a converter-path proof, not as a 35B quality or numeric result

#### Scenario: The full 8K stage is budget-gated

- **WHEN** the full Qwen4 8K attempt is requested
- **THEN** the tool preflights the source, free disk, host RAM, compiler, and device before downloading or compiling
- **AND** it stops before download/compile if the budget is insufficient, preserving any previous stage
- **AND** it records the measured required and available bytes and the stage status
- **AND** it does not claim a 256K or 1M Qwen4 artifact

### Requirement: Qwen4 tests are network-free, mockable, and integration-gated

The test suite SHALL cover the Qwen4 route without network, a device, `tpu_mlir`, or a multi-GB model. Unit tests SHALL use a synthetic `qwen4_moe` HF config with the real 35B dimensions and a mini/toy config, a synthetic `qwen4exp` GGUF metadata fixture, fake upstream/local converter modules, a fake MLIR importer/top-op recorder, captured `model_tool` text, and a mocked subprocess runner. A mini safetensors fixture SHALL exercise the real local converter end-to-end when the compiler is available. Integration tests SHALL skip with a named reason when Python 3.10, `tpu_mlir==1.31`, the Qwen4 source, the reference, a `cv84x6` target, the disk/RAM budget, or a device is absent, and SHALL never fake a conversion, bmodel, or numeric result.

#### Scenario: Qwen4 info and plan are unit-tested

- **WHEN** the unit suite runs on a host without `tpu_mlir`
- **THEN** it parses the synthetic Qwen4 config and GGUF metadata and asserts 40 trunk layers, 30/10 layer split, HC 4/256, PLE 16 x 128 at trunk index 1, QSA 4/1/128/2048/4, MTP 1, vocabulary 248320, and maximum positions 1048576
- **AND** it asserts the 95-net plan, 10 `block_kv`, the 8192-wide block signatures, `[4,T]` positions, the PLE nets only at layer 1, and the external table bytes

#### Scenario: The HC/PLE/QSA graph is unit-tested with a fake importer

- **WHEN** the local Qwen4 converter generates a block and the PLE nets with a fake MLIR importer/top recorder
- **THEN** the recorded op sequence contains the HC attention/FFN mixers and combines, the PLE key/value/gate/conv/history update, dense gated full attention, and no indexer or table read
- **AND** the output HC mixer is inside `lm_head`
- **AND** the converter never calls `gen_all_mlir`, `compile_all`, `execute_tasks`, or `run`

#### Scenario: Integration prerequisites are explicit

- **WHEN** the integration suite runs without the Qwen4 source, the compiler, the disk/RAM budget, or a device
- **THEN** each test is skipped or recorded with a reason naming the missing prerequisite
- **AND** the host-only and mini tests still run where their prerequisites exist
- **AND** no network download, device probe, fake bmodel, or numeric claim is produced by the unit suite
