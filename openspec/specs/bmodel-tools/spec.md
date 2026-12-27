# bmodel-tools Specification

## Purpose

Define the standalone bmodel-tools source-resolution, model-info, net-plan, manifest, compact tokenizer GGUF, CLI, and Python 3.10 compiler-boundary contract used to produce ds4 TPU artifacts.

## Requirements

### Requirement: The public CLI exposes exactly three modes

`bmodel-tools` SHALL provide exactly three user-facing modes: `--info <source>`, `--download <source>`, and default conversion (`--convert` or a bare `<source>`). The modes SHALL be mutually exclusive. The tool MUST NOT accept a user-authored JSON plan; `manifest.json` is an output only.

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
- **AND** M0 reports that compiler integration lands in M1 without producing a fake bmodel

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

`--info` SHALL parse HF `config.json` via `transformers` or GGUF metadata directly and print a human-readable summary containing architecture, layer and dimension counts, vocabulary and context limits, resolved defaults, the planned net set, and an estimated memory breakdown. It MUST NOT read weight tensors or run conversion.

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

#### Scenario: Memory estimate separates prefill and decode

- **WHEN** `--info` estimates memory
- **THEN** it reports weights, KV cache at `ctx`, prefill activation at `chunk`, decode workspace, and a total
- **AND** the prefill estimate scales with `chunk`, not with `ctx`

### Requirement: The conversion plan uses a bounded prefill chunk and per-layer streaming

The planned M1 conversion SHALL compile prefill nets at `chunk` and decode nets at `ctx`, process layers with bounded per-layer streaming, cap compile workers, avoid a whole-model ONNX export, and avoid `--gen_test_input` at full context. The net plan SHALL always include `block_{i}` (`prefill_block`) for prefill without history KV and `block_cache_{i}` (`decode_block`) at decode length 1; it SHALL add `block_kv_{i}` (`prefill_history_block`) at `chunk` only when history KV is enabled. M0 SHALL encode this plan in model info and design documentation even though it does not compile.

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

- **WHEN** conversion is planned for a model with many layers
- **THEN** the tool records a per-layer streaming schedule with at most the configured worker count active
- **AND** it does not plan to materialize all layers or a whole-model ONNX graph at once

#### Scenario: Full-context validation is off by default

- **WHEN** validation is not explicitly requested
- **THEN** no full-context test-input generation or validation is planned

### Requirement: Compact tokenizer GGUF is a small, metadata-only artifact

The tool SHALL provide a GGUF writer that produces a compact tokenizer/metadata GGUF of a few megabytes for GGUF sources by copying metadata and tokenizer records and never copying tensor payloads. Because GGUF stores no per-tensor data-length field, the writer MUST either omit the tensor directory (`n_tensors = 0`) or emit zero-element tensor entries whose derived byte count is zero. It MUST NOT emit real-shape tensor entries with a missing payload. For HF safetensors sources the writer SHALL expose a tested stub for synthesizing equivalent GGUF tokenizer metadata, with full synthesis deferred to M1.

#### Scenario: GGUF source produces a compact artifact

- **WHEN** the writer is given a GGUF source and an output path
- **THEN** the output contains the source metadata and tokenizer records
- **AND** the tensor directory is either absent with `n_tensors = 0` or contains only zero-element entries with zero derived payload bytes
- **AND** no tensor payload is copied
- **AND** the output is small relative to the source model

#### Scenario: Synthetic fixture round-trips

- **WHEN** the unit test builds a synthetic GGUF fixture and runs the compact writer
- **THEN** the output parses as GGUF
- **AND** its key/value metadata and tokenizer records match the fixture
- **AND** every tensor entry that remains has zero derived byte count
- **AND** the test does not assert weight-shape fidelity

#### Scenario: Real-shape entries without payload are rejected

- **WHEN** the writer is asked to emit real-shape tensor entries without tensor payloads
- **THEN** it rejects the request
- **AND** it does not create a GGUF whose derived tensor sizes exceed the file

#### Scenario: HF synthesis is an explicit stub

- **WHEN** an HF safetensors source is passed to the compact writer
- **THEN** the tool reports that HF tokenizer GGUF synthesis lands in M1
- **AND** it does not emit a misleading or empty artifact

#### Scenario: ds4 metadata-only consumption is a known risk

- **WHEN** the compact GGUF is presented to the current ds4 loader
- **THEN** the design notes that the current loader may parse it but model-shape and tensor validation still need a metadata-only mode
- **AND** the compact artifact is never treated as a weight source
- **AND** a ds4 metadata-only mode is recorded as an open question for M1 rather than silently assumed

### Requirement: manifest.json is a versioned machine contract for ds4

The tool SHALL define and write `manifest.json` as a versioned machine-readable artifact for ds4. It MUST include the tool version, source identity and hashes, model dimensions, resolved policy, quantization recipe, chip, net roles and shapes, KV layout, and produced artifact paths. It MUST NOT be accepted as a user input.

#### Scenario: Manifest describes a conversion result

- **WHEN** a manifest is written for a completed conversion
- **THEN** it includes `manifest_version`, tool identity, source kind/id/revision/hashes, model dimensions, resolved policy, quant recipe, chip, net entries, KV layout, and artifact paths
- **AND** every net entry has a name, role, stage, sequence length, and input/output shape descriptions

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
- **THEN** the manifest includes the resolved revision when available and SHA-256 hashes of the config, tokenizer, and weight index or GGUF file
- **AND** the hashes are computed from the actual resolved files

#### Scenario: Invalid manifest is rejected

- **WHEN** a manifest is missing a required top-level section or a net entry lacks a role
- **THEN** schema validation fails with the offending field named
- **AND** no partially valid manifest is treated as complete

#### Scenario: Manifest is not a plan input

- **WHEN** the user attempts to pass a manifest or other JSON plan to the CLI
- **THEN** the tool rejects it as an unsupported input
- **AND** the only accepted inputs remain model sources and explicit CLI options

### Requirement: The Python 3.10 compiler boundary is enforced honestly

`--info` and `--download` SHALL run on the host Python without `tpu_mlir`. Conversion SHALL require Python 3.10 and `tpu_mlir==1.31`. The tool MUST fail with an actionable message when either is absent or when the interpreter is outside the supported range. The documented first-cut environment SHALL be the `sophgo/tpuc_dev:latest` Docker image.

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

#### Scenario: Docker is the documented compiler environment

- **WHEN** the user follows the environment documentation
- **THEN** the first-cut compiler environment is `sophgo/tpuc_dev:latest`
- **AND** `psutil` is installed alongside `tpu_mlir` because the upstream shell helper imports it

### Requirement: M0 conversion is a truthful stub with a stable output contract

In M0, default conversion SHALL resolve the source, print the resolved plan, enforce the Python 3.10 and `tpu_mlir` boundary, and then stop with a clear "compiler integration lands in M1" diagnostic. It MUST NOT write a `.bmodel`, a fake manifest, or claim success. The eventual output layout SHALL be defined now as `./out/<slug>_<quant>_<chip>/` containing the bmodel, compact tokenizer GGUF, `manifest.json`, and optional `config/`.

#### Scenario: M0 conversion does not fake artifacts

- **WHEN** `--convert` reaches the M1 boundary in M0
- **THEN** it exits nonzero without writing a `.bmodel`
- **AND** it does not write a manifest that claims a conversion succeeded

#### Scenario: Output path is deterministic

- **WHEN** the plan is resolved for a source slug `qwen2.5-1.5b-instruct`, quantization `w4bf16`, and chip `bm1684x`
- **THEN** the default output directory is `./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x`
- **AND** an explicit output directory overrides it

#### Scenario: Resume is on by default

- **WHEN** conversion is planned and a previous run left recognizable intermediate outputs in the output directory
- **THEN** resume is enabled by default
- **AND** the user can disable it explicitly

### Requirement: The scaffold is testable without network or a device

The project SHALL include network-free unit tests covering CLI parsing and defaults, model-info calculations, manifest schema and writer, compact GGUF writer, and source resolution with mocked downloads. Tests MUST NOT require a Sophgo device, `tpu_mlir`, or large model downloads.

#### Scenario: Test suite runs on a host-only environment

- **WHEN** the unit test suite runs on a host with no device, no `tpu_mlir`, and no network
- **THEN** all tests pass or skip with an explicit reason
- **AND** no multi-gigabyte model is downloaded

#### Scenario: Source resolution is tested with mocks

- **WHEN** source-resolution tests exercise HF repo ids, revisions, `--file`, and `HF_HOME`
- **THEN** `snapshot_download` is mocked
- **AND** the tests assert the requested allow patterns and resolved paths
