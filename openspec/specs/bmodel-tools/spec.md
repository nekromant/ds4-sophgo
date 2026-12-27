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

`--info` and `--download` SHALL run on the host Python without `tpu_mlir`. Conversion SHALL require Python 3.10 and `tpu_mlir==1.31`. The compiler adapter SHALL import `tpu_mlir` only inside the compiler subpackage, probe the required upstream classes and binaries, and fail with an actionable message when the interpreter, wheel, class, or binary is absent. The documented first-cut environment SHALL be the `sophgo/tpuc_dev:latest` Docker image, and the compiler environment SHALL install `psutil`, `torch`, and `safetensors` alongside the wheel.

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

#### Scenario: Ready environment invokes the adapter

- **WHEN** `--convert` runs under Python 3.10 with `tpu_mlir==1.31` and the required binaries
- **THEN** the adapter constructs the upstream Qwen2 converter and proceeds with per-layer generation and deployment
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

The tool SHALL compare the produced bmodel against the reference bmodel structurally and SHALL treat that structural comparison as the hard gate. Structural comparison SHALL use `model_tool --print`/`--info` net inventory, shapes, and memory. If an existing Sophgo device or upstream simulator/`model_runner.py` path is available, the tool MAY run a small fixed-prompt numeric smoke check through that existing path and record its status/metrics. M1 SHALL NOT implement a home-grown bmodel execution session. The tool SHALL write `comparison.json` with structural status and optional numeric status (`pass`, `fail`, `skipped`, or `error`) plus the reason. `--require-numeric` SHALL be an opt-in hard failure when the user explicitly demands numeric proof.

#### Scenario: Structural comparison passes

- **WHEN** the target and reference contain the required embedding, per-layer prefill/decode, and output-head nets with matching hidden, KV-head, head-dim, sequence, and KV-capacity dimensions
- **THEN** `comparison.json` records `structural.status = "pass"`
- **AND** conversion may succeed when numeric is `pass` or `skipped`

#### Scenario: Structural mismatch fails

- **WHEN** a required net is missing, a layer count differs, a KV-capacity dimension differs, or a required input/output is absent
- **THEN** `comparison.json` records `structural.status = "fail"` with the named issues
- **AND** conversion exits nonzero even if the numeric smoke check was skipped

#### Scenario: Legacy and modern output heads are normalized

- **WHEN** the reference exposes full logits plus a greedy head while the target exposes a top-k token id, or the reverse
- **THEN** the structural check compares `lm_head` by role and semantics rather than by exact output shape
- **AND** the report records which output-head mode each model uses

#### Scenario: Numeric smoke uses an existing path only

- **WHEN** an existing device or upstream simulator/`model_runner.py` path is available
- **THEN** the tool runs a small fixed-prompt smoke check through that path and records the prompt, token ids, and whatever status/metrics the existing runner exposes
- **AND** M1 does not add a custom bmodel execution/session implementation

#### Scenario: No numeric backend is reported honestly

- **WHEN** no working device or simulator path is available
- **THEN** `comparison.json` records `numeric.status = "skipped"` and the exact missing prerequisite
- **AND** the artifact set is still produced and structural comparison still runs
- **AND** `--require-numeric` makes the skipped state a conversion failure

#### Scenario: Numeric parity is not claimed without a smoke result

- **WHEN** `comparison.json` has `numeric.status = "skipped"` or `"error"`
- **THEN** the manifest and CLI report structural verification only
- **AND** they do not claim numeric parity
