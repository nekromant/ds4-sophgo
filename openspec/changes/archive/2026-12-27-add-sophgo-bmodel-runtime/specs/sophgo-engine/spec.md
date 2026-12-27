## ADDED Requirements

### Requirement: TPU public interface requires an explicit bmodel

The TPU backend SHALL use `--tpu --bmodel FILE` as its normal public interface. `--tpu` without `--bmodel` MUST fail unless `--inspect` is used. Stub-specific flags MUST NOT be accepted.

#### Scenario: Normal startup requires a bmodel

- **WHEN** a user starts `--tpu` without `--bmodel` and without `--inspect`
- **THEN** startup fails with a clear message that the TPU backend requires `--bmodel`
- **AND** no stub or CPU fallback is selected

#### Scenario: Inspect may omit the bmodel

- **WHEN** a user starts `--tpu --inspect` without a bmodel
- **THEN** the runtime version and device count are reported
- **AND** startup does not require a bmodel

#### Scenario: Stub flags are gone

- **WHEN** a user passes `--tpu-stub`, `--tpu-stub-text`, or `--tpu-stub-delay-ms`
- **THEN** the option is rejected as unknown
- **AND** no deterministic stub is selected

### Requirement: TPU inspect mode reports runtime and artifact summary

`--inspect` SHALL provide the hardware-free TPU diagnostic path. It SHALL report the libbmrt version, device count, and, when `--bmodel` is supplied, the parsed bmodel memory sizes. It MUST NOT run inference.

#### Scenario: Inspect parses without a device

- **WHEN** `--inspect --tpu --bmodel FILE` is run with a valid bmodel and no device
- **THEN** the bmodel is parsed
- **AND** its memory sizes and the absence of a device are reported
- **AND** the command exits successfully

#### Scenario: Inspect enumerates nets on a device

- **WHEN** `--inspect --tpu --bmodel FILE` is run with a valid bmodel and a device present
- **THEN** the bmodel is loaded and its nets are enumerated
- **AND** no inference is run
- **AND** the device and runtime are released before exit

#### Scenario: Inspect rejects an invalid bmodel

- **WHEN** `--inspect --tpu --bmodel FILE` is run with a missing, malformed, or truncated bmodel
- **THEN** the command fails with an actionable invalid-artifact error
- **AND** the process does not abort or dump core

### Requirement: TPU KV payload remains disabled until real execution

Until the real TPU executor lands, the backend SHALL return a zero-byte session payload and MUST NOT write a payload that another backend could accept as valid KV state.

#### Scenario: No payload is written

- **WHEN** the server asks the pre-execution TPU session for its payload size
- **THEN** the backend returns zero
- **AND** `ds4_kvstore` does not store a TPU checkpoint

#### Scenario: No fake cache hit

- **WHEN** a request reuses a prompt prefix before the executor exists
- **THEN** no disk-cache hit is reported for TPU data
- **AND** the backend does not claim serializable KV state

## MODIFIED Requirements

### Requirement: TPU backend is non-graph and build-isolated

The TPU backend SHALL NOT be classified as a graph backend and MUST NOT link or call Metal/CUDA graph code. A TPU build MUST be selectable without affecting existing backend targets. `make tpu` SHALL link the vendored Sophgo runtime, but MUST NOT require CUDA, Metal, ROCm, a system libsophon installation, or a device.

#### Scenario: TPU build has no GPU dependencies

- **WHEN** `make tpu` is run
- **THEN** `ds4-server` and `ds4` are produced without CUDA, Metal, or ROCm libraries
- **AND** the build links the vendored `libbmrt` and `libbmlib`
- **AND** the build does not require a system libsophon installation or a device

#### Scenario: Existing targets are unaffected

- **WHEN** `make` or `make cpu` is run
- **THEN** the TPU objects and `DS4_ENABLE_TPU` branches are not compiled into those binaries
- **AND** the existing Metal, CUDA, ROCm, and CPU behavior is unchanged

### Requirement: Host tokenizer, chat, and sampling layer is reused

The TPU path SHALL reuse ds4’s existing Qwen4 tokenizer, chat/tool rendering, stop-token classification, sampling, penalties, argmax, and checkpoint bookkeeping. It MUST NOT introduce a second tokenizer or a separate chat-template implementation. The GGUF remains the source of vocabulary and chat syntax; a bmodel does not carry ds4’s tokenizer.

#### Scenario: Tokenization and tool syntax come from ds4

- **WHEN** a TPU request is rendered or a future executor receives prompt tokens
- **THEN** token IDs are produced by the existing `ds4_tokenize_*` and `ds4_chat_*` helpers
- **AND** special tokens such as `<tool_call>` and ` thinking` are recognized by the existing renderer

#### Scenario: Sampling runs on host logits

- **WHEN** the TPU executor eventually produces logits
- **THEN** `ds4_session_sample`, `ds4_session_argmax*`, and `ds4_session_top_logprobs` operate on the host logits buffer exactly as for other backends

### Requirement: TPU capabilities are reported honestly

The TPU backend SHALL report only capabilities it implements. Until the bmodel executor lands, it MUST report text-only operation and no vision, no MTP, no tensor parallelism, no distributed execution, and no SSD streaming. It MUST NOT advertise a working model before an executor exists.

#### Scenario: Capability-dependent server paths are disabled

- **WHEN** the server queries the TPU engine for vision, MTP, TP, distributed, or SSD capability
- **THEN** the engine reports false or zero for each unsupported capability
- **AND** the server does not enter those code paths

#### Scenario: Model list reflects text-only Qwen4

- **WHEN** the TPU engine is successfully opened for a Qwen4 configuration
- **THEN** `/v1/models` advertises the Qwen4 text model aliases
- **AND** it does not advertise vision input support

### Requirement: Real bmodel execution is rejected until implemented

The TPU backend MUST NOT silently accept a bmodel and pretend to execute it. It SHALL parse the artifact and MAY load it when a device is present, but until the bmodel executor lands, normal `--tpu --bmodel FILE` startup MUST fail with a clear diagnostic. `--inspect` MAY parse or load the artifact for diagnostics without serving requests.

#### Scenario: Bmodel is parsed before execution is rejected

- **WHEN** a user starts `--tpu --bmodel FILE` with a valid bmodel and no device
- **THEN** the bmodel is parsed
- **AND** startup fails with an error distinguishing “no Sophgo device” from an invalid bmodel
- **AND** the server does not advertise a working model

#### Scenario: Device load succeeds but execution is unavailable

- **WHEN** a user starts `--tpu --bmodel FILE` with a valid bmodel and a device present
- **THEN** the runtime opens the device, loads the bmodel, and enumerates its nets
- **AND** startup fails with a clear “execution is not implemented” diagnostic
- **AND** no inference is performed

#### Scenario: Invalid bmodel fails cleanly

- **WHEN** `--tpu --bmodel FILE` is run with a missing, malformed, or truncated bmodel
- **THEN** startup fails with an actionable invalid-artifact error
- **AND** the process does not abort or dump core

### Requirement: Unsupported TPU features fail clearly

The TPU backend SHALL reject unsupported options and inputs with actionable errors instead of ignoring them or falling through to another backend.

#### Scenario: Unsupported flags are rejected

- **WHEN** the TPU backend is combined with `--ssd-streaming`, `--tensor-parallel`, distributed role options, or `--gpu-vram`
- **THEN** startup fails with an error naming the unsupported option
- **AND** the server does not start in a partially configured state

#### Scenario: Image requests are rejected cleanly

- **WHEN** an image-bearing request is sent to the text-only TPU backend
- **THEN** the server returns the existing unsupported-modality error
- **AND** no vision encoder path is invoked

## REMOVED Requirements

### Requirement: TPU stub produces deterministic scripted text

**Reason**: The deterministic stub is retired; the public TPU interface now requires a bmodel and targets real execution.

**Migration**: Use `--inspect --tpu --bmodel FILE` for hardware-free runtime/artifact checks. Generated-content tests are deferred until a device and the bmodel executor exist.

### Requirement: Stub sync and eval preserve ds4 session semantics

**Reason**: Session execution is deferred to the hardware follow-up; there is no scripted session to preserve.

**Migration**: Implement the real sync/eval/logits contract together with the bmodel executor. The public `ds4_session_*` ABI remains unchanged.

### Requirement: Stub contract is testable without libbmrt or full weights

**Reason**: The stub is removed and the runtime is now linked. The relevant pre-hardware tests are link, inspect, parse, and no-device checks.

**Migration**: Use `make test-tpu-link` and the bmodel parse/failure tests. Server/API contract tests that require generated tokens are skipped until hardware.

### Requirement: Diagnostic delay is limited to stub mode

**Reason**: The stub and its diagnostic delay are removed.

**Migration**: No replacement is needed. Cancellation and SSE timing tests resume when the real executor can generate tokens.

### Requirement: Disk KV is disabled in the stub

**Reason**: The stub is removed; the requirement is replaced by “TPU KV payload remains disabled until real execution.”

**Migration**: Use the new requirement; the pre-execution backend still returns a zero-byte payload and does not write TPU checkpoints.
