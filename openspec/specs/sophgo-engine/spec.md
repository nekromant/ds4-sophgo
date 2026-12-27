# sophgo-engine Specification

## Purpose

Define the internal Sophgo TPU execution contract behind the existing public `ds4.h` engine/session ABI, the deterministic stub behavior, reuse of ds4's tokenizer/chat/sampling host layer, build isolation, capability honesty, payload namespace, and clear failure behavior for real bmodel execution and unsupported features.

## Requirements

### Requirement: Public engine and session ABI remains unchanged

The system SHALL preserve the existing public `ds4.h` engine/session ABI. Adding the TPU backend MUST NOT change existing function signatures, struct layouts, or semantics; it MAY append a new backend enum value and new engine options.

#### Scenario: Existing callers compile unchanged

- **WHEN** the project is built without `DS4_ENABLE_TPU`
- **THEN** existing CLI, server, agent, and test callers compile against `ds4.h` without source changes
- **AND** the new backend value does not alter existing backend behavior

#### Scenario: TPU serves through the existing API

- **WHEN** a caller uses `ds4_engine_open`, `ds4_session_create`, `ds4_session_sync`, and `ds4_session_eval` with the TPU backend
- **THEN** the caller uses the same public functions and token/logit contract as the CPU and GPU backends

### Requirement: TPU backend is non-graph and build-isolated

The TPU backend SHALL NOT be classified as a graph backend and MUST NOT link or call Metal/CUDA graph code. A TPU build MUST be selectable without affecting existing backend targets.

#### Scenario: TPU build has no GPU dependencies

- **WHEN** `make tpu` is run
- **THEN** `ds4-server` and `ds4` are produced without CUDA, Metal, or ROCm libraries
- **AND** the build does not require libbmrt or libsophon

#### Scenario: Existing targets are unaffected

- **WHEN** `make` or `make cpu` is run
- **THEN** the TPU objects and `DS4_ENABLE_TPU` branches are not compiled into those binaries
- **AND** the existing Metal, CUDA, ROCm, and CPU behavior is unchanged

### Requirement: Host tokenizer, chat, and sampling layer is reused

The TPU path SHALL reuse ds4’s existing Qwen4 tokenizer, chat/tool rendering, stop-token classification, sampling, penalties, argmax, and checkpoint bookkeeping. It MUST NOT introduce a second tokenizer or a separate chat-template implementation.

#### Scenario: Tokenization and tool syntax come from ds4

- **WHEN** a TPU session receives a prompt or scripted completion text
- **THEN** token IDs are produced by the existing `ds4_tokenize_*` and `ds4_chat_*` helpers
- **AND** special tokens such as `<tool_call>` and ` thinking` are recognized by the existing renderer

#### Scenario: Sampling runs on host logits

- **WHEN** the TPU module produces logits
- **THEN** `ds4_session_sample`, `ds4_session_argmax*`, and `ds4_session_top_logprobs` operate on the host logits buffer exactly as for other backends

### Requirement: TPU stub produces deterministic scripted text

The stub engine SHALL emit a deterministic completion derived from a host-tokenized script. The default script MUST be an ASCII Lorem ipsum sentence; `--tpu-stub-text` MUST override it. The stub MUST emit a one-hot logit distribution and MUST emit EOS after the script is exhausted.

#### Scenario: Default Lorem ipsum completion

- **WHEN** a chat completion is requested from the stub with no script override
- **THEN** the response content is the configured Lorem ipsum text
- **AND** the completion ends with an EOS-driven `stop` finish reason unless `max_tokens` is reached first

#### Scenario: Scripted tool-call completion

- **WHEN** the stub is started with `--tpu-stub-text` containing Qwen4 tool-call syntax
- **THEN** the server’s existing tool parser observes the corresponding tool-call tokens
- **AND** the response reports the expected tool-call structure

#### Scenario: Repeat requests are identical

- **WHEN** the same prompt is submitted twice to the same stub server
- **THEN** both responses contain the same text and finish reason

### Requirement: Stub sync and eval preserve ds4 session semantics

The TPU session MUST preserve ds4’s sync/eval contract: `sync` leaves logits for the first completion token; `eval` consumes one token and leaves logits for the next; checkpoint position advances exactly with emitted tokens.

#### Scenario: First completion token comes from sync

- **WHEN** `ds4_session_sync` completes for a stub session
- **THEN** the logits correspond to the first script token or EOS
- **AND** the server’s first sampled token is not a dummy pre-token

#### Scenario: Decode advances the script

- **WHEN** `ds4_session_eval` is called for each emitted token
- **THEN** the session position advances by one
- **AND** the logits advance to the next script token or EOS
- **AND** the host checkpoint token vector matches the emitted token history

### Requirement: TPU capabilities are reported honestly

The TPU backend SHALL report only capabilities it implements. The stub MUST report no vision, no MTP, no tensor parallelism, no distributed execution, and no SSD streaming.

#### Scenario: Capability-dependent server paths are disabled

- **WHEN** the server queries the TPU engine for vision, MTP, TP, distributed, or SSD capability
- **THEN** the engine reports false or zero for each unsupported capability
- **AND** the server does not enter those code paths

#### Scenario: Model list reflects text-only Qwen4

- **WHEN** a Qwen4 GGUF is loaded with the TPU stub
- **THEN** `/v1/models` advertises the Qwen4 text model aliases
- **AND** it does not advertise vision input support

### Requirement: Real bmodel execution is rejected until implemented

The TPU backend MUST NOT silently accept a bmodel and pretend to execute it. Until the bmodel executor lands, `--tpu --bmodel FILE` MUST fail with a clear diagnostic, and the stub MUST require an explicit stub mode.

#### Scenario: Bmodel path is rejected

- **WHEN** a user starts the TPU backend with `--bmodel FILE` but without a real executor
- **THEN** startup fails with a message stating that bmodel execution is not implemented
- **AND** the server does not advertise a working model

#### Scenario: Stub mode is explicit

- **WHEN** a user starts the TPU backend without `--tpu-stub`
- **THEN** startup fails unless a working bmodel executor exists
- **AND** the deterministic stub is not selected implicitly

### Requirement: Disk KV is disabled in the stub

The stub SHALL return a zero-byte payload so disk KV caching is disabled. It MUST NOT write a stub payload that another backend could later accept as valid KV state.

#### Scenario: Stub skips kvstore

- **WHEN** the server asks the TPU stub session for its payload size
- **THEN** the stub returns zero
- **AND** `ds4_kvstore` does not store a stub checkpoint

#### Scenario: No fake cache hit

- **WHEN** a request reuses a prompt prefix in the stub
- **THEN** live in-session prefix reuse may occur
- **AND** no disk-cache hit is reported for stub data

### Requirement: Unsupported TPU features fail clearly

The TPU backend SHALL reject unsupported options and inputs with actionable errors instead of ignoring them or falling through to another backend.

#### Scenario: Unsupported flags are rejected

- **WHEN** the TPU backend is combined with `--ssd-streaming`, `--tensor-parallel`, distributed role options, or `--gpu-vram`
- **THEN** startup fails with an error naming the unsupported option
- **AND** the server does not start in a partially configured state

#### Scenario: Image requests are rejected cleanly

- **WHEN** an image-bearing request is sent to the text-only TPU stub
- **THEN** the server returns the existing unsupported-modality error
- **AND** no vision encoder path is invoked

### Requirement: Stub contract is testable without libbmrt or full weights

The TPU stub SHALL be testable as an independent module and through the server without libbmrt and without loading the full Qwen4 weights. A sparse/tokenizer-only Qwen4 GGUF fixture MUST be provided for CI, or the dependency MUST be documented as a follow-up with a local-GGUF fallback.

#### Scenario: Standalone module test

- **WHEN** a unit test opens the stub with a synthetic vocabulary and script
- **THEN** it can create a session, sync, eval, and assert deterministic logits without ds4 internals or a device

#### Scenario: Server contract test

- **WHEN** the TPU stub server is started with a tokenizer/config GGUF fixture
- **THEN** it serves `/v1/models`, chat completions, SSE, and tool-call replay without the full model weights

### Requirement: Diagnostic delay is limited to stub mode

The stub MAY provide a diagnostic `--tpu-stub-delay-ms` option to make cancellation and timeout tests deterministic. The option MUST be rejected outside stub mode and MUST NOT affect production execution.

#### Scenario: Delay accepted only in stub mode

- **WHEN** `--tpu-stub-delay-ms` is used with `--tpu-stub`
- **THEN** the stub delays between prefill/eval steps
- **AND** cancellation and SSE keepalive tests can observe mid-generation interruption

#### Scenario: Delay rejected for real execution

- **WHEN** `--tpu-stub-delay-ms` is used without `--tpu-stub`
- **THEN** startup fails with a clear diagnostic
