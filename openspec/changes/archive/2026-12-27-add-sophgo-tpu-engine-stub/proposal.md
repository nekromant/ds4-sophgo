## Why

The ds4-sophgo port needs a runnable TPU execution seam before any bmodel work can begin. Today `ds4.c` contains the entire engine, session, tokenizer, chat/tool rendering, and sampling logic; the public `ds4.h` boundary is server-facing, not a backend plugin interface. Replacing `ds4_engine`/`ds4_session` wholesale would force the tokenizer, checkpoint, and payload layers to be extracted or duplicated. A deterministic stub behind an internal execution module validates the OpenAI/tool/SSE path now and establishes the exact contract the real bmodel implementation will fill later.

## What Changes

- Add `DS4_BACKEND_TPU` to the backend enum and backend-name mapping.
- Add an internal TPU execution module under `tpu/` with a narrow C ABI (`tpu/engine.h`); the public `ds4.h` engine/session ABI is preserved.
- Add a deterministic stub engine that returns host-tokenized Lorem ipsum by default, with `--tpu-stub-text` override and a diagnostic `--tpu-stub-delay-ms`.
- Add session dispatch for the TPU backend: create/free/reset/sync/eval/logits, progress, cancellation, and host checkpoint bookkeeping.
- Add `--tpu`, `--tpu-stub`, `--tpu-stub-text`, and `--bmodel` options to server and CLI, plus help text.
- Add a `make tpu` build target that compiles `ds4.c` with `-DDS4_NO_GPU -DDS4_ENABLE_TPU` and links `ds4-server` and `ds4` without GPU libraries.
- Report TPU capabilities honestly (no vision, MTP, tensor parallel, distributed, or SSD streaming); reject unsupported flags clearly and reject `--bmodel` until the real executor exists.
- Return `payload_bytes = 0` for the stub so disk KV is disabled; the real TPU KV payload is deferred to B4.
- Add unit and HTTP contract tests, plus a sparse/tokenizer-only Qwen4 GGUF fixture for CI.
- Document the module and correct the roadmap wording from “adapter implementing `ds4.h`” to “internal execution module behind `ds4.h`”.

## Capabilities

### New Capabilities

- `sophgo-engine`: Defines the internal TPU execution contract, the deterministic stub behavior, reuse of ds4’s tokenizer/chat/sampling host layer, build isolation, capability honesty, payload namespace, and clear failure behavior for real bmodel execution and unsupported features.

### Modified Capabilities

<!-- None. Existing fork-workspace requirements are unchanged. -->

## Impact

- **Public API**: `ds4.h` gains `DS4_BACKEND_TPU` and TPU-specific engine options; existing engine/session function signatures are unchanged.
- **Core**: `ds4.c` gains guarded TPU dispatch branches for engine open/close, session create/free/reset/sync/eval, logits, and capability reporting.
- **Frontends**: `ds4_server.c`, `ds4_cli.c`, and `ds4_help.c` gain TPU flags/help; CLI greedy routing is forced through sessions for TPU.
- **Build**: new `tpu/` module and `make tpu` target; existing Metal, CUDA, ROCm, and CPU targets are untouched.
- **Testing**: new stub unit tests and server contract tests; a Qwen4 sparse/tokenizer-only GGUF fixture enables CI without the full 61.7 GiB model.
- **Docs**: new `tpu/README.md` and Sophgo build/run notes; `ROADMAP.md` wording corrected to keep the public ABI and add an internal module.
- **Dependencies**: no libbmrt/libsophon linkage in this change; integration tests require a Qwen4 GGUF for tokenizer/config metadata.
- **Non-goals**: bmodel execution, PP, int8 KV, expert streaming, vision, MTP, speculative decoding, tensor parallelism, distributed inference, real model quality, compiler changes, tokenizer extraction, and a C++ engine port.
