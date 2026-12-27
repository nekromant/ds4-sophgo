## 1. Backend identity and build scaffolding

- [x] 1.1 Append `DS4_BACKEND_TPU` to the `ds4_backend` enum in `ds4.h` without changing existing values
- [x] 1.2 Add TPU engine options to `ds4_engine_options`: `bmodel_path`, `tpu_stub`, `tpu_stub_text`, and `tpu_stub_delay_ms`
- [x] 1.3 Map `DS4_BACKEND_TPU` to `"tpu"` in `ds4_backend_name`
- [x] 1.4 Add a `tpu/engine.h` header declaring the internal C ABI and opaque engine/session handles
- [x] 1.5 Add a `tpu/engine.c` stub translation unit with the default Lorem ipsum text and no external runtime dependency
- [x] 1.6 Add a `ds4_tpu.o` Makefile rule compiled from `ds4.c` with `-DDS4_NO_GPU -DDS4_ENABLE_TPU`
- [x] 1.7 Add a `tpu/engine.o` Makefile rule using the C compiler
- [x] 1.8 Add a `make tpu` target that builds `ds4-server` and `ds4` without CUDA/Metal/ROCm libraries
- [x] 1.9 Confirm `make` and `make cpu` still build unchanged with `DS4_ENABLE_TPU` absent

## 2. Internal TPU module and deterministic stub

- [x] 2.1 Define `ds4_tpu_engine_options` with model metadata passed from the host (vocab, layers, hidden, context, prefill chunk, eos id, model id)
- [x] 2.2 Implement `ds4_tpu_engine_open` / `ds4_tpu_engine_close` with stub-mode validation and clear errors
- [x] 2.3 Implement session create/free/reset and per-session script storage
- [x] 2.4 Implement `ds4_tpu_session_set_script` accepting host-tokenized token IDs
- [x] 2.5 Implement one-hot logit generation with a large finite margin and EOS fallback
- [x] 2.6 Implement `ds4_tpu_session_sync` so it records position and leaves logits for the first completion token
- [x] 2.7 Implement `ds4_tpu_session_eval` so it advances the script cursor and leaves logits for the next token or EOS
- [x] 2.8 Implement `ds4_tpu_session_copy_logits`
- [x] 2.9 Implement `ds4_tpu_session_payload_bytes` returning zero and clear errors for save/load in the stub
- [x] 2.10 Implement the diagnostic delay helper used only in stub mode
- [x] 2.11 Add a standalone module unit test that opens a synthetic vocabulary, sets a script, syncs, evals, and checks logits without ds4 internals

## 3. ds4.c engine and session dispatch

- [x] 3.1 Include `tpu/engine.h` under `DS4_ENABLE_TPU` and add TPU engine/session pointers to the private structs
- [x] 3.2 Extend the Qwen4 admission gate to accept `DS4_BACKEND_TPU` while keeping SSD, TP, distributed, DSpark, power, and external-MTP rejections
- [x] 3.3 Open the TPU engine after `vocab_load` and before graph/weight setup; duplicate or reference the stub text safely
- [x] 3.4 Close the TPU engine in `ds4_engine_close`
- [x] 3.5 Add a TPU branch to `ds4_session_create` before the `DS4_NO_GPU` early return; allocate host logits/sample buffers and the TPU session
- [x] 3.6 Add TPU session teardown to `ds4_session_free`
- [x] 3.7 Add a TPU branch to `ds4_session_sync_internal` preserving checkpoint resume/reset, progress, cancellation, and script tokenization
- [x] 3.8 Add a TPU branch to `ds4_session_eval_internal` preserving checkpoint push, logits copy, and draft invalidation
- [x] 3.9 Add TPU to the `ds4_session_eval_argmax` fallback path
- [x] 3.10 Route TPU greedy CLI execution through the session path so `ds4_engine_generate_argmax` never falls into CPU compute
- [x] 3.11 Add TPU reset to `ds4_session_invalidate`
- [x] 3.12 Report TPU capabilities: no vision, no MTP, no TP, no distributed, no SSD, `routed_quant_bits = 4`, `has_output_head = true`, `prefill_cap = ctx`
- [x] 3.13 Add a TPU branch to context-memory estimation using logits, sample probabilities, checkpoint tokens, and stub overhead
- [x] 3.14 Ensure TPU payload size is zero and save/load return a clear not-implemented error if reached

## 4. Server and CLI surface

- [x] 4.1 Parse `--tpu`, `--tpu-stub`, `--tpu-stub-text`, `--tpu-stub-delay-ms`, and `--bmodel` in `ds4_server.c`
- [x] 4.2 Parse the same options in `ds4_cli.c`
- [x] 4.3 Add TPU entries to `ds4_help.c` and the backend-selection help
- [x] 4.4 Reject `--tpu --bmodel FILE` with a clear “bmodel execution is not implemented” error
- [x] 4.5 Reject `--tpu` without `--tpu-stub` or a working bmodel executor
- [x] 4.6 Reject `--tpu-stub-delay-ms` outside stub mode
- [x] 4.7 Reject TPU with `--ssd-streaming`, `--tensor-parallel`, distributed options, and `--gpu-vram`
- [x] 4.8 Ensure image-bearing requests receive the existing text-only error and never enter vision code
- [x] 4.9 Confirm `/v1/models` advertises Qwen4 text aliases and no vision modality for the stub

## 5. Tests and fixtures

- [x] 5.1 Add the standalone TPU module unit test to the build and test targets
- [x] 5.2 Add a sync/eval off-by-one test asserting the first completion token comes from sync
- [x] 5.3 Add a repeat-request determinism test
- [x] 5.4 Add a server HTTP test covering `/v1/models`, chat completions, SSE, Responses, Anthropic, and tool replay
- [x] 5.5 Add error tests for bmodel rejection, unsupported flags, and image requests
- [x] 5.6 Add a cancellation test using `--tpu-stub-delay-ms`
- [x] 5.7 Add a sparse/tokenizer-only Qwen4 GGUF fixture generator for CI, or document the local-GGUF fallback and create a follow-up task
- [x] 5.8 Add a build regression check that `make`, `make cpu`, and `make tpu` all succeed
- [x] 5.9 Add a TPU stub test target (for example `make test-tpu-stub`) without changing the default `make test`

## 6. Documentation and roadmap

- [x] 6.1 Add `tpu/README.md` documenting the internal ABI, stub behavior, flags, build/run steps, and limitations
- [x] 6.2 Add Sophgo build/run notes to the appropriate docs page, including the GGUF + bmodel two-artifact deployment model
- [x] 6.3 Update `ROADMAP.md` to say the public ABI stays and the TPU work is an internal module, not a replacement adapter
- [x] 6.4 Record the C-for-stub / C++-later decision and the distinct TPU payload/model-id namespace in the roadmap
- [x] 6.5 Note that the local reference snapshot lacks `cpp_demo_pp` and that PP remains a later validation item

## 7. Validation and cleanup

- [x] 7.1 Run `make`, `make cpu`, and `make tpu` and confirm all succeed
- [x] 7.2 Run the new TPU stub tests and the existing test suite affected by changed files
- [x] 7.3 Smoke-test the stub server manually with a Qwen4 GGUF for chat, SSE, and tool replay
- [x] 7.4 Review the diff footprint: only intended files changed; `reference/` remains untracked
- [x] 7.5 Confirm no Metal/CUDA/ROCm target or existing public ABI behavior changed
