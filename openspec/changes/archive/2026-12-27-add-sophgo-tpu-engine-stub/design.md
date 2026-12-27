## Context

`ds4.c` is a 96k-line model-specific inference engine. Its public header, `ds4.h`, looks like a narrow engine boundary, but `struct ds4_engine` and `struct ds4_session` are private to `ds4.c`, and the tokenizer, chat/tool rendering, sampling, checkpoint/prefix logic, and KV payload framing all read those private structs. The existing “backends” are branches inside `ds4.c`; the CPU backend is the same file compiled with `-DDS4_NO_GPU`.

The roadmap originally described a new C++20 adapter implementing `ds4.h`. Research showed that this is the more intrusive path: it would require extracting or duplicating roughly 6,200 lines of tokenizer/chat/model-config logic, and an out-of-tree adapter cannot allocate the private session struct. The least intrusive path is to keep `ds4_engine`/`ds4_session` as the host objects and add a new internal TPU execution module behind them.

The Sophgo reference tree confirms the eventual execution shape: a bmodel is a bag of named nets (`embedding`, `block_<i>`, `block_cache_<i>`, `lm_head`, optional `greedy_head`/`sample_head`), with prefill and decode launches, runtime-owned KV/state memory, and optional multi-device/PP layouts. libbmrt exposes a C API, so the stub and likely the bmodel core can stay in C. The local reference snapshot does not contain `cpp_demo_pp`, and the public Qwen3.5 history-KV/chunked-prefill path is incomplete; PP and chunked prefill remain B3/B6/B7 risks, not stub blockers.

## Goals / Non-Goals

**Goals:**

- Add a TPU execution module (`tpu/engine.h`, `tpu/engine.c`) behind the existing public engine/session ABI.
- Provide a deterministic stub that lets the OpenAI Chat, Responses, Anthropic, SSE, tool-call, and KV-store paths run end-to-end before bmodel work.
- Prove build isolation: `make tpu` builds `ds4-server` and `ds4` without CUDA/Metal libraries or libbmrt.
- Keep the host layer authoritative: Qwen4 tokenizer, chat/tool syntax, sampling, stop tokens, checkpoint tokens, prefix logic, and payload framing stay in `ds4.c`.
- Report capabilities honestly so the server never enters vision, MTP, tensor-parallel, distributed, or SSD paths for the stub.
- Record the payload/model-id isolation decision now so B4 cannot accidentally collide with Metal/CUDA checkpoints.

**Non-Goals:**

- Loading or executing a bmodel.
- PP=3, int8 KV, expert streaming, vision, MTP, speculative decoding, tensor parallelism, or distributed inference.
- Real model quality or KLD evaluation.
- Compiler/converter changes or tokenizer extraction.
- A C++ engine port.
- Replacing the public `ds4_engine`/`ds4_session` objects.

## Decisions

### D1: Keep `ds4_engine`/`ds4_session`; add an internal module

The public ABI stays in `ds4.c`. A new `DS4_BACKEND_TPU` branch dispatches execution to `ds4_tpu_*` functions. The host still allocates the session shell, checkpoint token vector, logits, and sample buffers.

**Why not a standalone `ds4.h` adapter:** it would have to reproduce the tokenizer/chat/checkpoint/payload layers or extract them from `ds4.c`; both are larger and riskier than adding guarded branches. **Why not link-time symbol replacement:** the session struct is private, so a replacement cannot safely own it.

### D2: The TPU backend is non-graph

`ds4_backend_uses_graph(TPU)` remains false. TPU does not use `metal_graph_*`, `ds4_gpu_init`, OOM scoring, or graph memory estimates. This keeps a `-DDS4_NO_GPU` build free of GPU symbols and prevents accidental routing into Metal/CUDA code.

### D3: The stub is C; C++ is deferred

`tpu/engine.h` exposes only C types and `extern "C"`-compatible functions. The stub is C and links without a C++ runtime. If the bmodel implementation or PP orchestration later benefits from C++, it can be compiled as C++ behind the same C ABI. This preserves the `AGENT.md` “no C++” rule for the core while leaving the door open.

### D4: Host owns semantics, module owns execution

Host (`ds4.c`): Qwen4 GGUF config/vocab, tokenizer, chat/tool rendering, sampling/penalties/argmax, stop tokens, checkpoint tokens, prefix/reuse/rewind decisions, KV-store outer framing, progress/cancel callback storage.

Module (`tpu/`): bmodel/runtime/device lifetime, net discovery, prefill/decode sequencing, KV/state allocation and offsets, mask/position construction, logits staging, payload body, host n-gram upload.

### D5: The stub emits a host-tokenized script

The module does not own a tokenizer. On each `ds4_session_sync`, the host tokenizes the configured stub text with `ds4_tokenize_rendered_chat` and passes token IDs to `ds4_tpu_session_set_script`. The module resets its script cursor on sync.

- Default text: one ASCII Lorem ipsum sentence.
- Override: `--tpu-stub-text`.
- Special-token scripts: the rendered-chat tokenizer recognizes `<tool_call>`, `<think>`, etc., so tool/reasoning contract tests work.
- Logits: one-hot with a large finite margin (chosen token ~1000, others 0) so sampling is deterministic even at positive temperature.
- EOS: after the last script token, the next logits point to EOS.
- `sync` must leave logits for the **first completion token**; `eval` consumes the sampled token and produces the next. This avoids the off-by-one that would prepend a dummy token.

### D6: Capability honesty and fail-closed gates

The stub reports `has_vision=false`, `has_mtp=false`, `mtp_draft_tokens=0`, `tp`/distributed/SSD false, `can_eval_argmax=false`, `has_output_head=true`, `routed_quant_bits=4`, and a TPU-specific stable model id. The Qwen4 admission gate accepts `DS4_BACKEND_TPU` but keeps all other Qwen4 restrictions. Unsupported flags fail with clear errors rather than being silently ignored.

### D7: Stub payload is zero; B4 owns the real KV payload

`ds4_tpu_session_payload_bytes` returns 0, so `ds4_kvstore` skips the stub. Live prefix reuse within a session still works through host checkpoint tokens. The design records a distinct TPU model-id bit and payload magic/version for B4 so TPU and GPU checkpoints can never be confused.

### D8: Build isolation

Add `tpu/engine.c` and a `make tpu` target that mirrors `make cpu`:

- `ds4_tpu.o` compiled from `ds4.c` with `-DDS4_NO_GPU -DDS4_ENABLE_TPU`.
- Reuse `ds4_server_cpu.o`, `ds4_cli_cpu.o`, `ds4_help.o`, `ds4_kvstore.o`, `rax.o`, `ds4_gpu_args_cpu.o`, and the existing CPU support objects.
- Link `tpu/engine.o`.
- Build `ds4-server` and `ds4`.
- Do not modify `CORE_OBJS`, `CPU_CORE_OBJS`, CUDA/ROCm/Metal targets, or existing binaries.

### D9: The Qwen4 GGUF remains the config/tokenizer artifact

A bmodel does not carry ds4’s tokenizer. The TPU server still takes `-m <qwen4.gguf>` for config, vocab, chat/tool syntax, stop tokens, and model aliases. The bmodel is a second artifact added in B3. The stub uses the GGUF metadata only and does not upload weights.

### D10: CI uses a sparse/tokenizer-only Qwen4 GGUF fixture

Integration tests should not require the 61.7 GiB model. Add a fixture generator producing a Qwen4 GGUF with real tokenizer/config metadata and zero-weight tensors, analogous to the existing V4.1 sparse fixture. If the fixture proves infeasible in this change, fall back to a local Qwen4 GGUF for B1 and keep the fixture as a follow-up.

### D11: Integration seam

The TPU branches are additive and guarded by `DS4_ENABLE_TPU`:

| Area | Function / point |
|---|---|
| Backend identity | `ds4_backend` enum, `ds4_backend_name` |
| Engine admission | Qwen4 `backend_ok`, engine open/close |
| Session lifecycle | create/free/reset/sync/eval/logits |
| Greedy routing | `ds4_session_eval_argmax`, `ds4_engine_generate_argmax`, CLI session selection |
| Capabilities | vision/MTP/TP/SSD/model-id/quant-bits/memory estimate |
| Frontends | `--tpu`, `--tpu-stub`, `--tpu-stub-text`, `--tpu-stub-delay-ms`, `--bmodel` |
| Build | `make tpu`, `tpu/engine.o`, `ds4_tpu.o` |

### D12: Diagnostic delay only in stub mode

`--tpu-stub-delay-ms N` makes prefill/eval sleep between steps so cancellation, SSE keepalive, and timeout tests are deterministic. It is accepted only with `--tpu-stub`; it is not a production semantic.

## Risks / Trade-offs

| Risk | Mitigation |
|---|---|
| Qwen4 admission rejects TPU | Add TPU to `backend_ok`; keep non-graph and all other feature rejections |
| `generate_argmax` silently falls into CPU compute | Force TPU through the session path in CLI; add a regression test |
| Payload collision with Metal/CUDA checkpoints | Stub returns 0 payload; record distinct TPU model-id/tag for B4 |
| Global model shape and instance lock | One engine per process; document; keep tokenizer/config GGUF-based |
| Server assumes Metal/CUDA for Qwen4/MTP/vision/TP | Return false/0 capabilities; reject flags; test `/v1/models` and image 400 path |
| Chunked prefill/history KV not proven in public reference | Keep stub single-pass; validate with a real bmodel in B3/B6 |
| Qwen4 state-tensor naming/order unknown | Compiler contract task in B3; module fails closed on mismatch |
| PP not present in local reference snapshot | Design stage-aware ABI now; treat PP as B7 |
| Device topology/runtime family unknown | B0 hardware probe; abstract bmrt vs tpuv7 behind `tpu/bmodel.c` |
| Logits host copy cost | Acceptable for stub; measure at B3; consider device argmax later |
| Batched concurrency vs process-wide inference lock | Use sequential `ds4_sessions_eval_batch` fallback; respect the lock |
| Fixture creation more complex than expected | Fall back to local GGUF for B1; fixture becomes a follow-up |
| Feature creep into bmodel/PP | Proposal and tasks explicitly cap scope at the stub |

## Migration Plan

1. Land the additive change behind `DS4_ENABLE_TPU`; existing targets and tests are untouched.
2. Add `make tpu`; verify `make`, `make cpu`, and the TPU build independently.
3. Run the stub contract suite; keep it separate from quality gates.
4. Roll back by building without `DS4_ENABLE_TPU`; no data migration or public ABI removal is involved.
5. Update `ROADMAP.md` wording and add `tpu/README.md` / Sophgo run notes in the same change.

## Open Questions

- Exact Qwen4 bmodel state-tensor naming/order (K, V, indexer-K, block-key, PLE history, linear conv/recurrent state) — B3/compiler.
- Whether the compiler can support chunked prefill with history KV — B3/B6.
- PP=3 bmodel layout and stage handoff format — B7; local reference lacks a demo.
- SC7 HP75-I device topology (unified vs 3 × 16 GB) and `bmrt` vs `tpuv7` runtime family — B0 hardware probe.
- Feasibility of a sparse/tokenizer-only Qwen4 GGUF fixture for CI — test infrastructure.
- Whether to add `ds4-agent` to the `make tpu` target later — B8.
