# Sophgo TPU execution module (stub)

This directory is the internal TPU execution seam behind the existing public
`ds4.h` engine/session ABI. It is **not** a replacement adapter: `ds4_engine`
and `ds4_session` remain owned by `ds4.c`. A `DS4_BACKEND_TPU` branch dispatches
execution into this module while the host keeps the Qwen4 tokenizer, chat/tool
rendering, sampling, stop tokens, checkpoint bookkeeping, and KV-store framing.

The current implementation is a deterministic stub. It does not link
`libbmrt`/`libsophon`, does not load a bmodel, and does not touch a device.
It exists so the OpenAI Chat, Responses, Anthropic, SSE, tool-call, reasoning,
session, and checkpoint paths can run end-to-end before the real bmodel core
lands.

## Files

| File | Purpose |
|---|---|
| `tpu/engine.h` | Narrow C ABI and opaque `ds4_tpu_engine` / `ds4_tpu_session` handles |
| `tpu/engine.c` | Deterministic stub: script storage, one-hot logits, EOS fallback, diagnostic delay |
| `tests/test_tpu_stub.c` | Standalone module test (no ds4 internals, device, or weights) |

## Internal ABI

The host passes model metadata after loading the Qwen4 GGUF configuration and
vocabulary:

```c
typedef struct {
    int n_vocab;
    int n_layers;
    int n_embd;
    int ctx_size;
    uint32_t prefill_chunk;
    int eos_id;
    int model_id;
    const char *bmodel_path;   /* reserved; rejected until implemented */
    bool stub;
    const char *stub_text;
    int stub_delay_ms;
} ds4_tpu_engine_options;
```

The module owns no tokenizer. On each `ds4_session_sync`, the host renders the
configured stub text with `ds4_tokenize_rendered_chat` and installs the token
IDs through `ds4_tpu_session_set_script`. The module resets its script cursor on
sync and emits logits for the **first completion token**. Each
`ds4_tpu_session_eval` consumes one sampled token and emits logits for the next
script token, then EOS once the script is exhausted. This preserves ds4’s
sync/eval contract and avoids a dummy pre-token.

Logits are one-hot: the chosen token is `1000.0`, all others `0.0`, so sampling
is deterministic even at positive temperature. Special tokens such as
`<tool_call>` and ` thinking` work because they are produced by the host
renderer, not a second tokenizer.

## Stub behavior

- Default completion: a single ASCII Lorem ipsum sentence.
- `--tpu-stub-text TEXT` overrides the script.
- `--tpu-stub-delay-ms N` sleeps between steps for deterministic cancellation,
  SSE keepalive, and timeout tests. It is accepted only with `--tpu-stub`.
- `ds4_tpu_session_payload_bytes` returns zero. The stub writes no disk KV, so
  `ds4_kvstore` skips it and cannot produce a fake cache hit.
- `save_payload` / `load_payload` return a clear “no serializable KV payload”
  error if reached.
- Capabilities are honest: no vision, no MTP, no tensor parallelism, no
  distributed execution, no SSD streaming. `routed_quant_bits = 4`,
  `has_output_head = true`, `prefill_cap = ctx`.

## Build

`make tpu` compiles `ds4.c` as a non-graph object with
`-DDS4_NO_GPU -DDS4_ENABLE_TPU`, links `tpu/engine.o`, and produces
`./ds4` and `./ds4-server` without CUDA/Metal/ROCm or libbmrt.

```sh
make tpu
```

Existing targets are untouched:

```sh
make          # platform default (Metal on macOS, CUDA/ROCm on Linux)
make cpu      # CPU-only frontends
```

`DS4_ENABLE_TPU` is absent from both, so the TPU module is not compiled into
those binaries.

## Run

The TPU server still takes the Qwen4 GGUF for configuration, vocabulary, chat
and tool syntax, stop tokens, and model aliases. The bmodel is a second,
future artifact. The stub uses only the GGUF metadata.

```sh
./ds4-server -m qwen4.gguf --tpu --tpu-stub
```

Override the stub text for a tool-call contract test:

```sh
./ds4-server -m qwen4.gguf --tpu --tpu-stub \
  --tpu-stub-text '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
```

Diagnostic delay for cancellation/SSE tests:

```sh
./ds4-server -m qwen4.gguf --tpu --tpu-stub --tpu-stub-delay-ms 50
```

Greedy CLI generation is routed through the session path so
`ds4_engine_generate_argmax` never falls back to CPU compute:

```sh
./ds4 -m qwen4.gguf --tpu --tpu-stub -p "hello" --temperature 0
```

## Tests

```sh
make test-tpu-stub
```

The standalone test opens a synthetic vocabulary, installs a script, checks
that the first completion token comes from sync, advances through eval, checks
EOS fallback, verifies determinism, and exercises the closed failure modes.
`make test` is unchanged.

## Failure behavior

- `--tpu --bmodel FILE` fails with “bmodel execution is not implemented”.
- `--tpu` without `--tpu-stub` fails until a working bmodel executor exists.
- `--tpu-stub-delay-ms` outside stub mode fails.
- `--tpu` with `--ssd-streaming`, `--tensor-parallel`, distributed options, or
  `--gpu-vram` fails with an error naming the unsupported option.
- Image-bearing requests receive the existing text-only unsupported-modality
  error because `has_vision` is false; no vision encoder is invoked.

## Limitations / follow-ups

- Real bmodel loading and execution are deferred.
- PP=3, int8 KV, expert streaming, vision, MTP, speculative decoding, tensor
  parallelism, and distributed inference are out of scope for the stub.
- The stub KV payload is zero. The real TPU payload and a distinct TPU
  model-id bit are reserved for B4 so TPU state cannot be confused with
  Metal/CUDA/CPU checkpoints.
- A sparse/tokenizer-only Qwen4 GGUF fixture is generated by
  `tests/make_sparse_qwen4_gguf.py` (or `make qwen4-sparse-fixture`). It keeps
  the real metadata/tokenizer prefix and a sparse tensor body, so CI does not
  need the 61.7 GiB file. A local full Qwen4 GGUF also works.
- C is used for the stub; the real bmodel core may be compiled as C++ later
  behind the same `extern "C"` ABI.
