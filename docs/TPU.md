# Sophgo TPU (stub) build and run notes

[README](../README.md) | [Serving](SERVER.md) | [TPU module README](../tpu/README.md)

The Sophgo TPU backend keeps the public ds4 engine/session ABI and delegates
execution to the internal `tpu/` module. The first implementation is a
deterministic stub: it runs the OpenAI/Responses/Anthropic/SSE/tool/checkpoint
contract end-to-end without a device, bmodel, or `libbmrt`.

## Two-artifact deployment model

A TPU deployment has two artifacts:

| Artifact | Role |
| --- | --- |
| Qwen4 GGUF (`-m`) | Configuration, vocabulary, chat/tool syntax, stop tokens, model aliases; the host tokenizer stays here |
| bmodel (`--bmodel`) | Device weights and execution plan (reserved for the real executor) |

The GGUF is required now and remains required later. A bmodel does not carry
ds4’s tokenizer. The stub reads only GGUF metadata and does not upload weights.
`--bmodel` is rejected until the executor exists.

## Build

```sh
make tpu
```

This produces `./ds4` and `./ds4-server` without CUDA, Metal, ROCm, or
`libbmrt`. It compiles `ds4.c` with `-DDS4_NO_GPU -DDS4_ENABLE_TPU` and links
`tpu/engine.o`. Existing `make` and `make cpu` targets are unchanged.

## Run the stub

```sh
./ds4-server -m qwen4.gguf --tpu --tpu-stub
```

Useful stub options:

| Option | Effect |
| --- | --- |
| `--tpu-stub` | Required explicit selection of the deterministic stub |
| `--tpu-stub-text TEXT` | Host-tokenized completion text (default: one Lorem ipsum sentence) |
| `--tpu-stub-delay-ms N` | Delay between steps for cancellation/SSE tests (stub only) |

Greedy CLI generation is routed through the session path:

```sh
./ds4 -m qwen4.gguf --tpu --tpu-stub -p "hello" --temperature 0
```

## Behavior

- The first completion token comes from `ds4_session_sync`; each eval advances
  one script token and falls back to EOS.
- Logits are one-hot with a large finite margin, so sampling is deterministic.
- `/v1/models` advertises text-only Qwen4 aliases; image requests receive the
  existing unsupported-modality error.
- The stub reports `payload_bytes = 0`, so disk KV is disabled and no fake
  cache hit is produced.
- No vision, MTP, tensor parallelism, distributed execution, or SSD streaming.
  Combining TPU with `--ssd-streaming`, `--tensor-parallel`, distributed
  options, or `--gpu-vram` fails at startup.

## Tests

```sh
make qwen4-sparse-fixture
DS4_TPU_TEST_GGUF=gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.sparse.gguf make test-tpu-stub
```

`make qwen4-sparse-fixture` fetches only the GGUF metadata/tokenizer prefix
with an HTTP Range request and leaves tensor data as a sparse hole. The default
`make test` is unchanged.
