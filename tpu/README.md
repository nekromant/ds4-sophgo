# Sophgo TPU execution module

This directory is the internal TPU execution seam behind the existing public
`ds4.h` engine/session ABI. It is **not** a replacement adapter: `ds4_engine`
and `ds4_session` remain owned by `ds4.c`. A `DS4_BACKEND_TPU` branch dispatches
execution into this module while the host keeps the Qwen4 tokenizer, chat/tool
rendering, sampling, stop tokens, checkpoint bookkeeping, and KV-store framing.

This change is the pre-hardware skeleton. It links the vendored libsophon
runtime, parses a real bmodel, probes the device, and loads/enumerates nets
when a device exists. Real prefill/decode, logits, KV state, and payload I/O
are deferred until the bmodel executor lands, so session entry points fail
closed with a clear diagnostic.

## Files

| File | Purpose |
|---|---|
| `tpu/engine.h` | Narrow C ABI and opaque `ds4_tpu_engine` / `ds4_tpu_session` handles |
| `tpu/engine.c` | Engine/session policy: validate, parse, probe, load/enumerate, summary |
| `tpu/bmodel.h` | Internal runtime C ABI; no bmrt types leak to the engine/host |
| `tpu/bmodel.c` | The only file that calls libbmrt/libbmlib (version, device, parse, load, nets) |
| `tpu/bmodel_guard.cpp` | `extern "C"` `try`/`catch` around `bmrt_get_bmodel_info` |
| `tpu/vendor/libsophon/` | Pinned public headers, reference libraries, Apache-2.0 license, provenance |
| `tests/test_tpu_bmodel.c` | Direct runtime test (version/device/parse/failure) |
| `tests/test_tpu_bmodel_cli.py` | Inspect, truncated-bmodel, and no-device CLI/server tests |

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
    const char *bmodel_path;   /* required unless inspect */
    bool inspect;              /* parse/probe only; report instead of serving */
} ds4_tpu_engine_options;
```

`ds4_tpu_engine_open` order:

1. Reject normal startup without `--bmodel`.
2. Parse the bmodel with `bmrt_get_bmodel_info`. Invalid files fail first.
3. Query `bm_dev_getcount`. A missing driver/device is a clean zero.
4. If a device exists, `bm_dev_request`, `bmrt_create_ex`, `bmrt_load_bmodel`,
   and enumerate nets with `bmrt_get_network_number` / `bmrt_get_network_name`.
5. Normal mode then fails with “no Sophgo device” or “execution is not
   implemented yet”. Inspect mode succeeds and prints the summary.

The runtime layer (`bmodel.c`) owns every libbmrt/libbmlib call. `engine.c`
includes only `bmodel.h`, so a future tpuv7 runtime can replace the
implementation without touching the engine or the public `ds4.h` contract.

`libbmrt` throws a C++ `std::runtime_error` for missing, empty, garbage, and
truncated bmodels. `bmodel_guard.cpp` is the only C++ translation unit and
exists solely to convert that abort into an `invalid bmodel` C error. The rest
of the module stays C.

## Public surface

```sh
# Normal mode requires both artifacts
./ds4 -m qwen4.gguf --tpu --bmodel model.bmodel -p "hello" --temp 0
./ds4-server -m qwen4.gguf --tpu --bmodel model.bmodel

# Hardware-free diagnostics
./ds4 -m qwen4.gguf --inspect --tpu
./ds4 -m qwen4.gguf --inspect --tpu --bmodel model.bmodel
```

`--inspect --tpu --bmodel FILE` prints the GGUF summary, libbmrt version,
device count, bmodel memory sizes, and (with a device) the net list. It exits 0
when the artifact parses and nonzero for an invalid artifact. It never runs
inference or allocates session KV.

The removed stub flags (`--tpu-stub`, `--tpu-stub-text`,
`--tpu-stub-delay-ms`) are rejected as unknown options. `--tpu` without
`--bmodel` fails unless `--inspect` is used; `--bmodel` without `--tpu` fails.

## Behavior

- Session create, sync, eval, copy-logits, save-payload, and load-payload fail
  with a clear error. The payload size is zero, so `ds4_kvstore` skips TPU
  state and cannot report a fake cache hit.
- Capabilities stay honest: text-only, no vision, no MTP, no tensor
  parallelism, no distributed execution, no SSD streaming. `routed_quant_bits
  = 4` and `has_output_head = true` remain model-contract placeholders, not
  evidence of a working executor.
- The host still owns tokenization and chat/tool rendering; the bmodel does
  not carry ds4’s tokenizer.

## Build

```sh
make tpu
```

This is Linux-only on x86-64 or aarch64. It compiles `ds4.c` with
`-DDS4_NO_GPU -DDS4_ENABLE_TPU`, compiles `tpu/bmodel_guard.cpp` with `$(CXX)`,
and links `tpu/engine.o`, `tpu/bmodel.o`, and `tpu/bmodel_guard.o` against the
vendored `libbmrt`/`libbmlib` with an `$ORIGIN` rpath and `-lstdc++`. No system
libsophon, CUDA, Metal, ROCm, or device is required. `make` and `make cpu` do
not compile the TPU objects or define `DS4_ENABLE_TPU`.

## Tests

```sh
export DS4_TPU_TEST_GGUF=gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.sparse.gguf
export DS4_TPU_TEST_BMODEL=/path/to/valid.bmodel
export DS4_TPU_TEST_TRUNCATED_BMODEL=/path/to/truncated.bmodel
make test-tpu-link
make test-tpu-bmodel
```

The suite skips artifact tests when the environment paths are absent. The
truncated 285 MB Qwen2 fixture must produce a clean invalid-bmodel error, not
an abort or core dump. HTTP/API/SSE/tool tests that require generated tokens
are skipped until a device and the bmodel executor exist.

## Hardware prerequisites

- Sophgo kernel driver/firmware and a supported PCIe or SoC host.
- A bmodel built for the target device.
- On the first hardware run, validate `bm_net_info_t` ABI details, device
  load, and net enumeration before mapping net names/shapes to ds4’s Qwen4
  layer contract.

## Limitations / follow-ups

- Real bmodel load/execute is the next change; this module stops after load
  and net enumeration.
- PP=3, int8 KV, expert streaming, vision, MTP, speculative decoding, tensor
  parallelism, and distributed inference remain out of scope.
- The TPU payload and a distinct TPU model-id bit are reserved for the executor
  so TPU state cannot be confused with Metal/CUDA/CPU checkpoints.
