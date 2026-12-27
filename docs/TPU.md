# Sophgo TPU build and run notes

[README](../README.md) | [Serving](SERVER.md) | [TPU module README](../tpu/README.md)

The Sophgo TPU backend keeps the public ds4 engine/session ABI and delegates
execution to the internal `tpu/` module. This change is the pre-hardware step:
the vendored libsophon runtime is compiled and linked, a real bmodel is parsed,
and the device is probed. Real prefill/decode, logits, and KV payload I/O are
deferred until the bmodel executor lands.

## Two-artifact deployment model

A TPU deployment has two artifacts:

| Artifact | Role |
| --- | --- |
| Qwen4 GGUF (`-m`) | Configuration, vocabulary, chat/tool syntax, stop tokens, model aliases; the host tokenizer stays here |
| bmodel (`--bmodel`) | Device weights and execution plan |

The GGUF is required. A bmodel does not carry ds4’s tokenizer, so the host
keeps the existing Qwen4 tokenizer and renderer. In normal mode the bmodel is
required; `--inspect` may omit it to report runtime/device information only.

## Vendored runtime

The build uses `tpu/vendor/libsophon/`:

```
tpu/vendor/libsophon/
  include/           # pinned public libsophon ABI headers
  lib/x86_64/        # reference libbmrt.so.1.0 + libbmlib.so.0 (PCIe)
  lib/aarch64/       # reference libbmrt.so.1.0 + libbmlib.so.0 (SoC)
  LICENSE            # Apache-2.0
  README.md          # provenance, version strings, ABI notes
```

No system libsophon package or SDK installation is used. The Makefile selects
the library by `uname -m` and fails clearly on anything other than x86-64 or
aarch64. `make tpu` is Linux-only; `make` and `make cpu` are unchanged.

`make tpu` produces `./ds4` and `./ds4-server`, links the vendored runtime with
an executable-relative rpath, and adds `-lstdc++` for the tiny exception guard.
A device driver is required only for real device access, not for building,
linking, or parsing a bmodel.

## Public surface

Normal startup requires both the GGUF and the bmodel:

```sh
./ds4 -m qwen4.gguf --tpu --bmodel model.bmodel -p "hello" --temp 0
./ds4-server -m qwen4.gguf --tpu --bmodel model.bmodel
```

Without a device, startup parses the bmodel and fails with:

```
ds4: no Sophgo device found; install the driver and connect a supported device
```

The server does not bind or serve in that state. With a device present, the
runtime opens the device, loads the bmodel, and enumerates its nets, then
normal startup fails with a clear “TPU execution is not implemented yet”
diagnostic so the server never starts half-working.

Inspect mode is the hardware-free diagnostic path:

```sh
# Runtime version and device count only
./ds4 -m qwen4.gguf --inspect --tpu

# Parse a bmodel and report its memory sizes
./ds4 -m qwen4.gguf --inspect --tpu --bmodel model.bmodel

# With a device: also load and list nets, without inference
./ds4 -m qwen4.gguf --inspect --tpu --bmodel model.bmodel
```

The summary prints the existing GGUF summary plus:

- `TPU runtime:` the libbmrt version string,
- `TPU devices:` the `bm_dev_getcount` result or “no Sophgo device”,
- `TPU bmodel:` the parsed artifact and its instruction / variable-instruction /
  neuron / coefficient / I/O memory sizes,
- `TPU nets:` the net count and names when a device loaded the bmodel.

`--inspect --tpu --bmodel FILE` exits 0 when the artifact parses and nonzero
for a missing, empty, garbage, or truncated file. The C++ guard converts
libbmrt’s exception into an actionable “invalid bmodel” error; the process does
not abort or dump core.

The removed stub flags `--tpu-stub`, `--tpu-stub-text`, and
`--tpu-stub-delay-ms` are rejected as unknown options.

## Behavior

- The bmodel is parsed before any device work; invalid files fail first.
- `bm_dev_getcount` absence is a clean zero, not a crash.
- Session creation, sync, eval, and logits return “TPU execution is not
  implemented yet”.
- The pre-executor payload size is zero. Saving or loading a TPU payload fails
  with “TPU has no serializable KV payload yet”, so `ds4_kvstore` cannot store
  a fake TPU checkpoint or report a fake cache hit.
- No vision, MTP, tensor parallelism, distributed execution, or SSD streaming.
  Combining TPU with `--ssd-streaming`, `--tensor-parallel`, distributed
  options, or `--gpu-vram` fails at startup.
- `/v1/models` remains text-only for the Qwen4 model aliases; image requests
  receive the existing unsupported-modality error.

## Tests

The hardware-free suite takes paths from the environment and skips cleanly
when they are absent:

```sh
export DS4_TPU_TEST_GGUF=gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.sparse.gguf
export DS4_TPU_TEST_BMODEL=/path/to/valid.bmodel
export DS4_TPU_TEST_TRUNCATED_BMODEL=/path/to/truncated.bmodel
make test-tpu-link
make test-tpu-bmodel
```

`make test-tpu-link` checks `readelf -d` for `libbmrt`/`libbmlib` and
`nm -D --undefined-only` for `bmrt_get_bmodel_info`, `bm_dev_getcount`, and
`bmrt_load_bmodel` in both binaries.

`make test-tpu-bmodel` runs the direct runtime test and the CLI/inspect suite.
It covers a valid parse, a missing artifact, the truncated negative fixture,
normal no-device startup for both binaries, and the removed stub flags. HTTP,
API, SSE, and tool tests that need generated tokens are skipped with an
explicit message until a device and the bmodel executor exist; they are not
silently stubbed.

### Fixtures

- Valid local reference bmodels:
  - `reference/sophon-demo/application/LLM_api_server/models/BM1684X/chatglm3-6b_int4.bmodel` (4.19 GB)
  - `reference/sophon-demo/application/LLM_api_server/models/BM1684X/qwen2-7b_int4_seq512_1dev.bmodel` (4.97 GB)
- Negative fixture:
  `reference/sophon-demo/sample/Qwen/models/BM1684X/qwen2-7b_int4_seq512_1dev.bmodel`
  (285 MB) is an exact truncated prefix of the full Qwen2 file. libbmrt
  rejects it; the test asserts a clean error and no crash.
- Hardware-day candidate: `qwen2.5-1.5b_int4_seq512_1dev.bmodel` via `dfss`
  (~1 GB).
- The sparse Qwen4 GGUF fixture is generated by
  `tests/make_sparse_qwen4_gguf.py` (or `make qwen4-sparse-fixture`). It keeps
  the real metadata/tokenizer prefix and a sparse tensor body.

No multi-GB bmodel is committed.

### Observed hardware-free matrix

Recorded on a Linux x86-64 host with no Sophgo driver or device, using the
fixtures above:

| Check | Exit | Observed message |
| --- | --- | --- |
| `make test-tpu-link` | 0 | `test-tpu-link: OK` |
| `--inspect --tpu --bmodel <valid>` | 0 | `TPU runtime: ...`, `TPU devices: 0`, `TPU bmodel memory: instruction=... neuron=...` |
| `--inspect --tpu --bmodel <truncated>` | 1 | `ds4: invalid bmodel ...: failed to construct` |
| `--tpu --bmodel <valid>` (CLI, no device) | 1 | `ds4: no Sophgo device found; ...` |
| `--tpu --bmodel <valid>` (`ds4-server`, no device) | 1 | same device error; no bind |
| `--tpu-stub*` | 2 | `ds4: unknown option: --tpu-stub...` |
| `--tpu` without `--bmodel` | 2 | `ds4: TPU backend requires --bmodel FILE` |
| `--bmodel` without `--tpu` | 2 | `ds4: --bmodel requires --tpu` |
| `make test-tpu-bmodel` (no fixture env) | 0 | `SKIP` for artifact paths; version/device probes still run |

## Hardware prerequisites

Device access needs the Sophgo kernel driver/firmware and a supported PCIe or
SoC host. The first hardware run should validate the `bm_net_info_t` ABI,
device load, and net enumeration. Real execution, KV/state layout, net-name
mapping to ds4, and payload I/O remain the next change.
