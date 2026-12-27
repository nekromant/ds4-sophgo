## Why

The TPU backend is still a link-free deterministic stub: it never touches libbmrt, never parses a bmodel, and rejects `--bmodel`. The next step needs the public Sophgo runtime compiled into `ds4`/`ds4-server` and a real bmodel artifact validated before hardware is available. This is the last change that can be completed without a device.

## What Changes

- Vendor the Sophgo runtime ABI headers and the x86-64 PCIe / aarch64 SoC `libbmrt` + `libbmlib` binaries under `tpu/vendor/libsophon/`, with pinned provenance and an Apache-2.0 license note.
- Add a `tpu/bmodel` runtime layer that reports the libbmrt version, counts/opens devices, parses a bmodel with `bmrt_get_bmodel_info`, and can load/enumerate nets when a device exists.
- Add a tiny C++ exception guard around `bmrt_get_bmodel_info` so missing, truncated, or garbage bmodels become clean errors instead of aborting the process.
- Make `--tpu --bmodel FILE` the real TPU path: parse the bmodel, probe the device; without a device fail clearly, with a device load/enumerate nets and then report that execution is not implemented yet.
- Extend `--inspect` for TPU: print the existing GGUF summary plus libbmrt version, device count, and bmodel parse/memory sizes; exit successfully when the artifact parses. If a device is present, load and list nets without running inference.
- **BREAKING** remove `--tpu-stub`, `--tpu-stub-text`, `--tpu-stub-delay-ms`, the deterministic stub engine, and stub-only tests. `--tpu` now requires `--bmodel` unless `--inspect` is used.
- Replace stub tests with build/link checks, valid-bmodel parse tests, clean-failure tests for a truncated bmodel, and no-device startup failures. HTTP/API contract tests that need generated tokens are skipped until hardware.
- Update `docs/TPU.md`, `tpu/README.md`, `ROADMAP.md`, and the OpenSpec specs to describe the new public surface and the hardware prerequisite.

## Capabilities

### New Capabilities

- `sophgo-runtime`: Defines the vendored libsophon runtime, build/link guarantees, bmodel artifact parsing, device probing, clean failure behavior, and the boundary that keeps bmrt replaceable by a future tpuv7 runtime.

### Modified Capabilities

- `sophgo-engine`: Changes the public TPU surface from an explicit stub to `--tpu --bmodel`, removes stub requirements and diagnostic stub flags, adds the `--inspect` summary path, and requires honest no-device / execution-not-implemented behavior.

## Impact

- **Build**: `make tpu` links the vendored `libbmrt`/`libbmlib` with an `$ORIGIN` rpath and a C++ exception-guard object. It remains independent of CUDA/Metal/ROCm and of a system libsophon installation, but becomes Linux-only. A device driver is required only for real device access.
- **Code**: new `tpu/bmodel.{h,c}` and `tpu/bmodel_guard.cpp`; `tpu/engine.{h,c}` replaces the stub with a real runtime skeleton; `ds4.c`, `ds4_cli.c`, `ds4_server.c`, and `ds4_help.c` change the TPU flags and summary path; `Makefile` gains vendor include/link/check rules.
- **Tests**: stub unit and server-contract tests are removed. New tests cover the link, `--inspect` parsing, no-device failure, and clean rejection of a truncated bmodel. Server chat/SSE/tool tests are skipped until a device exists.
- **Dependencies**: vendored libbmrt 1.0.0 / libbmlib (public libsophon ABI headers, reference runtime binaries). No full Qwen4 bmodel is required; a local reference bmodel or sparse metadata fixture is used.
- **Non-goals**: real prefill/decode execution, KV/state allocation, logits, payload I/O, net-name mapping to ds4, PP, expert streaming, vision, MTP, and the tpuv7 runtime. Those remain for the hardware follow-up.
