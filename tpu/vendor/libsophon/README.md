# Vendored Sophgo libsophon runtime

This directory is a self-contained copy of the public Sophgo runtime ABI
headers and the reference `libbmrt` / `libbmlib` shared libraries used by
`make tpu`. It is the only runtime dependency of the TPU build: no system
libsophon package, SDK installation, or `reference/` checkout is required.

## Provenance

### Headers

- Upstream: <https://github.com/sophgo/libsophon>
- Pinned commit: `1547b32663153698487ac1e7baa40bcc0cd83cff`
  (`update libsophon to v26.03.01 release`, 2026-05-13)
- Paths:
  - `tpu-runtime/include/bmdef.h`
  - `tpu-runtime/include/bmruntime_interface.h`
  - `bmlib/include/bmlib_runtime.h`
- License: Apache-2.0 (see `LICENSE`).

The headers are used only to compile `tpu/bmodel.c` and
`tpu/bmodel_guard.cpp`. The engine, host, CLI, and server layers include only
`tpu/bmodel.h` / `tpu/engine.h`, so replacing this runtime later stays a
one-file change.

### Reference libraries

The shared libraries are the reference builds that ship with the public
`sophgo/LLM-TPU` support tree:

| Host | Source directory | Files |
| --- | --- | --- |
| x86-64 PCIe | `reference/LLM-TPU/support/lib_pcie` | `libbmrt.so.1.0`, `libbmlib.so.0` |
| aarch64 SoC | `reference/LLM-TPU/support/lib_soc` | `libbmrt.so.1.0`, `libbmlib.so.0` |

Both use the same libbmrt version string:

- x86-64: `libbmrt_version:1.0.0, branch:master,commit:0d7bcf00 ,compiled on 20250624-16:23:08.`
- aarch64: `libbmrt_version:1.0.0, branch:master,commit:0d7bcf00 ,compiled on 20250624-16:25:24.`

SHA-256:

```
9d435db0e7b209a98b9742771ba8085390e991cfda342ab83a99fc84f97344de  lib/x86_64/libbmrt.so.1.0
7fbf9977105fe3c35a0d38e72a7a69e33f9431b45d69a45c7d697960a4cb848e  lib/x86_64/libbmlib.so.0
3c78dbc025874ac8ee36ae47871eeadfe7e57a50e9dddc87e746a4f1608919d6  lib/aarch64/libbmrt.so.1.0
dabf3382122428f71abe8f35e113f6327efe1a5bdd08fe4faf2b4d606b3e23ed  lib/aarch64/libbmlib.so.0
```

`libbmrt.so` and `libbmlib.so` are kept as symlinks to the `.so.1.0` and
`.so.0` names so the linker and loader resolve the same ABI.

## ABI notes

- The public headers are newer than the reference binary. The fields this
  change reads from `mem_info_t` (`instruction_mem`, `variable_instruction_mem`,
  `neuron_mem`, `coeff_mem`, `io_mem`) and the shallow `bm_net_info_t` fields
  (name, input/output counts, stage count) have identical layouts in both.
- `bmrt_get_bmodel_info` parses a bmodel without a device. It throws a C++
  exception on a missing, empty, garbage, or truncated file; the tiny
  `tpu/bmodel_guard.cpp` translation unit converts that into a normal C error.
- Deep net-info traversal, shape validation, and device launch ABI details are
  intentionally deferred to the hardware follow-up. Validate them on the first
  real device.
- The libraries require a Sophgo kernel driver only for device access. Parsing
  a bmodel and reporting the runtime version work without one.

## No system install

Do not install libsophon system-wide for this build. `make tpu` adds
`-Itpu/vendor/libsophon/include`, links
`tpu/vendor/libsophon/lib/$(uname -m)`, and records an executable-relative
rpath (`$ORIGIN/tpu/vendor/libsophon/lib/<arch>`). Keep `ds4` and `ds4-server`
next to the `tpu/` directory, or set `LD_LIBRARY_PATH` to the vendored library
directory when moving them.
