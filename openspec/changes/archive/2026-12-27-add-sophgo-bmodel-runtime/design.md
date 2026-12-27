## Context

The current TPU backend is a deterministic, link-free stub. `ds4.c` dispatches TPU sessions into `tpu/engine.c`, which emits host-tokenized Lorem ipsum with one-hot logits. `--bmodel` is rejected in the CLI, server, and engine open; `make tpu` never links `libbmrt` or `libbmlib`. The backend exists to exercise the OpenAI/Responses/Anthropic/SSE/tool/session plumbing before device work.

The reference tree contains a public Sophgo runtime: `libbmrt.so.1.0`, `libbmlib.so.0`, and the `bmdef.h` / `bmlib_runtime.h` / `bmruntime_interface.h` ABI. It also contains bmodels, but the smallest-looking one (`sample/Qwen/.../qwen2-7b_int4_seq512_1dev.bmodel`, 285,090,000 bytes) is an exact truncated prefix of the full 4,968,972,652-byte file and is rejected by libbmrt. The smallest valid local bmodel is ChatGLM3 at 4,195,265,848 bytes; the full Qwen2 file is also valid. There is no system libsophon or Sophgo driver installed in the current environment.

This change is the pre-hardware ceiling: vendor the runtime, parse a real bmodel, probe the device, and make every no-device failure honest. Real execution is the next change.

## Goals / Non-Goals

**Goals:**

- Vendor the Sophgo runtime headers and binaries so `make tpu` can build and link on a machine with no system libsophon.
- Make `--tpu --bmodel FILE` the real public TPU path.
- Parse a bmodel with `bmrt_get_bmodel_info` without a device and report its memory sizes.
- Probe device presence and fail cleanly when no device exists.
- Preserve a clean `--inspect` summary path for runtime/device/bmodel checks.
- Compile and link the full runtime lifecycle into `ds4`/`ds4-server`, including device open and bmodel load/net enumeration for the hardware follow-up.
- Remove the deterministic stub and its public flags so the interface matches the final product.

**Non-Goals:**

- Real prefill/decode, logits, KV/state allocation, or session execution.
- Mapping bmodel net names/shapes to ds4’s Qwen4 layer contract.
- KV payload I/O, prefix reuse, or disk-cache behavior.
- PP, tensor parallelism, expert streaming, vision, MTP, or speculative decoding.
- A tpuv7 runtime implementation or a Qwen4 bmodel conversion.
- Serving HTTP requests with real model output; API contract tests that need generated tokens are deferred until hardware.

## Decisions

### D1: Public surface is `--tpu --bmodel FILE`

`--tpu` selects the backend; `--bmodel FILE` supplies the artifact. Normal TPU startup without `--bmodel` is an error. `--inspect` is the only mode that may run without a bmodel, because it reports runtime/device information only.

`--tpu-stub`, `--tpu-stub-text`, and `--tpu-stub-delay-ms` are removed. The stub engine and its tests are deleted. This is a deliberate breaking change: the stub did its job for the API contract, and keeping it as a public mode would make the final interface ambiguous.

**Alternative considered:** keep `--tpu-stub` as a hidden test flag. Rejected because tests should target the real path and skipped tests are preferable to a permanent test-only product mode.

### D2: Extend `--inspect` instead of adding `--tpu-probe`

The existing CLI convention is `--inspect` for “load the model and print a summary only.” CUDA/Metal have no per-backend probe flag; backend-specific diagnostics use names such as `--first-token-test` or `--metal-graph-test`. Adding `--tpu-probe` would be a new concept.

For TPU, `--inspect` prints the existing GGUF summary plus:

- libbmrt version,
- `bm_dev_getcount` result,
- bmodel path/size and parsed memory sizes,
- if a device is present, the loaded net list (no inference).

It exits successfully when the artifact parses. Without a device it stops after parsing and reports “no Sophgo device.” This keeps the CLI surface consistent and still gives a hardware-day smoke test.

**Alternative considered:** a no-GGUF `--tpu-probe`. Rejected for consistency; the sparse Qwen4 fixture is cheap enough for inspect mode.

### D3: Vendor public headers and reference runtime binaries

Layout:

```
tpu/vendor/libsophon/
  include/           # public libsophon headers, pinned commit
  lib/x86_64/        # libbmrt.so.1.0 + libbmlib.so.0 (reference lib_pcie)
  lib/aarch64/       # reference lib_soc
  LICENSE            # Apache-2.0
  README.md          # version, provenance, ABI notes
```

Headers come from the public `sophgo/libsophon` tree (Apache-2.0), pinned to the commit used for this change. The reference support headers are marked “for reference only” and are not vendored. The binaries are the reference `libbmrt` 1.0.0 / `libbmlib` builds; their version string is `libbmrt_version:1.0.0, commit:0d7bcf00, compiled 20250624`. A parse-only probe confirmed that the public headers’ `mem_info_t` and `bm_net_info_t` layouts work with this binary for the fields used here; deep net-info ABI is revalidated on hardware.

The Makefile selects `lib/$(uname -m)` and fails clearly on unsupported hosts. Both architectures are vendored so the same tree works on a PCIe x86 host and an aarch64 SoC host.

### D4: Runtime layer is `tpu/bmodel.{h,c}`; one C++ exception guard

`tpu/bmodel.c` owns all libbmrt/libbmlib calls:

- runtime version,
- device count/open/close,
- bmodel parse (`bmrt_get_bmodel_info`),
- device-side `bmrt_create_ex`, `bmrt_load_bmodel`, net count/name/info,
- bmodel/device close.

`tpu/engine.c` owns engine/session lifetime and policy; it does not call libbmrt directly. This keeps bmrt replaceable by a future tpuv7 layer in one file.

`libbmrt` throws a C++ `std::runtime_error` for missing, empty, garbage, and truncated bmodels; the C ABI does not catch it and the process aborts. `tpu/bmodel_guard.cpp` is a small `extern "C"` shim with `try`/`catch` around the parse. It is the only C++ translation unit and exists to convert aborts into actionable errors. The rest of the backend stays C.

### D5: Parse always; fail at device open; load only with a device

Engine open order:

1. Validate that a bmodel path is present (unless inspect).
2. Parse the bmodel. Invalid files fail before any device work.
3. Query `bm_dev_getcount`.
4. If no device: fail with “no Sophgo device found” (normal mode) or report and exit successfully (inspect).
5. If a device exists: `bm_dev_request`, `bmrt_create_ex`, `bmrt_load_bmodel`, enumerate nets.
6. In normal mode, after a successful load, fail with “TPU execution is not implemented yet” so the server never starts in a half-working state.

This means `--tpu --bmodel` on a no-device machine reaches the backend, parses the artifact, and fails honestly. On hardware day, the same command proves device open, bmodel load, and net enumeration before execution work begins.

### D6: Inspect mode does not load unless a device exists

`--inspect --tpu --bmodel FILE` parses without a device. If a device is present, it opens/loads/enumerates as a read-only smoke test. It never allocates session KV or runs inference. `--inspect --tpu` without a bmodel reports runtime and device count only.

### D7: Build and link isolation

`make tpu` adds:

- `-Itpu/vendor/libsophon/include`,
- `-Ltpu/vendor/libsophon/lib/$(arch) -lbmrt -lbmlib`,
- `-Wl,-rpath,'$ORIGIN/tpu/vendor/libsophon/lib/$(arch)'`,
- `-lstdc++` for the guard,
- `tpu/bmodel.o` and `tpu/bmodel_guard.o` to `TPU_LINK_OBJS`.

Both libraries are linked directly so the executable carries `DT_NEEDED` entries for `libbmrt.so.1.0` and `libbmlib.so.0`; the `$ORIGIN` rpath resolves both, including libbmrt’s indirect libbmlib dependency. `make tpu` remains independent of CUDA/Metal/ROCm and of a system libsophon install. It becomes Linux-only.

A `test-tpu-link` target checks `readelf -d` for both libraries and `nm -D --undefined-only` for the key symbols (`bmrt_get_bmodel_info`, `bm_dev_getcount`, `bmrt_load_bmodel`).

**Alternative considered:** `dlopen`/`dlsym` so the stub stays link-free. Rejected because the stub is removed and direct linkage gives the strongest “compiled and linked” guarantee.

### D8: Test strategy shifts from stub contracts to runtime/artifact contracts

Remove `tests/test_tpu_stub.c` and `tests/test_tpu_stub_server.py`. Add:

- link check (`make test-tpu-link`),
- `--inspect` parse test with a valid reference bmodel,
- clean-failure test with the truncated 285 MB bmodel (must not abort/core dump),
- no-device startup failure for `--tpu --bmodel`,
- optional `--inspect` net-enumeration check when a device is present.

HTTP/API/SSE/tool tests that require generated content are skipped until a device exists. This is intentional: the stub no longer hides the missing executor.

### D9: Fixtures

- Valid local: ChatGLM3 `chatglm3-6b_int4.bmodel` (4.19 GB) or Qwen2 `qwen2-7b_int4_seq512_1dev.bmodel` (4.97 GB).
- Negative: the 285 MB `sample/Qwen/...` file, which is a truncated prefix and must fail cleanly.
- Hardware-day candidate: `qwen2.5-1.5b_int4_seq512_1dev.bmodel` via `dfss` (~1 GB).

Tests take `DS4_TPU_TEST_BMODEL` and skip when it is absent. No multi-GB bmodel is committed. A 256 KB prefix plus a full-size sparse hole parses successfully, so a local fast fixture can be generated without copying the full file, but it is not committed.

### D10: Capabilities and payload stay honest

Until execution exists, the TPU backend reports text-only, no vision, no MTP, no TP, no distributed, and no SSD streaming. `ds4_tpu_session_payload_bytes` remains zero and save/load payload fail with “no TPU payload yet.” `routed_quant_bits=4` and `has_output_head=true` remain model-contract placeholders for the future Qwen4 bmodel; they are not evidence of a working executor.

## Risks / Trade-offs

- **Public headers newer than the reference .so may disagree on `bm_net_info_t`** → Keep the first hardware probe shallow (name/count/stage counts) and validate the ABI on hardware day; pin both versions in the vendor README.
- **SC7 may require tpuv7 instead of bmrt** → Keep all bmrt calls in `tpu/bmodel.c`; a future `tpu/tpuv7.c` can replace it without touching `ds4.c`.
- **libbmrt aborts on malformed files** → The C++ guard catches the exception; tests cover missing and truncated files.
- **No server/API contract coverage until hardware** → Accept and document; the spec explicitly defers generated-content tests. Keep the tests skipped, not silently stubbed.
- **`$ORIGIN` rpath breaks if binaries are moved out of the tree** → Document that `ds4`/`ds4-server` must stay beside `tpu/` or use `LD_LIBRARY_PATH`; keep the vendored layout stable.
- **`make tpu` becomes Linux-only** → Guard the target with a clear error on non-Linux; other targets are unchanged.
- **Large reference bmodels are local-only** → Tests skip when the env var is absent; no model data is committed.
- **The 285 MB “smallest” bmodel looks valid but is truncated** → Use it as the negative fixture and document the exact-prefix finding.
- **C++ guard conflicts with the “no C++” rule** → It is a 40-line exception boundary behind `extern "C"`, not core engine code; the archived design already allowed C++ behind the C ABI.

## Migration Plan

1. Vendor headers/binaries and add `tpu/bmodel.{h,c}` + `tpu/bmodel_guard.cpp`.
2. Rewrite `tpu/engine.{h,c}` around the runtime layer; remove stub script/logit state.
3. Update `ds4.c` to open the TPU engine in inspect mode and remove stub script/tokenization calls.
4. Remove `--tpu-stub*` from CLI/server/help; require `--bmodel` for normal TPU; extend `--inspect`.
5. Replace stub tests with link/inspect/no-device/truncated-bmodel tests; skip HTTP contract tests.
6. Update docs, roadmap, and the `sophgo-engine` spec; add `sophgo-runtime`.
7. Verify `make tpu`, `make cpu`, and the default target still build; run the hardware-free tests.
8. Rollback is a normal revert: the previous commit restores the stub and link-free build. No data or payload migration is involved.

## Open Questions

- Does the SC7 HP75-I use the bmrt/bmodel runtime or tpuv7? If tpuv7, how much of the vendor layout is reusable?
- What are the final Qwen4 bmodel net names, input/output shapes, and KV/state layout? This affects D5’s load validation and the next change.
- Should `--inspect` load/enumerate nets on a device, or stop at device count? The proposed behavior is to load/enumerate for a hardware-day smoke test.
- Which exact public libsophon commit should be pinned for the headers, and is the reference runtime binary license acceptable for redistribution in this fork?
- Do we want to download `qwen2.5-1.5b` for the hardware step, or use the local ChatGLM3/Qwen2 files?
