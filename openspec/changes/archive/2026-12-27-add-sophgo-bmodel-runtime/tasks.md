## 1. Vendor the Sophgo runtime

- [x] 1.1 Create `tpu/vendor/libsophon/{include,lib/x86_64,lib/aarch64}`.
- [x] 1.2 Copy `bmdef.h`, `bmlib_runtime.h`, and `bmruntime_interface.h` from the pinned public `sophgo/libsophon` commit and record the commit in the vendor README.
- [x] 1.3 Copy the reference `libbmrt.so.1.0` and `libbmlib.so.0` into `lib/x86_64` and `lib/aarch64`, preserving the `.so` symlinks.
- [x] 1.4 Add the Apache-2.0 license and a provenance README with the libbmrt version string, source location, ABI assumptions, and the no-system-install note.
- [x] 1.5 Verify the vendor files are tracked by git and are not ignored by `.gitignore`.

## 2. Add the runtime layer

- [x] 2.1 Add `tpu/bmodel.h` with the internal C ABI for runtime version, device count/open/close, bmodel parse, load, net enumeration, and close.
- [x] 2.2 Implement `tpu/bmodel.c` using only libbmrt/libbmlib calls; keep bmrt headers out of the engine and host layers.
- [x] 2.3 Add `tpu/bmodel_guard.cpp` with an `extern "C"` `try`/`catch` wrapper around `bmrt_get_bmodel_info`.
- [x] 2.4 Add stable diagnostics: libbmrt version, no-device result, invalid-bmodel error, load result, and enumerated net names.
- [x] 2.5 Add a small direct test for the runtime layer that parses a valid bmodel and rejects a missing/truncated one without aborting.
- [x] 2.6 Verify `bm_dev_getcount` and `bm_dev_request` failures are handled without a core dump or uncaught exception.

## 3. Replace the stub engine with the real skeleton

- [x] 3.1 Remove stub script, stub text, stub delay, and `set_script` fields/functions from `tpu/engine.h`.
- [x] 3.2 Rewrite `tpu/engine.c` around the runtime layer: parse the bmodel, probe the device, and load/enumerate nets when a device exists.
- [x] 3.3 Make `ds4_tpu_session_create`, sync, eval, and logits return a clear “TPU execution is not implemented yet” error.
- [x] 3.4 Keep the session payload at zero and make payload save/load fail with a clear “no TPU payload yet” error.
- [x] 3.5 Add an engine summary function that `--inspect` can call for runtime/device/bmodel information.
- [x] 3.6 Remove the stub-text tokenization and `ds4_tpu_session_set_script` call from the TPU sync path in `ds4.c`.
- [x] 3.7 Call the TPU engine in inspect mode from `ds4.c` and print the TPU summary from `ds4_engine_summary`.
- [x] 3.8 In normal mode, parse then fail at device open when no device exists; after a successful device load, fail with “execution is not implemented” rather than starting a half-working server.

## 4. Update CLI, server, and help

- [x] 4.1 Remove `--tpu-stub`, `--tpu-stub-text`, and `--tpu-stub-delay-ms` parsing and validation from `ds4_cli.c` and `ds4_server.c`.
- [x] 4.2 Require `--bmodel` for normal `--tpu` startup and allow `--inspect` without a bmodel.
- [x] 4.3 Keep `--bmodel` without `--tpu` rejected with a clear error.
- [x] 4.4 Update `ds4_help.c` to describe `--bmodel` and the TPU `--inspect` summary; remove all stub entries.
- [x] 4.5 Ensure `--inspect --tpu --bmodel FILE` exits 0 when the artifact parses and nonzero when it is invalid.
- [x] 4.6 Ensure server startup with `--tpu --bmodel FILE` does not bind or serve when no device is available.

## 5. Build system and linkage

- [x] 5.1 Add `TPU_VENDOR_DIR`, arch selection, vendor include paths, and a clear error for unsupported host architectures to the Makefile.
- [x] 5.2 Add `tpu/bmodel.o` and `tpu/bmodel_guard.o` to `TPU_LINK_OBJS`.
- [x] 5.3 Link `-lbmrt -lbmlib -lstdc++` with an `$ORIGIN/tpu/vendor/libsophon/lib/$(arch)` rpath.
- [x] 5.4 Add `CXX`/`CXXFLAGS` and a build rule for `tpu/bmodel_guard.o`.
- [x] 5.5 Guard `make tpu` on Linux and record the supported x86-64/aarch64 hosts.
- [x] 5.6 Update the help and clean targets for the new vendor/runtime objects.
- [x] 5.7 Add a `test-tpu-link` target that checks `readelf -d` for `libbmrt`/`libbmlib` and `nm -D --undefined-only` for the key runtime symbols.
- [x] 5.8 Replace the stub test target with `test-tpu-bmodel` and keep `test-tpu-build` covering `make`, `make cpu`, and `make tpu`.

## 6. Replace stub tests with runtime tests

- [x] 6.1 Delete `tests/test_tpu_stub.c`, `tests/test_tpu_stub_server.py`, and their Makefile rules.
- [x] 6.2 Add a runtime/CLI test that runs `--inspect --tpu --bmodel FILE` against a valid reference bmodel and asserts the memory sizes and exit code.
- [x] 6.3 Add a test that uses the truncated 285 MB bmodel and asserts a clean invalid-artifact error, not an abort or core dump.
- [x] 6.4 Add a test that runs normal `--tpu --bmodel FILE` with no device and asserts the “no Sophgo device” failure.
- [x] 6.5 Make the test suite skip cleanly when `DS4_TPU_TEST_BMODEL` or `DS4_TPU_TEST_GGUF` is absent.
- [x] 6.6 Mark HTTP/API/SSE/tool tests that require generated tokens as skipped until a device exists, and document why.
- [x] 6.7 Run the hardware-free test matrix and record the observed exit codes and messages.

## 7. Documentation and specs

- [x] 7.1 Rewrite `docs/TPU.md` around `--bmodel`, `--inspect`, the vendored runtime, no-device behavior, and the deferred executor.
- [x] 7.2 Rewrite `tpu/README.md` with the new files, runtime ABI, public surface, and hardware prerequisites.
- [x] 7.3 Update `ROADMAP.md` to retire the stub, add the pre-hardware runtime step, and state that the next step is hardware load/execution.
- [x] 7.4 Update the help/docs fixture guidance: valid ChatGLM3/Qwen2 files, the truncated negative fixture, and the downloadable Qwen2.5-1.5B candidate.
- [x] 7.5 Verify the `sophgo-engine` and `sophgo-runtime` spec deltas match the implemented behavior and have no stub references left.

## 8. Final verification

- [x] 8.1 `make tpu` succeeds from a clean checkout with no system libsophon and no device.
- [x] 8.2 `make test-tpu-link` finds both runtime libraries and the key bmodel/device symbols in `ds4` and `ds4-server`.
- [x] 8.3 `--inspect --tpu --bmodel <valid>` prints the GGUF summary, runtime version, device count, and bmodel memory sizes, and exits 0.
- [x] 8.4 `--tpu --bmodel <truncated>` fails with a clean invalid-artifact message and no core dump.
- [x] 8.5 `--tpu --bmodel <valid>` with no device fails with a clear device error and does not start a serving process.
- [x] 8.6 `make` and `make cpu` remain unaffected on the current platform.
- [x] 8.7 `--tpu-stub`, `--tpu-stub-text`, and `--tpu-stub-delay-ms` no longer appear in help or accepted options.
- [x] 8.8 No build rule or source file requires `reference/`; the vendored tree is the only runtime dependency.
