## 1. Compiler adapter foundation

- [x] 1.1 Add `bmodel_tools/compiler/` with `__init__.py`, `runtime.py`, `adapter.py`, `recipe.py`, `deploy.py`, `inspect.py`, and `state.py`; keep all `tpu_mlir` imports inside this subpackage.
- [x] 1.2 Implement `runtime.probe()`: enforce Python 3.10, import `tpu_mlir`, probe `llm.LlmConverter.LlmConverter`, `llm.LlmLoad.LlmLoad`, `llm.ModelHandle.SafetensorsModelHandle`, and resolve `model_deploy.py`, `model_tool`, and `tpuc-opt`.
- [x] 1.3 Return a structured `CompilerRuntime` (python version, `tpu_mlir` version, binary paths) and raise typed `CompilerEnvironmentError`/`CompilerAdapterError` for each missing surface.
- [x] 1.4 Add a dry-run/probe path that can be exercised on the host with a fake module and mocked `shutil.which`, and record the probe in `manifest.compile`.
- [x] 1.5 Verify the actual `tpu_mlir==1.31` wheel exposes the converter methods used by the adapter; if a method is absent, fail with a precise message rather than falling back to `llm_convert.py` silently.
- [x] 1.6 Add unit tests for version rejection, missing wheel, missing binary, missing class/method, and successful probe using fakes.

## 2. Reference inspection, Qwen2 recipe, and deploy runner

- [x] 2.1 Before conversion, run `model_tool --info`/`--print` on the reference and build a `ReferenceProfile`: net names/roles, per-layer vs shared blocks, `lm_head` mode (legacy full logits + greedy/sample head vs modern top-k), memory, and evidence for `--disable_layer_group`, `--dynamic`, and address modes.
- [x] 2.2 Implement a `Qwen2Profile` with the pinned Qwen2.5-1.5B dimensions and the target policy (`bm1684x`, `w4bf16`, `ctx=2048`, `chunk=2048`, history KV off, batch 1, device 1).
- [x] 2.3 Define the net set and compiler-accurate signatures for `embedding`, `embedding_cache`, `block_{i}`, `block_cache_{i}`, and `lm_head`, including `position_ids`, `attention_mask`, K/V outputs, and the `ctx + 1` decode mask length.
- [x] 2.4 Implement a `DeployTask` argv builder for embedding/embedding_cache/lm_head, prefill block, and decode cache block; use argv arrays, never shell strings.
- [x] 2.5 Start from the flag set that upstream `compile_block`/`compile_block_cache` would use for the resolved profile. Keep `--quantize bf16 --quant_input/--quant_output` for embedding, `--quantize bf16 --quant_input` for lm_head, and `--quantize w4bf16 --q_group_size 64 --quant_input --quant_output` for blocks; add `--skip_validation` by default.
- [x] 2.6 Add `--high_precision`, `--disable_layer_group`, or `--dynamic` only when reference inspection or upstream-version evidence requires them; do not assert `--high_precision` as a fixed requirement.
- [x] 2.7 Add `--addr_mode io_alone` for `block_cache_{i}` and any reference-required head unless the reference says otherwise; keep `basic` for embedding/embedding_cache/block/lm_head.
- [x] 2.8 Ensure `--gen_test_input` is impossible to emit for full-context prefill; add a unit test asserting its absence.
- [x] 2.9 Implement a bounded subprocess runner that executes `DeployTask` argv in the net directory, writes `logs/<net>.log`, enforces the worker cap, stops on first failure, and returns structured results.
- [x] 2.10 Implement `model_tool --combine` with deterministic argument order and atomic output (`model.bmodel.tmp` then rename); capture `model_tool --info`/`--print` to `logs/model_tool_info.txt`.
- [x] 2.11 Add unit tests for reference-profile parsing, evidence-selected `lm_head` mode, exact argv for every net role, `io_alone`, conditional `--high_precision`/dynamic/layer-group flags, worker bounds, failure propagation, and combine order.

## 3. Per-layer conversion pipeline

- [x] 3.1 Replace the M0 `run_convert()` pending boundary with orchestration: resolve plan, probe compiler, inspect the reference and choose the recipe, create output directory, synthesize tokenizer/config, initialize the adapter, compile, combine, inspect, manifest, compare.
- [x] 3.2 Instantiate the upstream Qwen2 converter with a `SimpleNamespace`/arguments object containing the target policy; load the HF config via `transformers.AutoConfig` and the safetensors handle via upstream classes.
- [x] 3.3 Generate embedding, embedding_cache, and lm_head MLIR/weights once; compile them with the bounded runner; delete their temporary npz files before layer streaming.
- [x] 3.4 For each layer `i`: call `gen_block_mlir(i)` directly, compile `block_i` and `block_cache_i` with at most the worker cap, verify both bmodels exist, update state, delete the layer npz, and `gc.collect()`.
- [x] 3.5 Never call `gen_all_mlir()`, `compile_all()`, or `LlmConverter.run()`; add a test that the pipeline uses per-layer calls and never starts layer N+1 generation before layer N compilation finishes.
- [x] 3.6 Set `torch.set_num_threads(1)` and do not spawn an upstream MLIR thread pool; keep `LLM_GEN_MLIR_WORKERS=1` as a defensive environment default.
- [x] 3.7 Implement resume: `state.json` records recipe hash, status, MLIR/bmodel hashes, size, and argv; skip only valid completed nets; honor `--no-resume`.
- [x] 3.8 Keep temporary MLIR/npz/logs on failure; clean them on success unless `--keep-intermediates`/`BMODEL_TOOLS_KEEP_INTERMEDIATES=1`.
- [x] 3.9 Ensure a failed layer or combine never leaves a half-valid `model.bmodel`; preserve the previous combined artifact.
- [x] 3.10 Add unit tests for pipeline ordering, resume skip/rebuild, cleanup, failure preservation, and no all-layer materialization using a fake adapter.

## 4. HF tokenizer GGUF synthesis

- [x] 4.1 Replace the `NotImplementedInM0` stub with `synthesize_hf_tokenizer_gguf()` implemented against `tokenizer.json`/`tokenizer_config.json`/`special_tokens_map.json`, with a `transformers` fast-tokenizer fallback.
- [x] 4.2 Build the token array indexed by id for `0 .. ModelInfo.vocab_size-1`; merge base vocab, added tokens, and special ids; fill unused ids with deterministic `<|unused_{id}|>` and token type `UNUSED`.
- [x] 4.3 Emit merges, token types, special-token ids, chat template, `tokenizer.ggml.model=gpt2`, `tokenizer.ggml.pre=qwen2`, and Qwen2 block/attention/RoPE/context metadata.
- [x] 4.4 Fail with a named error when a token id is `>= vocab_size`; warn and omit the chat template when it is absent; never truncate silently.
- [x] 4.5 Write with `tensor_mode="omit"` (`n_tensors=0`) by default and keep zero-element mode for compatibility tests; reject real-shape entries without payload.
- [x] 4.6 Copy `config.json`, `generation_config.json`, tokenizer files, and the chat template into `config/` and record it as `artifacts.config_dir`.
- [x] 4.7 Add a synthetic HF tokenizer fixture and unit tests for id mapping, merges, special tokens, chat template, out-of-range rejection, missing-template warning, compact size, and no payload.
- [x] 4.8 Run `ds4 --inspect --tpu -m tokenizer.gguf` in integration and capture stdout/stderr to `logs/ds4_inspect.txt`; record accepted/rejected and the exact limitation.
- [x] 4.9 If ds4 rejects the Qwen2 compact GGUF, emit the `config/` fallback and record the minimal metadata-only inspect mode as a separate follow-up proposal; do not modify `ds4.c`, `tpu/`, or `reference/` in M1.
- [x] 4.10 Add unit tests that the compact GGUF is never opened as a weight source by the compiler or comparison harness.

## 5. Manifest, provenance, and output contract

- [x] 5.1 Extend manifest v1 with optional `source.weight_shards`, `compile`, and `comparison` sections; keep required M0 sections and required artifact keys unchanged.
- [x] 5.2 Compute SHA-256 for config/tokenizer/generation/index files and every safetensors shard actually read; record sizes and the resolved revision.
- [x] 5.3 Build net entries from actual `model_tool --print`/`--info` signatures after combination, not from the M0 plan; include per-net bmodel hash/size and the real input/output shapes.
- [x] 5.4 Record `compile` metadata: Python/`tpu_mlir` versions, binary paths, workers, inspected reference profile and chosen `lm_head`/dynamic/disable-layer-group/address-mode flags, per-net and combined sizes, and timestamps.
- [x] 5.5 Record `comparison` metadata/status and `artifacts.comparison`; include optional `artifacts.state`, `artifacts.model_tool_info`, and `artifacts.ds4_inspect_log`.
- [x] 5.6 Validate optional sections when present; keep `write_manifest()` refusing missing required artifacts by default and writing atomically.
- [x] 5.7 Add unit tests for shard provenance, actual-net manifest, compile/comparison sections, optional-section validation, missing-artifact rejection, and v1 compatibility.
- [x] 5.8 Update `docs/ARTIFACTS.md` with the real artifact layout, manifest additions, state schema, and ds4 compact-GGUF limitation.

## 6. Reference comparison harness

- [x] 6.1 Add a `bmodel-compare` console script (including the `pyproject.toml` entry point) and comparison library; keep `bmodel-tools` at exactly three modes.
- [x] 6.2 Resolve the reference from `--reference`, `BMODEL_TOOLS_REFERENCE_BMODEL`, or a documented cache path; record SHA-256/size; add an explicit reference download command/Make target using `dfss`.
- [x] 6.3 Implement `model_tool --print`/`--info` parsing into `NetSignature`; fall back to `--info` names plus manifest shapes and record the degradation.
- [x] 6.4 Normalize the reference inventory: required embedding/embedding_cache/lm_head, exactly `n_layers` block and block_cache nets, no `block_kv` when history KV is off, and reference-only greedy/sample heads.
- [x] 6.5 Compare per-role shapes/dtypes for hidden, KV heads, head dim, sequence length, and KV capacity; compare memory totals within 5% with a 10% warning threshold.
- [x] 6.6 Implement the `lm_head` semantic normalization for top-k token ids vs full logits plus a greedy head.
- [x] 6.7 Implement an optional numeric smoke path that uses an existing device or upstream simulator/`model_runner.py` only; run a small fixed-prompt check and record the raw status/metrics. Do not implement a home-grown `BmodelSession`/bmodel execution loop.
- [x] 6.8 If no working device or simulator path exists, write `numeric.status="skipped"` with the exact missing prerequisite and never claim numeric parity.
- [x] 6.9 Record the optional smoke result as pass/fail/skipped/error using the existing runner's own report; do not invent new logits thresholds or a full execution session.
- [x] 6.10 Implement `comparison.json` with structural status/issues, optional numeric smoke status/metrics, reference identity, backend, and timestamps.
- [x] 6.11 Implement `--require-numeric` as an opt-in hard failure, the skipped/report path, and the structural hard-fail exit code.
- [x] 6.12 Add unit tests for structural pass/fail, legacy/modern lm_head normalization, memory warnings, skipped/required numeric, optional smoke status parsing, and report schema using captured `model_tool` text and a fake smoke backend.

## 7. CLI, environment, and documentation

- [x] 7.1 Add `--reference`, `--require-numeric`, `--validate-nets`, `--keep-intermediates`, and `--numeric-backend` options to `--convert` without adding a mode; reject them in `--info`/`--download` or ignore them with a clear diagnostic.
- [x] 7.2 Keep `--info`/`--download` compiler-free and ensure they never import the compiler subpackage.
- [x] 7.3 Update `requirements-tpu.txt` with `safetensors>=0.4` and document the wheel's `transformers==5.6.2`/`numpy==1.24.3` pins; keep `requirements.txt` host-only.
- [x] 7.4 Update the Dockerfile/README for the real conversion command, model/reference cache volumes, device access, and the explicit `dfss` reference fetch.
- [x] 7.5 Add integration environment variables and pytest markers: `BMODEL_TOOLS_RUN_INTEGRATION`, `BMODEL_TOOLS_SOURCE_DIR`, `BMODEL_TOOLS_REFERENCE_BMODEL`, `BMODEL_TOOLS_NUMERIC_BACKEND`, `BMODEL_TOOLS_KEEP_INTERMEDIATES`, `HF_HOME`.
- [x] 7.6 Update `docs/ARCHITECTURE.md`, `docs/MEMORY.md`, `docs/ENVIRONMENT.md`, and `README.md` with the adapter boundary, per-layer scheduler, exact recipe, comparison gates, and M1 non-goals.
- [x] 7.7 Add typed errors/exit codes for adapter, compile, and comparison failures; ensure per-net logs are included in CLI diagnostics.

## 8. Tests and acceptance

- [x] 8.1 Run the full host unit suite with networking disabled; confirm no device, no `tpu_mlir`, and no large download is required.
- [x] 8.2 Run the compiler unit tests with fake upstream modules and mocked subprocesses; confirm no binary is invoked.
- [x] 8.3 If the Python 3.10 compiler environment, Docker network access, `tpu_mlir`, the source model, or the reference bmodel is unavailable, implement the adapter and all mockable paths, record the missing prerequisite, and skip integration with an explicit reason. Do not fake a conversion, bmodel, or numeric parity.
- [x] 8.4 If the compiler environment is available, run a dry probe and a tiny synthetic per-net conversion smoke test before the full model.
- [x] 8.5 If the source and primary reference are available, resolve them via the documented commands/`dfss` and record source/reference hashes.
- [x] 8.6 If the full environment is available, run conversion with `workers=1` (or the resolved safe value) and confirm `model.bmodel`, `tokenizer.gguf`, `manifest.json`, `config/`, and `state.json` are produced.
- [x] 8.7 Run structural comparison against the primary reference and fix recipe/net-set mismatches; record the inspected `lm_head` mode, whether `--disable_layer_group`/`--dynamic` were required, and the chosen address modes.
- [x] 8.8 Run the optional numeric smoke check only through an existing device or upstream simulator/`model_runner.py`; if none exists, record `numeric.status="skipped"` and do not claim numeric parity.
- [x] 8.9 Run `ds4 --inspect --tpu -m tokenizer.gguf`; record accepted/rejected, emit the config fallback, and write the metadata-only ds4 proposal as a separate follow-up if rejected. Do not modify `ds4.c`, `tpu/`, or `reference/`.
- [x] 8.10 Verify the final `model.bmodel` with `model_tool --info`/`--print`, check net names/shapes, and confirm the combined size is consistent with the per-net sizes.
- [x] 8.11 Verify resume by interrupting after a layer, rerunning, and confirming completed layers are skipped and the final artifacts match.
- [x] 8.12 Confirm no files outside `bmodel-tools/` and the OpenSpec change were modified; `ds4.c`, `tpu/`, and `reference/` remain untouched.
- [x] 8.13 Acceptance rule: the change may be accepted with integration skipped only when the compiler adapter and structural/comparison code are covered by unit tests, the missing prerequisite is recorded, and the skip is documented in the change and README.
- [x] 8.14 Run `openspec validate add-bmodel-first-target --strict` and the full `pytest` suite; fix all failures.
