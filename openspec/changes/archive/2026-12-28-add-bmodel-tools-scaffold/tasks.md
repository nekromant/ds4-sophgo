## 1. Project scaffold and packaging

- [x] 1.1 Create `bmodel-tools/` with `src/bmodel_tools/` and `tests/` directories, `__init__.py`, and `__main__.py` delegating to `cli.main`.
- [x] 1.2 Write `bmodel-tools/pyproject.toml` using setuptools and a `src/` layout, with `requires-python = ">=3.10"` and the `bmodel-tools = "bmodel_tools.cli:main"` console script.
- [x] 1.3 Create `requirements.txt` for host `--info`/`--download` (`huggingface_hub`, `transformers`, `numpy`, `gguf`) without `torch` or `tpu_mlir`.
- [x] 1.4 Create `requirements-tpu.txt` pinned to `tpu_mlir==1.31`, `torch==2.11.0`, and `psutil`, plus the host requirements needed by the conversion path.
- [x] 1.5 Create `requirements-dev.txt` with `pytest` and the project lint/format tools, and record the dev install command in the README.
- [x] 1.6 Write a `Makefile` with `install`, `install-tpu`, `test`, `lint`, `info`, and `docker-build` targets that work from `bmodel-tools/`.
- [x] 1.7 Write a `Dockerfile` based on `sophgo/tpuc_dev:latest` that installs `requirements-tpu.txt` and does not download models or probe hardware at build time.
- [x] 1.8 Add a `bmodel-tools/.gitignore` for `out/`, virtualenvs, and test caches, and confirm it does not hide source or docs.
- [x] 1.9 Write the top-level `bmodel-tools/README.md` with the three-mode contract, quick-start examples, and explicit M0 non-goals.

## 2. CLI and deterministic defaults

- [x] 2.1 Implement `cli.py` with argparse exposing exactly `--info`, `--download`, and `--convert`, with a bare source defaulting to convert and mutually exclusive modes.
- [x] 2.2 Add the source positional argument plus `--file`, `--revision`, `--chip`, `--quant`, `--ctx`, `--chunk`, `--workers`, `--out`, `--no-validation`, and `--no-resume` options with documented help text.
- [x] 2.3 Reject any JSON plan/manifest argument explicitly and make the only accepted input a model source plus CLI options.
- [x] 2.4 Implement `defaults.py` with a `Policy` dataclass and resolution rules: chip `bm1684x`, quant `w4bf16`, `ctx = min(max_position_embeddings, 8192)`, `chunk = min(2048, ctx)`, history KV when `ctx > 4096`, workers `min(2, cpu_count)`, validation off, resume on.
- [x] 2.5 Implement validation and clamping for contradictory values, including `chunk > ctx`, non-positive dimensions, unsupported chip/quant, and an explicit error instead of silent repair.
- [x] 2.6 Implement the memory-aware worker reduction using `psutil` when available and a `os.sysconf` fallback otherwise, with an explicit override.
- [x] 2.7 Implement deterministic slug derivation and the default output path `./out/<slug>_<quant>_<chip>/`.
- [x] 2.8 Define typed user-facing errors and stable exit codes in `errors.py` (including a distinct conversion-pending code) and map them in `cli.main`.
- [x] 2.9 Add `tests/test_cli.py` covering each mode, bare-source default, conflicting modes, manifest-as-input rejection, and unknown options.
- [x] 2.10 Add `tests/test_defaults.py` covering the 32K, 2K, and 1K context cases, the history-KV threshold, worker cap, explicit overrides, and invalid combinations.

## 3. Source resolution and download contract

- [x] 3.1 Implement `source.py` with a discriminated source type for `hf_repo`, `local_hf`, and `local_gguf`.
- [x] 3.2 Implement HF repo resolution via `snapshot_download` with `allow_patterns`, `revision`, and `HF_HOME` honored by the library; never invent a cache path.
- [x] 3.3 Define separate allow-pattern sets for info (config/tokenizer only) and conversion (adds safetensors/index files), wire `--download` to the conversion set, and expose both for tests.
- [x] 3.4 Implement local HF directory and local GGUF detection with no network access, including a clear error for a missing path or a directory without `config.json`.
- [x] 3.5 Implement GGUF-in-repo selection: honor `--file`, infer only when exactly one `.gguf` exists, and reject missing or ambiguous selections.
- [x] 3.6 Implement file hashing and resolved-revision capture for the manifest, including SHA-256 for config, tokenizer, weight index, and GGUF files actually used.
- [x] 3.7 Add `tests/test_source.py` with a mocked `snapshot_download` asserting allow patterns, revision, `--file`, and `HF_HOME`, plus local-directory and local-GGUF cases that assert no network call.

## 4. Model info, net plan, and memory estimate

- [x] 4.1 Implement `info.py` dataclasses `ModelInfo` and `NetPlan` with the fields required by the manifest and CLI summary.
- [x] 4.2 Implement HF config parsing via `transformers` with `text_config` support, RoPE settings, `tie_word_embeddings`, and explicit errors for missing dimensions.
- [x] 4.3 Implement GGUF metadata parsing for the same fields from GGUF key/value records without reading tensor data.
- [x] 4.4 Implement the net-plan builder for `embedding`, `embedding_cache`, `block_{i}` (role `prefill_block`, always), `block_kv_{i}` (role `prefill_history_block`, only when history KV is on), `block_cache_{i}` (role `decode_block`, decode length 1 with KV capacity `ctx`), `lm_head`, and optional `sample_head`, with prefill length `chunk`.
- [x] 4.5 Implement `memory.py` estimates for quantized weights, KV cache at `ctx`, prefill activation at `chunk`, decode workspace, and total, with documented assumptions and a headroom note.
- [x] 4.6 Implement human-readable `--info` output covering architecture, dimensions, resolved policy, planned nets with roles and lengths, and the memory breakdown.
- [x] 4.7 Ensure `--info` does not read weight tensors, create the output directory, import `tpu_mlir`, or invoke the compiler.
- [x] 4.8 Add `tests/test_info.py` for HF config parsing, GGUF metadata parsing, net-role/length assertions (including `block_kv_{i}` presence only when history KV is on), and the no-weight/no-output guarantee.
- [x] 4.9 Add `tests/test_memory.py` for weight, KV, prefill, decode, and total arithmetic, including the `chunk`-scaling and KV-total consistency checks.

## 5. Compact tokenizer GGUF writer

- [x] 5.1 Implement minimal GGUF read/write helpers (header, key/value records, tokenizer arrays, tensor directory) using only the standard library plus numpy, or wrap `gguf` with a tested local adapter.
- [x] 5.2 Implement the GGUF-source compact writer: copy metadata and tokenizer records and never copy tensor payloads. Omit the tensor directory by default (`n_tensors = 0`); optionally emit zero-element entries (for example, first dimension 0) so every derived `bytes == 0`. Reject real-shape entries that lack payload.
- [x] 5.3 Implement the HF-tokenizer synthesis path as a typed `NotImplementedInM0` stub with a clear M1 message.
- [x] 5.4 Add a synthetic GGUF fixture builder in `tests/` with metadata, tokenizer records, and several tensors of known shape and dtype.
- [x] 5.5 Add `tests/test_gguf_writer.py` asserting the compact output parses, metadata/tokenizer match, the tensor directory is absent or contains only zero-element entries with zero derived payload, no tensor payload is copied, and the file remains a few megabytes for the fixture; do not assert weight-shape fidelity.
- [x] 5.6 Add a test asserting the HF synthesis stub raises the documented typed error and writes no file.
- [x] 5.7 Record the GGUF no-data-length constraint, the ds4 metadata-only risk, and the `n_tensors = 0` versus zero-element compatibility choice in `docs/ARTIFACTS.md` and the design’s open questions.

## 6. manifest.json schema and writer

- [x] 6.1 Implement `manifest.py` data structures for version 1 with sections `tool`, `source`, `model`, `policy`, `quant`, `nets`, `kv`, and `artifacts`.
- [x] 6.2 Implement strict validation: required keys, positive dimensions, known net roles (`prefill_block`, `prefill_history_block`, `decode_block`, and the embedding/head roles), unique net names, non-empty nets, and `sum(kv per-token bytes) == kv.total_bytes`.
- [x] 6.3 Implement the writer that serializes stable JSON, includes computed source hashes and resolved revision, and records artifact paths.
- [x] 6.4 Make the writer refuse missing artifact paths by default, with an explicit test-only override for synthetic manifests.
- [x] 6.5 Add `tests/test_manifest.py` for a valid manifest, missing section, missing net role, duplicate net name, KV-total mismatch, source-hash presence, missing-artifact rejection, and `block` vs `block_kv` vs `block_cache` role presence by history-KV setting.
- [x] 6.6 Add a test proving the CLI cannot consume a manifest or JSON plan as input.

## 7. Conversion stub, output contract, and environment boundary

- [x] 7.1 Implement `convert.py` as the M1 compiler boundary: resolve source metadata and policy, print the plan, then check Python 3.10 and import `tpu_mlir` lazily before any weight download.
- [x] 7.2 Raise `CompilerIntegrationPending` with the “compiler integration lands in M1” message after a successful boundary check, and make the CLI exit with the documented pending code.
- [x] 7.3 Ensure the M0 stub does not create the output directory, write a `.bmodel`, or write a success manifest.
- [x] 7.4 Define the output layout constants for the bmodel, compact tokenizer GGUF, `manifest.json`, and optional `config/`, and keep resume state wired as a no-op in M0.
- [x] 7.5 Add `tests/test_convert.py` asserting: host Python without `tpu_mlir` fails with the Python 3.10/wheel message; a simulated 3.10 environment without `tpu_mlir` fails with the wheel message; a simulated ready environment reaches the pending error; no fake artifacts are written.
- [x] 7.6 Ensure `--info` and `--download` never import `tpu_mlir` or require Python 3.10, and cover this with tests.

## 8. Documentation

- [x] 8.1 Write `docs/ARCHITECTURE.md` covering the data flow from source to info/download/convert, module boundaries, the compiler boundary, the net plan with `block`, `block_kv`, and `block_cache` roles, and why the tool is not a fork of LLM-TPU.
- [x] 8.2 Write `docs/MEMORY.md` covering the chunk-vs-ctx policy, history KV, per-layer streaming, bounded workers, the no-whole-model-ONNX and no-full-context-validation rules, and the estimate formulas and uncertainty.
- [x] 8.3 Write `docs/ARTIFACTS.md` covering the output layout, `manifest.json` schema and example (including `prefill_block`, `prefill_history_block`, and `decode_block`), source hashing, and the compact tokenizer GGUF structure (`n_tensors = 0` or zero-element entries, no payload) with the ds4 metadata-only risk.
- [x] 8.4 Write `docs/ENVIRONMENT.md` covering host Python for info/download, Python 3.10 for conversion, `tpu_mlir==1.31`, `torch==2.11.0`, `psutil`, and the `sophgo/tpuc_dev:latest` Docker path.
- [x] 8.5 Update `README.md` to link the docs and state the M0 non-goals: no real bmodel conversion, no Qwen3.6/Qwen4, no HF publication, no final license decision.

## 9. Verification and handoff

- [x] 9.1 Run the full `pytest` suite with networking disabled and confirm it passes without a device, `tpu_mlir`, or large downloads.
- [x] 9.2 Run a local synthetic-fixture `--info` smoke test and confirm the output contains dimensions, defaults, net roles, and the memory breakdown.
- [x] 9.3 Run the convert stub on the host and confirm exit code 3, the M1 message, and no `.bmodel`, `manifest.json`, or output directory.
- [x] 9.4 Confirm no files outside `bmodel-tools/` were modified except the OpenSpec change, and that `ds4.c`, `tpu/`, and `reference/` are untouched.
- [x] 9.5 Run `openspec validate add-bmodel-tools-scaffold --strict` and fix any validation errors.
