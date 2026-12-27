## Why

ds4 now has a Sophgo TPU runtime that parses and loads a `.bmodel`, but the project has no reproducible way to produce that bmodel for a target model. The public Sophgo conversion flows are memory-hostile: the legacy per-layer ONNX path compiles prefill at full `seq_length` (O(seq²) masks/attention, fp32 initializers, all layers in parallel), and even the modern `llm_convert.py` path can upcast weights to fp32, spawn unbounded compile workers, and validate against the full context. Qwen2.5-class models are about to become the first end-to-end target in M1, so the compiler boundary and artifact contract must be pinned before conversion work starts.

This change creates the `bmodel-tools` scaffold: a thin Python project that owns source resolution, model mapping, memory policy, scheduling, and the ds4 artifact contract, while delegating graph compilation to the upstream `tpu_mlir` wheel. It deliberately defers real bmodel conversion to M1.

## What Changes

- Create `bmodel-tools/` as a standalone Python project with packaging, dependency split, Docker, Makefile, README, and docs.
- Add exactly three CLI modes: `--info <model>`, `--download <model>`, and default `--convert` (M0 dispatch plus an honest "compiler integration lands in M1" stub; it must never fake a bmodel).
- Resolve models from an HF repo id, a local HF directory, or a local GGUF file; support `--file`, `--revision`, `HF_HOME`, and `snapshot_download` `allow_patterns`.
- Implement model info for HF configs and GGUF metadata: architecture, dimensions, resolved defaults, planned net set, and a memory estimate. Human-readable output only; no user-authored JSON plan.
- Define the sane defaults for chip, quantization, context, prefill chunk, history KV, worker count, output path, validation, and resume.
- Add a compact tokenizer/metadata GGUF writer for GGUF sources (copy metadata/tokenizer with an omitted or zero-element tensor directory and no weight payload) with a synthetic fixture test; structure the HF-tokenizer synthesis path as a tested stub for M1.
- Define and write the `manifest.json` machine contract consumed by ds4 (net roles/shapes, KV layout, quant recipe, source hash).
- Split dependencies so `--info` and `--download` never require `tpu_mlir`; `--convert` fails honestly on the Python 3.10 / `tpu_mlir` boundary.
- Add network-free unit tests for CLI parsing/defaults, model info calculations, manifest schema, GGUF writer, and source resolution.

## Capabilities

### New Capabilities
- `bmodel-tools`: the source-resolution, model-info, compact-tokenizer, manifest, CLI, and environment-boundary contract for the standalone bmodel conversion tool.

### Modified Capabilities

None. Existing `sophgo-runtime`, `sophgo-engine`, and `fork-workspace` requirements are unchanged; the new tool emits artifacts for the existing runtime but does not alter its behavior.

## Impact

- Adds a new `bmodel-tools/` tree, documentation under `bmodel-tools/docs/`, and unit tests. No existing C source, `tpu/`, `ds4.c`, or `reference/` files are modified.
- Adds host-side dependencies (`huggingface_hub`, `transformers`, `gguf`, `numpy`) and a separate Python 3.10 compiler environment (`tpu_mlir==1.31`, `torch==2.11.0`, `psutil`).
- Establishes `manifest.json` as the machine-readable handoff to ds4 and the compact tokenizer GGUF as the second deployment artifact; neither is consumed by the current runtime until M1.
- Explicitly non-goals for this change: real bmodel conversion, Qwen3.6/Qwen4 support, HF publication, and a final license decision.
