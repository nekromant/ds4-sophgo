## Why

M0 established the `bmodel-tools` planning and artifact contract, but default conversion still stops at the compiler boundary and produces no deployable artifact. M1 must turn that contract into a real, reproducible bmodel for one pinned target and prove it against an existing Sophgo reference, otherwise the ds4 TPU path has no trustworthy producer.

The first target is `Qwen/Qwen2.5-1.5B-Instruct` on `bm1684x` with `w4bf16`, `ctx = chunk = 2048`, and history KV disabled. The reference is `qwen2.5-1.5b_int4_seq2048_1dev.bmodel`, fetched with `dfss` as documented in `reference/LLM-TPU/models/Qwen2_5/README.md`. The local `qwen2-7b_int4_seq512_1dev.bmodel` with `Qwen/Qwen2-7B-Instruct` is only a fallback if the primary reference cannot be obtained.

## What Changes

- Add a Python 3.10 compiler adapter around the pinned `tpu_mlir==1.31` wheel. It uses upstream `llm.LlmConverter`/`LlmLoad` primitives per layer, `model_deploy.py` for MLIR-to-bmodel, and `model_tool` for inspection and combination; it does not vendor or patch the wheel.
- Replace the M0 conversion stub with a memory-aware, per-layer pipeline: generate one layer's prefill and decode MLIR/weights, compile its nets with at most the configured worker count, delete the temporary weights, then advance. No whole-model ONNX graph and no all-layer materialization.
- Inspect the reference first with `model_tool --info`/`--print` and derive the recipe from evidence: the `lm_head` mode (legacy full logits plus greedy/sample head vs modern top-k), per-layer vs shared blocks, `--disable_layer_group`, `--dynamic`, and address modes. Do not pin flags the reference contradicts.
- Implement the Qwen2.5-1.5B net set: `embedding`, `embedding_cache`, `block_{i}`, `block_cache_{i}`, `lm_head`; prefill at 2048, decode at 1 with KV capacity 2048, `io_alone` for cache nets unless the reference says otherwise, and no `block_kv` because history KV is off.
- Replace the HF-tokenizer GGUF stub with real synthesis of a compact, metadata-only GGUF (vocab, merges, special-token ids, chat template, and Qwen2 shape metadata) and emit an optional `config/` directory.
- Emit real deployment artifacts: combined `model.bmodel`, compact `tokenizer.gguf`, `manifest.json` with actual net signatures and source hashes, `config/`, and a resume state file.
- Add a structural comparison gate against the reference (`model_tool --print`/`--info` net names, shapes, and memory) and write `comparison.json`. Numeric comparison is an optional smoke check only: use an existing device or upstream simulator/`model_runner.py` path when available; otherwise record `numeric.status="skipped"` with the exact missing prerequisite. M1 does not implement a home-grown bmodel execution session, and `--require-numeric` is an opt-in hard failure.
- Gate compiler integration tests on Python 3.10, `tpu_mlir`, the source model, and the reference bmodel; keep all unit tests network-free, device-free, and mock the compiler. If the full integration environment is unavailable, implement and test all mockable paths, record the missing prerequisite, and skip the integration test explicitly rather than fake a conversion.
- Update documentation and the delta spec for the compiler boundary, scheduling, tokenizer synthesis, manifest provenance, comparison gates, and environment setup.

## Capabilities

### New Capabilities

None. The work extends the existing `bmodel-tools` contract.

### Modified Capabilities

- `bmodel-tools`: conversion becomes real (compiler invocation, per-layer scheduling, output artifacts), HF tokenizer GGUF synthesis replaces the M1 stub, the manifest records actual net signatures and provenance, and reference comparison becomes part of the conversion result.

## Impact

- Affects `bmodel-tools/` only: new compiler-adapter and comparison modules, real conversion orchestration in `convert.py`, tokenizer synthesis in `gguf_writer.py`, manifest extensions, tests, docs, and Docker/requirements pinning. `src/bmodel_tools/cli.py` keeps exactly three modes; comparison is a conversion option (`--reference`, `--require-numeric`) plus a separate `bmodel-compare` helper entry point, not a fourth mode.
- Adds Python 3.10 compiler dependencies (`tpu_mlir==1.31`, `torch==2.11.0`, `psutil`, `safetensors`, and the wheel's pinned `transformers==5.6.2`) and keeps the host-only `--info`/`--download` path free of them.
- Uses the existing `dfss` reference download and the Hugging Face source cache; no model weights are redistributed.
- M1 MUST NOT modify `ds4.c`, `tpu/`, or `reference/`. If the current ds4 inspect path rejects a Qwen2 compact GGUF, M1 records the exact rejection, emits the `config/` fallback, and proposes a metadata-only ds4 inspect mode as a separate follow-up; it does not claim ds4 runtime weight support.
- Explicit non-goals: Qwen3.6/Qwen4, MoE/TP/PP, vision, MTP/speculative decoding, SSD streaming, HF publication, a final license decision, a user-authored JSON plan format, a home-grown bmodel execution/session runtime, and any runtime source change.
