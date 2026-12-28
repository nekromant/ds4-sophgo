## 1. Model info and policy for Qwen3.6 hybrid MoE

- [x] 1.1 Add a synthetic `qwen3_5_moe` HF config fixture with the pinned dimensions: 40 layers, hidden 2048, 16 heads, 2 KV heads, head dim 256, 256 experts top-8, MoE/shared intermediate 512, vocab 248320, max positions 262144, rope theta 10000000, MRoPE `[11,11,10]`, partial rotary 0.25, linear 16/32/128, conv 4, `layer_types` 3:1, `mtp_num_hidden_layers=1`, `tie_word_embeddings=false`, and nested `text_config` with no dense `intermediate_size`.
- [x] 1.2 Extend `ModelInfo` with optional MoE, layer-type, linear-attention, MRoPE/partial-rotary, and MTP fields; keep the dense Qwen2 fields and `to_manifest_dict()` backward compatible.
- [x] 1.3 Update config normalization to merge nested `text_config` while preserving the top-level `model_type=qwen3_5_moe` and `architectures`.
- [x] 1.4 Fall back to `shared_expert_intermediate_size` when dense `intermediate_size` is absent; parse `rope_parameters` theta/MRoPE/partial rotary; derive `layer_types` from `full_attention_interval` when absent.
- [x] 1.5 Add a Qwen3.6 policy resolver: chip `cv84x6`, 4 cores, `w4bf16`, history KV on, `chunk=2048`, `workers=1`, batch 1, one device; keep the M1 `bm1684x` default for Qwen2.
- [x] 1.6 Add a bm1684x 35B preflight that estimates weights plus KV and rejects the request before compile with an actionable `cv84x6`/lower-context message.
- [x] 1.7 Record MTP as declared/deferred (including `weights_present` from the source index) when history KV is on, with the upstream v1 incompatibility reason.
- [x] 1.8 Add unit tests for the config fixture, top-level model type, absent dense intermediate size, MoE/linear/MTP fields, and the bm1684x rejection.

## 2. Hybrid net plan, signatures, and memory accounting

- [x] 2.1 Add an optional `weights` field to `NetSpec` for compiler-side operands such as `attention_mask.weight`; keep `to_dict()` additive.
- [x] 2.2 Extend `build_net_plan()` to branch on `layer_types`: full layers get `block_{i}`, `block_kv_{i}` only when history is on, and `block_cache_{i}`; linear layers get `block_{i}` and `block_cache_{i}` with no `block_kv_{i}`.
- [x] 2.3 Emit the full-attention signatures: prefill `input_states [1,chunk,2048]` + `position_ids [3,chunk]` with the `MASK_SIZE` small-mask weight; history prefill adds `history_k/v [1,ctx,2,256]`; decode adds `attention_mask [1,1,1,ctx+1]` + history and returns new K/V `[1,1,2,256]`.
- [x] 2.4 Emit the linear-attention signatures: prefill `input_states`, `recurrent_states [1,32,128,128]`, `conv_states [1,8192,4]` when history; outputs `output_states` + `conv_state`; decode `input_states`, `conv_state`, `recurrent_state`; outputs `output_states` + `conv_state`; no position/mask/KV tensors.
- [x] 2.5 Emit `embedding`, `embedding_cache`, and top-k `lm_head` signatures for Qwen3.6; support the legacy full-logits/sample-head mode as an evidence-based switch.
- [x] 2.6 Compute `MASK_SIZE = npu_num * 8` per chip (128 for cv84x6, 512 for bm1684x) and report it in the plan/summary.
- [x] 2.7 Extend memory estimates with routed-expert weights, shared-expert/non-expert weights, full-attention KV only for the 10 full layers, linear recurrent/conv state for the 30 linear layers, prefill activation at chunk, decode workspace, and per-worker peak.
- [x] 2.8 Add the 8K/32K/256K memory table values as tests (full KV 160 MiB/640 MiB/5 GiB; linear state ~64 MiB; bmodel ~20–22 GB).
- [x] 2.9 Update `format_model_summary()` to print MoE, layer types, linear-attention dims, MTP deferral, and the hybrid KV split.
- [x] 2.10 Add unit tests for the 93-net plan, 10 `block_kv` nets, linear/full shapes, small mask, MRoPE position shapes, `ctx+1` decode mask, and the memory table.

## 3. Compiler adapter and deploy recipe for `Qwen3_5Converter`

- [x] 3.1 Select `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe` and keep `llm.LlmConverter.LlmConverter` for the dense Qwen2 path.
- [x] 3.2 Select the source handle independently: `SafetensorsModelHandle` + HF config for an HF directory, `GGUFModelHandle` + `create_gguf_config` for a local `.gguf` (with `llm_only=True`, no mmproj).
- [x] 3.3 Probe the selected converter's `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `use_small_mask`, and `llm_config.layer_types`; fail with a typed `CompilerAdapterError` naming any missing surface.
- [x] 3.4 Extend `build_args()` with the full Qwen3.5 surface: `chunk_length=0`, source group size/symmetry, `use_history_kv`, `dynamic`, `mtp=False`, `mtp_draft_len`, `mtp_vocab_size`, `llm_only=True`, `max_pixels/max_shape` that satisfy the 32-pixel multiple, and `num_core=0`.
- [x] 3.5 Extend the profile/recipe with `quant_group_size`, `quant_symmetric`, MoE dims, layer types, linear dims, MTP state, and `cv84x6`/4-core fields; keep the Qwen2 defaults.
- [x] 3.6 Make `DeployRecipe.net_names()` and `deploy.build_layer_tasks()` layer-type aware: `block_kv_{i}` only for full-attention layers; linear cache gets `--same_addr 0:0,1:1`.
- [x] 3.7 Make quant flags use the source group size/symmetry (128/true for the GPTQ source) rather than hard-coded 64/false; keep `--quant_input/--quant_output`, `--skip_validation`, `--high_precision`, `--disable_gdma_check`.
- [x] 3.8 Keep `--dynamic` for `block`/`block_kv` when history or `chunk < ctx`, do not add it to `block_cache` unless reference evidence requires it, keep `--disable_layer_group` evidence-only, `io_alone` for cache nets, and `--gen_test_input` forbidden.
- [x] 3.9 Extend `ConverterAdapter.generate_top()` and `generate_layer()` for the hybrid net set; call `gen_block_mlir(i)` once per layer; never call `gen_all_mlir`, `compile_all`, `execute_tasks`, or `run`.
- [x] 3.10 Add a one-layer adapter smoke path that generates and compiles one full layer and one linear layer (including `block_kv` only for the full layer) before the full matrix.
- [x] 3.11 Add unit tests with fake `LlmConverter`/`Qwen3_5Converter`: converter selection, source-handle selection, arg construction, per-layer calls, full/linear net returns, `block_kv` absence for linear, linear cache `--same_addr`, group/symmetry argv, and no forbidden flags.

## 4. Source resolution and quantization provenance

- [x] 4.1 Add source preference `auto|gptq|autoround|gguf|bf16`; `auto` orders the exact-finetune GPTQ, AutoRound, GGUF Q4_K_M, then BF16.
- [x] 4.2 Resolve the exact-finetune GPTQ repo (6 shards), AutoRound repo (5 shards), GGUF file, and BF16 repo with the existing `snapshot_download`/`--file`/`--revision` path; no network in unit tests.
- [x] 4.3 Parse the source quantization config (method, bits, group size, symmetry, dynamic/unquantized patterns) for HF safetensors, and the GGUF per-layer quant info for the GGUF fallback; feed it into the recipe and profile.
- [x] 4.4 Record `source.quantization` and per-shard SHA-256/size provenance in the manifest; include `config.json`, `quantize_config.json`, `quantization_config.json`, tokenizer, and chat template hashes.
- [x] 4.5 Fail with a typed error when the source quantization method/packing is unsupported; do not silently re-quantize the BF16 checkpoint or substitute the base model.
- [x] 4.6 Add unit tests for the fallback order, exact-finetune identity, GPTQ group-128/symmetric metadata, GGUF handle/config selection, unsupported-method failure, and manifest provenance.

## 5. Staged matrix, disk budget, and per-layer combine

- [x] 5.1 Add `--stages 8192,32768,262144` (mutually exclusive with `--ctx`) and `--require-stage <ctx>` for conversion; keep the default single-stage `--ctx` behavior for Qwen2 and the safe Qwen3.6 default of 8192.
- [x] 5.2 Implement a stage preflight for free disk, host RAM, device budget, and estimated output size; fail before download/compile when the budget is insufficient.
- [x] 5.3 Implement the stage runner: separate output directory/state per context, 8K first, 32K only after 8K, 256K only after 8K+32K.
- [x] 5.4 Implement the 256K single-full-layer `block_kv`/`block_cache` compile probe and a configurable time/disk/memory cap; record `not_attempted` or `failed` with the measured reason.
- [x] 5.5 Implement a two-level combine: combine each layer's nets into `layer_{i}.bmodel`, verify it, then combine top + layers into the final bmodel atomically.
- [x] 5.6 If `model_tool --combine` rejects a combined input, fall back to the M1 one-shot combine, record the disk increase, and skip 256K when the disk budget cannot hold it.
- [x] 5.7 Delete per-net bmodels and npz after the per-layer combine; keep one layer's intermediates at most; `gc.collect()` after each layer.
- [x] 5.8 Write a machine-readable stage summary (`stages` in the manifest and/or a documented `matrix.json`) with complete/not_attempted/failed, sizes, hashes, inspection results, and reasons.
- [x] 5.9 Ensure a failed/skipped 256K does not invalidate the 8K/32K artifacts, and `--require-stage` turns an incomplete requested stage into a nonzero exit.
- [x] 5.10 Add unit tests for stage ordering, budget rejection, per-layer combine ordering, fallback combine, cleanup, 256K not_attempted, and `--require-stage` behavior.
- [x] 5.11 Verify that the per-layer combine accepts a combined input and deduplicates the shared `block`/`block_kv`/`block_cache` weights; if not, record the fallback and the disk impact.

- [x] 5.12 Add a bounded-memory final-combine resolver (`auto`/`stock`/`tree`, `--combine-mode`) and select the tree path from the estimated final size versus host RAM/disk.
- [x] 5.13 Integrate the balanced-tree fold and file-backed allocator shim into the normal conversion path, preserving inputs until the final artifact is verified and writing atomically.
- [x] 5.14 Fall back from a stock OOM or a missing shim/tree failure with a recorded warning; never fake success.
- [x] 5.15 Record `combine_mode`, `combine_strategy`, `shim_used`, estimate, and measured peak RSS in the manifest/compile metadata; keep three public CLI modes.

## 6. Structural comparison, reference scope, and token smoke

- [x] 6.1 Extend inspector/recipe normalization to infer full vs linear layers from `history_k`/`conv_state`/`recurrent_state` inputs and to classify `block_kv` as full-only.
- [x] 6.2 Require 1 embedding, 1 embedding_cache, 1 lm_head, 40 block, 40 primary block_cache, and exactly 10 block_kv when history is on; reject block_kv on linear layers; allow and record a reference-only `vit` and reference-only `block_cache_{i}_{stage}` decode-chunk variants for the LLM-only/single-decode target.
- [x] 6.3 Compare architecture dims (hidden, heads, KV heads, head dim, dtype, layer-type pattern, linear state shapes) and `lm_head` semantics for hybrid targets.
- [x] 6.4 Add same-context exact capacity/state comparison (`capacity_checked=true`) and cross-context architecture scope (`capacity_checked=false`, `reference.scope="architecture"`, both contexts).
- [x] 6.5 Record public reference identity: URL/path, SHA-256, size, context, base-model vs finetune, and whether a 256K reference exists (it does not).
- [x] 6.6 Keep the structural gate as the hard gate; missing reference -> `skipped`; never invent a reference.
- [x] 6.7 Keep the existing `BMODEL_TOOLS_NUMERIC_COMMAND` token smoke; record fixed prompts, token ids/text, bmodel/reference identities, backend, and the runner's own status. If 35B reference/device is unavailable, label a smaller Qwen3.5 history run as a converter-path smoke only.
- [x] 6.8 Add KLD gating: attempt only when the runner exposes logits; otherwise record `skipped` with `top-k lm_head exposes no logits` or `no logits path`; no home-grown session.
- [x] 6.9 Auto-scope a supplied different-context reference and record it; add `--require-exact-reference` as an opt-in hard failure and keep `--require-numeric` behavior; structure failures exit nonzero even when numeric is skipped.
- [x] 6.10 Add unit tests for hybrid normalization, linear/full roles, block_kv absence, cross-context scope, same-context exact capacity, missing reference, token smoke, KLD skip reasons, and the smaller-Qwen3.5 smoke label.

## 7. Manifest, tokenizer GGUF, and documentation

- [x] 7.1 Extend manifest validation/writing with optional `model.moe`, `model.layer_types`, `model.linear_attention`, `model.mtp`, `quant` bits/group/symmetry/source/mixed, `kv` full/linear split, `stages`, and `reference` scope/context/base-model fields.
- [x] 7.2 Keep `manifest_version: 1` and all required M0/M1 sections unchanged; manifest remains output-only; missing required artifacts still fail.
- [x] 7.3 Generalize `synthesize_hf_tokenizer_gguf()` to pick `qwen2` vs `qwen35moe`/`qwen3_5` metadata; emit Qwen3.6 MoE, linear, MTP, tokenizer, and chat-template records with `n_tensors=0`; read a standalone `chat_template.jinja`/`chat_template.json` when `tokenizer_config.json` does not embed the template.
- [x] 7.4 Copy `config/` for the Qwen3.6 source, including quantization config files; record artifact paths relative to the manifest directory.
- [x] 7.5 Record the `ds4 --inspect --tpu` result for the qwen35moe compact GGUF; set `ds4_metadata_mode_required=true` on rejection and keep the `config/` fallback.
- [x] 7.6 Add unit tests for manifest MoE/hybrid/stage/reference fields, qwen35moe tokenizer metadata, vocab bounds, no payload, chat template, and ds4 rejection recording.
- [x] 7.7 Update `docs/ARCHITECTURE.md`, `docs/MEMORY.md`, `docs/ARTIFACTS.md`, `docs/ENVIRONMENT.md`, and `README.md` with the Qwen3.6 route, `cv84x6` target, source priority, net set, memory table, stage caps, reference scope, token/KLD boundary, MTP deferral, ds4 rejection, and bm1684x 35B non-goal.

## 8. Integration and acceptance

- [x] 8.1 Add the Qwen3.6 integration fixtures/gates: `BMODEL_TOOLS_SOURCE_DIR`, `BMODEL_TOOLS_REFERENCE_BMODEL`, `BMODEL_TOOLS_STAGE_CTXS`, `BMODEL_TOOLS_NUMERIC_*`, `BMODEL_TOOLS_KEEP_INTERMEDIATES`, and `HF_HOME`.
- [x] 8.2 Skip each integration test with a named reason when Python 3.10, `tpu_mlir==1.31`, the source, the reference, the `cv84x6` target, or a device is absent; never fake artifacts or numeric results.
- [x] 8.3 Run a one-full-layer and one-linear-layer smoke with the real GPTQ source; verify the expected signatures, `block_kv` only on the full layer, linear `same_addr`, and no all-layer materialization.
- [x] 8.4 Run the 8K stage end-to-end: artifacts, `model_tool --info/--print`, net inventory, structural architecture scope, resume, and a recorded outcome.
- [x] 8.5 Run the 32K stage after 8K; verify the KV capacity change is the only expected dimension change and record the reference scope.
- [x] 8.6 Preflight and probe 256K; run the full 256K stage only if the caps pass. Otherwise record `not_attempted`/`failed` with the measured reason and do not claim it.
- [x] 8.7 Run token smoke through an existing device/runtime if available; record token ids/text and backend. Record KLD as skipped unless a logits path exists.
- [x] 8.8 Run `ds4 --inspect --tpu` on the compact GGUF; record the exact rejection and the `config/` fallback; do not modify `ds4.c`, `tpu/`, or `reference/`.
- [x] 8.9 Verify resume by interrupting after a layer and confirming completed layers are skipped and the final artifacts are unchanged; verify `--require-stage` on a skipped 256K.
- [x] 8.10 Confirm only `bmodel-tools/` and the OpenSpec change were modified; `ds4.c`, `tpu/`, and `reference/` remain untouched.
- [x] 8.11 Record the final environment, source/reference hashes, per-stage artifact sizes/hashes, structural scope, numeric status, and any skip reasons in an integration report.
- [x] 8.12 Run `openspec validate --all --strict` and the full host `pytest` suite; fix all failures.
- [x] 8.13 Acceptance rule: 8K must be complete for M2 acceptance. 32K is complete or `not_attempted` with a budget reason. 256K is complete or `not_attempted`/`failed` with a measured reason; it is never claimed unless the artifact exists and was inspected. A change with integration skipped is acceptable only with mock coverage and the missing prerequisite recorded.

- [x] 8.14 Prove the integrated combine path without recompiling: run the library tree/shim fold on a representative real subset extracted from the verified 8K artifact and verify the subset inventory.
