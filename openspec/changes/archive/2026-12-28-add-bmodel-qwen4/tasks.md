## 1. Qwen4 config, model info, and net plan

- [x] 1.1 Add `qwen4_moe`, `qwen4_moe_text`, and `qwen4exp` to the model-family constants in `info.py` and `defaults.py` without adding them to the Qwen3.5 converter selection.
- [x] 1.2 Extend `ModelInfo` with optional `hyper_connection`, `ple`, and `qsa` sections plus the existing MTP fields; keep the dense Qwen2 and Qwen3.6 manifest output unchanged.
- [x] 1.3 Parse the Qwen4 HF `text_config` fields: `hc_count`, `hc_lowrank`, `indexer_*`, `ngram_*`, `heads_per_ngram`, `ple_layer_ids`, `ple_conv_kernel_size`, `ple_embed_dim`, `layer_types`, `mtp`/`mtp_num_hidden_layers`, `partial_rotary_factor`, and MRoPE sections.
- [x] 1.4 Parse `qwen4exp.*` GGUF metadata: `hyper_connection.*`, `ple.*`, `attention.indexer.*`, `attention.compress_ratios`, `attention.recurrent_layers`, `nextn_predict_layers`, tokenizer vocabulary size, and `rope.dimension_sections` (accept the trailing zero section, e.g. `[11,11,10,0]`); trim the MTP block from `block_count`.
- [x] 1.5 Record the PLE table identity from HF (`ple_embedding.ngram_embedding.shard_{0..127}.weight`) and GGUF (`per_layer_token_embd.weight`): rows 160003584, head dim 128, BF16, 40,960,917,504 bytes, shard count 128, `included=false`.
- [x] 1.6 Add `_qwen4_net_plan()` to `info.build_net_plan()` with the 95-net set, 4-stream `[1,T,8192]` blocks, `[4,T]` positions, two PLE nets at trunk layer 1, 10 `block_kv`, and the output-mixer `lm_head`.
- [x] 1.7 Add the Qwen4 fields to `format_model_summary()`: HC, PLE/table, QSA approximation, MTP deferral, 30/10 layer split, 95 nets, and the block/PLE signatures.
- [x] 1.8 Add Qwen4 `defaults.py` policy resolution: `cv84x6`, `workers=1`, default `ctx=8192`, `chunk=2048`, history KV, group 128 for BF16 sources, and a bm1684x budget rejection before compile.
- [x] 1.9 Update `manifest.ModelInfo.to_manifest_dict()` only through the existing optional-section path so Qwen2/Qwen3.6 manifests remain byte-compatible.

## 2. Qwen4 memory accounting

- [x] 2.1 Add HC parameters to `memory._matrix_parameters()`: two mixes per layer, each `hc_dim x low_rank` down, `low_rank x hc_dim` up, and `hc_dim x hc` inject, for 40 layers.
- [x] 2.2 Add the PLE branch parameters (key 2048x8192, value 2048x2048, conv 8192x4, norms) and the 9x8192 PLE history state.
- [x] 2.3 Add `external_ple_table_bytes=40960917504` as a separate field that is excluded from `weights_bytes`/`total_bytes`, and add `ple_state_bytes` to the estimate/manifest.
- [x] 2.4 Update the Qwen4 prefill activation estimate for the 4-stream/8192-wide residual and the PLE branch; document that the estimate is guidance.
- [x] 2.5 Add Qwen4 8K assertions: device total ~22 GB, below the 32 GB `cv84x6` budget, and bm1684x rejected; table bytes never enter the device total.

## 3. Qwen4 source resolution and provenance

- [x] 3.1 Add Qwen4 source identities to `source.py`: Swift HF pin, `Qwen/Qwen4-35B-A3B`, the public GGUF repo/file, and explicit pre-quantized candidates; keep the Qwen3.6 candidate table untouched.
- [x] 3.2 Make `preferred_source()` family-aware: Swift pin + `auto` -> Swift BF16; explicit base/pre-quantized -> that source with `weight_identity="base_or_other"`; public GGUF + `auto` -> GGUF metadata path; never silently substitute Swift with base.
- [x] 3.3 Add a typed error for direct `qwen4exp` GGUF **weight** conversion stating that M3 supports the HF weight path and the GGUF is metadata/tokenizer/table only.
- [x] 3.4 Parse the HF `model.safetensors.index.json` for the table shard pattern/count and MTP `mtp.*` presence without reading tensor payloads.
- [x] 3.5 Record `weight_identity` and `exact_finetune` in `ResolvedSource`/`manifest_source()`; add the external table section to source provenance.
- [x] 3.6 Ensure `--info`/`--download` on the public GGUF reads only metadata/tokenizer and never fetches or hashes the table; document the 113.6 GB HF vs 61.7 GiB GGUF sizes.

## 4. Local Qwen4 graph builder

- [x] 4.1 Create `bmodel_tools/compiler/qwen4/` with a `Qwen4Converter` that exposes `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `gen_ple_mlir`, `use_small_mask`, `bmodel_dir`, `config_dir`, `num_core`, and `llm_config.layer_types`.
- [x] 4.2 Build a local `Qwen4Config` fallback from the on-disk `config.json` when `transformers.AutoConfig` does not know `qwen4_moe`; include the 40 trunk layer types, HC/PLE/QSA fields, and MTP metadata.
- [x] 4.3 Map the HF Qwen4 weight names: `self_attn.{q,k,v,o}_proj`, `q_norm`/`k_norm`, `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj,conv1d,A_log,dt_bias,norm}`, `mlp.experts.gate_up_proj/down_proj`, `mlp.shared_expert.*`, `mlp.gate.weight`, and the PLE/HC tensors; split combined tensors where the HF layout is packed.
- [x] 4.4 Implement the HC attention mixer: grouped RMS over 4 streams, down+inject projection split, `SiLU(x/4)`, up projection, sigmoid gate, stream mean, and `2*sigmoid(inject/4)`.
- [x] 4.5 Implement the HC residual combine and the FFN HC mixer/combine with the same semantics; keep the attention/MoE cores on the mixed 2048-wide tensor.
- [x] 4.6 Implement `embedding`/`embedding_cache` as the token embedding replicated into the four HC streams (`[1,T,8192]`).
- [x] 4.7 Implement the full-attention block by reusing the pinned wheel's gated GQA/qk-norm/partial-RoPE/small-mask helpers on the mixed tensor; keep history KV for `block_kv` and decode.
- [x] 4.8 Implement the linear-attention block by reusing the pinned wheel's gated delta rule/conv/recurrent-state helpers on the mixed tensor.
- [x] 4.9 Implement the Qwen4 MoE/shared-expert path and the final output HC mixer folded into `lm_head` (`[1,1,8192]` input).
- [x] 4.10 Implement `ple_1`/`ple_cache_1`: key/value projections, grouped norms, the ds4 gate (`dot/sqrt(E)`, `sqrt(|g|)`, sigmoid), value broadcast, causal dilated 4-tap conv with a 9-row history, and the residual update; never read the table.
- [x] 4.11 Add a dense full-attention fallback that does not emit the indexer q/k/norm weights; record `qsa.exact=false` and `indexer_weights_included=false`.
- [x] 4.12 Ensure the builder never calls `gen_all_mlir`, `compile_all`, `execute_tasks`, or `run`, and only calls individual `gen_*` methods.

## 5. Adapter, recipe, deploy, and scheduling

- [x] 5.1 Extend `compiler/adapter.py` with Qwen4 family detection and local-converter selection; probe `gen_ple_mlir` and the 40-entry `llm_config.layer_types`.
- [x] 5.2 Add Qwen4 fields to `build_args()` (`hc_count`, `hc_lowrank`, PLE/indexer values) and keep `mtp=False`, `llm_only=True`, `use_history_kv=True`, `dynamic=True`, `gen_test_input=False`.
- [x] 5.3 Extend `Qwen2Profile.from_model_info()` with HC/PLE/QSA and the Qwen4 family flag; keep the Qwen3.6 profile output unchanged.
- [x] 5.4 Add `ple_1`/`ple_cache_1` to `DeployRecipe.layer_nets()`/`net_names()` at layer 1 and recognize the nets in `classify_net()`.
- [x] 5.5 Extend `compiler/deploy.py`: PLE nets deploy `bf16` with `--quant_input --quant_output`, `--dynamic` only for `ple_1`, `io_alone` for `ple_cache_1`, and never `--gen_test_input`; block/PLE/lm_head addr/quant modes match the design.
- [x] 5.6 Update `convert.run_convert()`/`run_layer_smoke()` so layer 1 generates and compiles the PLE nets before its block nets, and the per-layer combine includes them.
- [x] 5.7 Add `ple_1`/`ple_cache_1` to the top/layer combine order and `state.json` resume hashing without changing Qwen2/Qwen3.6 behavior.

## 6. Qwen4 tokenizer and compact GGUF

- [x] 6.1 Add a Qwen4 branch to `gguf_writer.synthesize_hf_tokenizer_gguf()`: `general.architecture="qwen4exp"`, prefix `qwen4exp.`, `tokenizer.ggml.pre="qwen4"`, and the 248320-vocabulary tokenizer arrays.
- [x] 6.2 Emit Qwen4 metadata records: block/attention/MoE/linear/HC/PLE/QSA/MTP, table offsets/vocab/multipliers, RoPE sections, and the chat template when present.
- [x] 6.3 Add a `--tokenizer-gguf PATH` conversion option (and `BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF`) that copies a `qwen4exp` GGUF's metadata/tokenizer via `write_compact_gguf` with `n_tensors=0`; reject it for `--info`/`--download`.
- [x] 6.4 Make the HF fallback fail with a typed error when `tokenizer-compat/tokenizer.json` is absent or unsupported, instructing the operator to pass `--tokenizer-gguf`; never invent ids.
- [x] 6.5 Record `tokenizer_source` (`qwen4exp_gguf` or `hf_compat`), the exact `ds4 --inspect --tpu` result, and `ds4_metadata_mode_required` when rejected.
- [x] 6.6 Assert the compact GGUF has `n_tensors=0`, no table tensor, no payload, and a vocabulary with no id beyond 248320.

## 7. Manifest, comparison, and plan self-check

- [x] 7.1 Add validated optional manifest sections `model.hyper_connection`, `model.ple` (including the external table), `model.qsa`, `source.weight_identity`/`exact_finetune`, `kv.ple_state_bytes`/`ple_history_shape`, and `comparison.self_check`.
- [x] 7.2 Update `manifest.validate_manifest()` for the new sections and the combined KV/PLE state total; keep M2 manifests valid.
- [x] 7.3 Add `prefill_ple`/`decode_ple` roles to the known net roles and validate that PLE nets exist only at layer 1.
- [x] 7.4 Implement the plan self-check: 95 nets, 2 embedding, 2 PLE, 40 block, 40 block_cache, 10 block_kv, 1 lm_head, the layer-type pattern, the 8192-wide blocks, the table exclusion, and the QSA approximation.
- [x] 7.5 Make the self-check the hard gate when no Qwen4 bmodel reference exists; `structural.status="skipped"` with the exact reason, `comparison.self_check.status="pass"` or `fail`.
- [x] 7.6 Extend `compare/structural.py` for Qwen4 roles/signatures and reference-only MTP/verify nets; reject a Qwen3.6 or other-architecture reference as a Qwen4 reference.
- [x] 7.7 Record `qsa.mode="dense_fallback"`, `qsa.exact=false`, the budget, and the limitation in `comparison.json`; keep KLD/token-smoke claims separate.
- [x] 7.8 Record MTP `declared/weights_present/deferred/reason` and no MTP nets in the manifest.

## 8. Orchestration, budget, and staged acceptance

- [x] 8.1 Add Qwen4-specific stage preflight: HF source ~113.6 GB, bmodel ~21–22 GB, per-layer temp, tree-combine ~3x final, recommended ≥160 GB free disk and ≥32 GB RAM; stop before download/compile with measured bytes.
- [x] 8.2 Add Qwen4 source/GGUF/tokenizer/table options to `ConversionOptions` and the CLI conversion group; keep the three public modes and reject them for info/download.
- [x] 8.3 Make a direct Qwen4 GGUF conversion fail with the typed weight-path error after metadata/tokenizer resolution, without creating a fake output directory or bmodel.
- [x] 8.4 Ensure a skipped/failed 8K stage records `not_attempted`/`failed` and never claims an artifact; preserve any previous stage.
- [x] 8.5 Keep 256K/1M out of the M3 default matrix and document that they are not claimed.

## 9. Tests and fixtures

- [x] 9.1 Add `tests/qwen4_fixture.py` with the real 35B `qwen4_moe` config (metadata only), the DS4 mini dims, a synthetic `qwen4exp` GGUF metadata/tokenizer fixture (`n_tensors=0`), and a mini safetensors HF fixture builder.
- [x] 9.2 Add `test_qwen4_info.py`: HF/GGUF parsing, 40 trunk layers, 30/10 split, HC/PLE/QSA/MTP, table identity, maximum positions 1048576, and the no-transformers config fallback.
- [x] 9.3 Add `test_qwen4_plan.py`: 95 nets, 10 `block_kv`, PLE nets only at layer 1, `[1,T,8192]` blocks, `[4,T]` positions, `[1,9,8192]` PLE history, `lm_head` 8192 input, `ctx+1` decode mask, no MTP/verify nets.
- [x] 9.4 Add `test_qwen4_memory.py`: HC/PLE weights included, table excluded, PLE state, 8K device total under 32 GB, bm1684x rejection, and table bytes not in the device total.
- [x] 9.5 Add `test_qwen4_converter.py` with a fake MLIR importer/top recorder: HC mix/combine ops, PLE key/value/gate/conv/history, dense FAttention, output HC mixer in `lm_head`, no indexer/table read, and no `gen_all_mlir`/`compile_all`/`execute_tasks`/`run`.
- [x] 9.6 Add `test_qwen4_source.py`: Swift pin -> BF16, explicit base -> base identity, public GGUF -> metadata + typed weight error, table pattern/bytes, no silent Swift->base substitution, no table hash by default.
- [x] 9.7 Add `test_qwen4_tokenizer.py`: qwen4exp metadata, `pre=qwen4`, n_tensors=0, no table, chat template, missing-tokenizer typed error, ds4 rejection recording.
- [x] 9.8 Add `test_qwen4_manifest.py`/`test_qwen4_compare.py`: new sections, self-check pass/fail, no-reference skip, dense-QSA limitation, MTP reference-only, combined KV/PLE totals.
- [x] 9.9 Add `test_integration_qwen4.py`: mini end-to-end (compiler-gated), full 8K (source/disk/RAM/device-gated), ds4 inspect, and named skip reasons; never fake a bmodel or numeric result.
- [x] 9.10 Ensure all unit tests pass on a host with no network, no device, and no `tpu_mlir`; run `openspec validate --all --strict`.

## 10. Documentation and follow-ups

- [x] 10.1 Update `bmodel-tools/README.md`, `docs/ARCHITECTURE.md`, `docs/MEMORY.md`, `docs/ARTIFACTS.md`, and `docs/ENVIRONMENT.md` with the Qwen4 route, the 95-net set, HC/PLE/QSA contracts, the table/bmodel split, the source/disk matrix, the 8K gate, and the no-parity caveat.
- [x] 10.2 Document the external table sizes: 40,960,917,504 bytes (38.15 GiB) BF16; HF source 113.6 GB; public GGUF 61.7 GiB including table / ~23.56 GiB excluding; bmodel ~21–22 GB; recommended free disk ≥160 GB for the HF 8K path.
- [x] 10.3 Add a change-local `follow-ups.md` for exact QSA, `qwen4exp` GGUF weights (the ~23.56 GiB table-less source), MTP, ds4 host gather/execution, and full 8K/256K.
- [x] 10.4 Record the mini-conversion evidence and, when the full 8K is not attempted, the exact missing prerequisite/disk reason in `integration-report.md`; do not fabricate evidence.
- [x] 10.5 Run `openspec validate --all --strict` and the network-free unit suite; record any skipped integration prerequisite in the change and README.

## 11. Real pinned-wheel lowering and mini hard gate

- [x] 11.1 Subclass the pinned `llm.Qwen3_5Converter` in `compiler/qwen4/real.py` and reuse its `linear`, `rms_norm`, `moe`/`mlp`, MRoPE, small-mask, and weight-loading helpers for the real Qwen4 path.
- [x] 11.2 Lower the HC mix/combine, PLE gate/conv/history, dense QSA attention, linear attention, MoE/shared expert, and output HC mixer with real top ops; keep the semantic recorder only for `semantic_only=True`.
- [x] 11.3 Generate `embedding`, `embedding_cache`, `ple_1`, `ple_cache_1`, `block_*`, `block_kv_*`, `block_cache_*`, and `lm_head` MLIR through individual `gen_*` calls only.
- [x] 11.4 Build a 4-layer mini Qwen4 HF fixture with valid safetensors weights matching the Qwen4 names and a synthetic `qwen4exp` tokenizer GGUF.
- [x] 11.5 Compile the mini bmodel in the Python 3.10 compiler image at `ctx=128`, `chunk=64`, history KV on, and inspect it with `model_tool --info`/`--print`.
- [x] 11.6 Make the mini conversion the hard acceptance gate and record the exact artifact size, inventory, hashes, and compiler-image prerequisites.
- [x] 11.7 Re-run host and Python 3.10 pytest, ruff, and `openspec validate add-bmodel-qwen4 --strict`.
