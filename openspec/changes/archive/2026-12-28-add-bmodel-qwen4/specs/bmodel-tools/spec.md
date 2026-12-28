## ADDED Requirements

### Requirement: The Qwen4-35B-A3B target is supported

The tool SHALL support the Qwen4-35B-A3B architecture (`model_type=qwen4_moe`, GGUF `general.architecture=qwen4exp`) with 40 trunk layers plus one deferred MTP layer, hidden size 2048, 16 attention heads, 2 KV heads, head dim 256, 256 routed experts with top-8 routing, MoE intermediate size 512, shared-expert intermediate size 512, vocabulary 248320, maximum positions 1048576, 30 linear-attention and 10 full-attention layers with full attention at trunk layers 3, 7, ..., 39, 4 hyper-connection streams with low-rank 256, PLE at HF layer 2 / trunk index 1 with 16 heads of dim 128 and a base vocabulary of 10,000,000, and a QSA indexer with 4 query heads, 1 KV head, head dim 128, budget 2048, and compress ratio 4. The preferred source SHALL be the exact finetune `ukisai/Swift-Qwen4-35B-A3B`; the base `Qwen/Qwen4-35B-A3B` or a pre-quantized Qwen4 source SHALL be accepted only when passed explicitly and SHALL be recorded as a weight-identity mismatch. MTP SHALL be recorded as declared/deferred with `weights_present`, and no MTP or verify net SHALL be planned or compiled. The target SHALL NOT claim a bm1684x 35B build; a bm1684x request SHALL be budget-checked and rejected before compile.

#### Scenario: Target policy is resolved deterministically

- **WHEN** `--info` reads the public Qwen4 HF config or a `qwen4exp` GGUF metadata file
- **THEN** it reports 40 trunk layers, 1 MTP layer, 30 linear and 10 full-attention layers, hidden 2048, 16 heads, 2 KV heads, head dim 256, 256 experts, top-8 routing, MoE/shared intermediate 512, vocabulary 248320, maximum positions 1048576, HC 4/256, PLE 16 heads x 128 at trunk index 1, and QSA 4/1/128/2048/4
- **AND** the GGUF `block_count=41` is trimmed by `nextn_predict_layers=1` rather than reported as 41 trunk layers

#### Scenario: MTP is deferred rather than claimed

- **WHEN** the source config declares `mtp_num_hidden_layers=1` or the GGUF declares `nextn_predict_layers=1`
- **THEN** the plan records `mtp.declared=true`, `mtp.weights_present=<source index or GGUF result>`, and `mtp.deferred=true` with the reason that the M3 Qwen4 graph does not implement MTP and history KV is required
- **AND** no `mtp_block`, `mtp_block_cache`, `mtp_lm_head`, or `block_verify_i` net is planned or compiled
- **AND** a reference-only layer-40 or `mtp.*` net is recorded as `reference_only`, not failed

#### Scenario: The base or pre-quantized source is not confused with the finetune

- **WHEN** the operator passes `Qwen/Qwen4-35B-A3B` or a Qwen4 GPTQ/AutoRound repo instead of the Swift finetune
- **THEN** the manifest records `source.weight_identity="base_or_other"` and `source.exact_finetune=false`
- **AND** no quality or numeric claim is made from that source
- **AND** the tool does not silently substitute the base model when the Swift finetune is requested

### Requirement: Qwen4 model info and the 95-net plan are HC/PLE aware

The tool SHALL parse the Qwen4 HF config (nested `text_config`, `hc_count`, `hc_lowrank`, `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`, `ngram_size`, `ngram_vocab_size_base`, `heads_per_ngram`, `ple_layer_ids`, `ple_conv_kernel_size`, `ple_embed_dim`, `layer_types`, `mtp_num_hidden_layers`, `partial_rotary_factor`, and MRoPE sections) and the corresponding `qwen4exp` GGUF metadata (including `attention.recurrent_layers`, `attention.compress_ratios`, `hyper_connection.*`, `ple.*`, `attention.indexer.*`, and `nextn_predict_layers`). The plan for `ctx`, `chunk`, and history KV on SHALL contain exactly two top nets, two PLE nets at trunk layer 1, 40 `block` nets, 40 `block_cache` nets, exactly 10 `block_kv` nets on the full-attention layers, and one `lm_head` net, for a total of 95 nets. The block residual SHALL be the 4-stream `[1,T,8192]` contract; `position_ids` SHALL be `[4,T]`; the PLE nets SHALL consume `ple_emb` and a 9-row PLE history; and `lm_head` SHALL consume the final 4-stream state and apply the output HC mixer internally.

#### Scenario: The 95-net plan matches the Qwen4 layer pattern

- **WHEN** the plan is built for `ctx=8192`, `chunk=2048`, and history KV enabled
- **THEN** it contains `embedding`, `embedding_cache`, `ple_1`, `ple_cache_1`, `block_0..39`, `block_cache_0..39`, exactly 10 `block_kv` nets for layers 3, 7, ..., 39, and `lm_head`
- **AND** there are no `block_kv` nets for the 30 linear-attention layers and no MTP/verify nets
- **AND** the total is 95 nets

#### Scenario: Qwen4 block signatures use the 4-stream contract

- **WHEN** a full-attention `block_i` and `block_cache_i` signature is reported for `ctx=8192` and `chunk=2048`
- **THEN** `block_i` inputs are `input_states [1,2048,8192]` and `position_ids [4,2048]`, with the small mask weight, and outputs are `output_states [1,2048,8192]`, `k_cache [1,2048,2,256]`, and `v_cache [1,2048,2,256]`
- **AND** `block_cache_i` inputs are `input_states [1,1,8192]`, `position_ids [4,1]`, `attention_mask [1,1,1,8193]`, `history_k [1,8192,2,256]`, and `history_v [1,8192,2,256]`, and outputs are `output_states [1,1,8192]`, `k_cache [1,1,2,256]`, and `v_cache [1,1,2,256]`
- **AND** a linear-attention block keeps `recurrent_states [1,32,128,128]` and `conv_states [1,8192,4]`, and has no K/V cache or attention mask

#### Scenario: PLE nets are planned only at trunk layer 1

- **WHEN** the plan is built for `ctx=8192` and `chunk=2048`
- **THEN** `ple_1` has inputs `input_states [1,2048,8192]`, `ple_emb [1,2048,2048]`, and `ple_history [1,9,8192]`, and outputs `output_states [1,2048,8192]` and `ple_history [1,9,8192]`
- **AND** `ple_cache_1` has the same inputs and outputs at sequence length 1
- **AND** no other layer has a PLE net

### Requirement: Qwen4 hyper-connections are lowered with existing top ops

The tool SHALL represent the Qwen4 per-layer hyper-connection residual as four streams of 2048 values (`hc_dim=8192`) and SHALL implement both the attention and FFN mixers with the ds4 semantics: grouped RMS over the four streams, a low-rank-256 down projection followed by SiLU(`x/4`), a low-rank-256 up projection used as a sigmoid gate, a mean over the four gated streams to form the mixed 2048-wide input, and an inject projection of four values passed through `2*sigmoid(x/4)`. The HC residual combine SHALL add `inject_s * out` to each of the four streams. The final output mixer SHALL be applied inside `lm_head` without an inject gate. The lowering SHALL use only top ops already used by the pinned wheel's Qwen2/Qwen3.6 converters (for example `MatMul`, `RMSNorm`/`Reduce`/`Rsqrt`, `Slice`, `Reshape`, `Sigmoid`, `SiLU`, `Mul`, `Add`) and SHALL NOT require a new custom op. The manifest SHALL record the streams, low rank, dimension, mixer form, and the 8192-wide block contract.

#### Scenario: HC is present in every Qwen4 block

- **WHEN** a Qwen4 block MLIR is generated
- **THEN** it contains the attention HC mixer, the attention result combine, the FFN HC mixer, and the FFN result combine
- **AND** the block input and output tensors are 8192-wide
- **AND** the attention and MoE cores operate on the mixed 2048-wide tensor

#### Scenario: HC weights are mapped without the table

- **WHEN** the HF `attn_hyper_connection` and `mlp_hyper_connection` weights are loaded
- **THEN** the converter reads `hc_norm`, `input_mix_weight_down`, `input_mix_weight_up`, and `block_inject_weight` for both mixers and the output mixer
- **AND** the public GGUF fused `(8192,260)` down+inject tensor is split at column 256 if the GGUF path is used
- **AND** no PLE table shard is read as part of the HC mapping

#### Scenario: A missing HC surface fails precisely

- **WHEN** the selected wheel or weight layout lacks a required HC norm/down/up/inject tensor
- **THEN** conversion fails with a typed error naming the missing tensor or surface
- **AND** it does not silently drop HC or fall back to a single-stream residual

### Requirement: Qwen4 PLE is a host-gather branch and the 41 GB table stays out of the bmodel

The tool SHALL keep the Qwen4 PLE n-gram table out of the bmodel. The bmodel SHALL consume `ple_emb` rows gathered by the host and SHALL implement only the PLE key/value projections, grouped norms, gate, depthwise dilated conv, and residual update. The manifest SHALL record the PLE layer, n-gram size, heads per n-gram, head count and dim, convolution kernel, EOS id, head offsets and vocabulary sizes, layer multipliers, the table row count, head dim, dtype, byte size, HF shard pattern, GGUF tensor name, and `included=false`. The tool SHALL NOT copy, load, or hash the table payload by default. If the table is absent, conversion SHALL still produce a structurally complete PLE branch and SHALL record `table.present=false` and `runtime_gather_required=true`; it SHALL NOT claim that the bmodel can execute without the host table.

#### Scenario: The table is not in any bmodel net

- **WHEN** a Qwen4 bmodel is inspected
- **THEN** no tensor with the `ple_embedding.ngram_embedding` or `per_layer_token_embd` name is present
- **AND** the PLE nets consume only `ple_emb [1,T,2048]`, the PLE branch weights, and the 9-row history
- **AND** the manifest reports the external table bytes (about 40,960,917,504 bytes) and `included=false`

#### Scenario: The host-gather contract is explicit

- **WHEN** the manifest is written
- **THEN** it contains the n-gram size 3, 8 heads per n-gram, 16 heads of dim 128, EOS 248044, the 16 head offsets and vocabulary sizes, and the 3 layer multipliers
- **AND** it states that the host computes the 16 row ids from the token history and supplies 16 x 128 values per token as `ple_emb`
- **AND** it does not claim that ds4 already implements the gather

#### Scenario: A metadata-only fixture still produces a structurally complete PLE branch

- **WHEN** the source has the PLE branch weights but the 41 GB table is absent
- **THEN** conversion compiles `ple_1`/`ple_cache_1` from the branch weights and records `table.present=false`
- **AND** no numeric or runtime claim is made
- **AND** the plan self-check still verifies the PLE signatures

### Requirement: Qwen4 QSA is a recorded dense-prefix approximation in M3

The tool SHALL implement Qwen4 full attention as dense gated GQA over history in M3 and SHALL NOT claim exact QSA. The manifest and comparison SHALL record `qsa.mode="dense_fallback"`, `qsa.exact=false`, the 2048-token budget, the compress ratio 4, the indexer head counts and dimension, whether indexer weights are included, and the limitation that dense attention is exact only up to the QSA budget. The indexer q/k/norm weights MAY be omitted from the dense bmodel; if omitted, `indexer_weights_included=false`. The tool SHALL NOT use a Qwen3.6 bmodel or a different architecture as a Qwen4 reference. Exact QSA (block score, top-k block selection, and per-query gathered sparse attention) SHALL be a follow-up and SHALL NOT be claimed until a custom op or a host two-pass contract exists.

#### Scenario: The dense approximation is recorded

- **WHEN** a Qwen4 full-attention block is planned or compiled
- **THEN** it uses the main q/k/v and output projections with dense history attention
- **AND** the manifest records `qsa.mode="dense_fallback"`, `qsa.exact=false`, `budget=2048`, and the reason
- **AND** no report claims exact QSA or Qwen4 parity beyond 2048 tokens

#### Scenario: Indexer weights are not silently required

- **WHEN** the dense bmodel omits the indexer q/k/norm weights
- **THEN** the manifest records `indexer_weights_included=false`
- **AND** the plan self-check does not fail for omitting them
- **AND** a later exact-QSA build can set `qsa.exact=true` and include them without changing the dense artifact's claim

#### Scenario: A dense token smoke is not a parity result

- **WHEN** a device/runtime produces tokens for the dense-QSA bmodel
- **THEN** the comparison records a dense-prefix token smoke with the fixed prompts and token ids
- **AND** it records `qsa.approximation=true`
- **AND** KLD and Qwen4 parity remain `skipped` or unclaimed

### Requirement: Qwen4 source resolution records the table and weight identity

The tool SHALL resolve the Qwen4 exact finetune `ukisai/Swift-Qwen4-35B-A3B` as the preferred HF source, SHALL accept the base or a pre-quantized Qwen4 source only explicitly, and SHALL accept the public GGUF `antirez/qwen4-35b-a3b-gguf` as the metadata/tokenizer/table source. `auto` for the Swift finetune SHALL select BF16 because no exact-finetune Qwen4 GPTQ/AutoRound HF repo is pinned. `auto` for the public GGUF SHALL use its metadata/tokenizer path and SHALL fail conversion with a typed error that the `qwen4exp` GGUF weight path is not implemented in M3; it SHALL NOT silently use the GGUF, the base model, or a different quantization as a weight source. The manifest SHALL record the source kind, repo id, revision, quantization metadata, shards actually read, table identity, and `weight_identity`/`exact_finetune`. The 41 GB table SHALL NOT be hashed or downloaded as a side effect of metadata inspection.

#### Scenario: The Swift finetune resolves to BF16

- **WHEN** `--info` or conversion is requested for `ukisai/Swift-Qwen4-35B-A3B` with `--source-quant auto`
- **THEN** the resolved source is the Swift BF16 HF checkpoint
- **AND** the manifest records `weight_identity="exact_finetune"` and `exact_finetune=true`
- **AND** the tool does not substitute a base or pre-quantized repo

#### Scenario: The public GGUF is a metadata/table source, not a weight source

- **WHEN** conversion is requested directly from the public Qwen4 GGUF in M3
- **THEN** the tool can read its metadata and tokenizer and record the external table
- **AND** conversion fails with a typed error naming the unimplemented `qwen4exp` GGUF weight reader
- **AND** it does not produce a fake bmodel or silently use the GGUF's quantized weights

#### Scenario: The table is recorded without copying it

- **WHEN** the source index contains 128 `ple_embedding.ngram_embedding.shard_*.weight` tensors
- **THEN** the manifest records the shard pattern, shard count, rows, head dim, dtype, and bytes
- **AND** the converter does not request, copy, or hash those tensors by default
- **AND** `table.included=false`

### Requirement: The Qwen4 compact tokenizer GGUF is qwen4exp and metadata-only

The tool SHALL emit a compact `tokenizer.gguf` for Qwen4 with `general.architecture="qwen4exp"`, the `qwen4exp.` prefix, `tokenizer.ggml.pre="qwen4"`, the tokenizer arrays, special-token ids, the chat template when present, and the Qwen4 shape/HC/PLE/QSA/MTP metadata. It SHALL be metadata-only with `n_tensors=0` and SHALL NOT copy the 41 GB table or any tensor payload. When a `qwen4exp` GGUF is available, the tool SHALL copy its metadata/tokenizer records via the compact-GGUF writer; when only an HF directory is available, it SHALL synthesize the records from the HF config and tokenizer files. A missing or unsupported HF tokenizer SHALL fail with a typed error that tells the operator to pass the GGUF tokenizer source; it SHALL NOT invent token ids. The exact `ds4 --inspect --tpu` result SHALL be recorded; a rejection SHALL be a known metadata-only limitation with the `config/` fallback and `ds4_metadata_mode_required=true`.

#### Scenario: Qwen4 metadata is emitted

- **WHEN** the writer is given a Qwen4 HF directory or a `qwen4exp` GGUF
- **THEN** the output contains `general.architecture="qwen4exp"`, the tokenizer arrays, the chat template when present, and the Qwen4 HC/PLE/QSA/MTP metadata
- **AND** `n_tensors=0` and no tensor payload is present
- **AND** the vocabulary has no id beyond 248320

#### Scenario: The table is absent from the compact GGUF

- **WHEN** the compact Qwen4 GGUF is inspected
- **THEN** it contains no `ple_embedding.ngram_embedding`, `per_layer_token_embd`, or table payload
- **AND** the PLE metadata (offsets/vocab sizes/multipliers) is present
- **AND** the artifact is never used as a weight source

#### Scenario: ds4 rejection is recorded honestly

- **WHEN** the compact GGUF is presented to `ds4 --inspect --tpu`
- **THEN** the exact stdout/stderr and accepted/rejected state are recorded
- **AND** a rejection is reported as the known metadata-only limitation, with the `config/` fallback
- **AND** no ds4 runtime weight support is claimed

### Requirement: Qwen4 manifests, plan self-check, and comparison are explicit

The manifest v1 SHALL remain backward compatible and SHALL add validated optional Qwen4 sections for `model.hyper_connection` (count, low rank, dim, mixer), `model.ple` (layer ids/index, n-gram/head/conv/EOS/offsets/vocab/multipliers, and the external table), `model.qsa` (mode, exact, budget, compress ratio, head counts/dim, indexer weights included, reason), `model.mtp` (declared, layers, weights present, deferred, reason), `source.weight_identity`/`exact_finetune`, `kv.ple_state_bytes`/`ple_history_shape`, `stages`, and `comparison.self_check`. The plan self-check SHALL be the hard structural gate when no Qwen4 bmodel reference exists: it SHALL compare the inspected inventory and shapes against the resolved 95-net plan, the layer-type pattern, the 8192-wide block contract, the PLE nets at layer 1, the 10 `block_kv` nets, the KV/state shapes, the table exclusion, and the QSA approximation. A mismatch SHALL fail the conversion. If a Qwen4 bmodel reference is supplied, the structural comparison SHALL use architecture scope when contexts differ and SHALL NOT use a Qwen3.6 or other-architecture reference. Numeric SHALL be `skipped` without a device/runner; a token smoke SHALL not become a KLD or parity claim.

#### Scenario: The plan self-check passes without a reference

- **WHEN** a Qwen4 mini or full artifact is inspected and no Qwen4 bmodel reference exists
- **THEN** `comparison.structural.status="skipped"` with the exact missing-reference reason
- **AND** `comparison.self_check.status="pass"` with the 95-net inventory, 10 `block_kv`, 2 PLE at layer 1, the 8192-wide block contract, and the table exclusion
- **AND** the conversion may complete

#### Scenario: A wrong net set fails the self-check

- **WHEN** the inspected artifact is missing a PLE net, has a `block_kv` on a linear layer, has a single-stream 2048-wide block, or includes a table tensor
- **THEN** the plan self-check fails with the named issue
- **AND** the conversion exits nonzero even if numeric is skipped

#### Scenario: The dense-QSA limitation is machine-readable

- **WHEN** a Qwen4 manifest or comparison is written
- **THEN** it records `qsa.mode="dense_fallback"`, `qsa.exact=false`, the budget 2048, and the reason
- **AND** it does not claim Qwen4 parity or exact QSA

### Requirement: Qwen4 acceptance is staged and integration is gated

The tool SHALL accept the Qwen4 change only after the host-only metadata/tokenizer/GGUF and plan self-check tests pass, **and** a real mini/toy Qwen4 end-to-end conversion compiles and passes the plan self-check when the compiler environment is available. A missing compiler prerequisite is a named skip; an op/shape lowering failure is a hard failure, not a skip. The full 8K attempt SHALL be opt-in and gated by the exact source, the compiler environment, at least the recorded free-disk budget (about 160 GB for the HF BF16 path, including source, per-layer artifacts, and the tree combine), the host RAM budget, and optionally a device. If the source, disk, RAM, compiler, or device is absent, the stage SHALL be recorded `not_attempted` or `failed` with the measured reason; the tool MUST NOT fabricate a bmodel, hash, numeric result, or completed stage. The 256K/1M stages SHALL NOT be claimed in M3.

#### Scenario: Host-only acceptance is complete without the full source

- **WHEN** the apply environment has no Python 3.10 compiler or no 113 GB Qwen4 source
- **THEN** the Qwen4 config/GGUF parsing, 95-net plan, HC/PLE/QSA/MTP manifest, external table identity, tokenizer synthesis/copy, and plan self-check unit tests pass
- **AND** the full 8K stage is recorded `not_attempted` with the missing prerequisite
- **AND** no bmodel or numeric result is faked

#### Scenario: The mini conversion proves the graph

- **WHEN** the compiler is available and the mini Qwen4 fixture is supplied
- **THEN** the real pinned-wheel local converter produces a mini bmodel with the proportional net role set (2 embedding, 2 PLE at layer 1, 4 block, 4 block_cache, 1 block_kv, 1 lm_head), inspects it, and passes the plan self-check at `ctx=128`, `chunk=64`
- **AND** the mini bmodel is a real artifact with `model_tool` inventory; a lowering failure is reported with the exact op/shape rather than skipped or faked
- **AND** the result is recorded as a converter-path proof, not as a 35B quality or numeric result

#### Scenario: The full 8K stage is budget-gated

- **WHEN** the full Qwen4 8K attempt is requested
- **THEN** the tool preflights the source, free disk, host RAM, compiler, and device before downloading or compiling
- **AND** it stops before download/compile if the budget is insufficient, preserving any previous stage
- **AND** it records the measured required and available bytes and the stage status
- **AND** it does not claim a 256K or 1M Qwen4 artifact

### Requirement: Qwen4 tests are network-free, mockable, and integration-gated

The test suite SHALL cover the Qwen4 route without network, a device, `tpu_mlir`, or a multi-GB model. Unit tests SHALL use a synthetic `qwen4_moe` HF config with the real 35B dimensions and a mini/toy config, a synthetic `qwen4exp` GGUF metadata fixture, fake upstream/local converter modules, a fake MLIR importer/top-op recorder, captured `model_tool` text, and a mocked subprocess runner. A mini safetensors fixture SHALL exercise the real local converter end-to-end when the compiler is available. Integration tests SHALL skip with a named reason when Python 3.10, `tpu_mlir==1.31`, the Qwen4 source, the reference, a `cv84x6` target, the disk/RAM budget, or a device is absent, and SHALL never fake a conversion, bmodel, or numeric result.

#### Scenario: Qwen4 info and plan are unit-tested

- **WHEN** the unit suite runs on a host without `tpu_mlir`
- **THEN** it parses the synthetic Qwen4 config and GGUF metadata and asserts 40 trunk layers, 30/10 layer split, HC 4/256, PLE 16 x 128 at trunk index 1, QSA 4/1/128/2048/4, MTP 1, vocabulary 248320, and maximum positions 1048576
- **AND** it asserts the 95-net plan, 10 `block_kv`, the 8192-wide block signatures, `[4,T]` positions, the PLE nets only at layer 1, and the external table bytes

#### Scenario: The HC/PLE/QSA graph is unit-tested with a fake importer

- **WHEN** the local Qwen4 converter generates a block and the PLE nets with a fake MLIR importer/top recorder
- **THEN** the recorded op sequence contains the HC attention/FFN mixers and combines, the PLE key/value/gate/conv/history update, dense gated full attention, and no indexer or table read
- **AND** the output HC mixer is inside `lm_head`
- **AND** the converter never calls `gen_all_mlir`, `compile_all`, `execute_tasks`, or `run`

#### Scenario: Integration prerequisites are explicit

- **WHEN** the integration suite runs without the Qwen4 source, the compiler, the disk/RAM budget, or a device
- **THEN** each test is skipped or recorded with a reason naming the missing prerequisite
- **AND** the host-only and mini tests still run where their prerequisites exist
- **AND** no network download, device probe, fake bmodel, or numeric claim is produced by the unit suite

## MODIFIED Requirements

### Requirement: The Python 3.10 compiler boundary is enforced honestly

`--info` and `--download` SHALL run on the host Python without `tpu_mlir`. Conversion SHALL require Python 3.10 and `tpu_mlir==1.31`. The compiler adapter SHALL import `tpu_mlir` only inside the compiler subpackage, probe the required upstream classes and binaries, and fail with an actionable message when the interpreter, wheel, class, or binary is absent. The adapter SHALL select the upstream converter for the resolved model family: `llm.LlmConverter.LlmConverter` for the Qwen2 dense target and `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`. For `qwen4_moe`/`qwen4exp`, the adapter SHALL select a local Qwen4 graph builder that imports only `tpu_mlir` top ops and the pinned wheel's helper modules, probes `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `gen_ple_mlir`, and `use_small_mask`, and fails with a typed error naming any missing surface. The local builder SHALL NOT call `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`. The documented first-cut environment SHALL be the `sophgo/tpuc_dev:latest` Docker image, and the compiler environment SHALL install `psutil`, `torch`, and `safetensors` alongside the wheel.

#### Scenario: Info runs without the compiler

- **WHEN** `--info` runs under a host Python that does not have `tpu_mlir` installed
- **THEN** the command succeeds
- **AND** it does not import `tpu_mlir`

#### Scenario: Download runs without the compiler

- **WHEN** `--download` runs under a host Python that does not have `tpu_mlir` installed
- **THEN** the command succeeds
- **AND** it does not import `tpu_mlir`

#### Scenario: Convert fails honestly without the compiler

- **WHEN** `--convert` runs on a Python other than 3.10 or without `tpu_mlir`
- **THEN** the tool exits nonzero with a message naming the Python 3.10 and `tpu_mlir==1.31` requirement
- **AND** it does not attempt a partial or fake conversion

#### Scenario: Ready environment invokes the resolved converter

- **WHEN** `--convert` runs under Python 3.10 with `tpu_mlir==1.31` and the required binaries
- **THEN** the adapter constructs `llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`, `llm.LlmConverter.LlmConverter` for the Qwen2 target, and the local Qwen4 graph builder for `qwen4_moe`/`qwen4exp`
- **AND** it proceeds with per-layer generation and deployment
- **AND** it records the resolved upstream and binary versions

#### Scenario: Qwen4 uses the local graph builder

- **WHEN** the resolved model type is `qwen4_moe` and the compiler environment is ready
- **THEN** the adapter selects the local Qwen4 graph builder and probes its HC/PLE/block surface
- **AND** it does not select `Qwen3_5Converter` or fall back to a Qwen3.6-shaped graph
- **AND** a missing local surface fails with a typed adapter error naming it

#### Scenario: Missing upstream surface fails precisely

- **WHEN** the installed wheel lacks a required converter class, method, or compiler binary
- **THEN** conversion fails with a typed adapter error naming the missing surface
- **AND** it does not silently fall back to a different graph or an untracked shell command

#### Scenario: Docker is the documented compiler environment

- **WHEN** the user follows the environment documentation
- **THEN** the first-cut compiler environment is `sophgo/tpuc_dev:latest`
- **AND** `psutil` is installed alongside `tpu_mlir` because the upstream shell helper imports it
- **AND** image build performs no model download, compiler run, or hardware probe
