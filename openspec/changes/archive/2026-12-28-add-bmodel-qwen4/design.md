## Context

M2 delivered a reproducible per-layer Qwen3.6-35B-A3B hybrid MoE producer on `cv84x6`: 93 nets, history KV, `block`/`block_kv`/`block_cache`, per-layer streaming, a source-driven int4 recipe, a 41 GB-class-aware final combine, architecture-scoped comparison, and a metadata-only compact GGUF. M3 must move from Qwen3.6 to the actual project target, `ukisai/Swift-Qwen4-35B-A3B` (`model_type=qwen4_moe`, GGUF `qwen4exp`).

Qwen4 is not a small Qwen3.6 delta. It adds three graph-level features:

| Feature | Qwen4 semantics | M3 treatment |
|---|---|---|
| Hyper-connections (HC) | 4 residual streams of 2048 values (`hc_dim=8192`), grouped RMS, low-rank 256 down/up, sigmoid gate, mean over streams, inject `2*sigmoid(x/4)` | Lower into the block graph with existing top ops |
| PLE / hashed n-gram | 16 heads x 128 dims, 3-gram hashing, 160,003,584-row BF16 table (~40.96 GB), branch at HF layer 2 / trunk index 1 | Host gathers rows; bmodel has projection/gate/conv/norm nets only; table excluded |
| QSA sparse attention | 4 indexer query heads, 1 KV head, 128 dim, budget 2048, compress ratio 4, block-shared top-k | Dense-prefix approximation in M3; exact QSA deferred |
| MTP | 1 hybrid layer (trunk layer 40) | Deferred; no MTP/verify nets |

The exact resolved Qwen4 dimensions from the public HF config and the public GGUF metadata are:

| Field | Value |
|---|---|
| architecture / model type | `Qwen4MoeForConditionalGeneration` / `qwen4_moe` |
| GGUF architecture | `qwen4exp` |
| trunk layers / MTP | 40 / 1 (`mtp_num_hidden_layers=1`, GGUF `nextn_predict_layers=1`) |
| layer pattern | full at 3, 7, ..., 39; 30 linear + 10 full |
| hidden / heads / KV heads / head dim | 2048 / 16 / 2 / 256 |
| routed experts / top-k / MoE FFN / shared FFN | 256 / 8 / 512 / 512 |
| linear attention | 16 key heads, 32 value heads, key/value head dim 128, conv kernel 4 |
| HC | 4 streams, low-rank 256, `hc_dim=8192` |
| PLE | `ple_layer_ids=[2]` (1-based) => trunk index 1; `ngram_size=3`; 8 heads per n-gram => 16 heads; head dim 128; base vocab 10,000,000; conv kernel 4; EOS 248044 |
| QSA | `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_budget=2048`, `indexer_compress_ratio=4` |
| vocab / max positions | 248320 / 1048576 |
| RoPE | theta 10,000,000; partial rotary 0.25 (64 of 256); MRoPE sections `[11,11,10]` (GGUF `[11,11,10,0]`) |
| output gate | sigmoid (gated q, doubled q projection) |
| tied embeddings | false |

The public HF artifact layout is known:

- `ukisai/Swift-Qwen4-35B-A3B`: 33 safetensors shards (plus `model-00011-weights.safetensors`), `model.safetensors.index.json`, `total_size=113,646,523,896`, BF16 56.8 B params; `config.json`, `configuration.json`, `generation_config.json`, `tokenizer_config.json`, `tiktoken.model`, `tokenization_qwen4.py`, `encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenizer-compat/{tokenizer.json,vocab.json,merges.txt,tokenizer_config.json,chat_template.jinja}`, processor/preprocessor/video configs, and a 27-block vision tower.
- The PLE table is not one tensor in HF. It is `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` plus `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes`. The 128 shards total 160,003,584 x 128 BF16 = 40,960,917,504 bytes (38.15 GiB). HF weight names use `model.language_model.layers.N.{self_attn,linear_attn,mlp,attn_hyper_connection,mlp_hyper_connection}...`; MTP is `mtp.*`.
- The public GGUF `antirez/qwen4-35b-a3b-gguf` has `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf` (61.7 GiB including the BF16 table; ~23.56 GiB excluding it) and `Qwen4-35B-A3B-BF16.gguf` (113.7 GB). It carries `general.architecture=qwen4exp`, `qwen4exp.ple.*` offsets/vocab/multipliers, `qwen4exp.hyper_connection.*`, `qwen4exp.attention.indexer.*`, `qwen4exp.attention.recurrent_layers`, tokenizer arrays with `tokenizer.ggml.pre=qwen4`, and the chat template. It is the natural metadata/tokenizer/table source.

Constraints:

- Only `bmodel-tools/` and OpenSpec artifacts change. `ds4.c`, `tpu/`, and `reference/` are read-only.
- Host `--info`/`--download` stay compiler-free. Conversion stays Python 3.10 + `tpu_mlir==1.31`.
- No user-authored JSON plan. `manifest.json` and `comparison.json` are outputs.
- The public CLI keeps exactly three modes.
- No home-grown bmodel execution/session.
- The apply host has ~62 GB free disk and ~30 GB RAM at design time; the full Qwen4 8K attempt cannot fit there. The design must gate it, not fake it.

## Goals / Non-Goals

**Goals:**

- Make `--info` understand Qwen4 HF configs and `qwen4exp` GGUF metadata and report the exact 95-net plan, HC/PLE/QSA/MTP, the external table, and the memory/disk budget.
- Add a local Qwen4 graph builder that produces the real HC/PLE/hybrid block set and is selected by the compiler adapter without importing any new third-party dependency.
- Include HC in the bmodel and keep the 4-stream contract explicit for ds4.
- Keep the 41 GB PLE table out of the bmodel; consume host-gathered rows through `ple_emb`, and record the host-gather contract in the manifest.
- Implement QSA as an explicit dense-prefix approximation for the first bring-up, never claiming exact QSA or Qwen4 parity beyond the 2048-token budget.
- Defer MTP and record it with `weights_present` and the reason.
- Add a plan self-check that is the hard structural gate when no Qwen4 bmodel reference exists.
- Add a mini/toy Qwen4 end-to-end fixture and gated full-8K integration; no fake artifacts, no fabricated bmodel, no numeric claim without a device.
- Keep the M2 Qwen3.6 route and Qwen2 route unchanged.

**Non-Goals:**

- Exact QSA (block-shared top-k gather attention). It needs a custom op or a host two-pass contract; follow-up.
- MTP compilation/execution and `block_verify_*` nets.
- ds4 runtime execution, host gather implementation, KV payload, or prefix caching.
- Vision, TP/PP, SSD streaming, expert streaming, HF publication (M4).
- Direct `qwen4exp` GGUF **weight** conversion. M3 implements the HF weight path; the public GGUF is the metadata/tokenizer/table source in M3. The smallest identified weight source is the GGUF minus its table (~23.56 GiB), but a `qwen4exp` GGUF weight reader is a follow-up.
- Any claim that a dense-QSA 8K bmodel is numerically equivalent to Qwen4.

## Decisions

### D1. Qwen4 family detection, config model, and upstream boundary

Add `qwen4_moe`, `qwen4_moe_text`, and `qwen4exp` to the hybrid family detection (but **not** to the Qwen3.5 converter selection). `ModelInfo` gains optional Qwen4 sections:

```text
hyper_connection: {count: 4, low_rank: 256, dim: 8192, mixer: "grouped_rms_lowrank_sigmoid"}
ple: {hf_layer_ids: [2], trunk_index: 1, ngram_size: 3, heads_per_ngram: 8,
      num_heads: 16, head_dim: 128, conv_kernel: 4, eos_token_id: 248044,
      head_offsets: [16], head_vocab_sizes: [16], layer_multipliers: [3],
      table: {tensor_pattern, shard_count, rows: 160003584, head_dim: 128,
              dtype: "bf16", bytes: 40960917504, included: false}}
qsa: {mode: "dense_fallback", exact: false, budget: 2048, compress_ratio: 4,
      query_heads: 4, kv_heads: 1, head_dim: 128,
      indexer_weights_included: false, reason: "..."}
mtp: {declared: true, num_hidden_layers: 1, weights_present: true, deferred: true,
      reason: "M3 Qwen4 graph does not implement MTP; upstream v1 also rejects MTP with history KV"}
```

Config parsing:

- `_normalized_config_mapping()` already merges nested `text_config` and preserves top-level `model_type`/`architectures`. Qwen4's `config.json` uses exactly that shape.
- Parse `hc_count`, `hc_lowrank`, `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio`, `ngram_size`, `ngram_vocab_size_base`, `heads_per_ngram`, `ple_layer_ids`, `ple_conv_kernel_size`, `ple_embed_dim`, `mtp`/`mtp_num_hidden_layers`, and `layer_types`.
- For the GGUF path, parse `qwen4exp.{hyper_connection,ple,attention.indexer,attention.compress_ratios,attention.recurrent_layers,...}`. Use `nextn_predict_layers` to trim the MTP block from the trunk. Derive `layer_types` from `attention.recurrent_layers` (true=linear, false=full) rather than assuming a pattern; verify it matches full at 3,7,...,39.
- `ModelInfo.n_layers` is the **trunk** count (40). `mtp_num_hidden_layers` is separate. `layer_types` has 40 entries. The GGUF `block_count=41` is trimmed by `nextn_predict_layers=1`.
- The `vocab_size` from GGUF comes from `tokenizer.ggml.tokens` (248320); do not require a `qwen4exp.vocab_size` key.

The adapter imports a **local** `bmodel_tools.compiler.qwen4.converter.Qwen4Converter` for Qwen4, never `llm.Qwen3_5Converter` for this family. The local converter may import `llm.Qwen3_5Converter`/`LlmConverter` helpers (MLIR importer, `_fa_attention`, `_fa_save_weights`, `set_common_weight`, MoE helpers, `save_mlir_module`) but owns `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`, `gen_ple_mlir`, and `use_small_mask`.

`_load_config` tries `transformers.AutoConfig` first. If the installed transformers lacks `qwen4_moe`, it builds a local `Qwen4Config` from the on-disk JSON (no `trust_remote_code`, no network). The config exposes the attributes the graph needs, including `text_config`.

Alternatives considered:

- **Extend upstream `Qwen3_5Converter` in place.** Rejected: the wheel is pinned and read-only; HC/PLE change the residual contract and net signatures, and patching site-packages is not reproducible.
- **Keep HC/PLE outside the bmodel.** Rejected: it would move 40 layers of HC matmuls and the PLE branch into ds4, which M3 must not modify, and it would not test the real graph.
- **Treat Qwen4 as a Qwen3.6 config with a bigger head dim.** Rejected: it would silently produce a Qwen3.6-shaped bmodel that cannot run Qwen4.

### D2. The Qwen4 block graph and the 4-stream contract

Each trunk layer is a single net per stage. The residual `R` is `[1,T,hc,E]` flattened as `[1,T,8192]` at the bmodel boundary. The block performs:

```text
R [T,4,2048]
  ├─ HC attn mix: grouped RMS -> xn [T,4,2048]
  │     down+inject: xn @ [down(256); inject(4)] -> lo [T,260]
  │     lo_main = silu(lo[:256]/4); inj = 2*sigmoid(lo[256:]/4)
  │     gate = lo_main @ up [256->8192]
  │     mixed = mean_s(sigmoid(gate_s) * xn_s)          -> [T,2048]
  ├─ attention(mixed) -> out [T,2048]
  │     full: gated GQA + q/k norm + partial RoPE + FAttention (dense/history)
  │     linear: gated delta rule + conv/recurrent state (reuse Qwen3.6 core)
  ├─ HC combine: R_s += inj_s * out
  ├─ HC ffn mix: same grouped-RMS/down/up/inject on R -> mixed2 [T,2048], inj2 [T,4]
  ├─ MoE(mixed2) -> out2 [T,2048]  (256 experts top-8 + shared expert)
  └─ HC combine: R_s += inj2_s * out2
```

The HF weights are separate `attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}` and `mlp_hyper_connection.*`. The public GGUF fuses down+inject into `(8192,260)`; the converter uses the HF separate tensors and may fuse them for the GGUF path later. The fused and separate forms are mathematically identical when split at column 256.

Lowering uses only existing top ops:

| Step | Top ops |
|---|---|
| grouped RMS over 4 streams | `Reshape`, `Mul`, `Reduce` (mean of squares), `Rsqrt`, `Mul` (gamma), `Reshape` |
| low-rank down/up/inject | `MatMul` (or `A16MatMul`), `Slice`, `SiLU`, `Sigmoid` |
| mean over streams | `Reshape` to `[T,4,2048]`, `Reduce(mean, axis=1)` |
| combine | `Mul` broadcast `[T,4,1] * [T,1,2048]`, `Add` |
| gated q / qk norm / partial RoPE | reuse upstream `_fa_attention` (`Slice`, `Reshape`, `RMSNorm`, `Rope`, `FAttention`, `Sigmoid`) |
| linear attention | reuse upstream gated delta rule (`RecurrentGatedDeltaRule`, `ChunkGatedDeltaRule`, `Conv`) |

Why this shape:

- It matches `ds4.c` `qwen4_ref_hc_mix`/`qwen4_ref_hc_combine` exactly: `lo = silu(down(xn)/hc)`, `mixed = mean_s(sigmoid(up(lo)) * xn)`, `inj = 2*sigmoid(inject(xn)/hc)`.
- It keeps the attention/MLP cores on a single `[T,2048]` tensor, so the upstream Qwen3.6 attention and MoE helpers remain reusable. The HC wrapper is the only new residual logic.
- It gives ds4 one stable boundary: it passes and receives `[1,T,8192]`, not four separate tensors. The runtime can keep the four streams contiguous.

The final output HC mixer (`hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}`, no inject) is folded into `lm_head`: `lm_head` input is `[1,1,8192]`, internally mixes to `[1,2048]`, then projects to `token_id`/logits. This avoids an extra net and matches ds4's "final mixer on the last token only" behavior.

### D3. Net plan: 95 nets

For `ctx`, `chunk`, history KV on:

| Net | Role | Stage | Key inputs | Key outputs |
|---|---|---|---|---|
| `embedding` | `prefill_embedding` | prefill | `input_ids [1,chunk]` | `embedding [1,chunk,8192]` (same 2048 vector replicated to 4 streams) |
| `embedding_cache` | `decode_embedding` | decode | `input_ids [1,1]` | `embedding_cache [1,1,8192]` |
| `ple_1` | `prefill_ple` | prefill | `input_states [1,chunk,8192]`, `ple_emb [1,chunk,2048]`, `ple_history [1,9,8192]` | `output_states [1,chunk,8192]`, `ple_history [1,9,8192]` |
| `ple_cache_1` | `decode_ple` | decode | `input_states [1,1,8192]`, `ple_emb [1,1,2048]`, `ple_history [1,9,8192]` | `output_states [1,1,8192]`, `ple_history [1,9,8192]` |
| `block_i` full | `prefill_block` | prefill | `input_states [1,chunk,8192]`, `position_ids [4,chunk]`; small mask weight | `output_states [1,chunk,8192]`, `k_cache/v_cache [1,chunk,2,256]` |
| `block_kv_i` full | `prefill_history_block` | prefill | `input_states`, `position_ids [4,chunk]`, `history_k/v [1,ctx,2,256]`; small mask | `output_states [1,chunk,8192]`, new K/V `[1,chunk,2,256]` |
| `block_cache_i` full | `decode_block` | decode | `input_states [1,1,8192]`, `position_ids [4,1]`, `attention_mask [1,1,1,ctx+1]`, `history_k/v [1,ctx,2,256]` | `output_states [1,1,8192]`, new K/V `[1,1,2,256]` |
| `block_i` linear | `prefill_block` | prefill | `input_states [1,chunk,8192]`, `recurrent_states [1,32,128,128]`, `conv_states [1,8192,4]` | `output_states [1,chunk,8192]`, `conv_state [1,8192,4]` |
| `block_cache_i` linear | `decode_block` | decode | `input_states [1,1,8192]`, `conv_state`, `recurrent_state` | `output_states [1,1,8192]`, `conv_state` |
| `lm_head` | `lm_head` | output | `input_states [1,1,8192]` | `token_id [1,1]` or `logits [1,248320]` |

Count: 2 top + 2 PLE + 40 block + 40 block_cache + 10 block_kv + 1 lm_head = **95**. No MTP/verify nets. `position_ids` is `[4,T]` because ds4 writes four MRoPE axes (the fourth is zero; the converter slices/uses the three nonzero sections). Record `mrope_section=[11,11,10,0]`.

The PLE nets are adjacent to layer 1 (trunk index 1). The adapter `generate_layer(1)` calls `gen_ple_mlir()` before `gen_block_mlir(1)` and returns `ple_1, ple_cache_1, block_1, block_1's cache/kv`. `build_layer_tasks(1)` includes the PLE tasks. All other layers are unchanged. The host execution order is `embedding -> ple_1 -> block_1 -> ... -> block_39 -> lm_head` for prefill and `embedding_cache -> ple_cache_1 -> block_cache_1 -> ... -> block_cache_39 -> lm_head` for decode; the manifest net list preserves this order so ds4 can chain the nets without guessing.

### D4. PLE: host gather, bmodel branch, and table exclusion

The bmodel never contains the 160,003,584 x 128 table. The PLE net consumes `ple_emb [1,T,2048]`, which is 16 gathered rows of 128 values each, flattened in head order. The host computes the 16 row ids from the token history with the ds4/Qwen4 hash:

```text
for n in 2..3:
  mixed = token[0]*mult[0] xor token[1]*mult[1] xor ... xor token[n-1]*mult[n-1]
  for g in 0..7:
      head = (n-2)*8 + g
      row = mixed % head_vocab_sizes[head] + head_offsets[head]
```

EOS 248044 fills the context at and before the last EOS. The manifest records `ngram_size`, `heads_per_ngram`, `head_offsets`, `head_vocab_sizes`, `layer_multipliers`, `eos_token_id`, `table.rows=160003584`, `table.head_dim=128`, `table.row_bytes=256`, `table.bytes=40960917504`, `table.included=false`, the HF shard pattern, and the GGUF tensor name. The host gather is ds4's `qwen4_ple_step`/`qwen4_ngram_read`; M3 does not modify ds4.

The PLE branch computes, in the net:

```text
key   = ple_emb @ key_proj             # 2048 -> 8192
keyn  = grouped_rms(key, norm_key)     # 4 streams of 2048
query = grouped_rms(R, norm_query)
g_s   = dot(keyn_s, query_s) / sqrt(2048)
mag   = sqrt(max(|g_s|, 1e-6))
g_s   = sigmoid(sign(g_s) * mag)       # exact ds4 qwen4_ref_ple gate
gated = g_s * value_proj(ple_emb)      # value 2048 -> 2048, broadcast over 4 streams
normed = grouped_rms(gated, norm_conv)
conv[c] = sum_k conv_weight[c,k] * (k<3 ? history[9-(3-k)*3, c] : normed[c])
R[c] += gated[c] + silu(conv[c])
history = shift(history, normed)       # 9 rows of 8192
```

The four conv taps are `history[0]`, `history[3]`, `history[6]`, and the current `normed`; the kernel is dilated by the n-gram size (3), exactly as `qwen4_ref_ple`. The prefill net implements the causal conv across the chunk; the decode net is the T=1 case. Both are expressible with `Slice`/`Concat`/`Mul`/`Add`/`SiLU` (no new op). If the wheel's `Conv` supports dilation/groups, it may be used, but the explicit four-tap form is the reference.

If the table is absent (metadata-only fixture, or the operator did not download it), conversion still compiles the PLE branch from the small PLE weights and produces a structurally complete bmodel. The manifest sets `ple.table.present=false` and `runtime_gather_required=true`. Execution without the table is impossible and is not claimed; `--require-numeric` or a token smoke fails honestly.

### D5. QSA: dense-prefix approximation and the exact-QSA follow-up

QSA is not a dense attention with a different mask. The reference:

1. projects the indexer q/k (`4x128`, `1x128`) and normalizes them;
2. pools every 4 consecutive K rows into a block key (mean + RMS + RoPE);
3. scores each query against the block keys as `sum_h relu(q_h · block_key)` over the 4 indexer heads;
4. selects the top `budget/ratio = 512` blocks per query, plus the incomplete tail;
5. attends only the selected ~2048 tokens.

The score/selection part could be expressed with `MatMul`, `Relu`, `Reduce`, `TopK`, but the final per-query gather attention needs a dynamic gather of K/V rows shared by blocks and a per-query mask. `top.FAttentionOp` consumes a dense history, not a per-query gathered set. A host two-pass contract (bmodel emits block scores, host selects, bmodel runs a masked dense attention) is possible but is a runtime change and a second pass; it is not M3.

M3 therefore compiles **dense gated full attention** for the 10 full layers, using the main q/k/v weights and history KV. This is exact for positions `<= 2049` (the dense prefix) and approximate beyond. The indexer q/k/norm weights are not included in the bmodel; the manifest records:

```text
qsa: {mode: "dense_fallback", exact: false, budget: 2048, compress_ratio: 4,
      query_heads: 4, kv_heads: 1, head_dim: 128, indexer_weights_included: false,
      reason: "no existing top op for per-query block-sparse gather attention; dense attention is exact only up to the 2048-token QSA budget"}
```

M3 must never claim exact QSA, Qwen4 parity at 8K, or KLD. A future change may add an exact QSA net (indexer score + top-k + custom sparse attention) or a host two-pass contract. The manifest and comparison record the approximation so a later exact build is distinguishable.

### D6. Source policy: HF weights, GGUF metadata/tokenizer/table, explicit base fallback

| Priority | Source | Size | Role in M3 |
|---|---|---:|---|
| 1 | `ukisai/Swift-Qwen4-35B-A3B` BF16 | 113.6 GB (33 shards) | Exact finetune; primary HF weight path |
| 2 | `Qwen/Qwen4-35B-A3B` BF16 | ~113.7 GB | Base architecture; explicit only, recorded as base/weight mismatch |
| 3 | `antirez/qwen4-35b-a3b-gguf` `Q4_K-Routed-BF16.gguf` | 61.7 GiB incl. table; ~23.56 GiB excl. | Metadata/tokenizer/table source; **not** a weight source in M3 |
| 4 | a Qwen4 HF GPTQ/AutoRound repo | e.g. ~66 GB with table | Explicit base/pre-quantized source; recorded mismatch; only if the local converter's `read_quantized` path accepts the packing |

The HF API reports `gated:false` for the Swift repo and the base repo, but the model card still marks the Swift repo gated, so access is an operator prerequisite. The public GGUF is not gated and is the guaranteed metadata/tokenizer/table source. The exact-finetune HF source includes the 41 GB table; the converter must **never request** the `ple_embedding.ngram_embedding.shard_*.weight` tensors. `SafetensorsModelHandle` reads only requested tensors, so host memory stays bounded; the source still occupies 113.6 GB on disk.

`auto` for the Swift repo selects BF16 (there is no known exact-finetune GPTQ/AutoRound HF repo). `auto` for a GPTQ/AutoRound repo selects that repo. `auto` for the public GGUF selects the GGUF metadata path and fails conversion with a typed error: "qwen4exp GGUF weight conversion is not implemented in M3; use the HF BF16/GPTQ source; the GGUF is metadata/tokenizer/table only." It never silently substitutes the base for the finetune. An explicit base/pre-quantized source is accepted with `source.weight_identity="base_or_other"`, `source.exact_finetune=false`, and no quality/numeric claim.

The smallest **identified** usable weight source is the public GGUF without its table (~23.56 GiB), because the table is a separate concern and the non-table weights are Q4_K routed + BF16 rest. It is not usable in M3 because the local converter has no `qwen4exp` GGUF weight reader and the Q4_K packing/name mapping is unverified. If the full 8K is attempted, the HF path needs ~138 GB peak free disk; the GGUF-without-table path would need ~91 GB but is a follow-up.

The manifest records `source.kind`, repo id, revision, quantization metadata, shard hashes/sizes actually read, the table identity (pattern/shards/rows/dim/bytes/present/included), and whether the source is the exact finetune. The 41 GB table is not hashed by default; hashing is opt-in.

### D7. Quantization and deploy argv

- Routed experts: source quantization if pre-quantized, else `w4bf16` group 128 (or the source group) for block linears.
- HC down/up/inject and the PLE key/value/conv: keep BF16. They are small (~0.7 GB total) and accuracy-sensitive. The `ple_*` nets deploy with `--quantize bf16 --quant_input --quant_output` (and `--dynamic` for the prefill PLE only).
- `embedding`/`embedding_cache`/`lm_head`: BF16.
- `block_*`: `w4bf16`, `--quant_input --quant_output --skip_validation --high_precision --disable_gdma_check`; `--dynamic` for prefill blocks; `block_cache_*` `io_alone`; linear cache `--same_addr 0:0,1:1`.
- `ple_cache_1`: `io_alone`; `ple_1`: `--dynamic`; neither gets `--gen_test_input`.
- The `mask_size` for Qwen4 is 128 on `cv84x6` (same as Qwen3.6). Full prefill/history-prefill use the small static mask weight; decode uses `[1,1,1,ctx+1]`.

### D8. Memory and disk budget

Weights (planning, 8K, int4 block linears, table excluded):

| Item | Bytes |
|---|---:|
| Qwen4 main transformer (int4 + scales + BF16 non-expert, excluding embed/lm_head) | ~19.5–20.5 GB |
| HC (2 mixes x 40 layers, BF16) | ~0.68 GB |
| PLE branch (key/value/conv/norms, BF16) | ~0.04 GB |
| embedding + lm_head (BF16, untied) | ~2.0 GB |
| **bmodel estimate** | **~22 GB** |
| full-attention KV, 10 layers x 2048 B/token/layer at 8K | 160 MiB |
| linear state, 30 layers | 64 MiB |
| PLE history, 9 x 8192 x F32 | 288 KiB |
| **device total at 8K** | **~22 GB** (fits the 32 GB `cv84x6` budget) |
| **external PLE table (host/SSD, not device)** | **40.96 GB** |

Disk:

| Path | Source | Peak before combine | Peak after source delete |
|---|---:|---:|---:|
| HF BF16 Swift | 113.6 GB | ~138 GB (source + layer bmodels + temp) | ~85 GB (layer bmodels + tree combine) |
| Public GGUF Q4_K (if a weight path existed) | 66.3 GB | ~91 GB | ~85 GB |
| Public GGUF without table (identified, not implemented) | ~25.3 GB | ~50 GB | ~85 GB |

The tree combine needs about `3 x` the final size (one preserved-input level plus the output) and the file-backed shim. On a host with 62 GB free and 30 GB RAM, the full 8K HF attempt is `not_attempted` with the measured disk reason. The design recommends ≥160 GB free and ≥32 GB RAM for the HF 8K path; the tool preflights and stops before download/compile. The 256K/1M stages are out of M3.

### D9. Compact Qwen4 tokenizer GGUF and metadata

Two paths:

1. **Authoritative GGUF path** (`--tokenizer-gguf PATH` or `BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF`): call `write_compact_gguf(source, dest)` on a `qwen4exp` GGUF. This copies all metadata/tokenizer records (`general.architecture=qwen4exp`, `qwen4exp.*`, `tokenizer.ggml.pre=qwen4`, tokens/types/merges, special ids, chat template) with `n_tensors=0`; no payload, no table. Record the source hash and `tokenizer_source="qwen4exp_gguf"`.
2. **HF fallback**: synthesize from the HF tokenizer files with `general.architecture=qwen4exp`, prefix `qwen4exp.`, `tokenizer.ggml.pre=qwen4`, the Qwen4 shape/HC/PLE/QSA/MTP records, and the tokenizer arrays from `tokenizer-compat/tokenizer.json` (or `tokenizer.json`/`tiktoken.model` if compatible). A missing/unsupported tokenizer fails with a typed error and tells the operator to pass `--tokenizer-gguf`; it never invents a tokenizer. The synthesized artifact is metadata-only (`n_tensors=0`) and is not a weight source. It is marked `tokenizer_source="hf_compat"` with a warning that ds4 tokenizer parity is not proven.

The compact GGUF includes the PLE metadata but **not** the table tensor. The manifest records the table separately. `ds4 --inspect --tpu` on the compact GGUF is recorded; a rejection is a known metadata-only limitation, and `ds4_metadata_mode_required=true` is set if rejected. No ds4 runtime weight support is claimed.

### D10. Manifest, comparison, and the plan self-check

Manifest v1 stays backward compatible. Add validated optional sections:

```text
model.hyper_connection: {count, low_rank, dim, mixer}
model.ple: {hf_layer_ids, trunk_index, ngram_size, heads_per_ngram, num_heads,
            head_dim, conv_kernel, eos_token_id, head_offsets, head_vocab_sizes,
            layer_multipliers,
            table: {tensor_pattern, shard_count, rows, head_dim, dtype, bytes,
                    present, included}}
model.qsa: {mode, exact, budget, compress_ratio, query_heads, kv_heads, head_dim,
            indexer_weights_included, reason}
model.mtp: {declared, num_hidden_layers, weights_present, deferred, reason}
kv.ple_state_bytes / kv.ple_history_shape (optional; combined_total_bytes includes it)
source.weight_identity: "exact_finetune" | "base_or_other"
source.exact_finetune: bool
quant.mixed_precision / source_method / group / symmetry
stages: {ctx: {status, reason, ...}}
comparison.self_check: {status, expected_nets, issues, approximation}
```

The **plan self-check** is the hard gate when no Qwen4 bmodel reference exists. It compares the inspected net inventory to the resolved plan: 95 nets, 2 embedding, 2 PLE at layer 1, 40 block, 40 block_cache, exactly 10 block_kv (full layers only), 1 lm_head; layer-type pattern; `input_states` 8192; KV/state shapes; PLE table excluded; `qsa.exact=false` recorded. It runs for every completed conversion, including mini and full. A mismatch fails the conversion even if the reference is absent.

If a Qwen4 bmodel reference is supplied, compare it structurally with architecture scope when contexts differ, like M2. If no Qwen4 reference exists (the normal case), `structural.status="skipped"` with the exact reason; the self-check still passes. Do not use a Qwen3.6 bmodel as a Qwen4 reference; they are different architectures.

Numeric: no device/simulator -> `numeric.status="skipped"`. A token smoke is allowed only through an existing runner; KLD is skipped with `top-k lm_head exposes no logits`. Because QSA is dense-approximate, any token smoke is recorded as a dense-prefix smoke with `qsa.approximation=true`, not as Qwen4 parity.

### D11. Staged acceptance and test strategy

Stage 0 (always, host-only): HF config and GGUF metadata parsing, 95-net plan, HC/PLE/QSA/MTP manifest fields, external table identity, tokenizer synthesis/copy, plan self-check.

Stage 1 (compiler, no full source, **hard gate**): a synthetic mini Qwen4 HF directory (hidden 64, 4 trunk + 1 MTP, 2 heads, 1 KV, head dim 32, 4 experts top 2, MoE/shared intermediate 32, HC 4/8, PLE 16 heads x 8 dim, dense-QSA fallback; small vocab/table) with tiny safetensors weights and a synthetic `qwen4exp` tokenizer GGUF. Run the real local Qwen4 converter end-to-end at `ctx=128, chunk=64`, history KV on, inspect the mini bmodel with `model_tool --info`/`--print`, and run the plan self-check. This proves the HC/PLE/dense-QSA/hybrid graph and the real pinned-wheel lowering without the 113 GB source. A missing compiler prerequisite is a named skip; an op/shape failure is a hard failure, not a skip. Unit tests still cover the graph builder with a fake `MLIRImporter`/top op recorder.

Stage 2 (gated full 8K): opt-in `BMODEL_TOOLS_RUN_INTEGRATION=1`, `BMODEL_TOOLS_SOURCE_DIR` (HF Swift or explicit base), `BMODEL_TOOLS_STAGE_CTXS=8192`, `BMODEL_TOOLS_MIN_FREE_DISK_GB>=160`, optionally a reference and a device. If the source, disk, RAM, compiler, or device is absent, record `not_attempted` with the exact reason. If it runs, produce `model.bmodel`, `tokenizer.gguf`, `manifest.json`, `config/`, `state.json`, `comparison.json`, inspect it, run the self-check, and record structural/numeric status. No numeric claim is made without a device.

Tests:

- `tests/qwen4_fixture.py`: the real 35B HF config (metadata only) and a mini HF config; a `qwen4exp` GGUF metadata fixture with the exact keys and a small tokenizer, `n_tensors=0`; the mini safetensors fixture builder.
- `test_qwen4_info.py`: 40 trunk layers (41 GGUF minus MTP), 30/10 layer split, HC/PLE/QSA fields, table bytes, config fallback.
- `test_qwen4_plan.py`: 95 nets, 10 block_kv, PLE at layer 1 only, [1,T,8192] block signatures, [4,T] positions, PLE history [1,9,8192], lm_head 8192 input, ctx+1 decode mask.
- `test_qwen4_memory.py`: table excluded, HC/PLE weights included, PLE state, 8K device total < 32 GB, bm1684x rejection.
- `test_qwen4_converter.py`: fake MLIR importer/top recorder asserts HC mix/combine ops, PLE key/value/gate/conv taps, no indexer ops/weights, dense FAttention, output HC mixer in lm_head, no table read.
- `test_qwen4_source.py`: Swift pin -> BF16, base explicit -> base identity, GGUF -> metadata path + typed weight error, table shard pattern/bytes, no silent Swift->base substitution.
- `test_qwen4_tokenizer.py`: qwen4exp metadata, `pre=qwen4`, n_tensors=0, table absent, chat template, ds4 rejection recording.
- `test_qwen4_manifest.py` / `test_qwen4_compare.py`: new sections, self-check pass/fail, no-reference skip, dense-QSA limitation, MTP reference-only.
- `test_integration_qwen4.py`: mini end-to-end (compiler-gated), full 8K (source/disk/device-gated), ds4 inspect, and skip reasons.

### D12. Documentation and follow-ups

Update `README.md`, `docs/ARCHITECTURE.md`, `docs/MEMORY.md`, `docs/ARTIFACTS.md`, and `docs/ENVIRONMENT.md` with the Qwen4 route, the 95-net set, HC/PLE/QSA contracts, the table/bmodel split, the source/disk matrix, the full-8K gate, and the exact-QSA/MTP/ds4 follow-ups. Add a change-local `follow-ups.md` listing exact QSA, `qwen4exp` GGUF weights, MTP, ds4 host gather/execution, and the full 8K attempt.

## Risks / Trade-offs

- **The 8K full source may be unavailable or too large for the apply host.** → Stage 0/1 are the acceptance; the full 8K is `not_attempted` with the measured disk/source reason. No fake artifact. The HF source is 113.6 GB; the public GGUF is 61.7 GiB; the host has ~62 GB free.
- **Dense QSA is not Qwen4 attention beyond 2048 tokens.** → Record `qsa.exact=false`, the budget, and the limitation; no 8K parity/KLD claim. Exact QSA is a follow-up with a custom op or host two-pass contract.
- **HC is new graph code and may not lower cleanly on the pinned wheel.** → Use only top ops already used by Qwen3.6; mini graph test first; a fake-importer unit test asserts the op sequence; a typed adapter error names the missing surface. If `FAttention` cannot take the mixed tensor, fall back to a manual `MatMul/Softmax` dense attention in the full-layer path and record it.
- **The PLE host-gather contract is easy to get subtly wrong (hash order, EOS, dilation).** → Encode the ds4 exact formula in the manifest/tests; use the public GGUF metadata (offsets/vocab/multipliers) as the fixture; no table in the bmodel. A wrong gather is a runtime issue, not a silent conversion success.
- **The HF source's 128 table shards could be read accidentally.** → The converter never requests them; add a test/guard that asserts no `ple_embedding.ngram_embedding` tensor is read and the table is `included=false`. Source hashes record the shards only if explicitly requested.
- **The local Qwen4 converter may not match the HF weight layout (fused experts, indexer qk, HC fuse).** → Use the HF index names and split combined tensors; unit-test the mapping with a mini fixture; the GGUF fused layout is a follow-up.
- **MTP is deferred and the GGUF has layer 40.** → Trim by `nextn_predict_layers=1`; record `MTP declared/weights_present/deferred`; no MTP/verify nets; a reference-only MTP net is recorded, not failed.
- **Compact GGUF `qwen4exp` may be rejected by ds4's inspect/weight path.** → Record the exact inspect result, keep `config/`, set `ds4_metadata_mode_required=true` if rejected, and do not claim runtime support.
- **The `--tokenizer-gguf`/HF fallback tokenizer may not be byte-identical to the reference tokenizer.** → The GGUF path is authoritative; the HF path warns and records `tokenizer_source="hf_compat"`; no tokenizer parity claim without a parity test.

## Migration Plan

This is additive to M2. The public CLI keeps three modes. Qwen2 and Qwen3.6 behavior, net plans, and tests remain unchanged. New conversion options (`--tokenizer-gguf`, `--ple-table`) are rejected for `--info`/`--download`. The manifest stays v1 with optional Qwen4 sections; M2 manifests still validate. Rollback is reverting `bmodel-tools/`; no runtime source depends on the new artifacts. Generated `bmodel-tools/out/` artifacts are gitignored. If the full Qwen4 environment is unavailable, implement and test Stage 0/1, record the skip, and never fake a conversion, bmodel, or numeric result.

## Open Questions

1. Does the pinned `tpu_mlir==1.31` `FAttention`/`RMSNorm`/`MatMul` path accept the HC 4-stream reshape and the Qwen4 gated full attention without a new op? Resolved by the M3 mini bmodel: the real pinned-wheel lowering compiles the HC/PLE/dense-QSA/hybrid graph at `ctx=128`, `chunk=64`.
2. Can the local converter read the HF `mlp.experts.gate_up_proj`/`down_proj` packed layout with the pinned `SafetensorsModelHandle`? A one-layer BF16/GPTQ smoke resolves this.
3. Is the public HF Swift repo accessible to the operator despite the model-card gating flag? The base and public GGUF are the fallbacks; the manifest records the identity.
4. Is a Qwen4 bmodel reference available anywhere? None is known; the plan self-check is the hard gate and the structural reference is `skipped`.
5. Should M3 implement a `qwen4exp` GGUF weight reader to use the ~23.56 GiB table-less source? It is the smallest source but a separate loader/quant-mapping project; the design defers it.
6. Can exact QSA be expressed as a custom op or a host two-pass contract within the ds4 boundary? Deferred; it must not be claimed until it exists.
