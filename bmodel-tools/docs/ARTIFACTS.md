# Artifacts

M1 writes real deployment artifacts for the pinned Qwen2.5-1.5B target.

## Output layout

```text
./out/<slug>_<quant>_<chip>/
  model.bmodel        # combined bmodel (atomic temp + rename)
  tokenizer.gguf      # compact metadata/tokenizer artifact (no weights)
  manifest.json       # machine contract for ds4 (output only)
  comparison.json     # structural gate + optional numeric smoke result
  config/             # copied config/tokenizer/chat-template files
  state.json          # recipe-hash resume state
  logs/
    model_tool_info.txt   # captured model_tool --info and --print
    model_tool_combine.log
    ds4_inspect.txt       # when ds4 inspect was attempted
    <net>.log             # per-net deploy logs (kept on failure, cleaned on success)
  <bmodel_dir>/       # per-net intermediates while compiling
    embedding/embedding.bmodel
    block_0/block_0.bmodel
    ...
```

The slug is lowercase, keeps `[a-z0-9._-]`, replaces all other characters with
`-`, collapses repeated separators, and trims leading/trailing separators.  For
an HF repo id the final component is used, so
`Qwen/Qwen2.5-1.5B-Instruct` becomes `qwen2.5-1.5b-instruct`.  An explicit
`--out` overrides the directory.

## Qwen4 artifacts (M3)

The output layout is unchanged.  A Qwen4 manifest adds only optional sections,
so M1/M2 manifests remain valid:

```text
model.hyper_connection: {count, low_rank, dim, mixer}
model.ple: {hf_layer_ids, trunk_index, ngram_size, heads_per_ngram, num_heads,
            head_dim, conv_kernel, eos_token_id, head_offsets, head_vocab_sizes,
            layer_multipliers, runtime_gather_required,
            table: {tensor_pattern, gguf_tensor, shard_count, rows, head_dim,
                    row_bytes, dtype, bytes, present, included}}
model.qsa: {mode="dense_fallback", exact=false, budget, compress_ratio,
            query_heads, kv_heads, head_dim, indexer_weights_included=false,
            reason}
model.mtp: {declared, num_hidden_layers, weights_present, deferred, reason}
source.weight_identity: "exact_finetune" | "base_or_other" | "unknown"
source.exact_finetune: bool
source.external_table: {...}
kv.ple_state_bytes / kv.ple_history_shape
comparison.self_check: {status, expected_nets, issues, roles, block_width,
                        qsa_approximation, table_included}
```

`comparison.self_check` is the hard gate when no Qwen4 bmodel reference exists.
`comparison.structural` is `skipped` with the missing-reference reason and the
self-check must pass.  The comparison also records
`qsa.mode="dense_fallback"`, `qsa.exact=false`, `qsa_approximation=true`, and the
2048-token limitation.  MTP is reference-only; no MTP/verify net is planned.

The Qwen4 compact `tokenizer.gguf` is metadata-only:
`general.architecture="qwen4exp"`, `tokenizer.ggml.pre="qwen4"`,
`n_tensors=0`, no tensor payload, no PLE table.  `--tokenizer-gguf` copies the
authoritative GGUF records; the HF fallback requires
`tokenizer-compat/tokenizer.json` and records `tokenizer_source="hf_compat"`.
`ds4 --inspect --tpu` may reject the metadata-only artifact; the exact result
and `ds4_metadata_mode_required=true` are recorded and `config/` remains the
fallback.

## `manifest.json` v1

The manifest is written after a conversion and is **never accepted as CLI
input**.  Required top-level sections remain `manifest_version`, `tool`,
`source`, `model`, `policy`, `quant`, `nets`, `kv`, and `artifacts`.  M1 adds
optional validated sections `source.weight_shards`, `compile`, and `comparison`.

Key M1 changes:

- `nets` comes from the actual compiled bmodel (`model_tool --info`/`--print`),
  not the M0 planning table.  Every entry has `name`, `role`, `stage`,
  `seq_len`, real `inputs`/`outputs`, and optional `bmodel_sha256`/`bmodel_bytes`.
- `source.files` records SHA-256 for config/tokenizer/generation/index files.
- `source.weight_shards` lists `{name, bytes, sha256}` for every safetensors
  shard actually read.
- `compile` records Python/`tpu_mlir` versions, binaries, workers, the inspected
  reference profile, chosen `lm_head`/dynamic/layer-group/address-mode flags,
  per-net and combined sizes, and timestamps.
- `comparison` records structural/numeric status, the `comparison.json` path,
  and `ds4_inspect`/`ds4_metadata_mode_required` when the compact GGUF was
  presented to ds4.
- `artifacts` adds optional `comparison`, `model_tool_info`, `state`, and
  `ds4_inspect_log`.
- `artifacts` values are **relative to the manifest/artifact directory**, e.g.
  `model.bmodel`, `tokenizer.gguf`, `config/`, `logs/model_tool_info.txt`.
  `policy.output_dir` keeps a relative user-supplied path as given and otherwise
  uses the directory basename, so the manifest never embeds a build-host path.
  `compile.binaries`, source provenance, and the external reference path remain
  informational and may be absolute.

Example (abbreviated; a real manifest lists every layer):

```json
{
  "manifest_version": 1,
  "tool": {"name": "bmodel-tools", "version": "0.1.0"},
  "source": {
    "kind": "local_hf",
    "id": "/models/Qwen2.5-1.5B-Instruct",
    "revision": "local",
    "files": {"config.json": "sha256:...", "tokenizer.json": "sha256:..."},
    "weight_shards": [
      {"name": "model-00001-of-00002.safetensors", "bytes": 1987654321, "sha256": "sha256:..."}
    ],
    "gguf_sha256": null
  },
  "policy": {
    "chip": "bm1684x",
    "ctx": 2048,
    "prefill_chunk": 2048,
    "history_kv": false,
    "workers": 1,
    "validation": false,
    "resume": true,
    "output_dir": "./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x"
  },
  "nets": [
    {
      "name": "block_cache_0",
      "role": "decode_block",
      "stage": "decode",
      "seq_len": 1,
      "inputs": [
        {"name": "input_states", "shape": [1, 1, 1536], "dtype": "float32"},
        {"name": "position_ids", "shape": [1, 1], "dtype": "int32"},
        {"name": "attention_mask", "shape": [1, 1, 1, 2049], "dtype": "float32"},
        {"name": "history_k", "shape": [1, 2048, 2, 128], "dtype": "float32"},
        {"name": "history_v", "shape": [1, 2048, 2, 128], "dtype": "float32"}
      ],
      "outputs": [
        {"name": "output_states", "shape": [1, 1, 1536], "dtype": "float32"},
        {"name": "key_cache", "shape": [1, 1, 2, 128], "dtype": "float32"},
        {"name": "value_cache", "shape": [1, 1, 2, 128], "dtype": "float32"}
      ],
      "bmodel_sha256": "sha256:...",
      "bmodel_bytes": 123456
    }
  ],
  "kv": {
    "layout": "per_layer_k_v",
    "dtype": "bf16",
    "n_layers": 28,
    "n_kv_heads": 2,
    "head_dim": 128,
    "ctx": 2048,
    "bytes_per_token_per_layer": 1024,
    "total_bytes": 58720256
  },
  "compile": {
    "python": "3.10",
    "tpu_mlir": "1.31",
    "binaries": {"model_deploy.py": "/usr/local/bin/model_deploy.py", "model_tool": "/usr/local/bin/model_tool"},
    "workers": 1,
    "dynamic": false,
    "disable_layer_group": false,
    "lm_head_mode": "modern_topk",
    "addr_mode": {"common": "basic", "cache": "io_alone", "head": "basic"},
    "per_net_bmodel_bytes": {"embedding": 1, "block_0": 2},
    "combined_bmodel_bytes": 3,
    "started_at": "...",
    "finished_at": "..."
  },
  "comparison": {
    "status": "pass",
    "structural": "pass",
    "numeric_smoke": "skipped",
    "reference": "./reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel",
    "report_path": "comparison.json"
  },
  "artifacts": {
    "bmodel": "model.bmodel",
    "tokenizer_gguf": "tokenizer.gguf",
    "config_dir": "config/",
    "comparison": "comparison.json",
    "model_tool_info": "logs/model_tool_info.txt",
    "state": "state.json"
  }
}
```

Relative artifact values are resolved against the manifest's directory by the
writer and by consumers.  The writer serializes stable, sorted, indented JSON
atomically (temp + rename).  It refuses artifact paths that do not exist unless
the explicit test-only `allow_missing_artifacts` flag is set; the CLI cannot set
it.  The validator
checks required keys, positive dimensions, known roles/stages, unique names,
history-KV role presence, optional shard/compile/comparison types, and:

```text
kv.n_layers × kv.ctx × kv.bytes_per_token_per_layer == kv.total_bytes
```

## `comparison.json`

Structural comparison is the hard gate.  The report contains:

- reference and target paths plus SHA-256/size;
- `structural.status` (`pass`/`fail`/`skipped`), named issues, warnings, role
  counts, both `lm_head` modes, and memory deltas;
- `numeric.status` (`pass`/`fail`/`skipped`/`error`), backend, reason, prompt,
  token ids, and whatever metrics the existing runner reported;
- an optional `ds4_inspect` record and `ds4_metadata_mode_required` note.

`--require-numeric` turns `numeric.status = "skipped"` into a conversion failure.
A structural `fail` exits nonzero even when numeric was skipped.  Without a
reference, structural is `skipped` and the manifest records comparison as
`disabled`; the tool does not claim a structural gate it did not run.

## Resume state

`state.json` is versioned and keyed by net name:

```json
{
  "version": 1,
  "recipe_hash": "sha256:...",
  "nets": {
    "block_0": {
      "status": "complete",
      "mlir_sha256": "sha256:...",
      "bmodel_sha256": "sha256:...",
      "size": 123456,
      "argv": ["model_deploy.py", "--mlir", "block_0.mlir", "..."],
      "with_size": false,
      "completed_at": "2025-01-01T00:00:00+00:00"
    }
  }
}
```

A net is skipped only when the state entry is `complete`, the recipe hash
matches, the bmodel exists, and its SHA-256 and size still match.  `--no-resume`
ignores and rebuilds.  Layer npz files are temporary and never part of validity.
A failed net is recorded as `failed`; the previously combined `model.bmodel`
stays untouched.

## Source hashing and revision

For HF repos and local HF directories, SHA-256 hashes are recorded for
`config.json`, `generation_config.json`, tokenizer files, the chat template, and
the weight index.  Every `*.safetensors` shard actually read is also hashed and
sized.  For GGUF sources, the selected GGUF file is hashed and recorded as both
a file entry and `source.gguf_sha256`.  The resolved revision is the 40-hex
snapshot id when `snapshot_download` returned a standard `snapshots/<sha>` path,
otherwise the requested revision or `local`.

## Compact tokenizer GGUF

For HF safetensors sources, `synthesize_hf_tokenizer_gguf()` builds a compact
metadata-only GGUF from `tokenizer.json`/`tokenizer_config.json`/
`special_tokens_map.json` (with a `transformers` fast-tokenizer fallback).  It:

- builds a token string array indexed by id for `0 .. vocab_size-1`, merging the
  base vocab, added tokens, and special ids;
- fills unused ids with deterministic `<|unused_{id}|>` and token type `UNUSED`;
- emits merges, token types, special-token ids, the chat template, model
  `gpt2`, pre `qwen2`, and Qwen2 block/attention/RoPE/context metadata;
- fails with a named error when an id is `>= vocab_size` and warns rather than
  inventing a missing chat template;
- writes `n_tensors = 0` by default.  GGUF has no per-tensor data-length field,
  so real-shape entries without payload are rejected.  The zero-element mode is
  retained for compatibility tests.

`config/` copies `config.json`, `generation_config.json`, tokenizer files, and
the chat template.  The compact artifact is metadata-only and is never opened as
a weight source by the compiler or comparison harness.

### ds4 compact-GGUF limitation

After writing `tokenizer.gguf`, M1 attempts
`ds4 --inspect --tpu -m tokenizer.gguf` when a `ds4` binary is available and
captures stdout/stderr to `logs/ds4_inspect.txt`.  The current ds4
`config_validate_model()` understands `deepseek41`, `glm-dsa`, `glm5-next`,
`qwen4exp`, and `mistral5`; a `qwen2` GGUF falls through to DeepSeek validation
and is expected to be rejected.

M1 records the exact rejection, keeps the `config/` fallback, and adds a
`ds4_metadata_mode_required` note.  It does **not** modify `ds4.c`, `tpu/`, or
`reference/`, and does not claim ds4 runtime weight support.  A minimal
metadata-only ds4 inspect mode (skip family-specific weight/shape validation
when `opt.inspect_only && backend == TPU && n_tensors == 0`) is a separate
follow-up proposal.

## License

A final license and redistribution policy for the tool, the manifest, and
generated artifacts is undecided.  The compact tokenizer artifact does not grant
rights to redistribute model weights.

## Qwen3.6 additions (M2)

A completed Qwen3.6 stage writes the same artifact set as M1 (`model.bmodel`,
`tokenizer.gguf`, `manifest.json`, `config/`, `state.json`, `comparison.json`)
in its own directory.  A multi-stage run uses `ctx_8192/`, `ctx_32768/`,
`ctx_262144/` under the base `--out` directory and writes a top-level
`matrix.json`.

The compact tokenizer for `qwen3_5_moe` uses
`general.architecture=qwen35moe`, prefix `qwen35moe.`, tokenizer pre `qwen2`,
the tokenizer arrays, the chat template (from `tokenizer_config.json`,
`chat_template.jinja`, or `chat_template.json`), and shape/MoE/linear/MTP
metadata.  It remains metadata-only with `n_tensors=0` and is never a weight
source.  The current ds4 inspect path is expected to reject `qwen35moe`; the
exact result is recorded, `ds4_metadata_mode_required=true` is set, and
`config/` (including quantization configs and the chat template) is the
fallback.

Manifest v1 gains validated optional sections:

```text
model.moe: {num_experts, num_experts_per_tok, moe_intermediate_size,
            shared_expert_intermediate_size}
model.layer_types: ["linear_attention", ...]
model.linear_attention: {num_key_heads, num_value_heads, key_head_dim,
                         value_head_dim, conv_kernel_dim}
model.mtp: {declared, num_hidden_layers, weights_present, deferred, reason}
quant: {bits, group_size, symmetric, source_method, source_bits,
        source_group_size, source_symmetric, dynamic_patterns, mixed_precision}
kv: {layout: "hybrid_full_kv_and_linear_state", full_attention_layers,
     linear_attention_layers, full_kv_bytes, linear_state_bytes,
     combined_total_bytes, ...}
stages: {"8192": {status, bmodel_bytes, bmodel_sha256, inspection, structural,
                  reference_scope, reason}, ...}
reference: {path, sha256, bytes, scope, target_ctx, reference_ctx,
            capacity_checked, base_model, url}
```

`comparison.json` adds `capacity_checked`, `reference_scope`, `target_ctx`,
`reference_ctx`, `layer_types`, `reference_only`, `moe`, and
`numeric.kld_status`/`kld_reason`.  The structural gate stays the hard gate; a
missing reference is `skipped`; a cross-context reference is architecture-scoped
and never claims exact parity.  `stages` records `complete`, `not_attempted`, or
`failed` with the measured reason; a stage without artifacts and an inspection
is never marked complete.

The hybrid combine mode is recorded in `compile.combine_mode`:
`two_level_incremental` (default), `two_level` (single multi-input call),
`one_shot` (M1-style per-net combine), or `one_shot_fallback` (the acceptance
probe rejected a combined input).  Incremental folding consumes each per-layer
bmodel after folding it into the accumulator; `state.json` still records every
per-net hash/size so the manifest net entries retain their hashes.

### Recovered M2 8K artifact

The complete 8K stage was produced with the existing per-layer artifacts after
the stock final fold OOM-killed at a 7.92 GB accumulator.  The final artifact is
`model.bmodel` in the stage directory:

| Field | Value |
|---|---|
| Size | 21,653,549,056 bytes |
| SHA-256 | `sha256:67bb0428aad5bb430680c2859d013fe7ef1df7a58ba503bf3f8439a5fd7a6d38` |
| Nets | 93 (2 top, `lm_head`, 40 `block`, 40 `block_cache`, 10 `block_kv`) |
| Combine | balanced tree of `model_tool --combine` under the file-backed allocator shim |
| Inspection | `model_tool --info`/`--print`; plan self-check pass |

`manifest.json` records `compile.combine_mode=two_level_tree`,
`combine_strategy` (requested/resolved/estimate), `shim_used`,
`combine_method`, the combine elapsed/peak RSS, the 93 net entries, the six
verified source-shard hashes, and `stages.8192.status=complete`.  The source
weight shards were deleted after hashing (`source_deleted_after_layers=true`);
32K/256K are `not_attempted` with reasons.  `comparison.json` is
`structural=skipped`, `reference_scope=none`, numeric/KLD `skipped`, plus a
separate `plan_self_check=pass` for the plan/artifact signature check.

## Distribution layout (M4)

`bmodel-publish` stages one bmodel for one explicit HF model repo. The staging
root is a publication contract rather than the converter output layout:

```text
README.md              # generated model card (labels + limitations)
LICENSE                # Apache-2.0 text for the distributed artifact
NOTICE                 # source/compiler/runtime attribution
CHECKSUMS.sha256       # sorted sha256sum-compatible hashes
distribution.json      # machine contract, version 1
model.bmodel
tokenizer.gguf
manifest.json
config/
comparison.json
state.json             # optional when present
logs/model_tool_info.txt
logs/ds4_inspect.txt
```

Required source files are `model.bmodel`, `tokenizer.gguf`, `manifest.json`,
`comparison.json`, and a non-empty `config/`. `state.json` and the two named logs
are optional. The staging tree never includes `layers/`, `tree/`,
`combine-tmp/`, per-net bmodels, MLIR, npz, `*.safetensors`, other `.gguf` files,
or unlisted scratch; the publisher fails and names the first forbidden path
instead of silently omitting it.

`manifest.json` is consumed unchanged. The validator cross-checks the actual
bmodel SHA-256/size against, in order, `comparison.target.sha256`,
`manifest.stages.<ctx>.bmodel_sha256`, and an explicit
`--expect-bmodel-sha256`; all existing sources must agree and at least one must
exist. It also checks `compile.combined_bmodel_bytes`, stage bytes, net counts,
and a structural or plan self-check result.

`distribution.json` v1 records `distribution_version`, `kind`, `hf_repo`,
`created_at`, artifact identity/hashes/sizes, provenance (source repo/revision/
quantization/shard hashes, tool/Python/`tpu_mlir`, combine mode, commands),
`publication`, a mandatory `labels` block, the full-Qwen4 `target_gap`, and a
sorted hashed `files` list. It does not hash itself. `CHECKSUMS.sha256` covers
every published regular file except itself, including `distribution.json`, and
both metadata files are written atomically with sorted JSON keys and LF endings.

Labels are `public_analogue_baseline`, `converter_proof`, or `target_model`.
The Qwen3.6 8K artifact is a public analogue baseline (93 nets,
21,653,549,056 bytes), never Qwen4/target. The Qwen4 mini is a 14-net,
8,290,304-byte converter proof, never 35B quality/target. A future
`target_model` requires the real 95-net inventory, `ctx=8192`, `chunk=2048`, and
a passing Qwen4 self-check. Numeric parity/KLD is recorded as `skipped` unless
`comparison.json` records a pass.

See [Distribution](DISTRIBUTION.md) for the publish/fetch workflow.
