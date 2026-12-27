# Artifacts

M0 defines the output contract even though it does not compile a bmodel.  The
conversion stub never creates these files.

## Output layout

```text
./out/<slug>_<quant>_<chip>/
  model.bmodel        # M1: compiled bmodel
  tokenizer.gguf      # compact metadata/tokenizer artifact (no weights)
  manifest.json       # machine contract for ds4 (output only)
  config/             # optional copied config/tokenizer files
  state.json          # M1 resume state (M0 no-op)
```

The slug is lowercase, keeps `[a-z0-9._-]`, replaces all other characters with
`-`, collapses repeated separators, and trims leading/trailing separators.  For
an HF repo id the final component is used, so
`Qwen/Qwen2.5-1.5B-Instruct` becomes `qwen2.5-1.5b-instruct`.  An explicit
`--out` overrides the directory.

## `manifest.json` v1

The manifest is written after a conversion and is **never accepted as CLI
input**.  Required top-level sections are `manifest_version`, `tool`, `source`,
`model`, `policy`, `quant`, `nets`, `kv`, and `artifacts`.

Example (nets abbreviated; a real manifest lists every layer):

```json
{
  "manifest_version": 1,
  "tool": {"name": "bmodel-tools", "version": "0.1.0"},
  "source": {
    "kind": "hf_repo",
    "id": "Qwen/Qwen2.5-1.5B-Instruct",
    "revision": "main-or-commit",
    "files": {
      "config.json": "sha256:...",
      "tokenizer.json": "sha256:...",
      "model.safetensors.index.json": "sha256:..."
    },
    "gguf_sha256": null
  },
  "model": {
    "architecture": "qwen2",
    "model_type": "qwen2",
    "n_layers": 28,
    "hidden_size": 1536,
    "n_heads": 12,
    "n_kv_heads": 2,
    "head_dim": 128,
    "intermediate_size": 8960,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "tie_word_embeddings": false
  },
  "policy": {
    "chip": "bm1684x",
    "ctx": 8192,
    "prefill_chunk": 2048,
    "history_kv": true,
    "workers": 2,
    "validation": false,
    "resume": true,
    "output_dir": "./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x"
  },
  "quant": {
    "recipe": "w4bf16",
    "weight_bits": 4,
    "group_size": 64,
    "activation": "bf16",
    "symmetric": false
  },
  "nets": [
    {
      "name": "block_0",
      "role": "prefill_block",
      "stage": "prefill",
      "seq_len": 2048,
      "inputs": [{"name": "input_states", "shape": [1, 2048, 1536], "dtype": "bf16"}],
      "outputs": [{"name": "output_states", "shape": [1, 2048, 1536], "dtype": "bf16"}]
    },
    {
      "name": "block_kv_0",
      "role": "prefill_history_block",
      "stage": "prefill",
      "seq_len": 2048,
      "inputs": [
        {"name": "input_states", "shape": [1, 2048, 1536], "dtype": "bf16"},
        {"name": "history_k", "shape": [1, 8192, 2, 128], "dtype": "bf16"},
        {"name": "history_v", "shape": [1, 8192, 2, 128], "dtype": "bf16"}
      ],
      "outputs": [{"name": "output_states", "shape": [1, 2048, 1536], "dtype": "bf16"}]
    },
    {
      "name": "block_cache_0",
      "role": "decode_block",
      "stage": "decode",
      "seq_len": 1,
      "inputs": [
        {"name": "input_states", "shape": [1, 1, 1536], "dtype": "bf16"},
        {"name": "history_k", "shape": [1, 8192, 2, 128], "dtype": "bf16"},
        {"name": "history_v", "shape": [1, 8192, 2, 128], "dtype": "bf16"}
      ],
      "outputs": [{"name": "output_states", "shape": [1, 1, 1536], "dtype": "bf16"}]
    }
  ],
  "kv": {
    "layout": "per_layer_k_v",
    "dtype": "bf16",
    "n_layers": 28,
    "n_kv_heads": 2,
    "head_dim": 128,
    "ctx": 8192,
    "bytes_per_token_per_layer": 1024,
    "total_bytes": 234881024
  },
  "artifacts": {
    "bmodel": "./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x/model.bmodel",
    "tokenizer_gguf": "./out/qwen2.5-1.5b-instruct_w4bf16_bm1684x/tokenizer.gguf",
    "config_dir": null
  }
}
```

The writer serializes stable, sorted, indented JSON.  It refuses artifact paths
that do not exist unless the explicit test-only `allow_missing_artifacts` flag
is set; the CLI cannot set it.  The manifest validator checks required keys,
positive dimensions, known net roles/stages, unique net names, non-empty nets,
history-KV role presence, and:

```text
kv.n_layers × kv.ctx × kv.bytes_per_token_per_layer == kv.total_bytes
```

## Source hashing and revision

For HF repos and local HF directories, SHA-256 hashes are recorded for the files
actually used:

- `config.json`, `generation_config.json`
- tokenizer files (`tokenizer*`, `vocab.json`, `merges.txt`, `*.model`)
- the weight index (`model.safetensors.index.json`)

Full safetensors shards are covered by the index rather than hashed one by one.
For GGUF sources, the selected GGUF file is hashed and recorded as both a file
entry and `source.gguf_sha256`.  The resolved revision is the 40-hex snapshot id
when `snapshot_download` returned a standard `snapshots/<sha>` path, otherwise
the requested revision or `local`.

`--info` resolves metadata without hashing, so inspecting a large GGUF does not
stream its weight payload.  `--download` and the future conversion manifest
compute and record the hashes.

## Compact tokenizer GGUF

The compact writer copies every metadata key/value record, including tokenizer
arrays (`tokenizer.ggml.tokens`, `merges`, `scores`, `token_type`, and the chat
template).  It never copies tensor payloads.

GGUF has **no per-tensor data-length field**.  A reader derives each tensor's
byte count from its dimensions and GGML dtype, and a real-shape entry therefore
implies a real payload.  The compact writer supports two honest forms:

1. **Default: `n_tensors = 0`.**  The tensor directory is omitted entirely.  This
   is unambiguous and smallest.
2. **Compatibility mode: zero-element entries.**  Each source tensor keeps its
   name and dtype but its first dimension becomes `0`, so every derived byte
   count is `0` and no payload follows.

The writer rejects real-shape entries without payload, and rejects payload
length mismatches, before opening the destination file.  The compact artifact is
metadata-only by contract and must never be treated as a weight source.  The
output for a normal tokenizer is a few megabytes, not the size of the model.

The test fixture builds a synthetic GGUF with metadata, tokenizer arrays, and
several known-shape tensors with payloads.  The tests assert metadata/tokenizer
equality, `n_tensors = 0` or zero derived bytes, no copied payload, and a compact
size well below the source.  They do not assert weight-shape fidelity.

### ds4 metadata-only risk

The current ds4 loader computes absolute tensor offsets and skips its file-size
bounds check only when `t->bytes == 0`.  Zero-element entries can therefore parse,
while real-shape entries require the full payload.  However, ds4's model-shape
and tensor validation still need a metadata-only mode before it can consume the
compact GGUF as the `-m` artifact.  This is an explicit M1 open question, not an
assumption.  Never point the current runtime at the compact file as weights.

For an HF safetensors source, full tokenizer synthesis (vocab, merges, special
tokens, chat template) is deferred.  M0 exposes
`synthesize_hf_tokenizer_gguf()` as a typed `NotImplementedInM0` stub that writes
no file and reports that synthesis lands in M1.

## Resume state

Resume is on by default.  M1 will recognize completed per-net intermediates and
record them in `state.json` inside the output directory.  `convert.load_resume_state()`
is wired as a no-op in M0, and the conversion stub creates no state file.

## License

A final license and redistribution policy for the tool, the manifest, and
generated artifacts is undecided.  The compact tokenizer artifact does not grant
rights to redistribute model weights.
