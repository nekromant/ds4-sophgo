# Memory policy

The planner separates **context capacity** (`ctx`) from **prefill work**
(`chunk`).  This is the central memory decision: the KV cache is sized for the
context the runtime may reach, while prefill activations and attention masks are
bounded by the chunk that is actually compiled and executed.

## Defaults

| Setting | Default | Rationale |
|---|---|---|
| `ctx` | `min(max_position_embeddings, 8192)` | avoid compiling 32K+ contexts by default |
| `chunk` | `min(2048, ctx)` | bounded prefill activation and mask size |
| history KV | on when `ctx > 4096` | reuse prefix KV instead of re-prefilling |
| workers | `min(2, cpu_count)`, then memory-reduced | prevent parallel compile OOM |
| validation | off | full-context validation is the memory trap |

Explicit `--workers` is an operator override and skips automatic reduction.
`chunk` is never silently raised to `ctx`; an impossible combination fails with
a clear diagnostic.

## History KV and streaming

- With history KV on, the plan adds `block_kv_{i}` (`prefill_history_block`) at
  `chunk` for every layer.  The net reads history K/V and appends the new chunk.
- With history KV off, only `block_{i}` and `block_cache_{i}` are planned.
- Each block is compiled and processed independently.  At most the configured
  worker count is active, and the tool never materializes all layers or a
  whole-model ONNX graph.
- Full-context test-input generation (`--gen_test_input` at `ctx`) and
  full-context validation are not planned by default.

## Estimates

All estimates are planning guidance, not compiler guarantees.

### Quantized weights

Transformer matrices are grouped into:

```text
q_proj        hidden × (n_heads × head_dim)
k_proj        hidden × (n_kv_heads × head_dim)
v_proj        hidden × (n_kv_heads × head_dim)
o_proj        (n_heads × head_dim) × hidden
gate/up/down  3 × hidden × intermediate_size
```

For `w4bf16`, matrix parameters use 4 bits per parameter plus a bf16 group scale
per 64 parameters:

```text
packed = ceil(matrix_parameters / 2)
scales = ceil(matrix_parameters / 64) × 2 bytes
```

Token embeddings, the untied `lm_head`, and layer norms stay bf16.  If
`tie_word_embeddings` is true, the separate `lm_head` matrix is not counted.

### KV cache

```text
bytes_per_token_per_layer = 2 (K,V) × n_kv_heads × head_dim × 2 (bf16)
total_kv = n_layers × ctx × bytes_per_token_per_layer
```

This is the same formula used by `manifest.json`; the manifest validator checks
`n_layers × ctx × bytes_per_token_per_layer == total_bytes`.

### Prefill activation

```text
elements_per_token = 2×hidden + intermediate
                   + (n_heads × head_dim)          # Q
                   + 2×(n_kv_heads × head_dim)    # K and V

prefill_bytes = 2 (conservative multiplier)
              × chunk
              × elements_per_token
              × 2 (bf16)
```

The estimate scales with `chunk`, not `ctx`.  The O(chunk²) attention score
matrix is **not** modeled as resident memory because the compiler is expected to
tile it.  That tiling behavior is the dominant uncertainty and must be revisited
after the first real compile in M1.

### Decode workspace

A small constant per layer plus logits staging:

```text
decode_bytes = n_layers × 64 KiB + vocab_size × 4 bytes
```

### Total and headroom

```text
total = weights + kv_cache + prefill_activation + decode_workspace
headroom ≈ 25% of total
```

The CLI prints the breakdown and the headroom note.  The total deliberately does
not include the headroom; it is an advisory margin.

## Worker reduction

`per_worker_peak_bytes` is approximated as:

```text
max(prefill_activation, decode_workspace) + (weights / n_layers)
```

The scheduler reduces the default worker count using available memory:

```text
budget = available_memory × (1 − reserve_fraction)   # reserve_fraction = 0.25
allowed = max(1, budget // per_worker_peak_bytes)
workers = min(requested, allowed)
```

Available memory comes from `psutil.virtual_memory().available` when available
and from `os.sysconf("SC_AVPHYS_PAGES") × SC_PAGE_SIZE` otherwise.  `psutil` is a
hard dependency only in the compiler environment, where `tpu_mlir` imports it.
An explicit `--workers` skips this reduction but is still validated as positive.
