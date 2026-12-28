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

## Qwen4 accounting (M3)

Qwen4 adds HC and PLE weights and state on top of the hybrid MoE formula:

- HC: 40 layers x two mixers x (`hc_dim x low_rank` down, `low_rank x hc_dim`
  up, `hc_dim x hc_count` inject), BF16, with `hc_dim = hidden * 4 = 8192` and
  `low_rank = 256`.
- PLE branch: key `2048x8192`, value `2048x2048`, depthwise conv `8192x4`, and
  the three grouped norms, BF16.
- PLE history: `9 x 8192 x F32 = 294,912` bytes, recorded as
  `kv.ple_state_bytes` / `kv.ple_history_shape`.
- External table: **40,960,917,504 bytes** (38.15 GiB) BF16.  It is a separate
  `external_ple_table_bytes` field and is **never** part of `weights_bytes`,
  `total_bytes`, or the device budget.  Adding it would push the 8K total past
  the 32 GiB `cv84x6` budget, so the estimate deliberately excludes it.
- 8K planning total: ~20.7 GB, including weights, full-attention KV, linear
  state, PLE state, prefill activation, and decode workspace.  It is below the
  32 GiB `cv84x6` budget and rejected on bm1684x.
- The prefill activation estimate includes the 8192-wide residual and the PLE
  branch; it remains guidance because the compiler tiles the attention score
  matrix and may reuse buffers.

## History KV and streaming

- With history KV on, the plan adds `block_kv_{i}` (`prefill_history_block`) at
  `chunk` for every layer.  The net reads history K/V and appends the new chunk.
- With history KV off, only `block_{i}` and `block_cache_{i}` are planned.
- The M1 scheduler generates one layer's `block_i`/`block_cache_i` MLIR and its
  shared weight npz, compiles both nets with at most the configured worker cap,
  verifies the bmodels, updates `state.json`, deletes the npz, and only then
  advances to layer N+1.  It never calls `gen_all_mlir()`, `compile_all()`, or
  `run()`, and never materializes all layers or a whole-model ONNX graph.
- The top nets (`embedding`, `embedding_cache`, `lm_head`) are generated once,
  compiled, and their npz files are deleted before layer streaming.
- `torch.set_num_threads(1)` and `LLM_GEN_MLIR_WORKERS=1` are set defensively so
  the upstream MLIR importer does not spawn its own thread pool.
- Full-context test-input generation (`--gen_test_input` at `ctx`) and
  full-context validation are never planned.  `--validate-nets` may validate
  only the tiny `embedding_cache`/`lm_head` nets.

The actual footprint is recorded after conversion in
`manifest.compile.per_net_bmodel_bytes` and `combined_bmodel_bytes`.  Those are
real compiler outputs, not estimates; the planning estimate remains guidance.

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

## Qwen3.6 hybrid MoE accounting (M2)

The hybrid estimate separates the two state families:

- **Routed experts**: `40 layers × 3 × 2048 × 512 × 256` parameters at int4,
  about 16.1 GB packed plus group scales.
- **Non-expert weights**: gated full attention, linear-attention projections and
  conv, shared expert, and router, plus bf16 embedding/lm_head and norms; about
  19.0–19.5 GB as a combined int4/bf16 estimate.
- **Full-attention KV**: `2 × n_kv_heads × head_dim × 2` bytes per token per
  layer, for the 10 full layers only: 160 MiB at 8K, 640 MiB at 32K, 5 GiB at
  256K.
- **Linear state**: 30 layers × (recurrent `32×128×128` + conv `8192×4`) × 4
  bytes (F32 MLIR state) = 63.75 MiB, independent of `ctx`.
- **Prefill activation** at `chunk=2048` includes the top-8 routed-expert and
  shared-expert activations; **decode workspace** is per-layer fixed plus the
  logits row.

| Item | 8K | 32K | 256K |
|---|---|---|---|
| estimated weights | ~19.3 GB | same | same |
| full-attention KV | 160 MiB | 640 MiB | 5 GiB |
| linear-attention state | 63.75 MiB | same | same |
| estimated total | ~19.5 GB | ~19.9 GB | ~24.4 GB |
| device budget check | cv84x6 32 GiB | ok | ok |
| bm1684x 16 GiB | rejected | rejected | rejected |

`preflight_device_budget()` rejects a 35B request on `bm1684x` before compile
with a message naming `cv84x6` or a lower context.  `stage_preflight()` checks
free disk (`BMODEL_TOOLS_MIN_FREE_DISK_GB`), host memory
(`BMODEL_TOOLS_MAX_HOST_RSS_GB`), and the device budget before each stage;
`BMODEL_TOOLS_STAGE_TIME_LIMIT_S` caps the 256K single-layer probe.  A stage that
does not fit is recorded as `not_attempted`/`failed` and never claimed.

The two-level combine keeps the peak near one layer's variants plus the growing
final artifact instead of the sum of `block`/`block_kv`/`block_cache` for all 40
layers.  The final combine still needs the layer bmodels plus the output; if the
free disk cannot hold both, the stage stops and the previous stage is preserved.

### Measured per-layer combine (M2 smoke)

The real one-layer smoke on the installed wheel produced:

| Layer | Per-net bmodels | Combined | Ratio |
|---|---|---|---|
| full `block_3`/`block_kv_3`/`block_cache_3` | 3 × ~487.9 MB | 488.1 MB | 0.333 |
| linear `block_0`/`block_cache_0` | 2 × ~499.8 MB | 499.9 MB | 0.500 |

`model_tool --combine` deduplicates the shared layer weights when given distinct
per-net bmodels.  The final two-level combine is an **incremental fold**: the
accumulator (top + folded layers) is combined with the next distinct layer
bmodel and the consumed input is deleted.  This keeps the peak near the source
plus the layer set plus one accumulator instead of the sum of every input plus
the final output.  A failing fold leaves the previous accumulator intact, and an
acceptance probe runs before any per-net bmodel is deleted.  If the source is
on the same filesystem, `BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1` hashes the
source shards into the manifest and then deletes them before the fold; the
final fold then needs the accumulator plus the output instead of source plus
inputs plus output.

### Final-combine RAM bound

Disk is not the only combine bound.  `model_tool --combine` keeps the
accumulator, the next input, and the output resident; the measured integration
host (~30 GiB RAM, no swap) OOM-killed the fold at an 7.92 GB accumulator
(exit -9).  Plan for roughly twice the accumulator size in free host RAM, or
use a streaming/low-memory combine.  Per-layer combine cleanup keeps the disk
peak low but does not change this memory bound.

The M2 recovery combines in a balanced tree (one level of inputs plus outputs)
under the file-backed allocator shim.  Measured: a 7.92 GB accumulator + 0.5 GB
layer combined into 8.42 GB in 299 s with a peak RSS of 11.6 GB; the final
21.65 GB artifact was produced with the same shim.  The shim's temp files are
unlinked immediately, so the disk peak is inputs + file-backed output + final
output.
