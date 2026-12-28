# Architecture

`bmodel-tools` owns everything around the Sophgo compiler: source provenance,
model mapping, memory policy, per-layer scheduling, artifact emission, and the
contract consumed by `ds4`.  The upstream `tpu_mlir` wheel is an opaque installed
compiler, not a vendored dependency.

## Data flow

```text
source argument
  |
  +-- HF repo id --> snapshot_download(allow_patterns, revision)
  +-- local dir   --> read in place
  +-- local GGUF  --> read in place
  |
  v
ResolvedSource (kind, root, config/GGUF path, optional hashes/revision)
  |
  +-- --info ----------> ModelInfo -> Policy -> NetPlan -> MemoryEstimate
  |                         (printed, no output dir, no compiler import)
  |
  +-- --download ------> conversion allow-pattern set + hashes
  |
  +-- --convert -------> probe Python 3.10 + tpu_mlir==1.31 + binaries
                          -> inspect reference (model_tool --info/--print)
                          -> evidence-based recipe
                          -> tokenizer.gguf + config/
                          -> per-layer generate / compile / verify / state
                          -> model_tool --combine (atomic)
                          -> model_tool --info/--print
                          -> manifest.json -> comparison.json
```

`--info` and `--download` resolve metadata only.  `--convert` probes the
compiler before creating the output directory or fetching weights.

## Module boundaries

| Module | Responsibility |
|---|---|
| `cli.py` | argparse, three modes, convert-only option rejection, exit codes |
| `defaults.py` | `Policy`, deterministic defaults, validation, slug/output path, worker budget |
| `errors.py` | typed errors and stable exit codes (`CompilerAdapterError` 3, `CompileError` 7, `ComparisonError` 8) |
| `source.py` | HF/local/GGUF resolution, allow patterns, revision capture, SHA-256 |
| `info.py` | `ModelInfo`, HF/GGUF metadata parsing, compiler-accurate `NetPlan`, summary |
| `memory.py` | weight/KV/prefill/decode estimates and worker-footprint input |
| `gguf_writer.py` | GGUF read/write, compact copy, HF tokenizer synthesis, config copy |
| `manifest.py` | manifest v1 construction, optional compile/comparison validation, atomic writer |
| `convert.py` | orchestration: probe, inspect, recipe, tokenizer, per-layer pipeline, combine, manifest, compare |
| `compare_cli.py` | separate `bmodel-compare` helper entry point |
| `compiler/runtime.py` | Python/wheel/class/method/binary probe, `CompilerRuntime` |
| `compiler/adapter.py` | converter selection (`LlmConverter`, `Qwen3_5Converter`, local `Qwen4Converter`) and per-net generation |
| `compiler/qwen4/` | local Qwen4 graph builder: 4-stream HC, PLE, dense-QSA fallback, output mixer |
| `compiler/recipe.py` | `Qwen2Profile`, reference profile, net set, evidence-based flags |
| `compiler/deploy.py` | `DeployTask` argv arrays, bounded runner, atomic combine |
| `compiler/inspect.py` | `model_tool --print` JSON and `--info` parser -> `NetSignature` |
| `compiler/state.py` | recipe-hash resume state and atomic JSON writes |
| `compare/structural.py` | normalized inventory, shape/dtype/memory gate |
| `compare/numeric.py` | optional existing-runner smoke result, never a home-grown session |
| `compare/report.py` | `comparison.json` schema and pass/fail gate |

Only the `compiler/` subpackage imports `tpu_mlir`/`llm` or invokes compiler
binaries.  `cli.py` imports `convert` lazily for conversion, so `--info` and
`--download` never load the compiler module graph.

## Compiler boundary

`tpu_mlir` requires Python `>=3.10,<3.11`.  The host may run 3.11+ for
`--info`/`--download`.  `compiler.runtime.probe()` enforces:

1. `sys.version_info[:2] == (3, 10)`.
2. `import tpu_mlir` succeeds and reports `1.31`.
3. `llm.LlmConverter.LlmConverter`, `llm.LlmLoad.LlmLoad`, and
   `llm.ModelHandle.SafetensorsModelHandle` exist with the expected methods.
4. `model_deploy.py`, `model_tool`, and `tpuc-opt` resolve.

A missing interpreter, wheel, class, method, or binary fails with a typed,
actionable error.  The adapter never falls back to `llm_convert.py` or a
different graph.

## Compiler adapter

`ConverterAdapter` owns one upstream converter instance.  It:

- loads the HF config through `transformers.AutoConfig` (falling back to
  `llm.transformers_compat.load_auto_config`) and constructs
  `SafetensorsModelHandle`/`LlmConverter`;
- calls `gen_config()`, `gen_embedding_lmhead_mlir()`, and `gen_block_mlir(i)`
  directly;
- never calls `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`;
- sets `torch.set_num_threads(1)` and defaults `LLM_GEN_MLIR_WORKERS=1`.

`compiler/deploy.py` builds argv arrays for `model_deploy.py` and runs them
under a bounded thread pool, one log per net, stopping on the first failure.
`--gen_test_input` is rejected at `DeployTask` construction and is never emitted.

## Per-layer scheduler

The pipeline has a barrier per layer:

```text
generate top (embedding, embedding_cache, lm_head)
  -> compile top (workers cap) -> delete top npz
  -> for layer i:
       generate block_i + block_cache_i + shared layer npz
       compile block_i and block_cache_i (workers cap)
       verify both bmodels exist
       save state.json
       delete layer npz and gc.collect()
  -> combine -> inspect -> manifest -> compare
```

At most one layer's weight npz exists at a time, and layer N+1 generation never
starts before layer N's compile tasks finish.  Resume skips a net only when the
recipe hash, bmodel digest, and size still match.  A failed layer leaves the
previous combined `model.bmodel` untouched because combine writes
`model.bmodel.tmp` and renames only after success.

## Net plan

Every layer is compiled independently and streamed; no whole-model ONNX graph
is materialized.

| Net | Role | Stage | Sequence length |
|---|---|---|---|
| `embedding` | `prefill_embedding` | prefill | `chunk` |
| `embedding_cache` | `decode_embedding` | decode | 1 |
| `block_{i}` | `prefill_block` | prefill | `chunk` |
| `block_kv_{i}` | `prefill_history_block` | prefill | `chunk` (only with history KV) |
| `block_cache_{i}` | `decode_block` | decode | 1, KV capacity `ctx` |
| `lm_head` | `lm_head` | output | 1 |
| `greedy_head`/`sample_head` | `sample_head` | output | 1 (legacy full-logits mode only) |

History KV is enabled by default when `ctx > 4096`.  With it disabled, the plan
contains `block_{i}` and `block_cache_{i}` only.  Decode attention masks use
`ctx + 1` because upstream reserves the current decode position.

## Recipe and comparison

The recipe starts from upstream `tpu_mlir==1.31` behavior and is adjusted only
with inspection evidence: `lm_head` top-k vs full logits, `--dynamic`,
`--disable_layer_group`, and address modes.  `--high_precision` is recorded as
part of the pinned upstream flag set, not as a model requirement.

Structural comparison is the hard gate: required roles, exactly `n_layers`
prefill/decode blocks, no unexpected `block_kv`, and exact shapes/dtypes for
batch, sequence, hidden, KV heads, head dim, and KV capacity.  `lm_head` is
normalized by semantics.  Memory totals within 5% are accepted, 5–10% warn, and
more than 10% fail.  Numeric smoke results come only from an existing runner and
are otherwise `skipped`.

## Why not fork LLM-TPU

Forking LLM-TPU would inherit a large demo tree, a model zoo, and its memory
behavior (unbounded compile workers, possible fp32 upcasts, all-layer MLIR
materialization, full-context test inputs).  A thin adapter keeps the ds4
artifact contract in one place and treats the wheel as a compiler dependency.
`reference/LLM-TPU` is read-only reference material and is not a build dependency.

See [MEMORY.md](MEMORY.md) for the policy formulas, [ARTIFACTS.md](ARTIFACTS.md)
for the output contract, and [ENVIRONMENT.md](ENVIRONMENT.md) for the two Python
environments.

## Qwen3.6 hybrid MoE route (M2)

The compiler adapter selects the upstream graph owner by the resolved model
family: `llm.LlmConverter.LlmConverter` for dense Qwen2 and
`llm.Qwen3_5Converter.Qwen3_5Converter` for `qwen3_5`/`qwen3_5_moe`.  Source
handle selection is independent: `SafetensorsModelHandle` + the HF config for a
directory, or `GGUFModelHandle` + `create_gguf_config` (with `llm_only=True`) for
a local `.gguf`.

The adapter probes `gen_config`, `gen_embedding_lmhead_mlir`, `gen_block_mlir`,
`use_small_mask`, and `llm_config.layer_types` before generation and fails with
a typed `CompilerAdapterError` naming any missing surface.  It calls
`gen_block_mlir(i)` exactly once per layer and never `gen_all_mlir()`,
`compile_all()`, `execute_tasks()`, or `run()`.

The hybrid plan is layer-type aware (40 layers, 30 linear + 10 full):

| Layer type | Prefill nets | Decode nets |
|---|---|---|
| full attention | `block_i` and, with history KV, `block_kv_i` | `block_cache_i` |
| linear attention | `block_i` (with `conv_states` when history is on) | `block_cache_i` |

Full-attention prefill has no `attention_mask` input; it references the upstream
small static `attention_mask.weight` of `MASK_SIZE × MASK_SIZE`, with
`MASK_SIZE = npu_num * 8` (128 for `cv84x6`, 512 for `bm1684x`).
`position_ids` is the MRoPE `[3, seq]` tensor.  Full `block_kv_i` returns only the
new chunk K/V (`[1, chunk, 2, 256]`); the decode mask is `[1,1,1,ctx+1]`.
Linear layers use `recurrent_states [1,32,128,128]` and `conv_states [1,8192,4]`
(F32), carry no position/mask/KV tensors, and their cache net uses
`--same_addr 0:0,1:1`.

### Per-layer scheduling and two-level combine

The hybrid path keeps the M1 per-layer barrier and adds a per-layer combine:

```text
preflight (disk/RAM/device/output estimate)
  -> tokenizer.gguf + config/
  -> top nets -> top.bmodel
  -> for layer i: gen_block_mlir(i) -> compile layer nets -> layer_i.bmodel
                  -> delete per-net bmodels/npz -> gc.collect()
  -> top.bmodel + layer_*.bmodel -> model.bmodel (atomic)
  -> inspect -> manifest -> structural/numeric comparison -> matrix.json
```

The installed wheel accepts **distinct** combined inputs but crashes on a
single input or a duplicate-net combine.  The adapter therefore runs an
acceptance probe (combined `top.bmodel` + a distinct per-net block) before any
per-net bmodel is deleted.  The final combine strategy is resolved by `--combine-mode auto|stock|tree`
(default `auto`).  `auto` estimates the final size (top + layer bmodels) and
checks available RAM/disk; the `tree` path folds distinct inputs in a balanced
tree under the file-backed allocator shim (`native/file_backed_malloc.cpp`),
while `stock` keeps the incremental fold.  Inputs are hard-linked until the
final artifact is inspected; a stock OOM is retried with the tree path from the
preserved inputs, and a missing shim/tree failure falls back to stock with a
recorded warning.  If the per-layer acceptance probe fails, set
`BMODEL_TOOLS_TWO_LEVEL_COMBINE=0` to keep per-net bmodels and use the one-shot
combine, recording the disk increase.  The fold is also memory-bound:
plan for roughly twice the accumulator size in free host RAM (measured OOM at
an 7.92 GB accumulator on a ~30 GiB host).  The recovery path is a balanced-tree
fold under `native/file_backed_malloc.cpp`, an `LD_PRELOAD` shim that maps large
allocations to an unlinked sparse file so the page cache can evict them;
`scripts/combine_tree.py` drives it and hard-links the inputs for preservation.

### Source selection and provenance

`--source-quant auto` maps the pinned exact finetune onto the first supported
pre-quantized source (GPTQ-Int4), then AutoRound W4A16, then GGUF Q4_K_M, then
BF16 only with an explicit `bf16` preference.  Local paths are never rewritten
and base models are never substituted.  The manifest records the method, bits,
group size, symmetry, dynamic patterns, per-shard SHA-256/sizes, and the MTP
`weights_present` flag from `model.safetensors.index.json`.

### Reference scope and numeric boundary

Structural comparison is the hard gate.  When the reference context equals the
target context it enforces exact KV capacity and state shapes
(`capacity_checked=true`).  When the contexts differ (the only public Qwen3.6
references are 2048/131072-context base-model `cv84x6` builds) it compares
architecture parity, masks context-dependent dimensions, and records
`capacity_checked=false`, `reference.scope="architecture"`.  Reference-only
`vit`, staged decode `block_cache_{i}_{stage}`, and MTP verification nets are
recorded and do not fail the LLM-only target.  Token smoke uses an existing
runner only; a top-k `lm_head` exposes no logits, so KLD is `skipped`.

## Qwen4-35B-A3B route (M3)

For `qwen4_moe`/`qwen4exp`, the adapter selects the **local**
`bmodel_tools.compiler.qwen4.Qwen4Converter`, never the upstream
`Qwen3_5Converter`.  It probes `gen_config`, `gen_embedding_lmhead_mlir`,
`gen_block_mlir`, `gen_ple_mlir`, `use_small_mask`, and the 40-entry
`llm_config.layer_types`.  The local builder owns the graph contract:

- the residual is four streams of 2048 values (`[1,T,8192]`);
- each block runs HC attention mix -> attention/linear core -> HC combine ->
  HC FFN mix -> MoE -> HC combine;
- `ple_1`/`ple_cache_1` are generated at trunk layer 1 before its block nets;
- the output HC mixer is folded into `lm_head` (`[1,1,8192]` input);
- the 10 full-attention layers use dense gated GQA over history as an explicit
  QSA fallback (`qsa.exact=false`); indexer weights are not emitted;
- the PLE table is never read, hashed, or emitted.

The 95-net plan is 2 top + 2 PLE + 40 block + 40 block_cache + 10 block_kv +
1 lm_head.  Blocks take `position_ids [4,T]`; the fourth MRoPE section is zero
and recorded as `[11,11,10,0]`.  PLE nets take `ple_emb [1,T,2048]` and a 9-row
`ple_history [1,9,8192]`.  The plan self-check is the hard structural gate when
no Qwen4 bmodel reference exists; it validates the net inventory, layer-type
pattern, 8192-wide blocks, PLE placement, table exclusion, and QSA
approximation.  A Qwen3.6 bmodel is rejected as a Qwen4 reference.

The host-only path is fully exercised with a fake recorder.  The real
pinned-wheel lowering is `compiler/qwen4/real.py`: it subclasses
`Qwen3_5Converter`, reuses its weight/linear/norm/MoE/MRoPE/small-mask helpers,
and adds real top-op HC, PLE, dense-QSA attention, linear-attention, and output
mixer sequences.  A compiled 4-layer mini bmodel proves the path.  The builder
still fails typed rather than emitting a fake MLIR or bmodel when the pinned
surface is absent.
