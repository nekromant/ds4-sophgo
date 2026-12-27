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
| `compiler/adapter.py` | upstream `LlmConverter` lifecycle and per-net generation |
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
