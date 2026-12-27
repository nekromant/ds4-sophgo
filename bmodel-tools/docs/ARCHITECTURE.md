# Architecture

`bmodel-tools` owns everything around the Sophgo compiler: source provenance,
model mapping, memory policy, scheduling, and the artifact contract consumed by
`ds4`.  The upstream `tpu_mlir` wheel is an opaque installed compiler, not a
vendored dependency.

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
  |                         (printed as human-readable text, no output dir)
  |
  +-- --download ------> conversion allow-pattern set + hashes
  |                         (no compiler, no bmodel)
  |
  +-- --convert -------> ModelInfo -> Policy -> NetPlan -> print plan
                            -> Python 3.10 check
                            -> lazy import tpu_mlir
                            -> CompilerIntegrationPending (M1)
```

`--info` and `--convert` both resolve metadata first.  `--info` skips source
hashing and never loads weights.  `--download` explicitly uses the conversion
allow-pattern set and prints the resolved revision and file hashes.  `--convert`
checks the interpreter and compiler before any weight download; in M0 it stops
at the M1 boundary.

## Module boundaries

| Module | Responsibility |
|---|---|
| `cli.py` | argparse, the three modes, exit-code mapping, JSON-input rejection |
| `defaults.py` | `Policy`, deterministic defaults, validation, slug/output path, worker budget |
| `errors.py` | typed user-facing errors and stable exit codes |
| `source.py` | HF/local/GGUF resolution, allow patterns, revision capture, SHA-256 |
| `info.py` | `ModelInfo`, HF/GGUF metadata parsing, `NetPlan`, human summary |
| `memory.py` | weight/KV/prefill/decode estimates and worker-footprint input |
| `gguf_writer.py` | minimal GGUF read/write, compact tokenizer writer, HF stub |
| `manifest.py` | manifest v1 construction, strict validation, stable writer |
| `convert.py` | output constants, plan assembly, compiler boundary, M0 pending error |

Only `convert.py` may import `tpu_mlir`, and only inside
`check_compiler_boundary()`.  `cli.py` imports `convert` lazily for the
conversion mode, so `--info` and `--download` do not load the compiler module
graph at all.

## Compiler boundary

`tpu_mlir` requires Python `>=3.10,<3.11`.  The host may run 3.11+ for
`--info`/`--download`.  Conversion enforces:

1. `sys.version_info[:2] == (3, 10)`.
2. `import tpu_mlir` succeeds.
3. Only then may M1 fetch weight payloads and invoke the compiler.

M0 raises `CompilerIntegrationPending` after the boundary check and maps it to
exit code 3.  It does not create the output directory, a `.bmodel`, or a
success manifest.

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
| `sample_head` | `sample_head` | output | 1 (optional) |

History KV is enabled by default when `ctx > 4096`.  With it disabled, the plan
contains `block_{i}` and `block_cache_{i}` only.  Decode nets use sequence
length 1 but allocate KV capacity for `ctx`.

## Why not fork LLM-TPU

Forking LLM-TPU would inherit a large demo tree, a model zoo, and its memory
behavior (unbounded compile workers, possible fp32 upcasts, full-context test
inputs).  Upstream updates would also be harder to consume.  A thin tool keeps
the ds4 artifact contract in one place and treats the wheel as a compiler
dependency.  `reference/LLM-TPU` is read-only reference material and is not a
build dependency.

See [MEMORY.md](MEMORY.md) for the policy formulas, [ARTIFACTS.md](ARTIFACTS.md)
for the output contract, and [ENVIRONMENT.md](ENVIRONMENT.md) for the two Python
environments.
