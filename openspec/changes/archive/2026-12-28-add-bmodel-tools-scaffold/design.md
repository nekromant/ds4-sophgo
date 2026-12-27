## Context

The repository already ships a Sophgo TPU runtime (`tpu/`) that parses and loads a `.bmodel`, and ds4 separates `ctx_size` from `prefill_chunk` (`qwen4_prefill_chunk_resolve`, `ds4_tpu_engine_options.prefill_chunk`). What is missing is a repeatable producer for the bmodel and its companion metadata. The public Sophgo compiler is usable but its legacy export flow is memory-hostile: per-layer ONNX export compiles prefill at full `seq_length`, materializes O(seq²) masks, upcasts initializers to fp32, and compiles all layers in parallel. The modern `llm_convert.py`/`LlmConverter` path can compile prefill at `max_input_length` and reuse history KV, but still has pitfalls: `LlmLoad.read` can upcast to float32, compile workers are effectively unbounded (`max(cpu_count, 4)` plus a separate MLIR thread pool), and test-input validation defaults to the full context.

The project constraint is to consume the upstream `tpu_mlir` wheel as a compiler, not to fork it. The tool therefore owns everything around the compiler: model mapping, memory policy, scheduling, source provenance, and the artifact contract ds4 consumes. `reference/LLM-TPU`, `reference/onnx`, and `/tmp/opencode/mg` are read-only reference material and are not build dependencies.

This design covers M0 only: the scaffold, CLI, info/download paths, manifest and compact-GGUF utilities, tests, and documentation. Real conversion is M1.

## Goals / Non-Goals

**Goals:**

- A standalone `bmodel-tools/` Python project with a small, explicit public CLI.
- Deterministic source resolution from HF repo ids, local HF directories, and local GGUF files.
- Model inspection and planning that is useful before any compiler exists: dimensions, defaults, net set, memory estimate.
- A versioned `manifest.json` contract for ds4 and a compact tokenizer/metadata GGUF writer.
- A hard boundary between host Python (`--info`, `--download`) and the Python 3.10 compiler environment (`--convert`).
- Network-free unit tests and honest M0 behavior: no fake bmodel, no fake manifest.

**Non-Goals:**

- Real bmodel conversion, compiler invocation, quantization calibration, or validation (M1).
- Qwen3.6/Qwen4 model support, MoE/TP/PP planning, vision, MTP, or SSD streaming.
- HF publication, model redistribution, or a final license decision.
- Modifying `ds4.c`, `tpu/`, `reference/`, or the existing specs.
- A user-authored plan format. The manifest is output only.

### M1 anchor target

The first conversion target in M1 is `Qwen/Qwen2.5-1.5B-Instruct` at int4 with sequence length 2048. A reference bmodel (`qwen2.5-1.5b_int4_seq2048_1dev.bmodel`) is downloadable via `dfss`; the source weights are `Qwen/Qwen2.5-1.5B-Instruct`. M1 compares structural net shapes and logits/top-k against the reference. With the target’s `ctx = 2048` override, history KV is off, so the target plans only `block_{i}` and `block_cache_{i}`; `block_kv_{i}` is part of the contract for later history-KV runs. M0 only guarantees that the plan, defaults, net roles, and metadata contract match this target; it does not download or compile it.

## Decisions

### Standalone thin tool, not a fork of LLM-TPU

`bmodel-tools/` is a new project that imports the installed `tpu_mlir` package only in the conversion path. It does not vendor, patch, or disassemble the wheel; the wheel is treated as an opaque installed compiler with a plain setuptools install. The alternative — forking `LLM-TPU` — would inherit a large demo tree, its model zoo, and its memory behavior, and would make upstream updates harder. A thin tool also keeps the ds4 artifact contract in one place.

Proposed layout:

```
bmodel-tools/
  pyproject.toml
  requirements.txt          # host: --info / --download
  requirements-tpu.txt      # Python 3.10 compiler env
  requirements-dev.txt
  Dockerfile                # sophgo/tpuc_dev:latest based
  Makefile
  README.md
  docs/
    ARCHITECTURE.md
    MEMORY.md
    ARTIFACTS.md
    ENVIRONMENT.md
  src/bmodel_tools/
    __init__.py
    __main__.py
    cli.py                   # argparse, mode dispatch, exit codes
    defaults.py              # policy resolution and validation
    errors.py                # typed user-facing errors
    source.py                # HF/local/GGUF resolution, allow_patterns, hashing
    info.py                  # HF config + GGUF metadata -> ModelInfo/NetPlan
    memory.py                # weight/KV/activation estimates
    gguf_writer.py           # compact tokenizer GGUF writer
    manifest.py              # schema, validation, writer
    convert.py               # M0 stub; M1 compiler adapter boundary
  tests/
    test_cli.py
    test_defaults.py
    test_info.py
    test_memory.py
    test_gguf_writer.py
    test_manifest.py
    test_source.py
```

The console entry point is `bmodel-tools`; `python -m bmodel_tools` is equivalent.

### Three modes, no plan input

The CLI is `bmodel-tools [--info|--download|--convert] <source>` with a bare source meaning convert. `--info` and `--download` are intentionally cheap and compiler-free. There is no `--plan`, `--config-json`, or equivalent. The resolved policy is printed for humans in `--info` and serialized only as part of the output `manifest.json` after a conversion. This avoids a second source of truth and keeps ds4’s input surface to two artifacts plus metadata.

### Source and download contract

- HF repo id → `snapshot_download(repo_id=..., revision=..., allow_patterns=...)`.
- Local HF directory → read in place, no network.
- Local GGUF file → read in place, no network.
- HF repo with `--file foo.gguf` → `allow_patterns=["foo.gguf"]` plus tokenizer/config patterns; reject multiple GGUF candidates when `--file` is absent.
- `--revision` is passed through; the resolved commit hash is recorded when the hub exposes it.
- `HF_HOME` is honored by `huggingface_hub`; the tool does not invent a cache path.
- Info allow-patterns: `config.json`, `generation_config.json`, `tokenizer*`, `special_tokens_map.json`, `vocab.json`, `merges.txt`, `*.model` as applicable.
- Conversion allow-patterns add `*.safetensors`, `*.safetensors.index.json`, and `model.safetensors.index.json`. `--download` uses this conversion set explicitly. Default `--convert` resolves metadata first and checks the Python/`tpu_mlir` boundary before fetching weights, so an M0 run on an unprepared host fails fast without a large download; in a ready environment the same resolution continues into the M1 compile path.

GGUF-in-repo selection is explicit: if the repo contains exactly one `.gguf`, it may be inferred; otherwise `--file` is required. The tool never guesses among multiple candidates.

### Policy defaults

| Setting | Default | Rationale |
|---|---|---|
| chip | `bm1684x` | First supported target and reference bmodel family |
| quant | `w4bf16` | Weight-only int4 with bf16 activations; good quality/size trade-off |
| ctx | `min(max_position_embeddings, 8192)` | Avoid compiling for 32K+ by default |
| chunk | `min(2048, ctx)` | Bounded prefill activation and mask size |
| history KV | on when `ctx > 4096` | Reuse prefix KV instead of re-prefilling |
| workers | `min(2, cpu_count)`, then memory-aware | Prevent parallel compile OOM |
| output | `./out/<slug>_<quant>_<chip>` | Deterministic, no timestamp |
| validation | off | Full-context validation is the memory trap |
| resume | on | Reuse completed nets after interruption |

Explicit user options override defaults, then validation clamps contradictory values (for example `chunk > ctx`). `chunk` is never silently raised to `ctx`; if the user asks for an impossible combination the tool fails with a clear message.

### Planned net set and memory model

The M1 plan mirrors the upstream LLM converter’s per-role decomposition but with our own lengths:

| Net | Role | Stage | Sequence length | Notes |
|---|---|---|---|---|
| `embedding` | `prefill_embedding` | prefill | `chunk` | token embedding gather |
| `embedding_cache` | `decode_embedding` | decode | 1 | single-token embedding |
| `block_{i}` | `prefill_block` | prefill | `chunk` | one transformer layer, no history KV |
| `block_kv_{i}` | `prefill_history_block` | prefill | `chunk` | only when history KV is enabled; reads history K/V |
| `block_cache_{i}` | `decode_block` | decode | 1 | reads/writes KV at the current position; KV capacity `ctx` |
| `lm_head` | `lm_head` | output | 1 | final projection / top-k |
| `sample_head` | `sample_head` | output | 1 | optional, only when sampling is requested |

The plan always includes `block_{i}` at `chunk` and `block_cache_{i}` at decode length 1. It adds `block_kv_{i}` at `chunk` only when history KV is enabled. Every block net is compiled independently and streamed; the tool never materializes a whole-model ONNX graph. Decode nets use sequence length 1 but allocate KV capacity for `ctx`. The M0 `--info` output states this plan and the memory estimate even though no compiler runs.

The memory estimate is a planning aid, not a compiler guarantee. It reports:

- **Weights:** parameter count derived from config dims, with quantized matrices at roughly 0.5 byte/parameter plus group scales, and embeddings/norms/heads at bf16.
- **KV cache:** `n_layers × ctx × 2 (K,V) × n_kv_heads × head_dim × 2 bytes` (bf16 default), with an explicit `bytes_per_token_per_layer`.
- **Prefill activation:** proportional to `chunk × hidden_size`, heads, and the largest intermediate, with a documented conservative multiplier. It does not include the O(chunk²) attention score matrix as resident memory because the compiler tiles it; the estimate flags that this is the dominant uncertainty.
- **Decode workspace:** a small constant per layer plus logits staging.
- **Total:** sum with a headroom note.

Workers are reduced when `estimated_peak_per_worker × workers` exceeds a configurable fraction of available RAM (read via `psutil` when present, otherwise `os.sysconf`). `psutil` is a hard dependency of the compiler environment because `tpu_mlir`’s `mlir_shell.py` imports it, so the tool uses it there and treats it as optional on the host.

### Python 3.10 compiler boundary and Docker

`tpu_mlir` requires Python `>=3.10,<3.11`. The host may be 3.13 for `--info`/`--download`. The conversion path imports `tpu_mlir` lazily and checks `sys.version_info[:2] == (3, 10)` before import; it fails with a message naming the required interpreter and wheel. The first-cut environment is `sophgo/tpuc_dev:latest`, with `tpu_mlir==1.31`, `torch==2.11.0`, and `psutil` installed from `requirements-tpu.txt`. The Dockerfile does not download models or probe hardware at build time, matching the wheel’s plain setuptools behavior.

Host requirements (`requirements.txt`) are deliberately small: `huggingface_hub`, `transformers`, `numpy`, `gguf`, and `pyyaml`/`tomli` only if needed. `torch` is not required for info; GGUF metadata parsing uses the `gguf` package or a small local reader.

### Compact tokenizer GGUF

For a GGUF source, the writer copies all metadata key/value records and tokenizer records. It MUST NOT copy the weight payload. GGUF stores no per-tensor data-length field: `ds4` derives each tensor’s byte count from dtype and element count, so a real-shape entry implies a real payload of `bytes > 0`. The compact writer therefore either omits the tensor directory entirely (`n_tensors = 0`) or emits zero-element directory entries (for example, a first dimension of 0) so every derived `bytes == 0`. The preferred M0 form is `n_tensors = 0`; zero-element entries are an optional compatibility mode covered by the same tests. The output is a valid GGUF of a few megabytes. For an HF safetensors source, full tokenizer synthesis (vocab, merges, special tokens, chat template) is an M1 task; M0 exposes a function that raises a typed `NotImplementedInM0` error and a test asserting that behavior.

The current ds4 loader computes absolute tensor offsets and skips the file-size bounds check only when `t->bytes == 0`; zero-element entries therefore parse, while real-shape entries require the full data payload. The compact GGUF is metadata-only by contract and MUST NOT be treated as a weight source. Even when it parses, ds4’s model-shape and tensor validation still need a metadata-only mode before ds4 can use this file as the `-m` artifact. This is recorded as a risk and an explicit M1 open question, not assumed away.

Omitting the tensor directory is the preferred default because it is unambiguous and smallest. Zero-element entries remain an optional mode for generic GGUF readers that expect a tensor directory; they are still explicitly non-weight-bearing and must never be populated with real shapes.

### manifest.json contract

`manifest_version` starts at 1. Shape:

```json
{
  "manifest_version": 1,
  "tool": {"name": "bmodel-tools", "version": "0.1.0"},
  "source": {
    "kind": "hf_repo|local_hf|local_gguf",
    "id": "Qwen/Qwen2.5-1.5B-Instruct",
    "revision": "main-or-commit",
    "files": {"config.json": "sha256:...", "tokenizer.json": "sha256:..."},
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
    "bmodel": "./out/.../model.bmodel",
    "tokenizer_gguf": "./out/.../tokenizer.gguf",
    "config_dir": null
  }
}
```

The example’s `nets` array is abbreviated; a real manifest lists every planned net for every layer, including `embedding`, `embedding_cache`, `lm_head`, and the optional `sample_head`.

Validation is strict: required top-level keys, required model and policy keys, non-empty nets, unique net names, known roles, positive dimensions, and `sum(kv bytes) == total_bytes`. The writer refuses to emit a manifest whose artifact paths do not exist unless an explicit `allow_missing_artifacts` test-only flag is set; M0 tests use synthetic paths. The manifest is never read back as CLI input.

### Output layout, resume, and M0 honesty

Output directory: `./out/<slug>_<quant>_<chip>/`. Slug derivation is lowercase, keeps `[a-z0-9._-]`, replaces path separators and all other characters with `-`, collapses repeated separators, and trims leading/trailing separators. Artifacts: `<slug>.bmodel`, `tokenizer.gguf`, `manifest.json`, and optional `config/` containing copied config/tokenizer files. Resume is on by default: M1 skips a net whose recognized intermediate exists and records that in a state file. M0 does not create any of these on the conversion stub path.

The M0 `convert` function resolves the source and plan, verifies the interpreter and `tpu_mlir`, then raises `CompilerIntegrationPending` with a message such as “resolved plan for <model>; compiler integration lands in M1”. The CLI maps this to exit code 3 and does not create the output directory. A separate `--info` run remains exit 0.

### Dependency split

- `requirements.txt` (host): `huggingface_hub`, `transformers`, `numpy`, `gguf`; no `torch`, no `tpu_mlir`.
- `requirements-tpu.txt` (Python 3.10): `tpu_mlir==1.31`, `torch==2.11.0`, `psutil`, plus the host set needed by the compiler path.
- `requirements-dev.txt`: `pytest`, `pytest-cov`, `ruff`/`black` if the repo standardizes on them, and `mypy` optional.
- `pyproject.toml` uses setuptools, a `src/` layout, `requires-python = ">=3.10"`, and the `bmodel-tools` console script. The conversion extra is not installable on 3.13 because `tpu_mlir` metadata rejects it; host install remains possible via the base requirements.

## Risks / Trade-offs

- **Compact GGUF weights are unusable to ds4** → Keep it metadata-only (`n_tensors = 0` or zero-element entries) by contract; record a ds4 metadata-only mode as an M1 open question; never point current ds4 at it as a weight source.
- **Memory estimate is approximate** → Label it as planning guidance; report the dominant uncertainty (attention tiling); revisit after the first real compile in M1.
- **`tpu_mlir` internals may change net naming or flags** → Confine all compiler imports and flag construction to `convert.py`; keep the manifest and net plan compiler-agnostic.
- **HF tokenizer synthesis is not implemented in M0** → Typed stub plus test; M1 owns vocab/merges/special-token/chat-template synthesis and a compatibility fixture.
- **Host Python 3.13 cannot install `tpu_mlir`** → Docker is the documented first-cut compiler path; the tool fails early rather than attempting a doomed install.
- **Workers based on `cpu_count` can still OOM** → Cap at 2 by default and reduce using the memory estimate; expose an override.
- **Source hashes may change with hub revisions** → Record the resolved revision and hash the actual files; never hash a moving ref name alone.
- **License of the produced bmodel/tool distribution is undecided** → Non-goal for M0; documentation states the open question and avoids redistribution.

## Migration Plan

This is additive. No existing code path changes. The M0 deliverable is a new directory, tests, and docs. Rollback is deleting `bmodel-tools/` and the OpenSpec change; existing `ds4`/`tpu/` builds are unaffected. M1 will add compiler invocation behind the same CLI and manifest contract.

## Open Questions

1. Does ds4 need an explicit metadata-only GGUF mode? The current loader may parse a compact GGUF with `n_tensors = 0` or zero-element entries, but model-shape and tensor validation still need a metadata-only path before ds4 can use it as the `-m` artifact. Test the compact artifact against `ds4 --inspect` in M1. M0 records this as an open risk and does not point ds4 at the compact file.
2. Should the compact GGUF default to `n_tensors = 0` or to zero-element entries? The design prefers omitting the tensor directory and keeps zero-element entries as an optional compatibility mode; confirm what ds4 and downstream GGUF readers require. The M0 implementation defaults to `n_tensors = 0` and tests the zero-element mode as the explicit compatibility choice.
3. What exact `tpu_mlir` module/API surface should `convert.py` call, and are the net names `embedding`, `embedding_cache`, `block_{i}`, `block_kv_{i}`, `block_cache_{i}`, `lm_head` stable in 1.31?
4. Is `tie_word_embeddings` handled by sharing the embedding net or by emitting a separate `lm_head` net for the first target?
5. Which validation level (none, structural shape check, logits/top-k against a reference) belongs in M1 versus M2?
6. Final license and redistribution policy for the tool, the manifest, and generated artifacts.
