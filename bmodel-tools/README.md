# bmodel-tools

`bmodel-tools` resolves a language model, plans a Sophgo TPU net set, compiles
one pinned first target per layer, emits the `ds4` artifact contract, and
compares the result structurally with a reference bmodel.  It treats the
upstream `tpu_mlir` wheel as a compiler dependency: it does not vendor, patch, or
fork LLM-TPU.

**M1 first target:** `Qwen/Qwen2.5-1.5B-Instruct` on `bm1684x`, `w4bf16`,
`ctx = chunk = 2048`, history KV off, batch 1, one device.  The primary
reference is `qwen2.5-1.5b_int4_seq2048_1dev.bmodel` (see `make reference`).

## Three modes

The public CLI has exactly three mutually exclusive modes.  A bare source means
`--convert`.  Comparison re-runs live in a separate `bmodel-compare` helper, not
a fourth mode.

```text
bmodel-tools --info     <source>   # inspect only: no weights, no output dir
bmodel-tools --download <source>   # populate the HF cache with conversion inputs
bmodel-tools [--convert] <source>  # compile, combine, write artifacts, compare
```

`--info` and `--download` run on host Python (3.11+ is fine) and never import
`tpu_mlir` or the compiler subpackage.  `--convert` requires Python 3.10 and
`tpu_mlir==1.31`; on an unprepared host it fails honestly with an actionable
message and exit code 3 instead of producing a fake artifact.

There is **no JSON plan or manifest input**.  `manifest.json` is an output
contract for `ds4`, never a configuration file.

## Quick start

Host inspection (no compiler, no weights):

```bash
cd bmodel-tools
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m bmodel_tools --info Qwen/Qwen2.5-1.5B-Instruct
```

Download the conversion allow-pattern set without compiling:

```bash
.venv/bin/python -m bmodel_tools --download Qwen/Qwen2.5-1.5B-Instruct \
  --revision main
```

Fetch the reference explicitly with `dfss` (never implicit):

```bash
make reference REFERENCE=./reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel
```

Compile in the Python 3.10 compiler environment:

```bash
python -m bmodel_tools /models/Qwen2.5-1.5B-Instruct \
  --out ./out/qwen2.5-1.5b_w4bf16_bm1684x \
  --ctx 2048 --chunk 2048 --workers 1 \
  --reference ./reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel \
  --ds4 /opt/ds4
```

The run writes `model.bmodel`, compact `tokenizer.gguf`, `manifest.json`,
`config/`, `state.json`, and `comparison.json`.  Structural comparison is the
hard gate; numeric comparison is an optional smoke check through an existing
device or upstream runner.  If no such runner exists, the report records
`numeric.status = "skipped"` and never claims numeric parity.

Useful options include `--file` for a GGUF file inside an HF repo, `--revision`,
`--no-resume`, `--require-numeric`, `--validate-nets`, `--keep-intermediates`,
`--numeric-backend {auto,bmrt,sim,none}`, and `--ds4`.  Run
`bmodel-tools --help` for the full list.

## Defaults

| Setting | Default |
|---|---|
| chip | `bm1684x` |
| quantization | `w4bf16` |
| context | `min(max_position_embeddings, 8192)` |
| prefill chunk | `min(2048, ctx)` |
| history KV | on when `ctx > 4096` |
| compile workers | `min(2, cpu_count)`, reduced by the memory budget |
| output directory | `./out/<slug>_<quant>_<chip>/` |
| validation | off |
| resume | on |

`chunk` is never silently raised to `ctx`; contradictory explicit values fail
with a clear diagnostic.  The pinned acceptance run uses `workers=1`.

## Conversion pipeline

1. Resolve source/policy, then probe Python 3.10, `tpu_mlir==1.31`, and
   `model_deploy.py`/`model_tool`/`tpuc-opt`.
2. Inspect the reference with `model_tool --info`/`--print` and choose the
   `lm_head` mode, dynamic/layer-group flags, and address modes from evidence.
3. Synthesize the compact tokenizer GGUF and copy `config/`.
4. Generate and compile `embedding`, `embedding_cache`, `lm_head` once.
5. For each layer: generate `block_i`/`block_cache_i`, compile at most the
   worker cap, verify both bmodels, update `state.json`, delete the layer npz.
6. Combine deterministically into `model.bmodel.tmp` and rename.
7. Inspect the combined bmodel, write the actual net signatures and source
   hashes into `manifest.json`, run structural comparison, and record the
   optional numeric smoke result.

No all-layer MLIR materialization, no `gen_all_mlir()`, no `compile_all()`, no
whole-model ONNX graph, and no `--gen_test_input` at full context.

## Integration status

M1 integration needs Python 3.10, `tpu_mlir==1.31`, the ~3 GB HF source, and the
1–2 GB reference bmodel.  It is gated by environment variables and skipped
cleanly when a prerequisite is missing:

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_RUN_INTEGRATION=1` | opt in to the full conversion test |
| `BMODEL_TOOLS_SOURCE_DIR` | local HF Qwen2.5-1.5B directory |
| `BMODEL_TOOLS_REFERENCE_BMODEL` | reference bmodel path |
| `BMODEL_TOOLS_NUMERIC_COMMAND` | existing device/simulator runner command template |
| `BMODEL_TOOLS_NUMERIC_BACKEND` | `auto`, `bmrt`, `sim`, or `none` |
| `BMODEL_TOOLS_KEEP_INTERMEDIATES=1` | keep MLIR/npz/logs |
| `BMODEL_TOOLS_DS4` | ds4 binary for the compact-GGUF inspect check |
| `HF_HOME` | Hugging Face cache |

The numeric smoke path intentionally uses an existing runner (through
`BMODEL_TOOLS_NUMERIC_COMMAND`) and never implements a home-grown bmodel
session.  See `docs/ENVIRONMENT.md` for the exact recorded integration outcome.

## Development

```bash
cd bmodel-tools
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

The host suite is network-free and device-free.  Compiler tests use fake
`tpu_mlir` modules and mocked subprocesses; integration tests skip unless their
environment variables are present.

Make targets: `install`, `install-dev`, `install-tpu`, `test`, `lint`, `info`,
`convert`, `reference`, `docker-build`, `clean`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — data flow, compiler adapter, scheduler.
- [Memory policy](docs/MEMORY.md) — chunk vs. ctx, KV, per-layer streaming.
- [Artifacts](docs/ARTIFACTS.md) — output layout, manifest v1, state, compact GGUF.
- [Environment](docs/ENVIRONMENT.md) — host vs. Python 3.10 compiler image.

## M1 non-goals

- No Qwen3.6/Qwen4, MoE, TP/PP, vision, MTP/speculative decoding, or SSD streaming.
- No runtime bmodel execution in ds4; M1 only parses/inspects artifacts.
- No home-grown bmodel execution/session runtime or detailed logits-parity
  harness.  Numeric proof beyond the optional smoke check is M2/hardware work.
- No modifications to `ds4.c`, `tpu/`, or `reference/`.
- No user-authored plan format; the manifest is output only.
- No Hugging Face publication, model redistribution, or final license decision.

A Qwen2 compact GGUF is expected to be rejected by the current ds4 inspect path;
M1 records the exact rejection, emits the `config/` fallback, and proposes a
metadata-only ds4 inspect mode as a separate follow-up.

## License

A final license and redistribution policy for the tool, the manifest, and
generated artifacts is undecided.  Nothing here grants redistribution rights for
model weights.
