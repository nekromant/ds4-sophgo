# bmodel-tools

`bmodel-tools` is a thin host-side tool for resolving a language model, planning
a Sophgo TPU net set, estimating the memory envelope, and defining the
artifacts that `ds4` will consume.  It treats the upstream `tpu_mlir` wheel as a
compiler dependency: it does not vendor, patch, or fork LLM-TPU.

This is the **M0 scaffold**.  It can inspect and download models, but it does
not compile a real `.bmodel` yet.

## Three modes

The public CLI has exactly three mutually exclusive modes.  A bare source means
`--convert`.

```text
bmodel-tools --info     <source>   # inspect only: no weights, no output dir
bmodel-tools --download <source>   # populate the HF cache with conversion inputs
bmodel-tools [--convert] <source>  # M0: print the plan, then report M1 pending
```

`--info` and `--download` run on host Python (3.11+ is fine) and never import
`tpu_mlir`.  `--convert` requires Python 3.10 and `tpu_mlir==1.31`; on an
unprepared host it fails honestly with an actionable message and exit code 3
instead of producing a fake artifact.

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

Local source:

```bash
.venv/bin/python -m bmodel_tools --info /models/Qwen2.5-1.5B-Instruct
.venv/bin/python -m bmodel_tools --info /models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
```

Download the conversion allow-pattern set without compiling:

```bash
.venv/bin/python -m bmodel_tools --download Qwen/Qwen2.5-1.5B-Instruct \
  --revision main
```

Explicit overrides (the resolved values are printed and validated):

```bash
.venv/bin/python -m bmodel_tools --info /models/qwen \
  --chip bm1684x --quant w4bf16 --ctx 2048 --chunk 2048 --workers 1 \
  --out ./out/qwen-dev
```

Useful options include `--file` for a GGUF file inside an HF repo, `--revision`,
and `--no-resume`.  Run `bmodel-tools --help` for the full list.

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
with a clear diagnostic.

## Development

```bash
cd bmodel-tools
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

The test suite is network-free and device-free.  It uses synthetic HF configs,
a synthetic GGUF fixture, and a mocked `snapshot_download`; it never needs a
Sophgo device, `tpu_mlir`, or a large model download.

Make targets: `install`, `install-dev`, `install-tpu`, `test`, `lint`, `info`,
`docker-build`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — data flow, module boundaries, net roles.
- [Memory policy](docs/MEMORY.md) — chunk vs. ctx, history KV, estimates.
- [Artifacts](docs/ARTIFACTS.md) — output layout, manifest v1, compact GGUF.
- [Environment](docs/ENVIRONMENT.md) — host vs. Python 3.10 compiler image.

## M0 non-goals

- No real bmodel conversion, compiler invocation, quantization calibration, or
  validation.  The conversion path stops at the documented M1 boundary.
- No Qwen3.6 or Qwen4 support, MoE/TP/PP planning, vision, MTP, or SSD streaming.
- No Hugging Face publication, model redistribution, or final license decision.
- No modifications to `ds4.c`, `tpu/`, `reference/`, or the existing specs.
- No user-authored plan format; the manifest is output only.

## License

A final license and redistribution policy for the tool, the manifest, and
generated artifacts is undecided.  Nothing here grants redistribution rights for
model weights.
