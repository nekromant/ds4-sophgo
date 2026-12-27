# Environment

There are two deliberately separate Python environments.

## Host environment: `--info` and `--download`

`--info` and `--download` run on a normal host Python (3.11+ is fine).  They do
not import `tpu_mlir`, do not require a Sophgo device, and do not require
`torch`.

Install from `bmodel-tools/`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m bmodel_tools --info Qwen/Qwen2.5-1.5B-Instruct
```

Host requirements:

- `huggingface_hub` — `snapshot_download`, `HF_HOME` handling
- `transformers` — HF config parsing when available
- `numpy` — GGUF/synthetic fixture support
- `gguf` — optional ecosystem dependency; the tool ships a small local reader

The host path must remain installable on Python 3.13.  `tpu_mlir` is not part of
this environment and must not be added to `requirements.txt`.

## Compiler environment: `--convert`

Conversion requires exactly Python 3.10 because `tpu_mlir` declares
`>=3.10,<3.11`.  The first-cut environment is:

```text
sophgo/tpuc_dev:latest
```

with `requirements-tpu.txt`:

```text
-r requirements.txt
tpu_mlir==1.31
torch==2.11.0
psutil>=5.9
```

`psutil` is installed alongside `tpu_mlir` because the upstream shell helper
imports it.  The tool uses it for available-memory detection and falls back to
`os.sysconf` on a host where it is absent.

Build the Docker image from `bmodel-tools/`:

```bash
make docker-build
# or
docker build -t bmodel-tools:dev .
```

The image build installs `requirements-tpu.txt` and the local package.  It does
not download models, start a compiler, mount devices, or probe hardware.  Run
conversion explicitly, for example:

```bash
docker run --rm -it \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$PWD/out:/workspace/bmodel-tools/out" \
  bmodel-tools:dev --info Qwen/Qwen2.5-1.5B-Instruct
```

## Boundary behavior

M0 conversion is honest about the boundary:

- Python other than 3.10: exit code 3 with a message naming Python 3.10 and
  `tpu_mlir==1.31`.
- Python 3.10 without `tpu_mlir`: exit code 3 with a message naming the
  `tpu_mlir==1.31` wheel and the `sophgo/tpuc_dev:latest` path.
- Ready environment: reaches `CompilerIntegrationPending` and exits 3 with
  “compiler integration lands in M1”.

In all three cases the tool writes no `.bmodel`, no `manifest.json`, and no
output directory.

Do not attempt to install `tpu_mlir` on Python 3.13.  Its metadata rejects the
interpreter; the tool fails fast instead of attempting a doomed install.

## Development

```bash
cd bmodel-tools
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

`requirements-dev.txt` adds `pytest`, `pytest-cov`, `ruff`, `black`, and
`mypy`.  The tests are network-free and device-free: they use synthetic HF
configs, a synthetic GGUF fixture, and an injected `snapshot_download` mock.
They never need a Sophgo device, `tpu_mlir`, or a large model download.

Make targets: `install`, `install-dev`, `install-tpu`, `test`, `lint`, `info`,
`docker-build`, `clean`.
