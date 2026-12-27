# Environment

There are two deliberately separate Python environments.

## Host environment: `--info` and `--download`

`--info` and `--download` run on a normal host Python (3.11+ is fine).  They do
not import `tpu_mlir` or `bmodel_tools.compiler`, do not require a Sophgo device,
and do not require `torch`.

Install from `bmodel-tools/`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m bmodel_tools --info Qwen/Qwen2.5-1.5B-Instruct
```

Host requirements:

- `huggingface_hub` — `snapshot_download`, `HF_HOME` handling
- `transformers` — HF config parsing and tokenizer fallback
- `numpy` — GGUF/synthetic fixture support
- `gguf` — optional ecosystem dependency; the tool ships a small local reader

The host path must remain installable on Python 3.13.  `tpu_mlir` is not part of
this environment and must not be added to `requirements.txt`.

## Compiler environment: `--convert`

Conversion requires exactly Python 3.10 because `tpu_mlir` declares
`>=3.10,<3.11`.  The documented first-cut environment is:

```text
sophgo/tpuc_dev:latest
```

with `requirements-tpu.txt`:

```text
-r requirements.txt
tpu_mlir==1.31
torch==2.11.0
psutil>=5.9
safetensors>=0.4
flatbuffers>=24.12
six>=1.16
```

`model_deploy.py` imports `flatbuffers`/`six` even though the wheel lists them
only in its optional `all` extra, so a minimal Python 3.10 image must install
them explicitly.

Install the CPU-only torch wheel first so pip does not resolve CUDA packages:

```bash
python3 -m pip install \
  --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python3 -m pip install -r requirements-tpu.txt
```

The Dockerfile follows this order.

`psutil` is installed alongside `tpu_mlir` because the upstream shell helper
imports it.  The tool uses it for available-memory detection and falls back to
`os.sysconf` where it is absent.  `tpu_mlir==1.31` pins `transformers==5.6.2` and
`numpy==1.24.3`; pip resolves those in this environment.

Build the Docker image from `bmodel-tools/`:

```bash
make docker-build
# or
docker build -t bmodel-tools:dev .
```

The image build installs `requirements-tpu.txt` and the local package.  It does
not download models, start a compiler, mount devices, or probe hardware.  Run
conversion explicitly:

```bash
mkdir -p out reference
python -m dfss \
  --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen2.5-1.5b_int4_seq2048_1dev.bmodel
# move the downloaded file to reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel

docker run --rm -it \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "/models/Qwen2.5-1.5B-Instruct:/models/Qwen2.5-1.5B-Instruct:ro" \
  -v "$PWD/reference:/workspace/bmodel-tools/reference:ro" \
  -v "$PWD/out:/workspace/bmodel-tools/out" \
  --device /dev/bm-sophon0:/dev/bm-sophon0 \
  bmodel-tools:dev \
  /models/Qwen2.5-1.5B-Instruct \
  --out ./out/qwen2.5-1.5b_w4bf16_bm1684x \
  --ctx 2048 --chunk 2048 --workers 1 \
  --reference ./reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel
```

Device access (`--device /dev/bm-sophon0`) is needed only for the optional
numeric smoke check.  The structural gate needs no device.

### Non-`tpuc_dev` compatibility notes

The wheel bundles `libc`/`libm`/`libstdc++` and expects its own
`LD_LIBRARY_PATH`.  On a minimal `python:3.10-slim` host (Debian 13 in the M1
attempt), the bundled loader libraries can crash `tpuc-opt`, and a fresh
`model_deploy.py` Python process can fail to find `libexpat`.  The M1 attempt
worked around this at runtime, without changing the wheel:

```bash
export LD_PRELOAD=/lib/x86_64-linux-gnu/libc.so.6
export BMODEL_TOOLS_STRIP_LD_LIBRARY_PATH=1
```

`BMODEL_TOOLS_STRIP_LD_LIBRARY_PATH=1` starts `model_deploy.py` with a clean
loader path; the script re-adds the wheel paths itself.  `LD_PRELOAD` makes the
C++ tools use the system libc.  These are environment workarounds, not
requirements on `sophgo/tpuc_dev:latest`.

## Boundary behavior

Conversion is honest about the boundary:

- Python other than 3.10: exit code 3 naming Python 3.10 and `tpu_mlir==1.31`.
- Python 3.10 without `tpu_mlir`: exit code 3 naming the wheel.
- Missing converter class/method: `CompilerAdapterError`, exit code 3.
- Failed `model_deploy.py`/`model_tool` command: `CompileError`, exit code 7.
- Structural failure or `--require-numeric` without a numeric pass:
  `ComparisonError`, exit code 8.

No `.bmodel` is written for any of these failures, and the previous combined
`model.bmodel` is preserved.

## Integration gating

The full test is gated and skips cleanly:

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_RUN_INTEGRATION=1` | opt in to the full conversion test |
| `BMODEL_TOOLS_SOURCE_DIR` | local HF Qwen2.5-1.5B directory |
| `BMODEL_TOOLS_REFERENCE_BMODEL` | reference bmodel path |
| `BMODEL_TOOLS_NUMERIC_COMMAND` | existing device/simulator runner command template with `{target}`, `{reference}`, `{prompt}` |
| `BMODEL_TOOLS_NUMERIC_BACKEND` | `auto`, `bmrt`, `sim`, or `none` |
| `BMODEL_TOOLS_KEEP_INTERMEDIATES=1` | keep MLIR/npz/logs |
| `BMODEL_TOOLS_DS4` | ds4 binary for the compact-GGUF inspect check |
| `HF_HOME` | Hugging Face cache |

Numeric comparison is an optional smoke check through an existing runner.  M1
never implements a home-grown bmodel execution/session.  When no runner or
device is available, `comparison.json` records `numeric.status = "skipped"` with
the exact missing prerequisite.

## Recorded M1 integration outcome

The M1 apply run used `sophgo/tpuc_dev:latest` (Python 3.10.12) with
`tpu_mlir==1.31` and the CPU-only `torch==2.11.0+cpu`.  The primary source and
`dfss` reference were available, so the gated integration suite ran:

- full conversion, artifacts, and structural comparison: **pass**;
- numeric smoke: **skipped** (no device / existing runner), parity not claimed;
- ds4 compact-GGUF inspect: **rejected** with
  `ds4: required metadata key is missing: deepseek4.block_count`, config
  fallback emitted;
- resume: completed nets skipped, same combined size and net inventory.

Exact hashes, net inventory, memory delta, and commands are in
`openspec/changes/add-bmodel-first-target/integration-report.md`.  The
`--require-numeric` gate exits 8 when numeric proof is required but unavailable.

## Constrained environments

If Python 3.10, Docker network access, `tpu_mlir`, the ~3 GB source model, or the
1–2 GB reference bmodel is unavailable, the unit suite still covers the adapter,
recipe, scheduler, state, tokenizer, manifest, and comparison paths with fakes.
The integration test skips with the missing prerequisite recorded.  A missing
integration run must never be replaced by a fake bmodel or a numeric-parity
claim.

## Development

```bash
cd bmodel-tools
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m pytest
```

`requirements-dev.txt` adds `pytest`, `pytest-cov`, `ruff`, `black`, and `mypy`.
The host suite is network-free and device-free: compiler tests use fake
`tpu_mlir` modules and mocked subprocesses.

Make targets: `install`, `install-dev`, `install-tpu`, `test`, `lint`, `info`,
`convert`, `reference`, `docker-build`, `clean`.
