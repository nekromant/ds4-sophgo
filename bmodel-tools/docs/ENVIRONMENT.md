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

- `huggingface_hub` — `snapshot_download`, `HF_HOME` handling, and optional
  publication (`bmodel-publish --upload` / `bmodel-fetch`); not needed for the
  local dry-run/staging or `--from-dir` path
- `transformers` — HF config parsing and tokenizer fallback
- `numpy` — GGUF/synthetic fixture support
- `gguf` — optional ecosystem dependency; the tool ships a small local reader

The distribution scripts use the same host environment. `huggingface_hub` is
optional for publication only: `bmodel-publish` defaults to local dry-run and
does not import or call it, and `bmodel-fetch --from-dir` is fully offline. No
compiler, `tpu_mlir`, device, source weights, or token is needed for staging and
local verification. An actual `--upload` needs an HF token and written license
approval; M4 did not upload anything.

The host path must remain installable on Python 3.13.  `tpu_mlir` is not part of
this environment and must not be added to `requirements.txt`.

## Qwen4 environment and disk (M3)

Host `--info`/`--download` parse Qwen4 HF configs and `qwen4exp` GGUF metadata.
The public GGUF path reads only key/value metadata; it never downloads or hashes
the 40,960,917,504-byte table payload as a side effect.  Host tests are
network-free and device-free.

Qwen4 conversion still requires Python 3.10 + `tpu_mlir==1.31`.  Source/disk
sizes:

| Path | Source | Peak before combine |
|---|---:|---:|
| HF Swift BF16 | 113.6 GB (33 shards) | measured ~128 GiB required; >=160 GiB recommended |
| Public GGUF `Q4_K-Routed-BF16.gguf` | 61.7 GiB incl. table | metadata/tokenizer/table only in M3 |
| Public GGUF without table (identified, not implemented) | ~25.3 GB | `qwen4exp` GGUF weight reader is a follow-up |
| External PLE table | 40,960,917,504 bytes (38.15 GiB) | host/SSD only, never in the bmodel |
| Qwen4 8K bmodel estimate | — | ~20.7 GB device total (table excluded) |

The apply host measured 61.67 GiB free disk and ~12.5 GiB available RAM; the HF
8K preflight requires ~128 GiB and recommends 160 GiB + 32 GiB RAM, so the full
8K stage is recorded `not_attempted` with the measured reason.  The 256K/1M
stages are not claimed in M3.

## Distribution environment (M4)

`bmodel-publish` and `bmodel-fetch` are host-only console scripts. They import
no compiler/device modules; the HF client is imported lazily only for an online
fetch or an explicit upload. `bmodel-publish` validates and stages locally by
default, writes deterministic `distribution.json`/`CHECKSUMS.sha256`, and reads
no token. `bmodel-fetch --from-dir` never calls Hugging Face and verifies a local
snapshot offline.

The unit suite is network-free, token-free, device-free, and does not read a
multi-GB artifact. Distribution tests use tiny synthetic fixtures and injected
fake HF clients. Integration tests for a local fake repo or an operator-gated
real publish are skipped by default. Actual HF credentials, the destination
repo, and written license/redistribution approval remain open operator gates;
M4 performed no upload. See [Distribution](DISTRIBUTION.md).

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

## Qwen3.6 compiler environment (M2)

The M2 route reuses the M1 compiler image (`sophgo/tpuc_dev:latest`, Python
3.10.12) with `tpu_mlir==1.31`, `torch==2.11.0+cpu`, `psutil`, and
`safetensors`.  Host `--info`/`--download` stay on the host Python and never
import the compiler.

Required inputs (environment-gated; each integration test skips with a named
reason when one is missing):

- the exact-finetune pre-quantized source (GPTQ-Int4 preferred) mounted at
  `BMODEL_TOOLS_SOURCE_DIR`;
- an optional public `cv84x6` reference bmodel at
  `BMODEL_TOOLS_REFERENCE_BMODEL` (2048 or 131072 context, base-model build);
- the staged matrix override `BMODEL_TOOLS_STAGE_CTXS`;
- an existing token runner via `BMODEL_TOOLS_NUMERIC_COMMAND` and
  `BMODEL_TOOLS_NUMERIC_TARGET` for token smoke; KLD needs a logits path and is
  otherwise `skipped`;
- the ds4 binary via `BMODEL_TOOLS_DS4` and the compact GGUF via
  `BMODEL_TOOLS_TOKENIZER_GGUF` for the metadata inspect check.

Budget caps: `BMODEL_TOOLS_MIN_FREE_DISK_GB`, `BMODEL_TOOLS_STAGE_TIME_LIMIT_S`,
`BMODEL_TOOLS_MAX_HOST_RSS_GB`.  `BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1`
hashes every source shard into the manifest, then deletes the weight shards after
the last layer is compiled and before the incremental final combine; it trades
resumability for the final-combine disk peak and is never the default.  `BMODEL_TOOLS_TWO_LEVEL_COMBINE=0` falls back to
the one-shot combine when `model_tool --combine` cannot take a combined input.

Docker usage follows M1 (`/models` mounts, `HF_HOME`); the image build performs
no model download, compiler run, or hardware probe.

### Measured M2 environment limits

On the integration host the 22.7 GB GPTQ source left about 69 GiB free.  The
pinned `model_tool --combine` crashed with `SIGFPE` (exit 136) when given an
already-combined bmodel, so the two-level combine is opt-in and an acceptance
probe runs before any per-net bmodel is deleted.  The fallback one-shot combine
needs the per-net `block`/`block_kv`/`block_cache` variants plus the final
artifact (about 84 GiB at 8K, measured by `stage_preflight()`), which did not
fit.  The 8K stage was recorded `failed` before compile and 32K/256K
`not_attempted`; no bmodel or numeric result was fabricated.  See
`openspec/changes/add-bmodel-qwen36-moe/integration-report.md`.

### `tpuc-opt` wrapper requirement

Upstream `save_mlir_module()` runs `tpuc-opt --shape-infer` from `PATH`.  The
`sophgo/tpuc_dev:latest` image provides `/usr/local/bin/tpuc-opt`, a small
wrapper that initializes the simulated NPU (`--init`/`--deinit`) before invoking
the real binary.  Calling the raw
`tpu_mlir/bin/tpuc-opt` directly can segfault during shape inference even for a
trivial module.  Use the documented image (or ensure the wrapper is first on
`PATH`); the M1 pip-only image used in one probe resolved the raw binary and
produced a false `shape-infer failed` for a valid Qwen3.6 block MLIR.

### Final-combine memory (measured)

`model_tool --combine` is not streaming: it holds the accumulator, the next
input, and the output in host memory.  On the ~30 GiB integration host (no swap)
the incremental fold was killed by the kernel with exit code -9 (SIGKILL/OOM)
when the accumulator reached 7.92 GB.  A ~20 GiB final bmodel therefore needs a
low-memory/streaming combine or a host with substantially more RAM; this is the
recorded M2 acceptance blocker.  Disk was sufficient after the per-layer
combine cleanup and `BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1`.

The normal conversion path selects the strategy automatically:

```bash
python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --out ./out/qwen36-8k --ctx 8192 --chunk 2048 --combine-mode auto
```

`auto` chooses `tree` when `2.2 x estimated_final_size` exceeds 75% of
available host RAM (or when stock has already OOM-killed).  The shim is built
under `<out>/native` with `native/build.sh` (`g++` required).  `--combine-mode
stock` and `--combine-mode tree` force a path.

Recovery path (no tpu-mlir rebuild):

```bash
native/build.sh
python scripts/combine_tree.py \
  --model-tool /usr/local/lib/python3.10/dist-packages/tpu_mlir/bin/model_tool \
  --accum out/.../.model.accumN.bmodel --layers-dir out/.../layers \
  --start-layer N+1 --output out/.../model.bmodel \
  --work-dir out/.../tree --preserve-dir out/.../layers-preserved \
  --shim out/native/libfile_backed_malloc.so --tmp-dir out/combine-tmp \
  --threshold 1048576
```

The shim intercepts only large allocations; it is built with `build.sh` and
does not replace or link against the compiler.  Set `FILE_BACKED_MALLOC_DIR` to
a disk with room for the output; the temp files are unlinked immediately.

### Qwen4 mini compiler proof (M3, measured)

The real pinned-wheel lowering was proven in `bmodel-tpu:m1` with a 4-layer
mini Qwen4 HF fixture at `ctx=128`, `chunk=64`, history KV on, workers 1.  The
result is a real 8,290,304-byte `model.bmodel` with 14 nets and a passing plan
self-check.

That image needs a small runtime preparation for `model_deploy.py`/PPL:

```bash
apt-get update
apt-get install -y libexpat1 cmake
pip install flatbuffers pytest
# The image's third_party libc/libm/libstdc++/libgcc_s are older than the host
# system and shadow it under the wheel's LD_LIBRARY_PATH.  Remove them so the
# system libraries are used by model_deploy.py's child processes.
for f in libc.so.6 libm.so.6 libstdc++.so.6 libgcc_s.so.1; do
  rm -f /usr/local/lib/python3.10/site-packages/tpu_mlir/lib/third_party/$f
done
ldconfig
```

The conversion then runs with:

```bash
BMODEL_TOOLS_RUN_INTEGRATION=1 python -m pytest -q \
  tests/test_integration_qwen4.py::test_mini_qwen4_conversion_is_compiler_gated
```

A missing `cmake`/`libexpat`/`flatbuffers` or the older bundled libc is a named
skip; an op/shape lowering failure is a hard failure, not a skip.
