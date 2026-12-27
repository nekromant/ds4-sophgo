# M1 integration attempt

Date: 2026-12-28 (Europe/Moscow).  This file records the exact environment,
commands, and outcomes.  It is updated as the attempt progresses; a missing
numeric backend or a rejected ds4 inspect is recorded honestly, not replaced by
a fake result.

## Environment

| Item | Result |
|---|---|
| host Python | 3.13.5 (host-only `--info`/`--download` and unit tests) |
| compiler Python | Docker `python:3.10-slim`, Python 3.10.22 |
| compiler wheel | `tpu_mlir==1.31` (PyPI wheel, 293 MB) |
| torch | `torch==2.11.0+cpu` from `https://download.pytorch.org/whl/cpu` (CPU-only wheel; no CUDA packages) |
| Docker | 29.9.1, daemon available |
| free disk | ~111 GB at start of the attempt |
| source | `Qwen/Qwen2.5-1.5B-Instruct`, `model.safetensors` 3,087,467,144 bytes |
| reference | `qwen2.5-1.5b_int4_seq2048_1dev.bmodel`, 1,346,252,708 bytes, `dfss` |
| device | no `/dev/bm-sophon*` visible in the host/container |
| ds4 | repo `./ds4` binary available |

The compiler environment was built from `python:3.10-slim` instead of the
documented `sophgo/tpuc_dev:latest` image because the latter was not present
locally; this is the explicitly allowed equivalent Python 3.10 environment.

## Source hashes

```text
config.json             98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670
generation_config.json  e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6
tokenizer.json          c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
tokenizer_config.json   5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583
model.safetensors       dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee
```

The repository has no `special_tokens_map.json`; synthesis falls back to
`tokenizer_config.json` and handles it cleanly.

## Deviation found before compiling

The actual Qwen2.5-1.5B config has `tie_word_embeddings: true`; the design table
now records that resolved value.  M1 follows the resolved config (tied
embeddings), keeps
the separate `lm_head` net, and records the real flag in the manifest.  This does
not change the net set; it only changes weight accounting/deduplication.

## Compact tokenizer GGUF

Synthesized with the host `--info` environment on the real source:

```text
size                 5,932,711 bytes
n_tensors            0
data_start == size   true
vocab                151,936
merges               151,387
bos/eos/pad ids      151643 / 151645 / 151643
token types          151,643 normal, 14 control, 8 user-defined, 271 unused
chat template        present
qwen2.context_length 2048
```

The compact file contains no tensor payload.  It is metadata/tokenizer input
only.

## ds4 inspect

Inside the compiler container, the automatic ds4 call cannot load because the
host-built ds4 requires `GLIBC_2.38` while the `sophgo/tpuc_dev:latest` system
glibc is older (the tool now strips `LD_LIBRARY_PATH`/`LD_PRELOAD` for ds4 so it
uses the system loader rather than the wheel's bundled libc).  That loader
limitation is recorded verbatim in the manifest/comparison and is distinct from
the expected metadata rejection.

The same final `tokenizer.gguf` was therefore presented to ds4 on the host:

```bash
./ds4 --inspect --tpu -m bmodel-tools/out/m1-full/tokenizer.gguf
```

Result: **rejected**, exit 1.

```text
ds4: required metadata key is missing: deepseek4.block_count
```

This is the expected limitation: `config_validate_model()` dispatches only
`deepseek41`/`glm-dsa`/`glm5-next`/`qwen4exp`/`mistral5`, so `qwen2` falls through
to DeepSeek validation.  The `config/` fallback is present; the metadata-only
ds4 inspect mode is recorded in `follow-ups.md`.  `ds4.c`, `tpu/`, and
`reference/` were not modified.  No ds4 runtime weight support is claimed.

## Compiler/API verification

`compiler.runtime.probe()` against the actual wheel:

```text
python        3.10
tpu_mlir      v1.31-20261130 (pymlir version; tpu_mlir has no __version__)
model_deploy  .../tpu_mlir/python/tools/model_deploy.py
model_tool    .../tpu_mlir/bin/model_tool
tpuc-opt      .../tpu_mlir/bin/tpuc-opt
modules       llm.LlmConverter, llm.LlmLoad, llm.ModelHandle
```

The probe prefers the real tools under `TPUC_ROOT` over the thin
`/usr/local/bin` console-script wrappers, which re-execute Python with the
wheel's bundled libraries.  The required converter methods
(`gen_embedding_lmhead_mlir`, `gen_block_mlir`, `gen_config`, `load_pretrained`)
and `LlmLoad.read`/`is_exist` are present.

The actual wheel also needs `flatbuffers` and `six` for `model_deploy.py` even
though they are only in the wheel's optional ``all`` extra; `requirements-tpu.txt`
now lists them explicitly.

## Pre-full smoke (real adapter, no all-layer materialization)

With the real source and the `sophgo/tpuc_dev:latest` image:

```text
embedding             input_ids [1,2048] int32      -> embedding [1,2048,1536] bfloat16
embedding_cache       input_ids [1,1] int32         -> embedding_cache [1,1,1536] bfloat16
lm_head               hidden_states [1,1536] bf16   -> token_id [1,1] int32
block_0               input_states [1,2048,1536] bf16, position_ids [1,2048] int32,
                      attention_mask [1,1,2048,2048] bf16
                      -> output_states [1,2048,1536] bf16,
                         k_cache [1,2048,2,128] bf16, v_cache [1,2048,2,128] bf16
block_cache_0         input_states [1,1,1536] bf16, position_ids [1,1] int32,
                      attention_mask [1,1,1,2049] bf16,
                      history_k/v [1,2048,2,128] bf16
                      -> output_states [1,1,1536] bf16,
                         k_cache/v_cache [1,1,2,128] bf16
```

This confirmed the compiler-accurate output names are `embedding`,
`embedding_cache`, `token_id`, `k_cache`, and `v_cache`, and the mask dtype is
bfloat16.  The planner and structural comparison were updated to use these
names, with aliases accepted for older reference spellings
(`key_cache`/`value_cache`, `token_ids`).

A five-net combine smoke (`embedding`, `embedding_cache`, `lm_head`, `block_0`,
`block_cache_0`) produced a 500,428,800-byte combined bmodel and
`model_tool --info`/`--print` parsed all five nets.

The `python:3.10-slim` attempt exposed two host-loader incompatibilities
(bundled libc segfaulting `tpuc-opt`, and `LD_LIBRARY_PATH` breaking a fresh
`model_deploy.py` Python); the documented `sophgo/tpuc_dev:latest` image did not
need the workarounds.

## Reference inspection

`model_tool --info`/`--print` on the primary reference:

```text
nets                  61
device mem size       1,524,696,744 bytes
weight mem size       1,341,124,608 bytes
lm_head               full logits [1,151936] float32
heads                 greedy_head (dynamic), penalty_sample_head
prefill blocks        block_0..block_27, all static
cache blocks          block_cache_0..block_cache_27, addr mode 1 (io_alone)
block_kv              none (history KV off)
```

Evidence-based switch: the primary reference uses the **legacy full-logits
`lm_head` plus greedy/sample heads**, so the target switches to
`lm_head_mode=legacy_full_logits` (not a silent fallback).  Prefill blocks are
static, so `--dynamic` is not added to `block_i`; `block_cache_i` keeps
`--addr_mode io_alone`; `--disable_layer_group` stays off.  The reference's
`addr_mode` is encoded as `0`/`1`; the parser normalizes those to
`basic`/`io_alone`.

Reference tensor names differ from the target's compiler-generated names
(`out.1`, `hidden_states_Add`, `past_k_Add`, `past_v_Reshape`, `21_f32`), so the
structural compare was changed to compare inputs/outputs **by position** and
validate shape/dtype per role, reporting name differences as warnings.  Exact
names are not a cross-version contract.

## Full conversion

Final reference-driven run, `--ctx 2048 --chunk 2048 --workers 1`:

```text
artifact            bytes        sha256
model.bmodel        1,221,984,256 2f5c55d0834e4bfe9156b46c2c2bca2ce4d6dcb7724c31efc6d7cad941a68e75
tokenizer.gguf          5,932,705 15849fef15dd4ee2d49b2a5e32782210d8c123666d377500bab246c4699ab6c1
manifest.json             192,797 507b394c914693ba82250321a1d33f09ccd181d4a46363e1a13e4c66a921ed3e
comparison.json            13,398 33f37048524423872150c42c5a40eae607ddc9e8cf545ee78cc481190c8265c6
state.json                 54,014 ca85fac1adad3dbf8eb16d8c8a7d9d435bbef1d0fe808ef27c00de68cbf6f019
```

Artifact root: `bmodel-tools/out/m1-full/` (gitignored).  `config/` contains
`config.json`, `generation_config.json`, `tokenizer.json`, and
`tokenizer_config.json`.  The combined bmodel contains **61 nets**:
1 `embedding`, 1 `embedding_cache`, 1 `lm_head`, 2 sample/greedy heads, 28
`block_{i}`, and 28 `block_cache_{i}`, with no `block_kv`.

The per-net bmodel sum is 3,276,746,752 bytes; combined is 1,221,984,256 bytes
(ratio 0.373) because the tied embedding and lm_head weights are deduplicated by
`model_tool --combine`.  The manifest records
`compile.bmodel_size_consistent = true`.

## Structural comparison

**PASS.**

```text
status                 pass
issues                 []
target lm_head mode    legacy_full_logits
reference lm_head mode legacy_full_logits
roles                  prefill_embedding=1, decode_embedding=1, lm_head=1,
                       sample_head=2, prefill_block=28, decode_block=28
target device memory   1,418,654,536 bytes
reference device mem   1,524,696,744 bytes
delta                  6.95% (warning, below the 10% fail threshold)
```

All per-role inputs/outputs match by position for batch, sequence, hidden, KV
heads, head dimension, and KV capacity; both use the `ctx + 1 = 2049` decode mask.
Tensor-name differences between upstream versions are recorded as warnings and
do not fail the gate.

Recipe evidence recorded in `manifest.compile`:

```text
lm_head_mode           legacy_full_logits  (selected from the reference)
dynamic                false               (reference prefill blocks are static)
disable_layer_group    false               (no evidence; upstream default)
addr_mode              common=basic, cache=io_alone, head=basic
high_precision         true                (pinned upstream flag set)
flags                  ["--high_precision"]
```

## Resume

Second and later runs skipped all 29 resumable units (`3 top nets + 28 layers`)
with `0` layer generations and `0` deploy tasks.  The combined artifact stayed
byte-size identical (1,221,984,256 bytes).  Its SHA-256 changes between runs
because the bmodel embeds a creation timestamp; the net inventory, per-net
bmodels, state hashes, and structural result were unchanged.  `--no-resume` is
covered by a unit test that rebuilds every layer.

## Opt-in hard gate

A run with `--require-numeric` exited **8** with the structural pass preserved
and no numeric result, confirming that the opt-in gate turns a skipped numeric
smoke check into a conversion failure.

## Numeric smoke

`numeric.status = "skipped"`.

```text
backend  auto
reason   no existing upstream simulator/model_runner.py path is available;
         set BMODEL_TOOLS_NUMERIC_COMMAND to a runner command that accepts
         {target}, {reference}, and {prompt}
```

No `/dev/bm-sophon*` device is visible and no existing upstream `model_runner.py`
path was available.  Numeric parity is **not** claimed.  The optional smoke path
was unit-tested with a fake existing runner (JSON report -> `pass`, free-form
output -> `error`, no runner -> `skipped`).

## Resume

Pending: a second run will be used to confirm completed layers are skipped and
the combined artifact hash is unchanged.

## Gated integration suite

Command (inside `sophgo/tpuc_dev:latest`):

```bash
BMODEL_TOOLS_RUN_INTEGRATION=1 \
BMODEL_TOOLS_SOURCE_DIR=/models/qwen2.5-1.5b \
BMODEL_TOOLS_REFERENCE_BMODEL=/models/reference/qwen2.5-1.5b_int4_seq2048_1dev.bmodel \
BMODEL_TOOLS_DS4=/workspace/ds4 \
python3 -m pytest -q tests/test_integration_m1.py -rs
```

Result: **3 passed** (probe/dry-run, full conversion + structural gate + resume,
ds4 log capture).  No integration test was skipped.

Host suite in the same tree (no device/compiler): `167 passed, 3 skipped`.  The
same suite under Python 3.10 with the compiler installed: `166 passed, 4 skipped`
(the missing-environment test is skipped because the environment is ready).

`openspec validate add-bmodel-first-target --strict`: **valid**.

## Files changed

Only `bmodel-tools/` and the `openspec/changes/add-bmodel-first-target/` change
directory were modified.  `ds4.c`, `ds4*.c`, `tpu/`, `reference/`, the root
`Makefile`, and existing specs are untouched.  The generated `bmodel-tools/out/`
tree is gitignored.
