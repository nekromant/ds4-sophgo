# M2 integration report: `add-bmodel-qwen36-moe`

This report records the real M2 integration attempt on the pinned Qwen3.6-35B-A3B
hybrid MoE target.  It is written after the mock/unit implementation, the real
upstream converter probe, the compact-tokenizer synthesis, and the `ds4`
metadata inspect.  Numeric parity is never claimed; every skipped stage names the
measured prerequisite.

## Environment

| Item | Value |
|---|---|
| Host | Linux, 24 CPUs, ~30 GiB RAM at start, `rpool/ROOT/pve-1` 1.5 TB (free space recorded per stage) |
| Compiler container | `bmodel-tpuc` (`sophgo/tpuc_dev:latest` + `requirements-tpu.txt`) |
| Free disk at 8K start | 61.85 GiB (source complete, 22.77 GB on the same filesystem) |
| Python (compiler) | 3.10.12 |
| `tpu_mlir` | `v1.31-20261130` |
| `torch` | 2.11.0+cpu |
| `pytest` | 8.3.5 |
| Host Python | 3.13.5 (`.venv`) for `--info`/`--download` and unit tests |
| `tpuc-opt` | `/usr/local/bin/tpuc-opt` wrapper (initializes the simulated NPU) |
| Mounts | `/workspace` = repo, `/models` = `/tmp/opencode` |
| `HF_HOME` | default `~/.cache/huggingface` |

Host unit suite: `255 passed, 11 skipped` (all skips are integration gates).
Python 3.10 container suite: `254 passed, 12 skipped`.
`openspec validate --all --strict`: 5 passed, 0 failed.

## Source identity

Primary exact-finetune source (GPTQ-Int4), no substitution:

| Field | Value |
|---|---|
| Repo | `Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4` |
| Revision | `36eb5a0326e6f198ad04d8ce4dc53040e861fe83` |
| Files | 17; 6 safetensors shards |
| Total bytes | 22,765,455,909 (~22.7 GB) |
| Quantization | `gptq`, bits 4, group 128, symmetric true, `checkpoint_format=gptq`, `pack_dtype=int32` |
| Dynamic patterns | `-:.*attn.*`, `-:.*mlp\.gate$`, `-:.*mtp.*`, `-:.*shared_expert.*`, `-:.*visual.*`, `lm_head`, `model.language_model.embed_tokens` |
| Config model type | top-level `qwen3_5_moe`; nested text `qwen3_5_moe_text` |
| MTP declared | `mtp_num_hidden_layers=1` |
| MTP weights present | **false**: `model.safetensors.index.json` contains no `mtp.*` keys |

The BF16 source, AutoRound fallback, and GGUF Q4_K_M fallback were not selected;
the GPTQ source is the exact finetune and its metadata was accepted by the
pinned converter.  No base model or BF16 checkpoint was substituted.

The six shards were assembled into a local HF directory and SHA-256 verified:

| Shard | Bytes | SHA-256 |
|---|---|---|
| `model-00001-of-00006.safetensors` | 4,291,974,936 | `5ab94458b7a7e063140fa70b32a198bde8c5bdef2e7f531330dbb3bb090624a1` |
| `model-00002-of-00006.safetensors` | 4,297,721,744 | `6e590415f26aa68063063aceacf36e61c165952b65bd181a9e71beed026a08b3` |
| `model-00003-of-00006.safetensors` | 4,299,157,440 | `20401755b2344699ed8e876e958a6f76f1467c1bce55cf966f92d85f5a3d495b` |
| `model-00004-of-00006.safetensors` | 4,299,149,176 | `573ca8522753e51d685b379a4dc50598974b5fa3c96a8e69af1a6e8862e0e062` |
| `model-00005-of-00006.safetensors` | 4,299,142,712 | `97180ffcbb77f425744ee4ff1cc1bf21646f6b570f5662f3cc1cb5056ae88ea3` |
| `model-00006-of-00006.safetensors` | 1,243,499,560 | `c51aeb8a357d8ce2eb2d79865aa681306152d02684663bfdcd3d03c100179661` |

`_source_provenance()` re-hashes these files into the stage manifest; the
manifest records the paths and hashes actually read.

One environment pitfall was found and recorded: the pip-only M1 image exposed
the raw `tpu_mlir/bin/tpuc-opt` on `PATH`; shape inference then segfaulted even
for a trivial MLIR.  The documented `sophgo/tpuc_dev:latest` image provides the
`/usr/local/bin/tpuc-opt` wrapper (with `--init`/`--deinit`), and the same block
MLIR shape-infers successfully there.  Generation/compile was therefore run in
`bmodel-tpuc`, not the raw-binary image.

## Real converter probe (adapter path)

`ConverterAdapter.initialize()` on the GPTQ source (no weight generation):

```text
converter   llm.Qwen3_5Converter.Qwen3_5Converter
num_core    4
layer_types 40
quantize    w4bf16  group 128  symmetric True
use_small_mask True
bmodel_dir  ..._36eb5a..._w4bf16_seq8192_cv84x6_4core_history_llm_only_dynamic
config/     chat_template.jinja config.json generation_config.json processor_config.json
            quant_log.csv quantize_config.json tokenizer.json tokenizer_config.json
```

`gen_config` succeeded and copied the source metadata (no weight shards).
This confirms source-driven group 128/symmetry, `llm_only=True`,
`use_history_kv`, `dynamic`, `chunk_length=0`, and `mtp=False` reach the
upstream converter.

## Compact tokenizer GGUF and ds4

Synthesized from the real GPTQ HF directory:

| Field | Value |
|---|---|
| Path | `tokenizer.gguf` (in the stage output) |
| Size | 10,943,779 bytes |
| Architecture | `general.architecture=qwen35moe` |
| Vocabulary | 248,320 tokens, 247,587 merges |
| Chat template | present (read from `chat_template.jinja`) |
| Tensors | `n_tensors=0` (metadata only, no payload) |
| MoE metadata | `expert_count=256`, `expert_used_count=8`, expert/shared FF 512 |
| Linear metadata | `ssm.group_count=16`, `ssm.time_step_rank=32`, `ssm.state_size=128`, `ssm.conv_kernel=4` |
| MTP metadata | `nextn_predict_layers=1` |

`ds4 --inspect --tpu -m tokenizer.gguf` (host binary):

```text
ds4: required metadata key is missing: deepseek4.block_count
exit code 1
```

Recorded as the known metadata-only limitation; `ds4_metadata_mode_required=true`
is set by the tool and `config/` (including `quantize_config.json` and
`chat_template.jinja`) remains the fallback.  No ds4 runtime weight support is
claimed.  `ds4.c`, `tpu/`, and `reference/` were not modified.

## Reference and structural comparison

No public Qwen3.6 bmodel was available in this environment.  The public
`cv84x6` 35B references are base-model builds at 2048/131072 contexts; there is
no 256K or bm1684x 35B reference.  Structural comparison is therefore recorded
as `skipped` with the missing prerequisite, and no reference was invented.
When a reference is supplied, the gate compares architecture parity and records
`capacity_checked=false` for a different context (unit-tested).

## Numeric and token smoke

No Sophgo device/simulator is visible and no `BMODEL_TOOLS_NUMERIC_COMMAND`
runner was provided, so token smoke and KLD are `skipped`.  The top-k `lm_head`
exposes no logits, so KLD is recorded as `skipped` with reason
`top-k lm_head exposes no logits`.  No numeric parity or KLD is claimed.

## One-layer real-source smoke

Run in `bmodel-tpuc` (`sophgo/tpuc_dev:latest`) with the assembled GPTQ source
(shards 1 and 2, SHA-256 verified) at `ctx=8192`, `chunk=2048`, `cv84x6` 4-core:

```text
generate block_3 full attention mlir ...
  smoke layer 3: generated ['block_3', 'block_kv_3', 'block_cache_3']
  block_3: ok in 4.9s
  block_kv_3: ok in 3.9s
  block_cache_3: ok in 6.6s
generate block_0 linear attention mlir ...
  smoke layer 0: generated ['block_0', 'block_cache_0']
  block_0: ok in 39.2s
  block_cache_0: ok in 38.2s
SMOKE_OK
```

Observed `model_tool --info/--print` signatures:

```text
block_3        inputs  input_states [1,2048,2048], position_ids [3,2048]
               outputs output_states, k_cache [1,2048,2,256], v_cache
block_kv_3     inputs  input_states, position_ids [3,2048],
                       history_k [1,8192,2,256], history_v
               outputs output_states, k_cache [1,2048,2,256], v_cache
block_cache_3  inputs  input_states [1,1,2048], position_ids [3,1],
                       attention_mask [1,1,1,8193],
                       history_k [1,8192,2,256], history_v
               outputs output_states, k_cache [1,1,2,256], v_cache
block_0        inputs  input_states [1,2048,2048], recurrent_states [1,32,128,128],
                       conv_states [1,8192,4]
               outputs output_states, conv_state [1,8192,4]
block_cache_0  inputs  input_states [1,1,2048], conv_state [1,8192,4],
                       recurrent_state [1,32,128,128]
               outputs output_states, conv_state [1,8192,4]
```

The linear layer has no `block_kv`, no position/mask/KV tensors; the linear
cache task carries `--same_addr 0:0,1:1`.  Only the two chosen layers were
materialized; no all-layer call was made.

## Integrated combine strategy

The normal converter path now owns the strategy; the recovery scripts are no
longer required in the success path.

- `--combine-mode auto|stock|tree` (default `auto`, conversion-only; the public
  CLI remains three modes).
- `auto` estimates the final size from the top + layer bmodels and compares
  `2.2x` that size with 75% of available host RAM; it chooses `tree` when the
  stock path would exceed the budget or free disk is below three times the
  estimate.  `stock` and `tree` force a path.
- `tree` builds/reuses the file-backed allocator shim under `<out>/native` with
  `native/build.sh` (`g++` required), folds distinct inputs in a balanced tree,
  preserves inputs by hard link until the final artifact is inspected, and writes
  atomically.
- A stock OOM is retried with `tree`/shim from preserved inputs.  A missing shim
  or a failed tree falls back to stock with a recorded warning; no success is
  faked.
- `manifest.json` compile metadata now records `combine_mode`,
  `combine_strategy` (requested/resolved/estimate/RAM/disk/reason),
  `shim_used`, `combine_peak_rss_bytes`, and the combine summary.

Reproduce the 8K stage from a fresh source with one command:

```bash
BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1 \
python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --out ./out/qwen36-8k --ctx 8192 --chunk 2048 --combine-mode auto
```

The source-deletion opt-in frees the source before the final combine; without it
the tree's preserved inputs + one level + final output can exceed the remaining
disk (the converter now refuses that combination with a measured message).

The existing accepted 8K artifact was produced by the recovery tree; its
manifest records the same strategy fields.

### Integrated-path verification without recompiling

The new library tree/shim path was exercised on a representative real subset
extracted from the verified 8K `model.bmodel`:
`top` (embedding, embedding_cache, lm_head), `layer_0`, and `layer_3` were
recombined by `bmodel_tools.combine.combine_tree` under the built shim.

```text
output   3,009,490,944 bytes
nets     8 (embedding, embedding_cache, lm_head, block_0, block_cache_0,
            block_3, block_kv_3, block_cache_3)
shim     true
peak RSS 4,057,214,976 bytes
elapsed  146.259 s
```

`model_tool --info`/`--print` confirmed the expected signatures: `block_0`
has no `block_kv_3`-style cache (and no `block_kv_0`), `block_3`/`block_kv_3`/
`block_cache_3` carry the full-attention MRoPE/history/mask shapes.  No layer
was recompiled; extraction was from the accepted artifact.  Evidence:
`evidence/combine-subset.json`.

## Staged matrix

### Per-layer and two-level combine (task 5.11)

The real one-layer smoke combined the per-net bmodels on the installed wheel:

| Layer | Nets | Per-net sum | Combined | Ratio |
|---|---|---|---|---|
| 3 (full) | block_3, block_kv_3, block_cache_3 | 1,463,865,344 | 488,128,512 | 0.333 |
| 0 (linear) | block_0, block_cache_0 | 999,550,976 | 499,859,456 | 0.500 |

`model_tool --combine` accepts distinct per-net inputs and deduplicates the
shared layer weights.  A single-input or duplicate-net combine crashes with
`SIGFPE`; distinct combined inputs work.  The adapter runs an acceptance probe
(combined `top.bmodel` + a distinct per-net block) before deleting any per-net
bmodel.

The final fold is **memory-bound**: upstream `ModelGen` takes a `uint32_t`
reserve size and does `binary_.reserve(reserved_size)`, so a ~20 GiB output
cannot be preallocated (the value wraps at 4 GiB), and geometric vector growth
holds old+new buffers.  On this host the stock fold was OOM-killed at an 7.92 GB
accumulator (exit -9).  The recovery path is:

- `native/file_backed_malloc.cpp`: an `LD_PRELOAD` shim that places large
  allocations in an unlinked sparse file (`MAP_SHARED`), so pages are evictable
  and not anonymous RAM;
- `scripts/combine_tree.py`: a balanced-tree fold over the existing
  `layer_*.bmodel` files plus the existing accumulator, with every combine under
  the shim.  It hard-links the inputs for preservation before consuming the
  working copies;
- `scripts/finalize_stage.py`: inspects the final bmodel and writes the normal
  manifest/comparison/state/matrix without compiling.

Measured on the recovery: a 7.92 GB accumulator + a 0.5 GB layer combined into
8.42 GB in 299 s with a peak RSS of 11.6 GB (the stock tool was OOM-killed at the
same point).  The final recovery used 28 combines (27 tree merges + the final
accumulator merge) and 2,208 s of combine time, with an observed ~10.2 GB RSS.

### Measured stage preflight at 8K

```text
free_disk_bytes        66,418,000,000  (~61.85 GiB)
artifact_bytes         22,355,987,302  (~20.8 GiB)
required_disk_bytes    45,418,819,250  (two-level, 42.3 GiB)
one_shot_disk_bytes    90,130,793,854  (83.9 GiB)
host_available_bytes   12,832,874,496
host_required_bytes       706,844,646
device (cv84x6)        19,616,480,256 required / 34,359,738,368 budget -> ok
weights                18.05 GiB
```

The 8K stage started.  All 40 layers were generated, compiled, and per-layer
combined.  The stock incremental fold was OOM-killed at 7.92 GB, so the existing
per-layer artifacts and accumulator were combined with the file-backed shim and
a balanced tree instead.  The source was hashed and deleted after layer
compilation (`BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1`) to free the final-fold
disk; the six verified shard hashes are recorded above and in the manifest.

| Stage | Status | Measured reason / artifact |
|---|---|---|
| one-layer smoke | **pass** | 5 nets compiled; block_kv only on full layer 3; linear cache same_addr; per-layer combine dedup 0.333/0.500 |
| 8192 | **complete** | 93 nets inspected; 21,653,549,056 bytes; SHA-256 `sha256:67bb0428aad5bb430680c2859d013fe7ef1df7a58ba503bf3f8439a5fd7a6d38`; final combine: balanced tree + file-backed allocator; plan self-check pass |
| 32768 | **not_attempted** | 8K final combine required recovery and the source was deleted after hashing; remaining disk could not hold a second stage |
| 262144 | **not_attempted** | previous stage; preflight measured 24.82 GB device requirement vs 32 GiB budget (ok) but the full stage was not started |

Final artifact evidence: `evidence/manifest-8k.json`,
`evidence/comparison-8k.json`, `evidence/state-8k.json`,
`evidence/matrix-8k.json`, `evidence/combine-summary.json`,
`evidence/plan-self-check.json`, and `evidence/model_tool_info.txt`.

Verification of the final artifact:

- `model_tool --info`/`--print`: 93 nets; 40 `block`, 40 `block_cache`, exactly
  10 `block_kv` at layers 3,7,11,15,19,23,27,31,35,39; no `block_kv` on any
  linear layer.
- Shapes match the planned hybrid signatures (MRoPE `position_ids`, small mask,
  `ctx+1` decode mask, linear conv/recurrent state).
- `plan_self_check`: pass (93 nets, names/shapes/dtypes; `bfloat16`/`bf16` and
  conv/recurrent state naming aliases normalized).
- Independent `sha256sum`: `67bb0428aad5bb430680c2859d013fe7ef1df7a58ba503bf3f8439a5fd7a6d38`;
  size 21,653,549,056 bytes.
- Structural comparison against an external reference: `skipped` (no reference
  available; `capacity_checked=false`, `reference_scope="none"`).
- Numeric/token smoke: `skipped` (no device/simulator or numeric command);
  KLD `skipped` (`top-k lm_head exposes no logits`).

### Resume and idempotence

A deliberate restart at layer 16 exercised the resume path for real: the
resumed run logged `top nets: all complete; skipping` and `layer 0..16:
complete; skipping` (18 skip lines, kept in `evidence/resume-skipped.log`), then
continued at layer 17.  The final-combine recovery was rerun after the fold; the
finalization step was run twice and recomputed the same size, SHA-256, and 93-net
inventory (`evidence/plan-self-check.json`), so no layer was recompiled and the
final artifact is stable.  The creation timestamp inside the bmodel metadata is
not part of the content hash.

## Acceptance

- 8K: **complete**.  93 inspected nets, 21.65 GB final bmodel, SHA-256 recorded;
  the final artifact exists and was independently hashed.  Disk and RAM were the
  measured constraints; the recovery combine is documented and reproducible.
- 32K: `not_attempted` with the measured source/disk reason (allowed by 8.13).
- 256K: `not_attempted`; preflight measured a 24.82 GB device requirement against
  the 32 GiB budget, but the full stage was not started (allowed by 8.13).
- Structural: `skipped` (no external reference); numeric/KLD: `skipped` (no
  device/runner; top-k head has no logits).  No parity is claimed.
- Mock coverage: the host and Python 3.10 suites cover the hybrid config, the
  93-net plan, linear/full shapes, small mask/MRoPE, `ctx+1` decode mask,
  adapter selection/per-layer calls, deploy argv/`same_addr`, group/symmetry,
  stage ordering/budget gates, per-layer combine, two-level incremental
  combine/fallback, the tree-combine helper, per-layer cleanup, resume, compact
  Qwen3.6 GGUF, and architecture-scoped comparison.

## Deviations and follow-ups

- The GPTQ source omits the MTP head (`weights_present=false`) even though the
  config declares one MTP layer; MTP remains declared/deferred.
- The integration host is constrained on both axes: the 22.7 GB source plus the
  layer bmodels determine the compile-phase disk, and `model_tool --combine`
  determines the RAM needed for the final fold.  A stage that does not fit is
  recorded `not_attempted`/`failed` with the measured reason.
- `black --check` reports pre-existing formatting drift in M1 files under this
  `black` version; the new code passes `ruff check` and the test suite.
- **Final-combine memory is the M2 blocker.** `model_tool --combine` holds the
  accumulator, the next input, and the output in host memory; it was OOM-killed
  (exit -9) at a 7.92 GB accumulator on a ~30 GiB host with no swap.  A ~20 GiB
  final bmodel needs a low-memory/streaming combine or a host with substantially
  more RAM.  This is the primary M3 follow-up.
- The source was deleted after hashing by explicit opt-in
  (`BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1`) to make the fold fit the disk;
  the six shard hashes are recorded above.  Re-running a stage then needs a
  re-download.
- Other follow-ups for M3: MTP with history KV (upstream limitation), a ds4
  metadata-only inspect mode, a logits path for KLD, and a bm1684x 35B
  feasibility study.
