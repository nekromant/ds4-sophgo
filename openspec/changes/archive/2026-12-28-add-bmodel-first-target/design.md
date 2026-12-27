## Context

M0 delivered a host-side planner and artifact contract: source resolution, `--info`, `--download`, deterministic policy, net planning, memory estimates, a compact GGUF writer, a manifest v1 writer, and a truthful conversion boundary that never fakes a bmodel. M1 must now produce a real bmodel and prove it against an existing Sophgo reference.

The pinned first target is `Qwen/Qwen2.5-1.5B-Instruct`:

| Field | Value |
|---|---|
| architecture / model type | `Qwen2ForCausalLM` / `qwen2` |
| layers | 28 |
| hidden size | 1536 |
| attention heads | 12 |
| KV heads | 2 |
| head dim | 128 |
| intermediate size | 8960 |
| vocabulary | 151936 |
| max positions | 32768 |
| RoPE theta | 1000000.0 |
| tied embeddings | resolved from the HF config; the actual Qwen2.5-1.5B value is `true` (the separate `lm_head` net is still emitted) |

Target policy: chip `bm1684x`, quantization `w4bf16`, `ctx = 2048`, `chunk = 2048`, history KV off, validation off by default. The reference is `qwen2.5-1.5b_int4_seq2048_1dev.bmodel`, fetched with `dfss` from the URL in `reference/LLM-TPU/models/Qwen2_5/README.md`. If that reference cannot be obtained, the local `qwen2-7b_int4_seq512_1dev.bmodel` with `Qwen/Qwen2-7B-Instruct` is a fallback only; it changes sequence length, dimensions, and memory, so it is never the primary acceptance target.

Upstream `tpu_mlir==1.31` provides the modern LLM path: `llm_convert.py` dispatches `qwen2` to `llm.LlmConverter.LlmConverter`, which uses `llm.LlmLoad.LlmLoad`/`llm.ModelHandle.SafetensorsModelHandle` to read HF safetensors, builds per-net MLIR with `transform.MLIRImporter`, and invokes `model_deploy.py` through a shell command list. Its default behavior is unsafe for this project: `compile_all()` runs all nets through GNU `parallel -j max(cpu_count, 4)`, `gen_all_mlir()` materializes every layer's MLIR/weight npz before compiling, `LlmLoad.read()` upcasts fp16/bf16 to float32, and `--gen_test_input` at full context creates an O(ctx²) mask. The wheel is a compiler dependency, not a fork target.

Constraints:

- Only `bmodel-tools/` and OpenSpec artifacts change. `ds4.c`, `tpu/`, and `reference/` are read-only for this milestone.
- Host `--info`/`--download` remain Python 3.11+ and compiler-free. Conversion remains Python 3.10 plus `tpu_mlir==1.31`.
- No user-authored JSON plan. `manifest.json` and `comparison.json` are outputs.
- The tool must not download weights or probe hardware at image-build time.

## Goals / Non-Goals

**Goals:**

- Convert Qwen2.5-1.5B-Instruct to `bm1684x` `w4bf16` at `ctx = chunk = 2048` with history KV off.
- Produce `model.bmodel`, compact `tokenizer.gguf`, real `manifest.json`, optional `config/`, `state.json`, and `comparison.json`.
- Compile one layer at a time with bounded workers and no whole-model ONNX graph.
- Synthesize a compact HF-tokenizer GGUF that carries vocab, merges, special-token ids, chat template, and Qwen2 shape metadata, with no tensor payloads.
- Prove structural parity with the reference as a hard gate, and run a numeric smoke check only when an existing device or upstream simulator/`model_runner.py` path is available.
- Keep all unit tests network-free and device-free; integration tests skip with an explicit reason when prerequisites are missing.
- Record enough provenance and compile metadata that a later agent can reproduce the bmodel.

**Non-Goals:**

- Qwen3.6/Qwen4, MoE, tensor/pipeline parallelism, vision, MTP/speculative decoding, SSD streaming.
- HF publication, model redistribution, or a final license decision.
- Runtime execution of a bmodel in the current ds4 TPU module. M1 only parses/inspects artifacts and reports what is still missing.
- A home-grown bmodel execution/session runtime or detailed logits-parity harness. Numeric proof beyond an optional smoke check is a follow-up for M2/hardware.
- Any change to `ds4.c`, `tpu/`, or `reference/`.
- A user-authored plan format or a fourth `bmodel-tools` mode.
- Replacing `reference/LLM-TPU` demos or modifying the upstream wheel.

## Decisions

### D1. A thin compiler adapter, not a fork and not a wholesale `llm_convert.py` run

Add a `bmodel_tools.compiler` subpackage. Only this subpackage imports `tpu_mlir` or invokes compiler binaries. `cli.py`, `info.py`, `defaults.py`, `memory.py`, `source.py`, and `manifest.py` stay compiler-free.

Proposed layout:

```text
bmodel-tools/src/bmodel_tools/
  convert.py              # orchestration: plan -> compile -> artifacts -> compare
  compiler/
    __init__.py
    runtime.py            # Python 3.10 + tpu_mlir probe, binary discovery, versions
    adapter.py            # LlmConverter/SafetensorsModelHandle lifecycle
    recipe.py             # Qwen2 net set, shapes, deploy argv, role mapping
    deploy.py             # bounded subprocess runner, per-net logs, exit handling
    inspect.py            # model_tool --print/--info parser -> NetSignature
    state.py              # resume state and artifact hashes
  tokenizer_gguf.py       # HF tokenizer -> compact GGUF (or extend gguf_writer.py)
  compare/
    __init__.py
    structural.py         # normalized net inventory and shape comparison
    numeric.py            # optional device/simulator smoke check, no home-grown session
    report.py             # comparison.json schema and pass/fail gate
```

The adapter uses these upstream surfaces, all lazily imported and pinned to `tpu_mlir==1.31`:

| Upstream surface | Use | Stays upstream |
|---|---|---|
| `llm.LlmConverter.LlmConverter` | Qwen2 dense MLIR/weight generation and model-specific graph code | graph construction, quantization semantics, layer math |
| `llm.LlmLoad.LlmLoad` / `llm.ModelHandle.SafetensorsModelHandle` | safetensors access and HF config/weight mapping | tensor reading and naming |
| `transformers.AutoConfig` | Qwen2 config object passed to the converter | config schema |
| `model_deploy.py` | MLIR -> per-net bmodel | lowering, codegen, quantization |
| `tpuc-opt --shape-infer` | upstream MLIR sanity check (already called by `save_mlir_module`) | shape inference |
| `model_tool --print` / `--info` / `--combine` | inspect and merge bmodels | bmodel parsing/merging |

What stays in our code: source resolution, policy, memory budgeting, per-layer scheduling, deploy argv construction, validation policy, resume state, tokenizer synthesis, manifest/provenance, comparison, and reporting.

Alternatives considered:

- **Run `llm_convert.py` as a black box.** Rejected: it owns unbounded worker counts, all-layer MLIR materialization, and full-context test-input behavior; we cannot bound memory or resume cleanly without shell wrappers or environment tricks.
- **Subclass `LlmConverter` and override `execute_tasks`.** Useful as a fallback, but still inherits all-layer `gen_all_mlir` and shell-string tasks. The adapter instead calls individual `gen_*_mlir` methods and owns the deploy runner.
- **Export our own ONNX per layer and call `model_transform.py`/`model_deploy.py`.** Rejected for M1: duplicates upstream Qwen2 graph/quantization logic and is exactly the memory-hostile legacy path M0 set out to avoid.

`runtime.probe()` checks `sys.version_info[:2] == (3, 10)`, imports `tpu_mlir`, imports the converter classes, and resolves `model_deploy.py`, `model_tool`, and `tpuc-opt` via `shutil.which` (plus `sys.executable`-relative locations if needed). It fails with a typed `CompilerEnvironmentError` naming the missing item. It records `tpu_mlir.__version__`, the Python version, and the binary paths in `manifest.compile`.

### D2. The exact Qwen2.5-1.5B recipe and net set

Before conversion, the first substantive step is reference inspection. Run `model_tool --print` and `model_tool --info` on the reference bmodel and derive a `ReferenceProfile`: net names and roles, per-layer vs shared blocks, `lm_head` mode (legacy full logits + greedy/sample head vs modern top-k), memory breakdown, and whether the reference suggests `--disable_layer_group`, `--dynamic`, or a non-default address mode. The target recipe is chosen from that evidence, not from an assumed upstream default.

The primary target starts from upstream `LlmConverter` behavior for `model_type=qwen2`:

| Setting | Value | Rationale |
|---|---|---|
| `seq_length` | 2048 | matches `ctx` and reference name |
| `max_input_length` | 2048 | prefill `block` is compiled at the full 2048 chunk |
| `chunk_length` | 0 | no history-KV chunking; decode is not segmented |
| `use_history_kv` | false | `ctx = 2048`, history KV off; no `block_kv_{i}` |
| `batch` | 1 | reference is `1dev`, single sequence |
| `num_device` | 1 | single BM1684X |
| `quantize` | `w4bf16` | weight-only int4, bf16 activations |
| `q_group_size` | 64 | reference recipe |
| `dynamic` | start false | enable only if `chunk < ctx` or the inspected reference requires it |
| `symmetric` | false | upstream default for this recipe |
| `do_sample` | start false (modern top-k) | switch to legacy full logits + greedy/sample head only if the reference profile requires it |
| `disable_layer_group` | start unset | add only if the inspected reference proves it is required |

Net set and expected signatures for `ctx = chunk = 2048`:

| Net | Role | Stage | Inputs | Outputs |
|---|---|---|---|---|
| `embedding` | `prefill_embedding` | prefill | `input_ids` `[1,2048]` int32 | `input_states` `[1,2048,1536]` bf16 |
| `embedding_cache` | `decode_embedding` | decode | `input_ids` `[1,1]` int32 | `input_states` `[1,1,1536]` bf16 |
| `block_{i}` | `prefill_block` | prefill | `input_states` `[1,2048,1536]` bf16; `position_ids` `[1,2048]` int32; `attention_mask` `[1,1,2048,2048]` f32 | `output_states` `[1,2048,1536]` bf16; new `key_cache` `[1,2048,2,128]` bf16; new `value_cache` `[1,2048,2,128]` bf16 |
| `block_cache_{i}` | `decode_block` | decode | `input_states` `[1,1,1536]` bf16; `position_ids` `[1,1]` int32; `attention_mask` `[1,1,1,2049]` f32; `history_k` `[1,2048,2,128]` bf16; `history_v` `[1,2048,2,128]` bf16 | `output_states` `[1,1,1536]` bf16; new `key_cache` `[1,1,2,128]` bf16; new `value_cache` `[1,1,2,128]` bf16 |
| `lm_head` | `lm_head` | output | `hidden_states` `[1,1536]` bf16 | greedy token id `[1,1]` int32 (default modern top-k form) |

`attention_mask` for `block_cache` is `ctx + 1` because upstream reserves the current decode position in addition to the 2048 cached positions. Any existing numeric smoke runner must respect this. `block` returns new K/V for the prefilled chunk; `block_cache` returns one new K/V token per step and consumes the previous capacity-`ctx` history.

The adapter builds `model_deploy.py` argv itself, starting from the flag set that upstream `compile_block`/`compile_block_cache` would use for the resolved profile. It adds `--high_precision`, `--disable_layer_group`, or `--dynamic` only when reference inspection or upstream-version evidence requires them. It does not assert `--high_precision` as a fixed requirement.

```text
# embedding / embedding_cache / lm_head
model_deploy.py --mlir <name>.mlir --chip bm1684x --model <name>.bmodel \
  --quantize bf16 [--quant_input] [--quant_output] --skip_validation \
  <upstream flag set for the resolved profile> [<evidence-only flags>]

# block_{i}
model_deploy.py --mlir block_<i>.mlir --chip bm1684x --model block_<i>.bmodel \
  --quantize w4bf16 --q_group_size 64 --quant_input --quant_output --skip_validation \
  [--high_precision only if evidence] [--disable_layer_group only if evidence] \
  [--dynamic only if evidence] <other upstream flags for the resolved profile>

# block_cache_{i}
model_deploy.py --mlir block_cache_<i>.mlir --chip bm1684x --model block_cache_<i>.bmodel \
  --quantize w4bf16 --q_group_size 64 --quant_input --quant_output --skip_validation \
  --addr_mode io_alone [<evidence-only flags>] <other upstream flags for the resolved profile>
```

`--dynamic` is passed to `block` only when `chunk < ctx` or when the inspected reference proves a dynamic prefill. `--disable_layer_group` is passed to `block` only when the inspected reference proves it is required. `--addr_mode io_alone` is used for `block_cache` (and any reference-required greedy/sample head) unless the reference says otherwise. `--gen_test_input` is never passed at full context. Per-net `--skip_validation` is the default; an explicit `--validate-nets` may add small-shape checks for embedding/lm_head only, never full-context blocks.

The reference may expose a legacy full-logits `lm_head` plus `greedy_head`/`penalty_sample_head`, or the modern top-k `lm_head`. `inspect.py` reads the reference first and produces the `ReferenceProfile`. The target starts from modern top-k; the comparison normalizes `lm_head` by semantics (top-k token vs full logits followed by a greedy head). If the inspected reference proves a different required net set or a legacy full-logits target is needed, the recipe switches to `do_sample=true` (full `lm_head` + `greedy_head`/`sample_head`) and records that in the manifest. This is a deliberate, evidence-based compatibility switch, not a silent fallback.

Combination order is deterministic: `embedding`, `embedding_cache`, `lm_head`, then `block_0`, `block_cache_0`, `block_1`, `block_cache_1`, ... `model_tool --combine ... -o model.bmodel`. `model_tool --print`/`--info` output is captured to `logs/model_tool_info.txt`. The final bmodel is written atomically (temporary path then rename) so a failed run never leaves a half-valid `model.bmodel`.

### D3. Per-layer scheduler and memory policy

The orchestration is a pipeline with a barrier per layer:

```text
resolve source + policy
  -> probe compiler + reference
  -> inspect reference -> choose net/head/flag/address-mode recipe
  -> create output dir, state.json, config/, tokenizer.gguf
  -> instantiate LlmConverter (loads HF config + safetensors handles)
  -> gen embedding/embedding_cache/lm_head MLIR + npz
  -> compile embedding/embedding_cache/lm_head (bounded)
  -> delete embedding/lm_head npz
  -> for layer i in 0..27:
       gen block_i + block_cache_i MLIR + one shared layer npz
       compile block_i and block_cache_i with at most `workers` concurrent tasks
       verify both bmodels exist and parse
       update state.json, delete layer npz (keep MLIR only with --keep-mlir)
       gc.collect()
  -> model_tool --combine -> model.bmodel
  -> model_tool --print/--info -> NetSignature list
  -> write manifest.json
  -> structural compare; optional numeric compare -> comparison.json
```

Memory controls:

- `torch.set_num_threads(1)` and no upstream MLIR thread pool: call `gen_block_mlir(i)` and `gen_embedding_lmhead_mlir()` directly, never `gen_all_mlir()`.
- Keep at most one layer's weight npz alive. Upstream `LlmLoad.read()` upcasts one layer's bf16/fp16 tensor to float32; for 1.5B this is roughly 220 MB for one layer's matrices, acceptable. The adapter deletes the npz after compiling that layer.
- `converter.max_workers` is set from policy but the adapter's own runner enforces the cap; acceptance uses `workers=1` for reproducibility and may use `2` for prefill/decode of the same layer. No layer N+1 generation starts until layer N's deploy tasks finish.
- No MoE concatenation path is reachable for Qwen2 dense. The 7B fallback is opt-in and may need `workers=1`; it is not the primary target.
- The memory estimate is updated with the actual bmodel sizes after conversion; `manifest.compile.per_net_bmodel_bytes` and `combined_bmodel_bytes` record the real footprint.

Resume:

- `state.json` is a versioned mapping keyed by net name with `{status, mlir_sha256, bmodel_sha256, size, argv, completed_at}`.
- On startup, a net is skipped only when the state entry is `complete`, the bmodel exists, its SHA-256 matches, and the recorded recipe hash matches the current policy. `--no-resume` ignores and rebuilds.
- Layer npz files are temporary and never part of resume validity.
- A failed net leaves its state as `failed` and the previous combined `model.bmodel` untouched.

### D4. HF tokenizer GGUF synthesis

Replace `synthesize_hf_tokenizer_gguf()`'s M0 stub with a real writer in `tokenizer_gguf.py` (or a clearly separated section of `gguf_writer.py`). Inputs are the resolved HF directory and `ModelInfo`.

Algorithm:

1. Read `config.json` and `tokenizer_config.json`; read `tokenizer.json` (fast tokenizer) with `tokenizers.Tokenizer.from_file`, falling back to `transformers.AutoTokenizer.from_pretrained(..., local_files_only=True)`.
2. Build a token string array indexed by token id for `0 .. vocab_size-1`:
   - base vocab from `tokenizer.json` `model.vocab` and `added_tokens`;
   - all ids in `tokenizer_config.json` `added_tokens_decoder`;
   - special ids from `special_tokens_map.json`/config (`bos`, `eos`, `unk`, `pad`);
   - any gap below `vocab_size` gets a deterministic placeholder `<|unused_{id}|>` and token type `UNUSED` (5). Never silently truncate; fail if an id is `>= vocab_size`.
3. Build `tokenizer.ggml.merges` from `tokenizer.json` `model.merges` (space-separated pair strings).
4. Build `tokenizer.ggml.token_type` using GGUF/llama.cpp conventions: normal 1, unknown 2, control 3, user-defined 4, unused 5, byte 6. Special/added tokens are control or user-defined according to `added_tokens_decoder`.
5. Read the chat template from `tokenizer_config.json` `chat_template`. If it is a list of named templates, choose the default/first and record the choice; if absent, warn and omit the key.
6. Emit GGUF metadata:
   - `general.architecture = qwen2`, `general.name`;
   - `qwen2.block_count`, `qwen2.embedding_length`, `qwen2.attention.head_count`, `qwen2.attention.head_count_kv`, `qwen2.attention.key_length`, `qwen2.feed_forward_length`, `qwen2.context_length`, `qwen2.rope.freq_base`, `qwen2.rms_norm_eps`;
   - `tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen2`, `tokenizer.ggml.tokens`, `token_type`, `merges`, `bos_token_id`, `eos_token_id`, `unknown_token_id`, `padding_token_id`, `add_bos_token = false`, `add_space_prefix = false`, `tokenizer.chat_template`.
7. Write with `tensor_mode="omit"` (`n_tensors = 0`) as the default. The compact artifact is metadata-only; it is never a weight source. Keep zero-element mode available for compatibility tests.

The writer is deterministic (stable key order from the `ModelInfo`, stable token order by id) and is small (roughly the tokenizer JSON size, a few MB). `config/` is copied separately (config, generation config, tokenizer files, chat template) and recorded in `manifest.artifacts.config_dir`.

ds4 acceptance: after writing `tokenizer.gguf`, run `ds4 --inspect --tpu -m tokenizer.gguf` (the inspect path does not require `--bmodel`). Capture stdout/stderr in `logs/ds4_inspect.txt`. The current ds4 `config_validate_model()` only understands `deepseek41`, `glm-dsa`, `glm5-next`, `qwen4exp`, and `mistral5`; a `qwen2` GGUF falls through to DeepSeek validation and is expected to be rejected. M1 therefore records one of:

- **Accepted:** ds4 inspect parses the compact GGUF and reports the Qwen2 dimensions/tokenizer; record pass.
- **Rejected as expected:** record the exact error and emit the `config/` fallback plus a `ds4_metadata_mode_required` note in `comparison.json`/manifest. Document the minimal metadata-only inspect mode as a proposal: when `opt.inspect_only && backend == TPU && n_tensors == 0`, skip family-specific weight/shape validation, require only `general.architecture` plus generic `<arch>.*` dimensions and tokenizer arrays, and report metadata without binding weights.

M1 MUST NOT modify `ds4.c`, `tpu/`, or `reference/`, and MUST NOT claim ds4 runtime weight support. The metadata-only ds4 inspect mode is a separate follow-up, not part of this change. The compact GGUF is still useful to the comparison harness and to any future ds4 metadata-only path; it is never pointed at as weights.

### D5. Real manifest and source provenance

Keep `manifest_version: 1` so the ds4-facing contract does not churn. M1 fills real values and adds optional, validated sections:

- `source.files`: SHA-256 for config/tokenizer/generation/index files actually used.
- `source.weight_shards`: optional list of `{name, bytes, sha256}` for every safetensors shard actually read. This is additive; the M0 index-only provenance remains valid, but M1 records shard hashes because conversion reads them.
- `source.revision`: resolved commit when the hub exposes one, else `local`/requested ref.
- `model`: dimensions from the resolved config, plus `quantization_source` (none for the target).
- `policy`: real resolved values; `history_kv=false`.
- `quant`: `w4bf16`, 4 bits, group 64, bf16 activation, asymmetric false.
- `nets`: actual signatures from `model_tool --print` after combination, not the M0 plan. Each entry keeps `name`, `role`, `stage`, `seq_len`, `inputs`, `outputs`, and adds `bmodel_sha256` and `bmodel_bytes` for the per-net intermediate. Shapes are the real compiler shapes, including `position_ids`, `attention_mask`, and K/V outputs.
- `kv`: same formula; `ctx=2048`, `bytes_per_token_per_layer = 2 * 2 * 128 * 2 = 1024`, `total_bytes = 28 * 2048 * 1024 = 58,720,256`.
- `compile`: `{python, tpu_mlir, binaries, workers, dynamic, disable_layer_group, addr_mode, flags, per_net_bmodel_bytes, combined_bmodel_bytes, started_at, finished_at}`. Timestamps are informational; the stable identity is the source/recipe hashes.
- `comparison`: `{status, structural, numeric_smoke, reference, report_path}` or `null` if comparison was disabled.
- `artifacts`: `bmodel`, `tokenizer_gguf`, `config_dir`, plus optional `comparison`, `model_tool_info`, `state`, `ds4_inspect_log`. Values are relative to the manifest/artifact directory; `policy.output_dir` preserves a relative user path or uses the directory basename. `compile.binaries`, source provenance, and the external reference path remain informational and may be absolute.

`manifest.write_manifest()` still refuses missing required artifacts by default, resolving relative artifact values against the manifest directory. The CLI writes to a temporary path and renames only after all required artifacts exist. The manifest validator is extended to validate optional `source.weight_shards`, `compile`, and `comparison` when present, and to require every net's `role` and real input/output shapes. The manifest remains output-only.

### D6. Reference comparison harness

Add `bmodel-compare` as a separate console script (not a fourth `bmodel-tools` mode) and call the same library from `--convert` when `--reference` is supplied. The public `bmodel-tools` CLI stays exactly three modes.

Structural comparison (always, no device):

1. Resolve the reference from `--reference`, `BMODEL_TOOLS_REFERENCE_BMODEL`, or the cache path; record SHA-256 and size. `make reference` and the README document the `dfss` command. `--download-reference` may invoke `python -m dfss` explicitly, but it is never implicit.
2. Parse `model_tool --print` for both bmodels into `NetSignature` records. If `--print` is unavailable, parse `--info` names and use the manifest's actual shapes; record the degradation.
3. Normalize the inventory:
   - required: one `embedding`, one `embedding_cache`, one `lm_head`, and exactly `n_layers` `block_{i}` plus `n_layers` `block_cache_{i}`;
   - `block_kv_{i}` must be absent when history KV is off;
   - reference-only `greedy_head`/`penalty_sample_head`/`sample_head` are allowed and ignored for structural pass if the target's `lm_head` is top-k; if the target uses full logits, require a compatible greedy head;
   - `lm_head` is compared by semantics: top-k token id `[1,1]` or logits `[1,vocab]`; a mismatch is reported as `lm_head_mode` rather than a hard shape failure.
4. Compare per-role shapes and dtypes exactly for batch, sequence, hidden, KV-head, head-dim, and KV capacity. Dynamic dimensions are allowed only when both sides mark them dynamic. Compare `model_tool --info` memory totals within 5% and report the breakdown; a memory difference alone is a warning unless it exceeds 10%.
5. Pass gate: all required roles present, exactly `n_layers` blocks, no unexpected `block_kv`, hidden/KV/seq/capacity dimensions match, and no required input/output missing. Any failure is `structural.status = "fail"` with named issues.

Numeric smoke check (optional, existing path only):

1. M1 does not implement a home-grown `BmodelSession` or bmodel execution loop. If a device is visible through an existing libsophon/`bmrt` tool, or a working upstream simulator/`model_runner.py` path exists, run a small fixed-prompt smoke check through that existing path and record its raw status/metrics. Otherwise record `numeric.status = "skipped"` with the exact missing prerequisite.
2. Use the same HF tokenizer and chat template from `config/` for the target and reference when the smoke path supports both. Record the prompt/token ids and whatever token or top-k metrics the existing runner exposes; do not invent thresholds beyond the runner's own report.
3. Write `comparison.json` with reference identity, target identity, net inventory, structural issues, optional numeric smoke status/metrics, backend, and timestamps. Conversion exits 0 when structural passes and numeric is `pass` or `skipped`; `--require-numeric` is an opt-in hard failure that turns `skipped` into failure. A structural failure exits nonzero even if numeric was skipped.

Fallback/report path: if no device or working simulator path is available, the conversion still produces artifacts and a structural report, but the report clearly says `numeric.status = "skipped"` and why. M1 acceptance is claimed on structural parity plus a complete, mocked/tested comparison and adapter implementation; numeric parity beyond the optional smoke check is a follow-up for M2/hardware and must not be claimed.

### D7. Environment, dependencies, and integration gating

The compiler environment remains Python 3.10. Keep the `sophgo/tpuc_dev:latest` Dockerfile; a `python:3.10` image with the wheel is an acceptable alternative. `requirements-tpu.txt` becomes:

```text
-r requirements.txt
tpu_mlir==1.31
torch==2.11.0
psutil>=5.9
safetensors>=0.4
```

The wheel pins `transformers==5.6.2` and `numpy==1.24.3`; pip resolves them in the compiler environment. The host `requirements.txt` stays `transformers>=4.40` and does not gain `torch`/`tpu_mlir`. `psutil` remains required because upstream `utils/mlir_shell.py` imports it.

Integration prerequisites are expressed as environment variables and skipped cleanly:

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_RUN_INTEGRATION=1` | opt in to the full conversion test |
| `BMODEL_TOOLS_SOURCE_DIR` | local HF Qwen2.5-1.5B directory (else use `HF_HOME` + repo id) |
| `BMODEL_TOOLS_REFERENCE_BMODEL` | reference bmodel path |
| `BMODEL_TOOLS_NUMERIC_BACKEND` | `auto`, `bmrt`, `sim`, or `none`; selects an existing upstream path, not a home-grown session |
| `BMODEL_TOOLS_KEEP_INTERMEDIATES=1` | keep MLIR/npz/logs for debugging |
| `HF_HOME` | Hugging Face cache |

Tests:

- Unit tests use fake `tpu_mlir` modules, fake `subprocess.run`, captured `model_tool` text, a synthetic HF tokenizer fixture, and a synthetic GGUF. They assert command construction, worker bounds, per-layer ordering, resume, tokenizer id mapping, manifest validation, structural normalization, and numeric skip/require gating. No network, no device, no multi-GB file.
- Integration tests are marked `@pytest.mark.integration` and `skipif` on missing Python 3.10, missing `tpu_mlir`, missing source, or missing reference. The full test asserts `model.bmodel` + `tokenizer.gguf` + `manifest.json` + `config/` exist and structural pass; numeric is an optional smoke result when a backend is present and is recorded as `skipped` otherwise, not a reason to skip the structural integration. It also runs `ds4 --inspect --tpu` on the compact GGUF and records the result.
- Docker build still performs no model download, compiler run, or hardware probe.

Constrained-environment fallback: the apply agent may not have Python 3.10, Docker network access, `tpu_mlir`, the ~3 GB source model, or the 1–2 GB reference bmodel. In that case it SHALL implement the adapter, unit tests, and every mockable path; record the missing prerequisite; and skip the integration test with an explicit reason. It MUST NOT fake a conversion, a bmodel, or numeric parity. The change may be accepted with integration skipped only when the compiler adapter and structural/comparison code are covered by unit tests and the skip is recorded in the change and README.

### D8. Error handling and exit codes

Add typed errors:

- `CompilerAdapterError` (exit 3): upstream API missing, converter construction failed, unsupported model type.
- `CompileError` (exit 7): `model_deploy.py`/`model_tool` nonzero, missing per-net bmodel, combine failure.
- `ComparisonError` (exit 8): structural failure or `--require-numeric` with no numeric backend.
- Existing `CompilerEnvironmentError`, `ManifestError`, `SourceResolutionError`, `PolicyError` keep their codes.

Per-net logs go to `logs/<net>.log`; failures include the last 40 lines in the CLI error. Temporary directories are cleaned on success unless `--keep-intermediates`; on failure they are kept for diagnosis.

### D9. Testing and verification sequence

1. Unit tests for reference-profile parsing and recipe/deploy argv: evidence-selected `lm_head` mode, `io_alone`, no `--gen_test_input`, and conditional `--high_precision`/`--dynamic`/`--disable_layer_group`.
2. Unit tests for scheduler ordering/barrier using a fake adapter: no layer N+1 generation before layer N compile completion; worker count never exceeds policy.
3. Unit tests for tokenizer synthesis with a synthetic HF tokenizer: ids, merges, special tokens, chat template, `n_tensors=0`, size.
4. Unit tests for inspector parsing and structural normalization: legacy full-logits `lm_head`, modern top-k `lm_head`, missing block, wrong KV capacity, extra greedy head.
5. Unit tests for numeric gating: no backend -> skipped; `--require-numeric` -> fail; optional smoke status parsing.
6. Integration: real conversion + structural comparison + ds4 inspect, gated as above; numeric smoke only when an existing backend is present.
7. If the full environment is unavailable, record the missing prerequisite, keep the unit/mock coverage, and skip integration explicitly; never fake artifacts or numeric parity.
8. `openspec validate --all --strict` and the full host `pytest` suite.

## Risks / Trade-offs

- **Upstream API drift between the 1.31 wheel and the reference files** -> The adapter probes required classes/methods and fails with a precise message; it records versions and never silently falls back to a different graph. Apply must verify against the actual installed wheel before implementing the full pipeline.
- **Reference net set is not known until inspection** -> `inspect.py` runs before conversion; the recipe has an evidence-based `lm_head` mode switch, conditional `--disable_layer_group`, and no fixed `--high_precision`. Do not hard-code legacy assumptions.
- **Numeric comparison may be unavailable in CI** -> Structural check always runs and is the hard gate; the numeric smoke check skips with a report. M1 does not implement a home-grown session. `--require-numeric` gives an opt-in hard gate when the user explicitly demands numeric proof.
- **Current ds4 rejects Qwen2 compact GGUF** -> Test it, record the exact error, emit `config/` fallback, and write the minimal metadata-only inspect-mode proposal as a separate follow-up. M1 MUST NOT modify `ds4.c`, `tpu/`, or `reference/`, and must not claim ds4 runtime weight support.
- **Apply environment may lack Python 3.10/Docker/`tpu_mlir`/the source or reference** -> Implement and unit-test the adapter and structural/comparison paths, record the missing prerequisite, and skip integration explicitly. Do not fake a conversion or numeric parity; acceptance with integration skipped is allowed only with mock coverage and a recorded skip.
- **Memory pressure from `LlmLoad.read()` float32 upcast and upstream graph construction** -> One layer at a time, delete npz, one MLIR thread, `workers` cap, `torch.set_num_threads(1)`. The 1.5B target should fit; the 7B fallback is opt-in and may require `workers=1`.
- **`transformers==5.6.2` pin conflicts with host `>=4.40`** -> Host stays unpinned; the compiler environment lets `tpu_mlir` resolve its pin. Record the actual version in `manifest.compile`.
- **Reference download via `dfss` may be unavailable** -> Primary reference is fetched explicitly; fallback is the local 7B bmodel with adjusted policy. The report names which was used; no silent substitution.
- **Manifest v1 additive fields may surprise ds4** -> Keep required sections unchanged, validate optional sections, and never treat the manifest as input. If ds4 later needs a different schema, that is a separate change.
- **Quantized target may not match the reference exactly** -> Structural parity is the hard gate; numeric parity is only an optional smoke result and is never claimed when skipped. Divergence is reported, not hidden.
- **License/redistribution remains undecided** -> No weight redistribution; artifacts stay local. Non-goal for M1.

## Migration Plan

This is additive to M0. The public CLI keeps three modes; `--convert` changes from pending to real conversion, and `bmodel-compare` is a new helper entry point. Existing M0 unit tests are updated where the M0 stub behavior is intentionally replaced (conversion now writes artifacts, HF synthesis no longer raises `NotImplementedInM0`). `ds4.c`, `tpu/`, and `reference/` remain untouched; M1 makes no runtime source changes, including no ds4 inspect-mode change. If the compact GGUF is rejected, the metadata-only ds4 inspect mode is proposed as a separate follow-up. Rollback is reverting the `bmodel-tools` change; no existing runtime behavior depends on the new artifacts yet. If the apply environment is constrained, integration is skipped and recorded rather than simulated.

## Open Questions

1. Does the downloaded `qwen2.5-1.5b_int4_seq2048_1dev.bmodel` use legacy per-layer `block_{i}`/`block_cache_{i}` with full `lm_head` + `greedy_head`, or modern top-k `lm_head`? The structural inspector resolves this before the recipe is finalized.
2. Is an existing Sophgo device or upstream simulator/`model_runner.py` path available for the optional numeric smoke check? If not, M1 is structurally verified only and numeric remains a hardware/M2 follow-up.
3. The current ds4 inspect path cannot accept a Qwen2 compact GGUF without a metadata-only branch. M1 ships only the `config/` fallback and a written proposal; the ds4 change is a separate follow-up and is not part of this change.
4. Should `manifest_version` stay 1 with optional `compile`/`comparison` sections, or become 2? M1 prefers additive v1 to avoid churn; confirm before ds4 consumes it.
5. What exact worker count should the acceptance run use? Design default is memory-aware `min(2, cpu)`; the first real run should record `workers=1` for reproducibility if memory is tight.
6. When does the 7B fallback become acceptable? Only when the primary reference is unavailable and the report explicitly records the substitution and changed `ctx`/dimensions.
