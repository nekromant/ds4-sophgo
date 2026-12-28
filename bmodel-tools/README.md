# bmodel-tools

`bmodel-tools` resolves a language model, plans a Sophgo TPU net set, compiles
one pinned first target per layer, emits the `ds4` artifact contract, and
compares the result structurally with a reference bmodel.  It treats the
upstream `tpu_mlir` wheel as a compiler dependency: it does not vendor, patch, or
fork LLM-TPU.

**M1 first target:** `Qwen/Qwen2.5-1.5B-Instruct` on `bm1684x`, `w4bf16`,
`ctx = chunk = 2048`, history KV off, batch 1, one device.  The primary
reference is `qwen2.5-1.5b_int4_seq2048_1dev.bmodel` (see `make reference`).

**M3 target:** `ukisai/Swift-Qwen4-35B-A3B` (`model_type=qwen4_moe`, GGUF
`qwen4exp`) on `cv84x6`, 4 hyper-connection streams, host-gathered PLE, and a
dense-QSA approximation.  See [Qwen4-35B-A3B route](#qwen4-35b-a3b-route).

**M2 second target:** `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled`
(`model_type=qwen3_5_moe`) on `cv84x6` with 4 cores, `w4bf16`, source-driven int4
group/symmetry, history KV on, `chunk=2048`, and a staged 8K → 32K → 256K matrix.
The exact finetune GPTQ-Int4 source
(`Sociopacific/...-GPTQ-Int4`, 6 shards, group 128, symmetric) is preferred over
the 72 GB BF16 checkpoint; AutoRound W4A16 and GGUF Q4_K_M are explicit
fallbacks.  A bm1684x 35B build is a non-goal and is rejected before compile.
See [Qwen3.6 hybrid MoE route](#qwen36-hybrid-moe-route).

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

## Distribution (M4)

Publication and fetch are separate console scripts, not a fourth mode:

```bash
bmodel-publish --input ./out/qwen36-8k \
  --repo-id <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline          # dry-run local staging by default

bmodel-fetch <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --local-dir ./bmodels/qwen36-8k
bmodel-fetch --from-dir ./bmodels/qwen36-8k # offline verify; no HF call
```

The staging root contains `model.bmodel`, `tokenizer.gguf`, `manifest.json`,
`config/`, `comparison.json`, `README.md`, `LICENSE`, `NOTICE`,
`CHECKSUMS.sha256`, and `distribution.json`; `state.json` and two logs are
optional. `layers/`, `tree/`, `combine-tmp/`, per-net bmodels, MLIR, npz, and
`*.safetensors` are refused. Labels are exactly `public_analogue_baseline`,
`converter_proof`, or `target_model`.

Dry-run validates the manifest, bmodel/comparison/stage hashes, sizes, required
files, forbidden files, and labels, then writes the card and deterministic
metadata without any network call or token read. `--upload` additionally requires
an explicit repo id, token (`--token` or `HF_TOKEN`), and `--approve-license
NOTE`; `--create-repo` is explicit. M4 performed **no upload**.

`bmodel-fetch` validates `distribution.json`/`CHECKSUMS.sha256`/README labels
before downloading the large bmodel, verifies hashes/sizes, rejects LFS
pointers/truncation, cross-checks the manifest/comparison, and prints:

```bash
ds4 -m <dir>/tokenizer.gguf --tpu --bmodel <dir>/model.bmodel --inspect
```

Current ds4 is expected to reject the compact metadata GGUF; `config/` is a
converter/reproduction fallback, not a ds4 `-m` substitute, and a compatible
tokenizer can be selected with `--ds4-gguf PATH`. The TPU executor is not
implemented: fetch is download + parse/load/inspect, not inference. Verify with
`sha256sum -c CHECKSUMS.sha256`. The full Qwen4 8K remains `not_available`
(61.67 GiB free vs ~128.23 GiB required; ~12.5 GiB RAM vs >=32 GiB recommended)
and is never replaced by a relabeled Qwen3.6 artifact. See
[Distribution](docs/DISTRIBUTION.md).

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

## Qwen3.6 hybrid MoE route

The M2 target is `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled`
(`qwen3_5_moe`): 40 layers, hidden 2048, 16 heads, 2 KV heads, head dim 256, 256
routed experts (top-8), MoE/shared intermediate 512, vocab 248320, max positions
262144, RoPE theta 10000000, MRoPE `[11,11,10]`, partial rotary 0.25, linear
attention 16 key / 32 value heads with 128-dim heads and conv-4, and a 3:1
linear/full layer pattern (full at layers 3, 7, ..., 39).

Defaults for this route: `--chip cv84x6` (4 cores), `w4bf16`, `--chunk 2048`,
history KV on, `workers=1`, one decode net per layer, `ctx=8192` for a single
stage.  The upstream `llm.Qwen3_5Converter.Qwen3_5Converter` owns the graph and
the adapter calls `gen_block_mlir(i)` once per layer; the `--mtp`/history-KV
combination is rejected upstream, so MTP is recorded as declared/deferred.

The hybrid net set before sample heads is 93 nets: 2 top, `lm_head`, 40
`block_{i}`, 40 `block_cache_{i}`, and 10 `block_kv_{i}` (full-attention layers
only).  Full-attention prefill uses `position_ids [3, chunk]` and the small
`attention_mask.weight` (`MASK_SIZE = npu_num * 8`: 128 for cv84x6, 512 for
bm1684x); decode uses `attention_mask [1,1,1,ctx+1]` and `history_k/v
[1,ctx,2,256]`.  Linear layers use `recurrent_states [1,32,128,128]` and
`conv_states [1,8192,4]` (F32), with `--same_addr 0:0,1:1` on the linear cache.

Source priority (`--source-quant`, default `auto`):

1. `Sociopacific/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-GPTQ-Int4`
   (6 shards, ~22.7 GB, group 128, symmetric, mixed dynamic layers);
2. `LeaderboardModel1/...-AutoRound-W4A16-RTN` (~20.9 GB, 5 shards);
3. `hesamation/...-GGUF` `Q4_K_M` (~21.2 GB);
4. the BF16 finetune (~72 GB), only with an explicit `bf16` preference.

A base model is never substituted.  The manifest records the source
quantization, dynamic patterns, per-shard hashes/sizes, and the MTP
`weights_present` flag from the source index.

Staged matrix:

```bash
# 8K first, then 32K, then 256K; each stage has its own output directory
python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --stages 8192,32768,262144 --out ./out/qwen36 --workers 1

# reproducible single 8K stage from a fresh source; the source is hashed and
# deleted after layer compilation so the bounded-memory tree fold fits disk
BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1 \
  python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --out ./out/qwen36-8k --ctx 8192 --chunk 2048 --combine-mode auto

# one full-attention + one linear-attention layer before the matrix
python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 --smoke-layers

# single-layer 256K block_kv/block_cache probe with a cap
BMODEL_TOOLS_STAGE_TIME_LIMIT_S=600 \
  python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 --ctx 262144 --probe-256k
```

`matrix.json` records each stage as `complete`, `not_attempted`, or `failed`
with the measured reason.  `--require-stage 262144` turns an incomplete
requested stage into a nonzero exit.  A skipped stage is never claimed.

The final two-level combine is selected by `--combine-mode auto|stock|tree`
(default `auto`).  `auto` estimates the final size and chooses the
balanced-tree fold under the file-backed allocator shim when the stock path
would exceed host RAM or disk; `stock` keeps the incremental fold and `tree`
forces the bounded-memory path.  It remains a conversion option, not a fourth
CLI mode.

The stock fold is **memory-bound**:
`model_tool --combine` keeps the accumulator and output resident.  The M2
integration host (~30 GiB RAM, no swap) OOM-killed the fold at an 7.92 GB
accumulator after all 40 layers had been compiled and per-layer combined.  A
~20 GiB final bmodel needs a low-memory combine or a host with substantially
more RAM.  The repository therefore includes a bounded-memory recovery path:

- `native/file_backed_malloc.cpp` — an `LD_PRELOAD` shim that backs large
  allocations with an unlinked sparse file, so `model_tool --combine`'s
  `ModelGen` output buffer is pageable instead of resident;
- `scripts/combine_tree.py` — a balanced-tree fold over the existing
  `layer_*.bmodel` files (plus an existing accumulator) that runs each combine
  under the shim;
- `scripts/finalize_stage.py` — inspects an existing final bmodel and writes the
  normal manifest/comparison/state/matrix after a recovery combine.

The M2 recovery produced a 21,653,549,056-byte final artifact with 93 inspected
nets; see `openspec/changes/add-bmodel-qwen36-moe/integration-report.md`.

Reference comparison is architecture-scoped when the reference context differs:
the public Qwen3.6 bmodels are base-model `cv84x6` builds at 2048 and 131072
contexts, there is no 256K or bm1684x 35B reference.  `--require-exact-reference`
is an opt-in hard failure.  Token smoke uses an existing runtime command; a
top-k `lm_head` exposes no logits, so KLD is recorded as `skipped`.

The compact `tokenizer.gguf` for this route is metadata-only
(`general.architecture=qwen35moe`, `n_tensors=0`) and is never a weight source.
The current ds4 inspect path is expected to reject `qwen35moe`; the exact result
is recorded, `ds4_metadata_mode_required=true` is set, and `config/` remains the
fallback.

## Qwen4-35B-A3B route

The M3 target is `ukisai/Swift-Qwen4-35B-A3B` (`qwen4_moe`, GGUF `qwen4exp`):
40 trunk layers + 1 deferred MTP layer, hidden 2048, 16 heads, 2 KV heads,
head dim 256, 256 routed experts top-8, MoE/shared intermediate 512, vocab
248320, max positions 1048576, 30 linear + 10 full-attention layers (full at
3, 7, ..., 39), HC 4 streams / low-rank 256 / `hc_dim=8192`, PLE 16 heads x 128
at HF layer 2 / trunk index 1, and QSA 4 query heads / 1 KV head / 128 dim /
budget 2048 / compress ratio 4.

Defaults: `--chip cv84x6`, `w4bf16`, `--ctx 8192`, `--chunk 2048`, history KV
on, `workers=1`, group 128 for BF16 sources.  A bm1684x Qwen4 request is rejected
before compile.  The 256K/1M stages are not part of the M3 default matrix and
are not claimed.

The local `bmodel_tools.compiler.qwen4.Qwen4Converter` owns the graph:
4-stream `[1,T,8192]` blocks, HC attention/FFN mixers, the PLE branch, the
output HC mixer folded into `lm_head`, and the dense gated-GQA fallback for the
10 full layers.  It never calls `gen_all_mlir`, `compile_all`, `execute_tasks`,
or `run`.  The host-only unit suite exercises the HC/PLE/QSA op sequence with a
fake recorder.  The real pinned-wheel path lives in `compiler/qwen4/real.py`,
subclasses the pinned `Qwen3_5Converter`, and has been proven by a compiled
4-layer mini bmodel (`ctx=128`, `chunk=64`, 14 nets, 8,290,304 bytes, plan
self-check pass).  See `openspec/changes/add-bmodel-qwen4/integration-report.md`.

The Qwen4 net set is **95 nets**: `embedding`, `embedding_cache`, `ple_1`,
`ple_cache_1`, 40 `block_{i}`, 40 `block_cache_{i}`, exactly 10 `block_kv_{i}`
(full layers only), and `lm_head`.  Blocks take `input_states [1,T,8192]` and
`position_ids [4,T]`; decode uses `attention_mask [1,1,1,ctx+1]`; linear layers
keep `recurrent_states [1,32,128,128]` and `conv_states [1,8192,4]`.  The PLE
nets take `ple_emb [1,T,2048]` and a 9-row `ple_history [1,9,8192]`.

The 40,960,917,504-byte (38.15 GiB) PLE table is **external**: HF
`ple_embedding.ngram_embedding.shard_{0..127}.weight` or GGUF
`per_layer_token_embd.weight`.  It is never copied, hashed by default, or
included in the bmodel/manifest weights.  The host computes 16 row ids with
the n-gram hash and supplies `ple_emb`; the manifest records the table
identity, offsets/vocab sizes/multipliers, EOS 248044, and
`included=false`.  A metadata-only source still produces a structurally
complete PLE branch.

QSA is a **dense-prefix approximation** in M3: `qsa.mode="dense_fallback"`,
`qsa.exact=false`, indexer weights omitted, and exact only up to the 2048-token
budget.  No exact-QSA, 8K parity, or KLD claim is made.  MTP is recorded
`declared/weights_present/deferred`; no MTP/verify nets are planned.

Source policy:

1. `ukisai/Swift-Qwen4-35B-A3B` BF16 (33 shards, ~113.6 GB), exact finetune;
2. `Qwen/Qwen4-35B-A3B` BF16, explicit only, recorded as `base_or_other`;
3. `antirez/qwen4-35b-a3b-gguf` `Q4_K-Routed-BF16.gguf` (61.7 GiB including the
   BF16 table; ~23.56 GiB excluding), metadata/tokenizer/table source only;
4. an explicit pre-quantized Qwen4 HF repo, recorded as a weight-identity
   mismatch.

A direct `qwen4exp` GGUF **weight** conversion fails with a typed error; the
GGUF is metadata/tokenizer/table only in M3.  Swift `auto` selects BF16 and does
not silently substitute the base.

Tokenization is compact and metadata-only (`n_tensors=0`,
`general.architecture=qwen4exp`, `tokenizer.ggml.pre=qwen4`).  Use the
authoritative GGUF path:

```bash
python -m bmodel_tools /models/Swift-Qwen4-35B-A3B \
  --out ./out/qwen4-8k --ctx 8192 --chunk 2048 \
  --tokenizer-gguf /models/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

The HF fallback requires `tokenizer-compat/tokenizer.json` (or a compatible
`tokenizer.json`) and records `tokenizer_source="hf_compat"`; a missing
tokenizer fails with a typed error instead of inventing ids.  `--info` and
`--download` on the public GGUF read only metadata/tokenizer and never hash the
table payload.

The full 8K HF path needs the ~113.6 GB source plus per-layer artifacts and the
tree combine (~128 GiB measured requirement, >=160 GiB recommended) and >=32 GiB
RAM.  The apply host (61.67 GiB free, ~12.5 GiB available RAM) records the 8K
stage `not_attempted` with the measured reason.  The 8K bmodel estimate is
~20.7 GB device total (table excluded), below the 32 GiB `cv84x6` budget.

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

M2 adds (all optional; each skip names the missing prerequisite):

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_STAGE_CTXS` | staged matrix override, for example `8192,32768,262144` |
| `BMODEL_TOOLS_SOURCE_QUANT` | `auto`, `gptq`, `autoround`, `gguf`, or `bf16` |
| `BMODEL_TOOLS_MIN_FREE_DISK_GB` | abort a stage before download/compile |
| `BMODEL_TOOLS_STAGE_TIME_LIMIT_S` | wall-clock cap for the 256K probe |
| `BMODEL_TOOLS_MAX_HOST_RSS_GB` | optional host-memory preflight cap |
| `BMODEL_TOOLS_TWO_LEVEL_COMBINE` | `0` keeps per-net bmodels for a one-shot combine |
| `BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1` | delete source shards after layer compilation, after hashing them, to fit the final combine |
| `BMODEL_TOOLS_REFERENCE_URL` | public reference URL recorded with the reference identity |
| `BMODEL_TOOLS_REFERENCE_BASE_MODEL=1` | record that the reference is a base-model build |
| `BMODEL_TOOLS_NUMERIC_TARGET` | produced bmodel passed to the existing token runner |
| `BMODEL_TOOLS_TOKENIZER_GGUF` | compact GGUF for the ds4 metadata inspect test |
| `BMODEL_TOOLS_OUT_DIR` | integration output base directory |
| `BMODEL_TOOLS_RESUME_TEST=1` | opt in to the expensive full-stage resume test |

M3 adds:

| Variable | Purpose |
|---|---|
| `BMODEL_TOOLS_QWEN4_MINI_DIR` | optional mini Qwen4 HF directory for the gated conversion |
| `BMODEL_TOOLS_QWEN4_TOKENIZER_GGUF` | default `--tokenizer-gguf` source (same as the option) |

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
- [Distribution](docs/DISTRIBUTION.md) — M4 layout, publish/fetch, labels, checksums.
- [Environment](docs/ENVIRONMENT.md) — host vs. Python 3.10 compiler image.

## M1 non-goals (still true for M1)

- No Qwen3.6/Qwen4, MoE, TP/PP, vision, MTP/speculative decoding, or SSD streaming
  on the dense M1 path.
- No runtime bmodel execution in ds4; M1 only parses/inspects artifacts.
- No home-grown bmodel execution/session runtime or detailed logits-parity
  harness.  Numeric proof beyond the optional smoke check is M2/hardware work.
- No modifications to `ds4.c`, `tpu/`, or `reference/`.
- No user-authored plan format; the manifest is output only.
- No Hugging Face publication, model redistribution, or final license decision.

## M2 non-goals

- No MTP compilation/execution with history KV (upstream v1 limitation).
- No Qwen4 HC/PLE/QSA, HF publication, vision, TP/PP, SSD streaming, or ds4
  runtime weight support.
- No bm1684x 35B build; the request is budget-checked and rejected before compile.
- No exact structural parity against a different-context or base-model reference.
- No silent substitution of the base model, a different quantization, or BF16.

## M3 non-goals

- No exact QSA, per-query block-sparse gather, or Qwen4 parity/KLD beyond the
  2048-token dense prefix.
- No MTP compilation/execution or `block_verify_*` nets.
- No direct `qwen4exp` GGUF weight reader; the GGUF is metadata/tokenizer/table
  only.
- No ds4 host gather/runtime execution or PLE table payload in the bmodel.
- No 256K/1M Qwen4 artifact claim, HF publication, vision, TP/PP, or SSD
  streaming.

A Qwen2 compact GGUF is expected to be rejected by the current ds4 inspect path;
M1 records the exact rejection, emits the `config/` fallback, and proposes a
metadata-only ds4 inspect mode as a separate follow-up.  The same applies to the
`qwen35moe` compact GGUF in M2.

## License

A final license and redistribution policy for the tool, the manifest, and
generated artifacts is undecided.  Nothing here grants redistribution rights for
model weights.
