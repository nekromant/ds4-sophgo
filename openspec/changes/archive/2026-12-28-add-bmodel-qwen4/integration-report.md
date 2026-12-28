# Qwen4-35B-A3B M3 integration report

Status: host-only acceptance passed; **real mini Qwen4 conversion passed** in
the Python 3.10 compiler image (compiled bmodel, inspected inventory, plan
self-check pass); full 8K `not_attempted` with measured disk/RAM reasons; ds4
metadata-only inspect rejected and recorded.  No bmodel, hash, numeric result,
or completed stage was fabricated.

## Environment

| Item | Measured / recorded |
|---|---|
| Host Python | 3.13.5 (unit suite) |
| Compiler Python | 3.10.22 in `bmodel-tpu:m1` (`tpu_mlir==1.31`) |
| Host free disk (repo filesystem) | 61.67 GiB |
| Host available RAM | ~12.5 GiB |
| Container | `bmodel-tpu:m1` (existing M2 image; no new image build) |
| Network | unit suite network-free; no Qwen4 source/GGUF/table download |

Commands:

```bash
cd bmodel-tools
.venv/bin/ruff check .                 # All checks passed
python3 -m pytest -q                   # 308 passed, 14 skipped
# Python 3.10 in the existing compiler image, repo mounted at /work:
docker run --rm -v "$PWD/bmodel-tools:/work" -w /work bmodel-tpu:m1 bash -lc \
  'python -m pip install pytest --quiet >/dev/null 2>&1; python -m pytest -q'
# 307 passed, 15 skipped (one extra compiler-ready skip)
openspec validate add-bmodel-qwen4 --strict   # valid
```

## Source and external table identity

| Item | Recorded |
|---|---|
| Preferred finetune | `ukisai/Swift-Qwen4-35B-A3B` BF16, 33 shards, 113,646,523,896 bytes |
| Base | `Qwen/Qwen4-35B-A3B` explicit only, `base_or_other`, `exact_finetune=false` |
| Public GGUF | `antirez/qwen4-35b-a3b-gguf`, `Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf`, 61.7 GiB incl. table |
| GGUF role | metadata/tokenizer/table only; direct weight conversion raises `Qwen4GGUFWeightsNotImplemented` |
| PLE table (HF) | `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` |
| PLE table (GGUF) | `per_layer_token_embd.weight` |
| Table shape | rows 160,003,584 x head_dim 128, BF16 |
| Table bytes | 40,960,917,504 (38.15 GiB), `included=false` |
| Table hashing | never by default; `--info`/`--download` on the public GGUF hash no payload |

The 128 HF table shards named by `model.safetensors.index.json` are excluded from
`source.weight_shards`; the manifest records the table identity instead.  A
metadata-only source still compiles the PLE branch from the small PLE weights.

## Host-only acceptance

- Qwen4 HF/GGUF metadata parsing: 40 trunk layers (GGUF `block_count=41` minus
  `nextn_predict_layers=1`), 30 linear + 10 full, hidden 2048, 16/2 heads, head
  dim 256, 256 experts top-8, vocab 248320, max positions 1048576, HC 4/256/8192,
  PLE 16 x 128 at trunk index 1, QSA 4/1/128/2048/4, MTP 1.
- 95-net plan: 2 embedding + 2 PLE + 40 block + 40 block_cache + 10 block_kv +
  1 lm_head.  No MTP/verify net.
- Signatures: blocks `[1,T,8192]`, positions `[4,T]`, PLE `ple_emb [1,T,2048]`,
  PLE history `[1,9,8192]`, lm_head `[1,1,8192]`, decode mask `[1,1,1,ctx+1]`.
- Memory: weights ~20.1 GB, 8K total ~20.7 GB, table excluded; bm1684x rejected,
  cv84x6 accepted; PLE state 294,912 bytes.
- Graph builder: 47 Qwen4 tests cover HC mix/combine, PLE key/value/gate/conv/
  history, dense FAttention, output HC mixer in `lm_head`, no indexer/table read,
  and no `gen_all_mlir`/`compile_all`/`execute_tasks`/`run`.
- Plan self-check: passes for the fixture inventory and fails on a wrong block
  width or a PLE net off layer 1; no-reference structural status is `skipped`
  with the exact reason.
- Compact tokenizer GGUF: `qwen4exp`, `pre=qwen4`, `n_tensors=0`, no table
  tensor/payload, vocab bounded by 248320, chat template preserved.
- Source policy: Swift `auto` -> BF16 exact finetune; base explicit ->
  `base_or_other`; public GGUF -> metadata path + typed weight error; no silent
  Swift -> base substitution.

## Mini/toy conversion (real, passed)

The real pinned-wheel lowering in `compiler/qwen4/real.py` subclasses the
installed `Qwen3_5Converter` and reuses its weight/linear/norm/MoE/MRoPE/
small-mask helpers.  The 4-layer mini Qwen4 HF fixture (hidden 64, 2 heads / 1
KV, head dim 32, 4 experts top 2, HC 4/8, PLE 16 x 8, dense-QSA fallback,
1 deferred MTP) was converted in `bmodel-tpu:m1`:

```text
ctx=128, chunk=64, history KV on, workers=1
output: out/qwen4-mini/
model.bmodel: 8,290,304 bytes
inventory: 14 nets
  embedding, embedding_cache,
  block_0, block_cache_0, ple_1, ple_cache_1,
  block_1, block_cache_1, block_2, block_cache_2,
  block_3, block_kv_3, block_cache_3, lm_head
plan self-check: pass (expected_nets=14, issues=[])
```

Measured `model_tool --info` highlights:

- blocks are `[1,T,256]` (4 HC streams of 64) and `position_ids [4,T]`;
- `ple_1`/`ple_cache_1` consume `ple_emb [1,T,128]` and `ple_history [1,9,256]`;
- `block_kv_3` is the only `block_kv` net (the only full-attention layer);
- `block_cache_3` has `attention_mask [1,1,1,129]` and history K/V;
- `lm_head` consumes `input_states [1,1,256]` and emits `token_id [1,1]`;
- no MTP/verify net and no PLE table tensor.

Hashes (final artifact):

```text
model.bmodel    ef582a4ddb0a93e98033fe2c03ae48bd00c145831f69833003f2f108465263be
tokenizer.gguf  fc635c9d6b2fc9996dbaecec345756db88d0e86b8072aeb77bca60e277fbaa70
manifest.json   caa8ecad733cc360eca7cee9f98358df1a1df5a10969c7614bc8b1c7df8b31e8
comparison.json cc84aca76dfbeffc46e37b79f8ce2cc97fdc819d875619ab9dbd05e9b5f26cb2
state.json      be5e376d9409dd5a83de0e83e00e5ec0b4b389a14f43929df12f19eb3edd0174
```

The mini is a converter-path proof, not a 35B quality/numeric result.
Numeric smoke/KLD are `skipped` with the existing no-device/no-logits reasons.

### Compiler image preparation used

`bmodel-tpu:m1` needed a small runtime preparation (not a model change):

```bash
apt-get install -y libexpat1 cmake
pip install flatbuffers
for f in libc.so.6 libm.so.6 libstdc++.so.6 libgcc_s.so.1; do
  rm -f /usr/local/lib/python3.10/site-packages/tpu_mlir/lib/third_party/$f
done
ldconfig
```

Without this, `model_deploy.py` fails on missing `libexpat`/`flatbuffers`, or
PPL JIT fails because the bundled older libc/libstdc++/libm shadow the system
ones.  The mini gate test was run with:

```bash
BMODEL_TOOLS_RUN_INTEGRATION=1 python -m pytest -q \
  tests/test_integration_qwen4.py::test_mini_qwen4_conversion_is_compiler_gated
# 1 passed
```

## Full 8K preflight

`not_attempted`.  Measured with the real 35B metadata fixture and the Swift
source identity:

```text
free_disk_bytes           61.67 GiB
qwen4_source_bytes       105.84 GiB (113.6 GB)
required_disk_bytes       43.98 GiB (generic preflight estimate)
qwen4_required_disk_bytes 128.23 GiB
recommended_disk_bytes   160.00 GiB
recommended_ram_bytes     32.00 GiB
host_available_bytes      12.53 GiB
ok                        False
reason: Qwen4 needs about 128.23 GiB free disk for the source, per-layer
artifacts, and temporary weights (measured free: 61.67 GiB); the HF 8K path
recommends at least 160.00 GiB free and 32.00 GiB RAM
```

The full 8K stage is therefore `not_attempted`; no 8K bmodel or numeric result
exists.  256K/1M are out of the M3 default matrix and are not claimed.

## ds4 metadata-only inspect

A compact `qwen4exp` GGUF (`n_tensors=0`, small synthetic tokenizer, no table)
was presented to the existing `ds4` binary:

```text
$ ds4 --inspect --tpu -m qwen4exp-tokenizer-compact.gguf
ds4: expected ssm.state_size=32 for Qwen3.8 Flash Next mini, got 16
exit=1
```

The rejection is recorded as the known metadata-only limitation.  The compact
artifact is not claimed as a weight source and no ds4 runtime weight support is
claimed.  `ds4_metadata_mode_required=true` is set on rejection; `config/`
remains the fallback.  `ds4.c` was not modified.

## Changes and scope

Only `bmodel-tools/` and `openspec/changes/add-bmodel-qwen4/` were modified.
`ds4.c`, `tpu/`, `reference/`, and existing main specs were not changed.
Generated `bmodel-tools/out/` artifacts remain gitignored.  The small synthetic
`qwen4exp` GGUF files used for the ds4 check are test inputs, not bmodels.

## Follow-ups for M4

See `follow-ups.md`:

- exact QSA (indexer + block top-k + per-query gather attention);
- `qwen4exp` GGUF weight reader (~23.56 GiB table-less source);
- MTP draft/verify execution;
- ds4 host gather/execution and the 9-row PLE history;
- full 8K on a >=160 GiB / >=32 GiB RAM host, then 256K/1M evaluation;
- rebuild the compiler image with `libexpat1`, `cmake`, `flatbuffers`, and
  non-shadowing system libc/libm/libstdc++/libgcc so the mini proof runs without
  the runtime preparation above.
