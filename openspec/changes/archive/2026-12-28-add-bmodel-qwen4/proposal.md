## Why

M2 proved the Qwen3.6 hybrid MoE route and produced a 93-net `cv84x6` bmodel, but the actual project target is `ukisai/Swift-Qwen4-35B-A3B`, which adds three architectural pieces the Qwen3.6 graph does not have: 4-stream hyper-connections (HC), a 41 GB hashed n-gram/PLE table at trunk layer 1, and a QSA sparse-attention indexer. The upstream `Qwen3_5Converter` cannot express these. Without this change the project cannot produce an honest Qwen4 bmodel, cannot tell ds4 what to gather from the table, and cannot state which Qwen4 semantics are exact versus approximated.

## What Changes

- Add a **Qwen4-35B-A3B target** (`model_type=qwen4_moe`, GGUF `qwen4exp`) with 40 trunk layers + 1 deferred MTP layer, hidden 2048, 16 heads, 2 KV heads, head dim 256, 256 experts top-8, MoE/shared intermediate 512, vocab 248320, max positions 1048576, 30 linear + 10 full-attention layers, HC 4 streams / low-rank 256, PLE 16 heads × 128 dim at HF layer 2 / trunk index 1, and QSA 4 query heads / 1 KV head / 128 dim / budget 2048 / compress ratio 4.
- Add a **local Qwen4 graph builder** selected by the compiler adapter. It reuses the pinned wheel's attention, linear-attention, MoE, norm, and MLIR helpers where possible, and adds the HC mixer, the PLE branch, the output HC mixer, and the hybrid net plan. It never calls `gen_all_mlir()`, `compile_all()`, `execute_tasks()`, or `run()`.
- Change the per-layer residual contract for Qwen4 from a single `[1,T,2048]` stream to a 4-stream `[1,T,8192]` contract. Each block performs the HC attention mixer, attention, HC combine, HC FFN mixer, MoE, and HC combine; the final output mixer is folded into `lm_head`.
- Add **two PLE nets** (`ple_1`, `ple_cache_1`) that consume host-gathered rows (`ple_emb [1,T,2048]`) plus a 9-row PLE conv history, and never include the 41 GB table. The bmodel is structurally complete without the table; execution requires the host to gather rows from the GGUF/host table using the manifest contract.
- Add **QSA as a dense-prefix approximation** for the first bring-up. The full-attention nets use dense gated GQA over history, which is exact only up to the 2048-token QSA budget. The manifest records `qsa.mode="dense_fallback"`, `qsa.exact=false`, the budget, and the limitation. Exact QSA is a follow-up, not claimed in M3.
- Add **Qwen4 model-info, memory, source, manifest, comparison, and tokenizer** support: parse the nested HF config and `qwen4exp` GGUF metadata, plan the 95-net set, estimate weights/KV/PLE state while excluding the table, record the external table identity, synthesize or copy a `qwen4exp` compact tokenizer GGUF (`n_tensors=0`), and add a plan self-check that is the hard gate when no Qwen4 bmodel reference exists.
- Add a **staged acceptance matrix** for Qwen4: metadata/tokenizer/GGUF + HC/PLE/QSA structural and mini/toy conversion tests first; then a full 8K attempt gated by source access, ≥160 GB free disk, host RAM, compiler, and (optionally) a device. A stage that cannot run is recorded `not_attempted`/`failed` with the exact reason and is never claimed.
- Defer MTP (layer 40), exact QSA, ds4 runtime execution, vision, TP/PP, SSD streaming, and HF publication.

## Capabilities

### New Capabilities

None. The work extends the existing `bmodel-tools` contract.

### Modified Capabilities

- `bmodel-tools`: conversion gains a Qwen4-35B-A3B route with a local Qwen4 graph builder, 4-stream HC residuals, host-gathered PLE nets, a dense-QSA approximation with an explicit limitation, a 95-net hybrid plan, Qwen4 model-info/source/memory support, a table-excluding manifest and compact tokenizer GGUF, a plan self-check for the no-reference case, and a source/gated acceptance matrix.

## Impact

- Affects `bmodel-tools/` only: `info.py`, `defaults.py`, `memory.py`, `source.py`, `manifest.py`, `gguf_writer.py`, `convert.py`, `compiler/{adapter,recipe,deploy,inspect}.py`, a new local Qwen4 converter/graph module, `compare/structural.py`, tests, and docs. The public CLI keeps exactly three modes; new options are conversion-only.
- Adds Qwen4 source identities: the public HF finetune `ukisai/Swift-Qwen4-35B-A3B` (33 shards, ~113.6 GB, BF16 56.8 B params, Apache-2.0; the HF API reports `gated:false`), the base `Qwen/Qwen4-35B-A3B`, and the public GGUF `antirez/qwen4-35b-a3b-gguf` (Q4_K routed, 61.7 GiB including the BF16 table; ~23.56 GiB excluding it) as the metadata/tokenizer/table source. Explicit base or pre-quantized sources are recorded as a weight-identity mismatch; no silent substitution.
- Adds a 41 GB-class external table and a ~21–22 GB bmodel. The design defines the table/bmodel split, the host/device budgets, the source disk budget, and the full-8K gate. No weight redistribution is added.
- `ds4.c`, `tpu/`, and `reference/` remain unchanged. The bmodel's PLE/QSA/runtime contracts are recorded for the ds4 follow-up; ds4 execution is not implemented or claimed.
- Non-goals: exact QSA, MTP execution, vision, HF publication (M4), TP/PP, SSD streaming, ds4 runtime execution, and a device KLD harness.
