# Qwen4-35B-A3B M3 follow-ups

These items are deliberately outside the M3 acceptance.  None is claimed by the
current manifest, comparison, README, or integration report.

## Exact QSA

M3 compiles dense gated GQA over history for the 10 full-attention layers.  This
is exact only up to the 2048-token QSA budget.  A follow-up must add the indexer
q/k/norm weights, the 4-token block pooling, the top-512 block selection, and a
per-query gathered attention path.  Existing `FAttentionOp` consumes a dense
history, so this likely needs a custom op or a host two-pass contract (bmodel
emits block scores, host selects, bmodel runs masked dense attention).  Until
then, `qsa.exact=false`, `qsa.indexer_weights_included=false`, and no Qwen4
parity or KLD claim is valid.

## `qwen4exp` GGUF weight reader

The smallest identified weight source is the public GGUF without its table
(~23.56 GiB; Q4_K routed + BF16 rest).  M3 has no GGUF weight reader and does not
verify the Q4_K packing/name mapping.  Direct GGUF weight conversion fails with
the typed `Qwen4GGUFWeightsNotImplemented` error.  A follow-up should add a
`qwen4exp` reader, map the fused HC `(8192,260)` down+inject tensor by splitting
at column 256, and validate the expert packing against the HF layout.

## MTP

MTP (trunk layer 40 / `nextn_predict_layers=1`) is recorded
`declared/weights_present/deferred`.  No `mtp_block`, `mtp_block_cache`,
`mtp_lm_head`, or `block_verify_*` net is planned.  The existing upstream v1
rejects MTP with history KV.  Implementing MTP requires separate state/KV and a
draft/verify execution contract.

## ds4 host gather and execution

M3 does not modify `ds4.c`.  The bmodel expects the host to compute the 16
n-gram row ids with the Qwen4 hash (EOS 248044, three layer multipliers, 16 head
offsets/vocab sizes), gather 16 x 128 values per token from the external table,
and pass them as `ple_emb [1,T,2048]`.  It also needs to maintain the 9-row
`ple_history [1,9,8192]`, chain `ple_1` before `block_1`, and supply
`position_ids [4,T]` with a zero fourth section.  The manifest records the
contract but does not claim ds4 execution.

## Full Qwen4 8K and 256K/1M

The HF 8K path needs about 128 GiB free disk (measured requirement) and
recommends >=160 GiB plus >=32 GiB RAM.  The apply host measured 61.67 GiB free
and ~12.5 GiB available RAM, so the full 8K stage is `not_attempted` with the
measured reason.  256K/1M are out of the M3 default matrix and are not claimed.
A follow-up should run the full 8K conversion on a larger host, inspect the 95
nets, run the plan self-check, and only then consider exact QSA and a device KLD
harness.

## Real pinned-wheel MLIR lowering

Completed in M3.  `compiler/qwen4/real.py` subclasses the pinned
`Qwen3_5Converter`, reuses its `linear`, `rms_norm`, `moe`/`mlp`, MRoPE,
small-mask, and weight-loading helpers, and adds real top-op HC/PLE/dense-QSA/
linear-attention/output-mixer sequences.  A 4-layer mini bmodel was compiled at
`ctx=128`, `chunk=64` with 14 nets and a passing plan self-check.  The semantic
recorder remains only for `semantic_only=True` host unit tests.

The compiler image `bmodel-tpu:m1` still needs a small runtime preparation for
`model_deploy.py`/PPL: install `libexpat1`, `cmake`, and `flatbuffers`, and
remove the bundled older `third_party` `libc`/`libm`/`libstdc++`/`libgcc_s`
copies so the system versions are used.  See the integration report for the
exact commands.  Rebuilding the compiler image with these prerequisites is a
follow-up, not a model limitation.
