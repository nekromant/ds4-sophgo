# M2 follow-ups

These are deliberately **not** part of `add-bmodel-qwen36-moe` and are not
implemented in M2.

## 1. MTP with history KV

Upstream `tpu_mlir==1.31` v1 rejects `--mtp` together with `--use_history_kv`
(and also rejects `--do_sample`, LoRA, batch > 1, and multi-device for MTP).
M2 requires history KV, so MTP is recorded as `declared`/`deferred` (with
`weights_present` from the source index) and no `mtp_block`,
`mtp_block_cache`, `mtp_lm_head`, or `block_verify_i` nets are generated.

A future change may add MTP without history KV, or when upstream lifts the
combination. It must re-evaluate the extra ~40 verify nets and the draft
vocabulary size.

## 2. KLD / logits path

The default `lm_head` is the modern top-k `token_id` head, which exposes no
logits. M2 runs token/text smoke only through an existing Sophgo runtime and
records KLD as `skipped` with the exact reason unless the runtime exposes a
logits path. A future change may add a full-logits head plus an existing
runtime logit reader, or a device/simulator KLD harness. It must not add a
home-grown bmodel execution session.

## 3. ds4 metadata-only compact-GGUF inspect mode

The compact GGUF is metadata-only (`n_tensors=0`, `general.architecture=qwen35moe`).
The current ds4 `config_validate_model()` dispatches only
`deepseek41`/`glm-dsa`/`glm5-next`/`qwen4exp`/`mistral5`; a `qwen35moe` compact
GGUF is expected to be rejected before weight binding. M2 records the exact
rejection, sets `ds4_metadata_mode_required=true`, and keeps `config/`.
The metadata-only inspect mode remains a separate follow-up (same shape as the
M1 Qwen2 follow-up).

## 4. bm1684x 35B feasibility

The 35B int4 bmodel is roughly 20–22 GB plus KV state, so it does not fit a
16 GB bm1684x. M2 targets the public `cv84x6` 4-core builds and budget-checks
and rejects a bm1684x 35B request before compile. A future feasibility study
would need a smaller/quantized variant, a larger device, or external-weight
streaming (which is also out of scope).

## 5. 256K reference and long-context evidence

The public Qwen3.6 references are 2048-context and 131072-context `cv84x6`
history builds. There is no public 256K reference. M2 compares 256K
architecture-scoped against the 131072 build if available, runs a single-layer
compile probe, and records `not_attempted`/`failed` if the caps are exceeded.
It never claims a 256K artifact or exact 256K structural parity without one.

## 6. Exact-finetune GPTQ layout verification

The primary pre-quantized source is the exact-finetune GPTQ-Int4 repo. The
apply agent must verify on one full-attention and one linear layer that the
installed `Qwen3_5Converter` can read its qweight/scales/qzeros/dynamic layout.
If not, use the documented AutoRound or GGUF fallback explicitly; do not
silently re-quantize the BF16 checkpoint or substitute the base model.
