# M1 follow-ups

These are deliberately **not** part of `add-bmodel-first-target` and were not
implemented in M1.

## 1. ds4 metadata-only compact-GGUF inspect mode (separate proposal)

**Why:** the compact HF-tokenizer artifact is metadata-only (`n_tensors = 0`).
The current ds4 `config_validate_model()` dispatches only `deepseek41`,
`glm-dsa`, `glm5-next`, `qwen4exp`, and `mistral5`; any other
`general.architecture` falls through to DeepSeek validation. A `qwen2` compact
GGUF is therefore expected to be rejected before any weight binding.

**Proposed minimal change (not applied):**

- In the inspect path only (`opt.inspect_only && backend == TPU`), if
  `n_tensors == 0`, skip family-specific weight/shape validation.
- Require only `general.architecture` and generic `<arch>.*` dimensions
  (`block_count`, `embedding_length`, `attention.head_count`,
  `attention.head_count_kv`, `attention.key_length`, `context_length`,
  `feed_forward_length`, `rope.freq_base`) plus tokenizer arrays.
- Report metadata without binding weights, and print an explicit
  “metadata-only / no tensors” banner.
- Keep the normal (non-inspect or tensor-bearing) path unchanged.

**M1 behavior:** record the exact inspect stdout/stderr in
`logs/ds4_inspect.txt`, keep the `config/` fallback, and add
`ds4_metadata_mode_required` to `comparison.json`. M1 must not modify `ds4.c`,
`tpu/`, or `reference/`.

## 2. Numeric parity on hardware (M2)

M1 implements only an optional smoke check through an existing device or
upstream simulator/`model_runner.py`, configured with
`BMODEL_TOOLS_NUMERIC_COMMAND`. It does not add a home-grown bmodel execution
session. A real fixed-prompt numeric acceptance gate belongs in M2/hardware.

## 3. Reference fallback path

If the primary `qwen2.5-1.5b_int4_seq2048_1dev.bmodel` cannot be obtained, the
local `qwen2-7b_int4_seq512_1dev.bmodel` with `Qwen/Qwen2-7B-Instruct` is only an
explicit fallback (`ctx = 512`, different dimensions/memory). The report must
record the substitution; it is never a silent primary-target replacement.

## 4. Manifest schema version decision

M1 keeps `manifest_version: 1` and adds validated optional `source.weight_shards`,
`compile`, and `comparison` sections. If ds4 needs a different schema, that is a
separate change.
