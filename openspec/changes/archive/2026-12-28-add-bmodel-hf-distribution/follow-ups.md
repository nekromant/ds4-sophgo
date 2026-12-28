# M4 distribution follow-ups

These items are deliberately outside the M4 acceptance.  None is claimed by the
staging metadata, model card, or integration report.  M4 does not upload
anything and does not modify `ds4.c`.

## HF credentials, destination, and license approval

M4 implements the publisher and verifies a local staging tree.  An actual
upload still needs:

- an operator-chosen HF org/repo id for the two M4 artifacts
  (`bmodel-qwen36-35b-a3b-8k-cv84x6` and `bmodel-qwen4-mini-128-cv84x6`
  recommended, but not assumed);
- a token with write access (never committed or logged);
- explicit license/redistribution approval recorded through
  `--approve-license`;
- a decision on whether a bmodel derived from the gated Swift Qwen4 finetune may
  be redistributed under its Apache-2.0 metadata.

Until those exist, `bmodel-publish` remains in dry-run mode and
`distribution.json.publication.license_approval` stays `pending`.

## ds4 metadata-only TPU inspect/load

### Exact current behavior (`ds4.c`, M4 read-only)

`config_validate_model()` dispatches only `deepseek41`, `glm-dsa`, `glm5-next`,
`qwen4exp`, and `mistral5`. Any other `general.architecture` (including
`qwen2`, `qwen35moe`, or a generic compact GGUF) falls through to
`config_validate_deepseek4_model()` and fails on missing `deepseek4.*` keys.
The observed Qwen3.6 rejection is:

```text
ds4: required metadata key is missing: deepseek4.block_count
```

Even `qwen4exp` validates the embedding length against the three compiled Qwen4
shapes and requires exact HC/PLE/QSA/SSM/attention metadata. The M3 compact mini
GGUF was rejected with `expected ssm.state_size=32 ... got 16`, showing that a
metadata-only artifact can fail family shape validation even when the header and
tokenizer are valid.

`--inspect` still calls `model_open()` and `config_validate_model()` before the
inspect return. The TPU engine options use `DS4_N_LAYER`, `DS4_N_EMBD`, and
`DS4_MODEL_VARIANT`. With `n_tensors=0` there is no executable model and no
runtime claim.

### Minimal follow-up (`add-ds4-metadata-inspect`, separate change)

Do **not** modify `ds4.c` in M4. A separate change should:

1. After `model_open()`, detect
   `opt.inspect_only && backend == DS4_BACKEND_TPU && model.n_tensors == 0`.
2. Skip `config_validate_model()` and family shape selection for that case.
3. Print a generic GGUF/tokenizer summary from metadata and, with `--bmodel`,
   parse and print the bmodel memory/device status without opening a session.
4. Report an explicit `metadata-only inspect` status that distinguishes a valid
   metadata GGUF from an executable model, with a documented exit-code policy.
5. Never open a session, never infer, and never claim weight support.

`bmodel-fetch` prints the current `--inspect` command and the expected rejection
warning. `config/` is a converter/reproduction fallback, not a ds4 `-m`
substitute.

## Draft proposal: `add-ds4-metadata-inspect` (not applied)

```text
## Why
The M4 baseline/mini repos publish compact metadata GGUFs with n_tensors=0.
Current ds4 --inspect rejects them before the metadata-only inspect path can
report what was downloaded: unknown architectures fall through to DeepSeek
validation, and qwen4exp requires exact compiled shapes.

## What Changes
- Add a metadata-only branch after model_open() for
  inspect_only && backend == TPU && n_tensors == 0.
- Generic summary: architecture, key/tensor counts, file size, tokenizer
  presence, and optional bmodel parse/memory/device status.
- Explicit status and exit code; never open a session or infer.
- No change to weight loading, runtime execution, or generation.

## Capabilities
- Modified: ds4 inspect/load boundary (or a new ds4-metadata-inspect capability).

## Tasks (draft)
1. Add the branch and generic summary without changing normal model loading.
2. Add CLI tests for n_tensors=0, unknown architecture, qwen4exp mismatch, and
   the explicit metadata-only status.
3. Keep all execution/inference paths untouched and skip on non-TPU backends.
```

This is a draft only. It is not a new `openspec/changes/` apply item in M4.

## Full Qwen4 8K

The full Qwen4 8K artifact remains `not_attempted` on the M3/M4 apply host:

```text
free disk:        61.67 GiB
required disk:    128.23 GiB (>=160 GiB recommended)
available RAM:    ~12.5 GiB (32 GiB recommended)
```

The larger-host path is the HF Swift BF16 source (~113.6 GB) or a pre-quantized
Qwen4 source, `ctx=8192`, `chunk=2048`, history KV, `--tokenizer-gguf` from the
authoritative `qwen4exp` GGUF, the full 95-net conversion, `model_tool`
inspection, and a passing plan self-check. Only then can a `target_model`
staging tree be produced and published. No Qwen3.6 bmodel is relabeled as
Qwen4.

## Draft proposal: full-Qwen4 8K larger-host run (not applied)

```text
## Why
M4 publishes only the Qwen3.6 baseline and the Qwen4 mini proof. The real
95-net, ctx=8192 Qwen4 artifact requires disk/RAM the apply host does not have.

## What Changes
- Add a documented larger-host run: >=160 GiB free disk, >=32 GiB RAM.
- Use the authoritative qwen4exp tokenizer via --tokenizer-gguf.
- Record the exact source/revision/recipe and plan self-check.
- Publish only after the target_model gate passes and license approval exists.

## Tasks (draft)
1. Provision the larger host and retain the source or pre-quantized weights.
2. Convert/inspect/self-check the 95-net ctx=8192 artifact.
3. Run bmodel-publish dry-run, review the card, obtain approval, then fetch.
```

## `qwen4exp` GGUF weight reader

The smallest identified Qwen4 weight source is the public GGUF without its
table (~23.56 GiB, Q4_K routed + BF16 rest). M3/M4 have no GGUF weight reader and
do not verify the Q4_K packing/name mapping. A follow-up should:

- add a `qwen4exp` weight reader that maps the HF/Qwen4 tensor names;
- split the fused HC `(8192,260)` down+inject tensor at column 256;
- validate expert packing against the HF layout;
- record the table separately and never copy it into the bmodel.

Until then, the public GGUF is metadata/tokenizer/table only, and direct Qwen4
GGUF conversion fails with the typed `Qwen4GGUFWeightsNotImplemented` error.

## Draft proposal: `qwen4exp` GGUF weight reader (not applied)

```text
## Why
The table-less qwen4exp GGUF is the smallest identified Qwen4 weight source,
but M3/M4 intentionally implement no GGUF weight loader.

## What Changes
- Add a qwen4exp weight reader with tensor-name/packing validation.
- Split the fused HC tensor at column 256 and map routed/shared expert weights.
- Never load or copy the external PLE table.
- Gate on plan/self-check and a small real conversion before a full run.

## Tasks (draft)
1. Implement and unit-test name/packing/shape mapping with synthetic tensors.
2. Prove a tiny real conversion through the pinned compiler.
3. Record the larger-host full run as a separate follow-up.
```

## Exact QSA, MTP, and host PLE gather

M4 prepares only a Qwen4 mini proof and a Qwen3.6 baseline for publication.  It
does not claim:

- exact QSA (the bmodel uses dense gated GQA, exact only to the 2048-token
  budget; exact block top-k/per-query gather is a follow-up);
- MTP/draft-verify nets (MTP remains `declared/weights_present/deferred`);
- ds4 host PLE gather, the 9-row PLE history, `[4,T]` positions, or execution;
- numeric parity/KLD without a device and a logits path.

## Packaging/ops follow-ups

- Optionally use `HF_HUB_ENABLE_HF_TRANSFER=1` and resumable upload for the
  21.65 GB baseline; verify the final commit and re-run `bmodel-fetch` from a
  clean cache.
- Consider a `--sanitize-paths` packaging option for informational manifest/
  state fields (currently published as-is for hash integrity; they contain no
  credentials).
- Consider a single multi-artifact repo only if a future need outweighs the
  simpler one-repo-per-bmodel verification and label gate.
