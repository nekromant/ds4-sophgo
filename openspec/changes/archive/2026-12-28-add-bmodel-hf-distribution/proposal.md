## Why

M2 produced a real 21.65 GB Qwen3.6-35B-A3B 8K bmodel (93 nets) and M3 produced a
real 8.29 MB mini Qwen4 bmodel (14 nets), but both are stranded in gitignored
local output directories.  ds4 users cannot pull them, cannot verify them, and
cannot tell which artifact is a public-analogue baseline, which is a converter
proof, and which Qwen4-35B artifact does not exist yet.  M4 turns those local
artifacts into an honest, verifiable Hugging Face distribution while keeping the
unavailable full Qwen4 8K clearly unclaimed.

## What Changes

- Add a **distribution contract**: a required artifact set (`model.bmodel`,
  compact `tokenizer.gguf`, `manifest.json`, `config/`, `comparison.json`,
  model card, checksums, LICENSE/NOTICE) plus an optional `state.json` and
  provenance/log subset.  Intermediates (`layers/`, source shards, tree
  scratch, per-net bmodels) are never published.
- Add a separate **`bmodel-publish`** entry point (not a fourth
  `bmodel-tools` mode) that validates a local output directory, builds a
  staging tree, writes a model card and `CHECKSUMS.sha256`, and uploads to a
  configurable HF repo.  Dry-run/local staging is the default; upload requires
  an explicit `--upload` plus a resolved repo id and HF token.  It refuses a
  mismatched manifest/artifact hash and refuses to publish an unlabeled or
  mislabeled model.
- Add a separate **`bmodel-fetch`** entry point that snapshots the published
  repo into the HF cache, verifies the manifest and uploaded SHA-256 values,
  stages a loadable directory, and prints the `ds4` invocation.  It is
  dry-run-capable, offline-verifiable from a local snapshot, and works for the
  Qwen3.6 8K baseline, the Qwen4 mini proof, and a future full Qwen4 8K.
- Prepare exactly two artifacts for publication in M4: the **Qwen3.6 8K
  public analogue** (labeled baseline, not Qwen4) and the **Qwen4 mini converter
  proof** (labeled proof, 14 nets, not 35B quality).  The actual upload remains
  gated on credentials/approval.  **No full Qwen4 8K bmodel is published or
  claimed**, because it was `not_attempted` on this host (61.67 GiB free disk
  vs ~128 GiB required, ~12.5 GiB RAM vs 32 GiB recommended).
- Document the **full-Qwen4 path**: larger-host requirement (>=160 GiB free
  disk, >=32 GiB RAM), the `qwen4exp` GGUF weight-reader follow-up, and the
  `--tokenizer-gguf` authoritative tokenizer path.
- Document and specify, but do not implement, the minimal **ds4 metadata-only
  TPU inspect/load** follow-up: skip family-specific `config_validate_model()`
  when `inspect_only && backend == TPU && n_tensors == 0`, and report generic
  GGUF metadata/tokenizer/BModel information without claiming execution.
  `ds4.c` is not modified by M4.
- Record license and redistribution provenance: Qwen3.6 finetune, Qwen4 Swift
  finetune/base, and Qwen4 GGUF are Apache-2.0 per HF metadata; `tpu_mlir` is
  BSD-2-Clause; vendored `libsophon` is Apache-2.0.  Publishing remains gated
  on explicit operator approval; M4 creates the NOTICE/model-card text and does
  not upload anything.

## Capabilities

### New Capabilities

- `bmodel-distribution`: HF repository layout, required/optional artifact set,
  labels, checksums, model-card/NOTICE content, dry-run-first publish workflow,
  verified fetch/stage workflow, reproducibility metadata, and network-free
  tests with mocked HF APIs.

### Modified Capabilities

None.  The existing `bmodel-tools` three-mode CLI and manifest v1 contract are
consumed unchanged; publication and fetch are separate entry points.  The ds4
metadata-only inspect limitation is recorded as a follow-up, not a requirement
change in this change.

## Impact

- Affects `bmodel-tools/` packaging: new `scripts/publish_hf.py` /
  `scripts/fetch_bmodel.py` (or `bmodel_tools.distribution` helpers plus thin
  script entry points), small packaging metadata for `huggingface_hub`, docs,
  and tests.  `bmodel-tools` keeps exactly three modes.
- Adds no new model source, no weight conversion, no device dependency, and no
  runtime bmodel execution.  Unit tests use a fake HF API and temporary
  directories; no network, token, multi-GB model, or upload is needed.
- Generated `bmodel-tools/out/` artifacts remain gitignored and are never
  committed to this repository.  M4 publishes (in a later approved run) to an
  external HF repo only.
- Non-goals: actual upload without credentials/approval, a full Qwen4 8K
  artifact on this host, exact QSA/MTP, ds4 runtime inference or host gather,
  TP/PP, vision, and SSD streaming.
