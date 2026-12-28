## Context

M0–M3 built a converter that writes a stable artifact directory, but every
artifact is local and gitignored.  The M2 8K baseline is a real 21,653,549,056-byte
`cv84x6` `model.bmodel` with 93 nets and a compact `tokenizer.gguf`; the M3
Qwen4 mini is a real 8,290,304-byte, 14-net converter proof.  Neither can be
discovered, downloaded, or verified by another ds4 operator, and neither has a
model card that distinguishes it from the actual Qwen4-35B target.

The M3 change explicitly deferred HF publication.  M4 now needs an honest
distribution layer:

- a deterministic, validated staging format and model card;
- a publish path that defaults to local dry-run and never assumes credentials;
- a fetch path that verifies hashes and prints the ds4 command;
- clear labels for a Qwen3.6 **public analogue baseline** and a Qwen4 **mini
  converter proof**, with no fake full Qwen4 8K;
- a documented ds4 metadata-only inspect limitation and a minimal follow-up.

Constraints:

- Only `bmodel-tools/` and OpenSpec artifacts change.  `ds4.c`, `tpu/`, and
  `reference/` are read-only; M4 does not implement runtime execution.
- `bmodel-tools` keeps exactly three modes (`--info`, `--download`,
  `--convert`).  Publication and fetch are separate entry points.
- `manifest.json` v1 remains output-only and unchanged.  Publication consumes it.
- No source weights, bmodels, or generated `out/` content are committed to this
  repository.  M4 does not upload anything.
- The apply host cannot produce a full Qwen4 8K bmodel (61.67 GiB free disk vs
  ~128 GiB measured requirement; ~12.5 GiB available RAM vs 32 GiB recommended).
- Unit tests must run without network, a token, a device, or a multi-GB model.

## Goals / Non-Goals

**Goals:**

- Define the HF repository layout and required/optional artifact set for one
  bmodel artifact per repo.
- Add `bmodel-publish` with validation, dry-run/local staging by default, and an
  explicit upload gate requiring a repo id, token, and `--upload`.
- Add `bmodel-fetch` with `snapshot_download`, distribution/checksum
  verification, cache-aware staging, and a printed ds4 invocation.
- Generate an honest model card and NOTICE/checksums from manifest/comparison
  metadata; refuse mislabeled or unlabeled artifacts.
- Publish the Qwen3.6 8K baseline and Qwen4 mini proof; never publish a fake
  Qwen4 8K.
- Record exact reproduction metadata and the larger-host follow-up for the full
  Qwen4 8K.
- Specify the minimal ds4 metadata-only inspect change as a separate follow-up.

**Non-Goals:**

- Any actual upload to Hugging Face in M4.
- A full Qwen4 8K/256K/1M artifact on this host.
- Exact QSA, MTP execution, vision, TP/PP, SSD streaming, or expert streaming.
- ds4 runtime inference, host PLE gather, KV payload I/O, or a TPU executor.
- Modifying `ds4.c`, `tpu/`, `reference/`, or the `bmodel-tools` three-mode CLI.
- Re-quantizing, re-combining, or rewriting the bmodel/manifest during publish.

## Decisions

### D1. New capability and separate entry points

Create a new `bmodel-distribution` capability instead of extending the large
`bmodel-tools` spec.  The implementation lives under `bmodel-tools/` as a small
library (`bmodel_tools/distribution/{package,publish,fetch,model_card,verify}.py`)
with thin script entry points:

```text
bmodel-publish   -> bmodel_tools.distribution.publish:main
bmodel-fetch     -> bmodel_tools.distribution.fetch:main
```

They are installed as separate console scripts, not added to
`bmodel-tools`'s mutually exclusive modes.  `bmodel-tools` imports no
publication code on its normal paths.

Alternatives considered:

- **A fourth `bmodel-tools` mode.** Rejected: the M0–M3 spec and tests assert
  exactly three modes; publication is a different lifecycle and credential
  boundary.
- **Commit a staging tree to this repository.** Rejected: 21.65 GB exceeds repo
  and review limits; `out/` is intentionally gitignored.
- **Use `huggingface-cli upload` directly.** Rejected: no artifact validation,
  no manifest/hash gate, and no honest model card.

### D2. One artifact set per HF repo, root-level layout

Each published bmodel gets its own model repo.  The repo id is configurable and
must be supplied explicitly for staging and upload.  The recommended names are:

```text
<org>/bmodel-qwen36-35b-a3b-8k-cv84x6      # Qwen3.6 public analogue baseline
<org>/bmodel-qwen4-mini-128-cv84x6         # Qwen4 converter proof
<org>/bmodel-qwen4-35b-a3b-8k-cv84x6       # future full target; not published in M4
```

Root layout:

```text
README.md                 # model card
LICENSE                   # Apache-2.0 text for the distributed artifact
NOTICE                    # source/license attribution and limitations
CHECKSUMS.sha256          # sha256sum-compatible, every published file
distribution.json         # machine-readable publication contract, version 1
model.bmodel
tokenizer.gguf
manifest.json
config/                   # config.json, generation/tokenizer/chat-template files
comparison.json
state.json                # optional but recommended
logs/model_tool_info.txt  # optional
logs/ds4_inspect.txt      # optional
```

Required: `model.bmodel`, `tokenizer.gguf`, `manifest.json`, `config/`,
`comparison.json`, `README.md`, `LICENSE`, `NOTICE`, `CHECKSUMS.sha256`,
`distribution.json`.  Optional: `state.json`, the two logs, and additional
config files already copied by the converter.  A source shard, `layers/`,
`tree/`, `combine-tmp/`, per-net bmodel, MLIR, npz, or any `*.safetensors` file
MUST be rejected, even if it is under the output directory.

One repo per artifact avoids ambiguous "which bmodel is at this path" fetch
behavior and lets a future full Qwen4 8K exist without overwriting the baseline
or prototype.  A single repo with subdirectories was considered and rejected for
M4 because it complicates verification, the ds4 command, and the label gate.

The bmodel/tokenizer are ordinary HF files; `huggingface_hub` handles large
blobs through LFS and resumable uploads.  The staging tree never authors an LFS
pointer manually, and fetch verifies the resolved file's size/SHA-256, not a
pointer body.

### D3. `distribution.json` and checksum contract

`distribution.json` is generated, deterministic, and versioned:

```json
{
  "distribution_version": 1,
  "kind": "public_analogue_baseline",
  "hf_repo": "<org>/bmodel-qwen36-35b-a3b-8k-cv84x6",
  "created_at": "...",
  "artifact": {
    "model_name": "...",
    "architecture": "qwen3_5_moe",
    "target_chip": "cv84x6",
    "ctx": 8192,
    "nets": 93,
    "bmodel": {"path": "model.bmodel", "bytes": 21653549056,
               "sha256": "sha256:67bb..."},
    "tokenizer_gguf": {"path": "tokenizer.gguf", "bytes": 10943752, "sha256": "..."},
    "manifest": {"path": "manifest.json", "sha256": "..."},
    "comparison": {"path": "comparison.json", "sha256": "..."}
  },
  "provenance": {
    "source_repo": "...",
    "source_revision": "...",
    "source_quant": "gptq-int4",
    "tool": "bmodel-tools 0.1.0",
    "python": "3.10.12",
    "tpu_mlir": "v1.31-20261130",
    "combine_mode": "two_level_tree",
    "reproduction_command": "..."
  },
  "publication": {
    "status": "staged",
    "license_approval": "pending",
    "approval_note": null
  },
  "target_gap": {
    "full_qwen4_8k": {
      "status": "not_available",
      "reason": "needs ~128.23 GiB free disk (>=160 GiB recommended) and >=32 GiB RAM; host measured 61.67 GiB free and ~12.5 GiB available",
      "required": ["95 nets", "ctx=8192", "plan self-check pass", "authoritative qwen4exp tokenizer"]
    }
  },
  "labels": {
    "is_target_model": false,
    "is_full_qwen4": false,
    "runtime_execution": "not_implemented",
    "numeric_parity": "skipped",
    "qsa": "not_applicable",
    "mtp": "not_applicable",
    "ple_table": "not_applicable"
  },
  "files": [{"path": "...", "bytes": 0, "sha256": "sha256:..."}]
}
```

`kind` is one of `public_analogue_baseline`, `converter_proof`, or
`target_model`.  The label block is mandatory and is what prevents a Qwen3.6
artifact from being presented as Qwen4, or the mini proof from being presented
as 35B quality.

`CHECKSUMS.sha256` is a sorted `sha256sum`-compatible list of every published
regular file except itself.  `distribution.json` repeats the hash of each
required artifact so a fetch can verify without trusting the checksum file
alone.  `distribution.json` does not hash itself in its own `files` list
(avoiding a circular hash); `CHECKSUMS.sha256` does include `distribution.json`.
Both files are written atomically and deterministically (sorted keys,
sorted file order, LF, no timestamps in the checksum body).

The publish validator computes hashes from the actual files and cross-checks the
bmodel against, in order, `comparison.target.sha256`,
`manifest.stages.<ctx>.bmodel_sha256`, and an explicit
`--expect-bmodel-sha256`.  If none of those sources exists, or the values
disagree, publication fails.  It also checks the actual bmodel size against
`manifest.compile.combined_bmodel_bytes` when that field is present, the
artifact path set, the net count, and that `comparison` records a
structural/self-check result.  An explicit `--allow-unhashed` is not provided; a
mismatched or unverifiable artifact is a hard failure.

### D4. Publish workflow: dry-run by default, explicit upload gate

CLI:

```text
bmodel-publish --input <output-dir> --repo-id <org>/<repo> \
  --kind public_analogue_baseline|converter_proof|target_model \
  [--staging DIR] [--revision main] [--source-repo REPO] \
  [--expect-bmodel-sha256 HASH] \
  [--upload [--approve-license NOTE]] [--create-repo] \
  [--model-name TEXT] [--print-plan] [--force]
```

Default behavior (no `--upload`):

1. Resolve and validate `manifest.json` with the existing
   `bmodel_tools.manifest.validate_manifest()`.
2. Check required files and the allowlist; reject forbidden intermediates.
3. Verify artifact hashes/sizes as in D3.
4. Resolve `provenance.source_repo` from `--source-repo` when supplied, else
   from a manifest `source.id` that is an HF repo id, else `local`.  The card
   shows this identity, the manifest revision (which may be `local`), and the
   shard hashes, so a local conversion is never presented as an HF revision.
5. Generate `README.md`, `NOTICE`, `LICENSE`, `distribution.json`,
   `CHECKSUMS.sha256`, and the optional file copy into a staging directory
   (default `<input>/dist/<repo-slug>/`).
6. Print the file plan, total bytes, LFS-sized files, labels, and the exact
   upload command; exit 0 without any network call.

Upload behavior (`--upload`):

- Requires `--repo-id`, a resolved token from `--token`/`HF_TOKEN`, an explicit
  `--approve-license` note, and a successful staging validation.  The approval
  note is recorded in `distribution.json` and the model card; without it, upload
  is refused even when a token is present.
- Calls `HfApi.create_repo(repo_id, repo_type="model", exist_ok=True)` only when
  `--create-repo` is explicit; otherwise the repo must already exist and be
  writable.
- Uploads the staging folder once with `HfApi.upload_folder(...,
  repo_type="model", revision=..., commit_message=...)`.  It does not use git,
  does not commit to this repository, and never logs the token.
- Re-validates the staged hashes immediately before upload and prints the
  resulting commit/revision.
- Refuses to upload when `README.md` lacks the mandatory label section, when
  `distribution.json` kind/labels are inconsistent with the manifest, or when
  the bmodel is a Qwen4 artifact that does not pass the Qwen4 self-check.

The tool is idempotent: a repeated dry-run produces byte-identical
`distribution.json` and `CHECKSUMS.sha256` for the same inputs.  `--force` only
allows replacing an existing staging directory; it never bypasses a hash or
label failure.

Alternatives considered:

- **Upload from `bmodel-tools --convert` automatically.** Rejected: conversion
  is already long-running and credential-free; publication must be a separate,
  reviewable step.
- **Require `--upload` but default to the real repo.** Rejected: the default must
  be safe and local; an operator must name the destination and provide a token.

### D5. Fetch workflow: download, verify, stage, print ds4

CLI:

```text
bmodel-fetch <repo-id> [--revision main] [--local-dir DIR] \
  [--from-dir DIR] [--ds4-gguf PATH] [--verify-only] [--allow-partial] [--json]
```

Behavior:

1. Fetch the small metadata files first (`distribution.json`,
   `CHECKSUMS.sha256`, `README.md`) with `hf_hub_download`, validate
   `distribution_version=1`, a recognized `kind`, and the label block, and
   refuse a mislabeled/tampered repo before requesting the multi-GB bmodel.
2. Resolve the remaining snapshot with `huggingface_hub.snapshot_download` using
   the published allow patterns (`LICENSE`, `NOTICE`, `model.bmodel`,
   `tokenizer.gguf`, `manifest.json`, `comparison.json`, `state.json`,
   `config/**`, `logs/**`).  `--from-dir` skips network and validates a local
   snapshot instead.
3. Verify every required file exists and matches `CHECKSUMS.sha256` and the
   `distribution.json` artifact hashes/sizes.  Reject an LFS pointer file or a
   truncated/short bmodel with the expected vs actual bytes.
4. Cross-check `manifest.json` and `comparison.json` hashes against
   `distribution.json`; when `comparison.target.sha256` exists, require it to
   equal the bmodel hash.
5. Default to using the HF snapshot directory directly; `--local-dir` copies or
   hard-links the verified files into a user-controlled directory.  Never
   mutate the cache.
6. Print the exact ds4 invocation and the honest status.  With `--ds4-gguf
   PATH`, the command uses that tokenizer GGUF:
   `ds4 -m <PATH> --tpu --bmodel <dir>/model.bmodel --inspect`.  Otherwise it
   prints the fetched compact tokenizer path and warns that current ds4
   `config_validate_model()` is expected to reject it until the follow-up.
   `config/` is available for inspection/reproduction, but ds4 `-m` still needs
   a compatible tokenizer GGUF (a source GGUF or a future accepted compact
   GGUF), and the TPU executor is not implemented, so this is download + parse,
   not inference.
7. Exit nonzero on any missing file, hash/size mismatch, inconsistent label, or
   pointer/truncated artifact.  `--allow-partial` may stage only metadata for
   inspection, but it must mark the bmodel as missing and exit 2, never claim a
   complete artifact.

Fetch is offline-verifiable with `--from-dir`; the unit suite uses that path and
never needs the network.

### D6. Model-card content and honesty gate

`README.md` is generated from manifest/comparison/distribution metadata and has
mandatory sections:

- **What this is**: one-line kind and model name.
- **What this is not**: explicit label for the Qwen3.6 baseline
  ("public analogue baseline, not Qwen4"), the mini proof ("14-net converter
  proof, not 35B quality, not the target model"), and a missing-full-Qwen4
  statement.
- **Artifact facts**: target chip `cv84x6`, context, quantization recipe, net
  inventory/roles, bmodel size/hash, tokenizer, manifest, comparison status.
- **Provenance/reproduction**: source repo/revision/quantization, source shard
  hashes, converter/tool version, Python/`tpu_mlir`, combine mode, exact
  commands, and the date.
- **Limitations**: no ds4 TPU execution; metadata-only inspect may be rejected
  until the follow-up; Qwen4 QSA dense fallback (exact only to 2048 tokens),
  MTP deferred, PLE table external and not included, no numeric/KLD parity, no
  TP/PP/vision/SSD streaming.
- **Download/verify/use**: the `bmodel-fetch` command and the ds4 invocation.
- **License/NOTICE**: Apache-2.0 sources, `tpu_mlir` BSD-2-Clause, libsophon
  Apache-2.0, and the approval gate.

The generator refuses to write a card when:

- a Qwen3.6 baseline says it is Qwen4 or the target model;
- a `converter_proof` claims 35B quality or target parity;
- a `target_model` lacks the full 95-net inventory, the plan self-check, or the
  exact `ctx=8192`/`chunk=2048` policy;
- a Qwen4 card omits the QSA dense-fallback/MTP/PLE-table limitations;
- a card claims numeric parity when comparison says `skipped`/`error`.

The card for the two M4 artifacts says exactly:

| Field | Qwen3.6 8K baseline | Qwen4 mini proof |
|---|---|---|
| kind | `public_analogue_baseline` | `converter_proof` |
| chip/ctx | `cv84x6` / 8192 | `cv84x6` / 128 |
| nets | 93 | 14 |
| bmodel bytes | 21,653,549,056 | 8,290,304 |
| is target Qwen4 | false | false |
| is full 35B | false | false |
| numeric | skipped | skipped |
| full Qwen4 status | not published | not published |

The mini proof's source is the synthetic 4-layer mini Qwen4 fixture recorded by
the M3 integration test, not the Swift 35B checkpoint.  Its card states that
explicitly and does not imply 35B provenance, quality, or numeric parity.

### D7. Full Qwen4 8K: document, do not fake

The real full Qwen4 8K is unavailable on this host.  `distribution.json` and the
model card for both published artifacts record:

```text
full_qwen4_8k: {
  status: "not_available",
  reason: "needs ~128.23 GiB free disk (>=160 GiB recommended) and >=32 GiB RAM;
           host measured 61.67 GiB free and ~12.5 GiB available",
  required_artifacts: ["95 nets", "8K ctx", "plan self-check pass"],
  next_step: "larger host + authoritative qwen4exp tokenizer + optional GGUF weight reader"
}
```

No placeholder, truncated, or relabeled Qwen3.6 bmodel is accepted as Qwen4.
The future `target_model` path requires the full 95-net artifact, the self-check,
`--tokenizer-gguf` from the authoritative `qwen4exp` GGUF, and the recorded
source/recipe.  The `qwen4exp` GGUF **weight reader** (table-less ~23.56 GiB
source) remains a follow-up; M4 does not implement or claim it.

### D8. ds4 metadata-only/generic load: exact limitation and follow-up

Investigation of `ds4.c`:

- `config_validate_model()` dispatches only `deepseek41`, `glm-dsa`,
  `glm5-next`, `qwen4exp`, and `mistral5`.  Any other `general.architecture`
  (`qwen2`, `qwen35moe`, or a generic compact GGUF) falls through to
  `config_validate_deepseek4_model()` and fails on missing `deepseek4.*` keys;
  the observed Qwen3.6 rejection is
  `ds4: required metadata key is missing: deepseek4.block_count`.
- Even `qwen4exp` validates the embedding length against the three compiled
  Qwen4 shapes and requires exact HC/PLE/QSA/SSM/attention keys.  The M3 compact
  mini GGUF was rejected with `expected ssm.state_size=32 ... got 16`, showing
  that a metadata-only artifact can fail shape validation even when the header
  and tokenizer are valid.
- `--inspect` still calls `model_open()` and `config_validate_model()` before
  the inspect return, and the TPU engine options use `DS4_N_LAYER`,
  `DS4_N_EMBD`, and `DS4_MODEL_VARIANT`.  With `n_tensors=0` there is no
  executable model and no runtime claim.

Minimal follow-up (not implemented in M4, `ds4.c` unchanged):

1. After `model_open()`, detect `opt.inspect_only && backend == DS4_BACKEND_TPU
   && model.n_tensors == 0`.
2. Skip `config_validate_model()` and family shape selection for that case.
3. Run a generic metadata/tokenizer summary from GGUF key/values (architecture,
   key/tensor counts, file size, tokenizer presence) and, when `--bmodel` is
   supplied, parse the bmodel and print TPU memory/device status without a
   session.
4. Return an explicit `metadata-only inspect` status and nonzero/zero policy
   that distinguishes a valid metadata GGUF from an executable model.
5. Never open a session, never infer, and never claim weight support.

This is a separate change (`add-ds4-metadata-inspect`) after M4.  M4's
`bmodel-fetch` prints the current command with the expected rejection warning;
`config/` is for converter/reproduction fallback, not a ds4 `-m` substitute.
It does not patch ds4.

### D9. License and redistribution gate

Verified via targeted HF API reads:

| Component | License | Notes |
|---|---|---|
| `hesamation/Qwen3.6-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled` | Apache-2.0 | `gated:false` |
| `Sociopacific/...-GPTQ-Int4` | Apache-2.0 | quantized from the finetune, `gated:false` |
| `ukisai/Swift-Qwen4-35B-A3B` | Apache-2.0 | HF API `gated:false` but model card `gated:true`; access is an operator prerequisite |
| `Qwen/Qwen4-35B-A3B` | Apache-2.0 | base model |
| `antirez/qwen4-35b-a3b-gguf` | Apache-2.0 | metadata/tokenizer/table source; `gated:false` |
| `sophgo/tpu-mlir` | BSD-2-Clause | compiler only, not redistributed |
| vendored `libsophon` | Apache-2.0 | runtime only, not redistributed in the bmodel repo |

`LICENSE` in each model repo is the Apache-2.0 text for the distributed
artifact.  `NOTICE` names the source model(s)/revisions, the quantized derivative,
the compiler's BSD-2-Clause license, the libsophon Apache-2.0 license, and the
converter's still-pending code license.  It states that the bmodel is a
derivative of the source weights and that the operator is responsible for
complying with the source model card and any gating/acceptable-use terms.

Publication remains an explicit approval gate: M4 implements the generator and
staging, but `--upload` is not run without the operator's token and written
approval.  `bmodel-publish` refuses to upload if `NOTICE` or `LICENSE` is
missing, and the model card records the approval/date fields as `pending` until
the upload run fills them.

### D10. Reproducibility and what a fetched repo can do

`distribution.json` and the manifest together record:

- source repo/revision/quantization method/bits/group/symmetry and every shard
  hash actually read (manifest); when the conversion used a local directory the
  revision may be `local`, and `distribution.json.provenance.source_repo` records
  the upstream repo identity separately when it is known;
- tool version, Python, `tpu_mlir`, compiler binaries, worker count, combine
  mode/strategy/shim, and per-net/combined sizes (manifest `compile`);
- exact conversion, combine/recovery, and fetch commands (model card and
  `distribution.json.provenance`);
- bmodel/tokenizer/manifest/comparison hashes and sizes (`distribution.json`).

The recorded M2/M3 reproduction commands are:

```bash
# M2 Qwen3.6 8K baseline (source hashed, then deleted after layers to fit disk)
BMODEL_TOOLS_DELETE_SOURCE_AFTER_LAYERS=1 \
  python -m bmodel_tools /models/Qwen3.6-35B-A3B-GPTQ-Int4 \
  --out ./out/qwen36-8k --ctx 8192 --chunk 2048 --combine-mode auto

# M3 Qwen4 mini converter proof (compiler-gated; ctx=128, chunk=64)
BMODEL_TOOLS_RUN_INTEGRATION=1 \
  python -m pytest -q tests/test_integration_qwen4.py::test_mini_qwen4_conversion_is_compiler_gated

# M4 packaging dry-run and verified fetch
bmodel-publish --input ./out/qwen36-8k \
  --repo-id <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline
bmodel-fetch <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 --local-dir ./bmodels/qwen36-8k
```

The M2 recovery fold command is recorded in the manifest/README and is not
re-invented by M4.  The Qwen3.6 baseline manifest records
`combine_mode=two_level_tree`, `shim_used=true`, the 93 nets, and the six
verified source-shard hashes.  The mini manifest records 14 nets, `ctx=128`,
`chunk=64`, and the plan self-check.  The model card prints these values from
the actual files rather than hard-coding them.

A fetched repo is usable **without the original source weights for the bmodel**
because the bmodel is a standalone combined artifact.  It is **not** fully
standalone for Qwen4 execution: the host still needs the PLE table (or its GGUF)
for the 16-row gather, and ds4 tokenization still needs a compatible tokenizer
GGUF until the compact metadata GGUF is accepted.  `config/` supports inspection
and reproduction, but it is not a substitute for ds4's `-m` GGUF.  The model card
states both facts; it never claims that the table is included or that ds4
executes the bmodel.

### D11. Tests: mocked HF, no network, no large files

Unit tests use `tmp_path`, tiny synthetic artifacts, and mocks:

- `test_distribution_package.py`: required/optional/forbidden classification,
  deterministic ordering, `CHECKSUMS.sha256` and `distribution.json` generation,
  model-card labels for baseline/proof/target, refusal on mislabeling.
- `test_publish.py`: dry-run creates only the staging tree and calls no HF API;
  missing required file, forbidden `layers/`/`*.safetensors`, mismatch against
  `comparison.target.sha256`/`manifest.stages`, missing repo id, and upload
  without token all fail; `HfApi` is a fake and is not called unless `--upload`.
- `test_fetch.py`: a fake `snapshot_download` asserts the allow patterns/revision;
  `--from-dir` verifies a staged fixture offline; missing file, wrong hash,
  wrong size, LFS pointer, and tampered `distribution.json` all fail; the ds4
  command and metadata-only/TPU-not-implemented warnings are printed.
- `test_distribution_labels.py`: Qwen3.6 baseline cannot be labeled Qwen4/target;
  mini proof cannot claim 35B; Qwen4 target requires 95 nets/self-check; Qwen4
  cards include QSA/MTP/PLE-table limitations; no numeric parity claim when
  comparison is skipped.
- `test_distribution_no_network.py`: imports/uses no live `huggingface_hub`
  network functions; all HF calls are injected fakes.  No test requires a token,
  a device, `tpu_mlir`, or a multi-GB file.

Integration tests (skipped by default) can publish/fetch against a local fake
repo or a staging directory; an actual HF upload remains operator-gated and is
never part of the unit suite.

## Risks / Trade-offs

- **A 21.65 GB single-file upload is slow and LFS-sensitive.** → Dry-run first,
  print size/LFS plan, use `huggingface_hub`'s resumable upload (optional
  `HF_HUB_ENABLE_HF_TRANSFER=1`), keep the source staging tree until the upload
  commit is confirmed, and never commit the artifact to git.
- **The Qwen3.6 baseline could be mistaken for the Qwen4 target.** → Mandatory
  `kind`/labels, a "What this is not" card section, and a generator that refuses
  a Qwen4/target label on a `qwen3_5_moe` artifact.
- **The mini proof could be mistaken for 35B quality.** → `converter_proof`
  label, net/size/ctx facts, and a refusal to claim numeric/35B parity.
- **The compact GGUF is rejected by current ds4.** → Fetch prints the exact
  expected rejection and the separate ds4 follow-up; `config/` is available for
  converter/reproduction fallback, not as a ds4 `-m` substitute, and no runtime
  support is claimed.
- **Manifest/state contain build-host paths.** → They are informational, contain
  no credentials, and are published as-is for hash integrity; the model card
  omits host paths.  A future sanitization option is a follow-up, not a silent
  rewrite.
- **License/gating ambiguity for the Swift finetune and derivative bmodels.** →
  NOTICE records Apache-2.0 and the gated-model-card fact; the upload gate
  requires explicit operator approval and is never run by M4.
- **Publishing a target Qwen4 artifact without the table/PLE contract would be
  misleading.** → A `target_model` publish requires the 95-net self-check and
  the external-table/runtime-gather limitations; the current host cannot produce
  it, so it stays unpublished.
- **A user fetches only the bmodel and expects inference.** → The printed ds4
  command is `--inspect`, the card says the TPU executor is not implemented, and
  fetch exits nonzero on incomplete artifacts.

## Migration Plan

This is additive.  Existing `bmodel-tools` commands, tests, and manifest v1 are
unchanged.  New console scripts are opt-in.  No dataset or model repo is created
or modified by the implementation or test suite.  Rollback is deleting the new
`bmodel_tools/distribution/` module, scripts, tests, docs, and this OpenSpec
change; existing conversion artifacts and the three-mode CLI are unaffected.

The actual publication run (after M4 apply) is a separate operator action:

1. Produce/retain the Qwen3.6 8K and Qwen4 mini output directories.
2. Run `bmodel-publish` in dry-run, review the model card/checksums/labels.
3. Obtain license/redistribution approval.
4. Provide a token/repo and run `--upload` explicitly.
5. Run `bmodel-fetch` from a clean cache and verify the printed ds4 command.

## Open Questions

1. Which HF org/account will host the model repos, and is the operator's token
   allowed to create them?  M4 keeps the repo id required and does not assume an
   org.
2. Does the source-model license/acceptable-use review approve redistribution of
   a bmodel derived from the Swift Qwen4 finetune, even though the base/finetune
   metadata says Apache-2.0 and the card is gated?  The upload gate stays closed
   until answered.
3. Should the future full Qwen4 8K use the HF BF16 path (>=160 GiB) or first add
   the `qwen4exp` GGUF weight reader (~23.56 GiB table-less)?  M4 documents both
   and publishes neither.
4. Should the ds4 metadata-only inspect follow-up be a standalone proposal now or
   after the full-Qwen4 host run?  This change records the minimal patch and
   leaves `ds4.c` untouched.
