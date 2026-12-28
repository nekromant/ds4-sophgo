## Purpose

Define the Hugging Face distribution contract for bmodel artifacts: one validated artifact set per repository, honest model-card labels, deterministic metadata and checksums, dry-run-first publication, and verified offline/online fetch.

## Requirements

### Requirement: Publication and fetch are separate entry points

The distribution tooling SHALL provide a `bmodel-publish` entry point and a
`bmodel-fetch` entry point independent of the `bmodel-tools` conversion CLI.
It MUST NOT add a fourth mode to `bmodel-tools`, and it MUST NOT require the
compiler environment, a Sophgo device, or source weights for packaging,
validation, or verification.  The existing `bmodel-tools` three-mode contract
and manifest v1 output contract SHALL remain unchanged.

#### Scenario: Publication does not change the converter CLI

- **WHEN** `bmodel-publish`, `bmodel-fetch` are installed alongside `bmodel-tools`
- **THEN** `bmodel-tools` still accepts only `--info`, `--download`, and conversion
- **AND** no publication or fetch flag is accepted by `bmodel-tools`
- **AND** the normal converter path does not import the distribution modules

#### Scenario: Packaging needs no compiler or source weights

- **WHEN** `bmodel-publish` or `bmodel-fetch` runs on a host without `tpu_mlir`, Python 3.10, a device, or the original model source
- **THEN** local staging and local verification still succeed
- **AND** no compiler, device probe, or weight download is attempted

### Requirement: Publication uses one artifact set per Hugging Face repository

Each published bmodel SHALL be packaged for one explicit Hugging Face model
repository with a root-level artifact set.  The repository id SHALL be supplied
by the operator; the tooling MUST NOT assume an organization or destination.
The repository layout MUST include `model.bmodel`, `tokenizer.gguf`,
`manifest.json`, `config/`, `comparison.json`, `README.md`, `LICENSE`,
`NOTICE`, `CHECKSUMS.sha256`, and `distribution.json`.  `state.json`,
`logs/model_tool_info.txt`, and `logs/ds4_inspect.txt` SHALL be optional but
included by default when present.  Source weight shards, `layers/`, `tree/`,
`combine-tmp/`, per-net bmodels, MLIR, npz, and raw `*.safetensors` files MUST
be rejected from a publication staging tree.

#### Scenario: Required and optional artifacts are staged

- **WHEN** a completed output directory is packaged
- **THEN** the staging tree contains the required bmodel, tokenizer, manifest, config, comparison, model card, license, notice, checksum, and distribution files
- **AND** `state.json` and the two logs are copied when present
- **AND** no source shard or per-layer intermediate is copied

#### Scenario: Forbidden intermediates are refused

- **WHEN** the output directory contains `layers/`, a `*.safetensors` file, a per-net bmodel, or a `tree/` scratch directory
- **THEN** publication fails with a message naming the forbidden path
- **AND** it does not silently omit the file and produce a partial publication

#### Scenario: Repository naming is explicit and distinguishable

- **WHEN** the operator publishes the Qwen3.6 baseline, the Qwen4 mini, or a future full Qwen4 artifact
- **THEN** each uses a distinct explicit repo id such as `bmodel-qwen36-35b-a3b-8k-cv84x6`, `bmodel-qwen4-mini-128-cv84x6`, or `bmodel-qwen4-35b-a3b-8k-cv84x6`
- **AND** publication fails when no repo id is supplied

### Requirement: `distribution.json` and `CHECKSUMS.sha256` are the machine contract

The staging tree SHALL include a versioned `distribution.json` and a sorted
`CHECKSUMS.sha256`.  `distribution.json` MUST record `distribution_version`,
`kind`, `hf_repo`, `created_at`, artifact identity and hashes/sizes, source and
converter provenance, a mandatory `labels` block, a `target_gap` block for the
full Qwen4 status, and a hashed file list.
`kind` SHALL be one of `public_analogue_baseline`, `converter_proof`, or
`target_model`.  `CHECKSUMS.sha256` MUST be `sha256sum`-compatible and MUST
cover every published regular file except itself.  Both files MUST be written
deterministically and atomically.

#### Scenario: A baseline hashes every artifact

- **WHEN** the Qwen3.6 8K baseline is staged
- **THEN** `distribution.json.artifact.bmodel.sha256` equals the manifest/comparison bmodel hash
- **AND** the bmodel size is 21,653,549,056 bytes and the net count is 93
- **AND** `CHECKSUMS.sha256` verifies with `sha256sum -c`
- **AND** the label block identifies `kind="public_analogue_baseline"` and `is_target_model=false`

#### Scenario: A converter proof hashes every artifact

- **WHEN** the Qwen4 mini proof is staged
- **THEN** the bmodel size is 8,290,304 bytes and the net count is 14
- **AND** the label block identifies `kind="converter_proof"`, `is_full_qwen4=false`, and `is_target_model=false`
- **AND** the Qwen4 QSA/MTP/PLE-table and no-numeric limitations are present

#### Scenario: Missing or mismatched hashes are refused

- **WHEN** the bmodel hash does not match `comparison.target.sha256`, the matching `manifest.stages.<ctx>.bmodel_sha256`, or an explicit expected hash
- **THEN** publication fails before staging any upload-ready tree
- **AND** an unverifiable artifact is never marked complete

#### Scenario: Deterministic packaging

- **WHEN** the same output directory is packaged twice with the same repo id and kind
- **THEN** `distribution.json` and `CHECKSUMS.sha256` are byte-identical apart from the recorded creation timestamp
- **AND** file order is sorted and JSON keys are stable

#### Scenario: Source identity is not invented

- **WHEN** the manifest source id is a local path and `--source-repo` is absent
- **THEN** `provenance.source_repo` is `local` (or the manifest HF id when one exists)
- **AND** the model card states that the source was local and that the manifest shard hashes are authoritative
- **AND** it does not invent an HF revision

### Requirement: Publish defaults to dry-run local staging

`bmodel-publish` SHALL default to local staging with no network access and no
credentials.  It SHALL validate the manifest, artifact hashes, required files,
forbidden files, and labels, write the model card and checksum files, print the
planned file list and total size, and exit successfully without contacting
Hugging Face.  `--upload` SHALL be required for any remote operation.

#### Scenario: Dry-run writes only a local staging tree

- **WHEN** `bmodel-publish --input <dir> --repo-id <org>/<repo> --kind converter_proof` runs without `--upload`
- **THEN** it creates a local staging directory and the required metadata files
- **AND** it performs no HF API call and reads no token
- **AND** it prints the exact upload command for a later approved run

#### Scenario: Dry-run refuses an incomplete output directory

- **WHEN** the bmodel, tokenizer, manifest, config, or comparison is missing
- **THEN** the command exits nonzero and names the missing required artifact
- **AND** it does not create a misleading partial staging tree

#### Scenario: Dry-run does not mutate the source output

- **WHEN** staging is written under the output directory or a separate staging path
- **THEN** the original artifact files and their hashes are unchanged
- **AND** no file is moved or deleted from the conversion output

### Requirement: Upload requires an explicit flag, destination, token, and approval

Remote upload SHALL require `--upload`, an explicit `--repo-id`, a readable HF
token, an explicit license-approval note, and a fully validated staging tree.
The tool MUST NOT print or persist the token value and MUST NOT include it in
the staging tree or logs.  It SHALL use the
`huggingface_hub` model-repo upload path, create the repository only with an
explicit `--create-repo`, and fail closed when the repository is not writable,
the token is absent, or approval is absent.  No actual upload SHALL be performed
by the implementation or test suite in this change.

#### Scenario: Upload is gated

- **WHEN** `--upload` is passed without a token, without a repo id, or without an approval note
- **THEN** the command exits nonzero with an actionable message
- **AND** no network upload occurs

#### Scenario: Explicit upload uses the verified staging tree

- **WHEN** `--upload` is passed with a token, repo id, and valid staging tree
- **THEN** the tool re-verifies staged hashes and uploads the folder to the named model repo
- **AND** it records the resulting revision/commit for the operator
- **AND** it never logs the token

#### Scenario: Repository creation is explicit

- **WHEN** the destination repo does not exist and `--create-repo` is absent
- **THEN** upload fails without creating a repo
- **AND** the tool SHALL create a model repository only when `--create-repo` is present

#### Scenario: Publication never commits to this repository

- **WHEN** staging or upload completes
- **THEN** no bmodel, source shard, or generated artifact is added to the Sophgo git repository
- **AND** `bmodel-tools/out/` remains gitignored

### Requirement: Fetch downloads, verifies, and stages a published artifact

`bmodel-fetch` SHALL resolve a published repo into the HF cache, verify
`distribution.json` and `CHECKSUMS.sha256`, reject missing, truncated, pointer,
or mismatched files, stage the verified files optionally into a user directory,
and print the exact ds4 invocation.  It SHALL validate the small distribution
metadata and labels before downloading the multi-GB bmodel.  It SHALL support
an offline `--from-dir` verification mode, a read-only snapshot mode that never
mutates the cache, and an optional `--ds4-gguf PATH` for the tokenizer GGUF
when the compact metadata GGUF is not accepted by current ds4.

#### Scenario: A published baseline fetches and verifies

- **WHEN** `bmodel-fetch <org>/bmodel-qwen36-35b-a3b-8k-cv84x6` runs with the HF cache
- **THEN** the metadata (`distribution.json`, `CHECKSUMS.sha256`, README) is validated before the bmodel is requested
- **AND** the snapshot resolves the remaining required files and the bmodel is verified against the distribution/checksum/manifest/comparison hashes
- **AND** the tool prints `ds4 -m <dir>/tokenizer.gguf --tpu --bmodel <dir>/model.bmodel --inspect`
- **AND** it warns that the compact metadata GGUF is expected to be rejected by current ds4, that `config/` is available for converter/reproduction fallback, and that ds4 `-m` still needs a compatible tokenizer GGUF until the follow-up

#### Scenario: Mislabeled metadata is rejected before the large download

- **WHEN** the fetched `distribution.json` has an unknown `kind`, a missing label block, or a Qwen3.6/target identity mismatch
- **THEN** fetch fails before downloading `model.bmodel`
- **AND** it does not print a ready-to-use ds4 command

#### Scenario: A published mini proof fetches and verifies

- **WHEN** `bmodel-fetch <org>/bmodel-qwen4-mini-128-cv84x6` runs
- **THEN** the 8,290,304-byte, 14-net artifact verifies
- **AND** the printed card/command identifies it as a converter proof, not a 35B target

#### Scenario: A user-supplied tokenizer GGUF can be selected for ds4

- **WHEN** `bmodel-fetch` is given `--ds4-gguf PATH`
- **THEN** the printed ds4 command uses that GGUF for `-m`
- **AND** the tool still verifies the published bmodel/tokenizer/manifest hashes
- **AND** it does not copy or claim ownership of the external GGUF

#### Scenario: Offline verification uses a local snapshot

- **WHEN** `bmodel-fetch --from-dir <staged-dir>` runs without network
- **THEN** the same hash, size, label, and required-file checks run
- **AND** no HF API is called

#### Scenario: Tampered or incomplete downloads fail

- **WHEN** a required file is missing, shorter than its recorded size, an LFS pointer, or has a different SHA-256
- **THEN** the command exits nonzero with expected and actual values
- **AND** it does not print a ready-to-use ds4 command

#### Scenario: Fetch never claims inference

- **WHEN** a verified artifact is printed
- **THEN** the output states that the TPU executor is not implemented
- **AND** it describes fetch as download + parse/load/inspect, not inference
- **AND** it does not print a normal generation command as if it worked

### Requirement: The model card prevents misleading labels

The generated `README.md` SHALL identify the artifact kind, model, target chip,
context, net inventory, quantization, provenance, verification command,
limitations, and license/NOTICE.  It MUST contain an explicit "what this is not"
statement.  A
Qwen3.6 artifact MUST NOT be labeled Qwen4 or the target model; a
`converter_proof` MUST NOT claim 35B quality or target parity; a
`target_model` MUST have the full expected net set and a passing Qwen4
self-check.  The card MUST NOT claim numeric parity when `comparison.json`
records numeric as `skipped` or `error`.

#### Scenario: The Qwen3.6 baseline is labeled honestly

- **WHEN** the Qwen3.6 8K model card is generated
- **THEN** it says "public analogue baseline, not Qwen4" and `is_target_model=false`
- **AND** it records `qwen3_5_moe`, `cv84x6`, `ctx=8192`, `chunk=2048`, 93 nets, `w4bf16`, the GPTQ-Int4 source identity (`Sociopacific/...-GPTQ-Int4`, six shards, group 128, symmetric; the manifest `source.id` was a local tree and its shard hashes are authoritative), and the tree-combine recovery
- **AND** it records 32K/256K as `not_attempted`

#### Scenario: The Qwen4 mini is labeled honestly

- **WHEN** the Qwen4 mini model card is generated
- **THEN** it says "14-net converter proof, not 35B quality, not the target model"
- **AND** it records `ctx=128`, `chunk=64`, 14 nets, the two PLE nets, one `block_kv`, and no table payload
- **AND** it states that the source is the synthetic mini Qwen4 fixture, not the Swift 35B checkpoint
- **AND** it records QSA dense fallback, MTP deferred, and numeric/KLD skipped

#### Scenario: A mislabeled artifact is refused

- **WHEN** a `qwen3_5_moe` baseline is given `kind=target_model` or a Qwen4 label
- **THEN** the model card generation and publication fail
- **AND** no artifact is uploaded with that label

#### Scenario: Numeric claims follow the comparison report

- **WHEN** `comparison.json` records `numeric.status="skipped"` or `"error"`
- **THEN** the card records numeric/KLD as skipped or failed with the reason
- **AND** the card does not claim numeric parity, KLD, or quality

### Requirement: The missing full Qwen4 8K is documented, never fabricated

The distribution metadata and both M4 model cards SHALL record that the full
Qwen4 8K artifact is not available on this host, with the measured disk/RAM
reason and the larger-host path.  The tooling MUST NOT publish a fake,
truncated, or relabeled Qwen3.6 artifact as Qwen4.  A future full Qwen4
publication SHALL require the real 95-net artifact, `ctx=8192`, the plan
self-check, the authoritative `qwen4exp` tokenizer, and the recorded source.

#### Scenario: The baseline card states the full-Qwen4 gap

- **WHEN** the Qwen3.6 baseline card is generated
- **THEN** it records `full_qwen4_8k.status="not_available"` with the measured 61.67 GiB free disk and ~12.5 GiB RAM reason
- **AND** it names the >=160 GiB free disk and >=32 GiB RAM recommendation
- **AND** it does not present the Qwen3.6 bmodel as Qwen4

#### Scenario: The mini card states the scale and proof status

- **WHEN** the Qwen4 mini card is generated
- **THEN** it records the mini dimensions and 14-net inventory as a converter proof
- **AND** it states that the full 95-net 8K artifact was not attempted on this host

#### Scenario: A target artifact is gated by the real inventory

- **WHEN** a future `target_model` publication is requested
- **THEN** publication requires 95 nets, 40 block, 40 block_cache, 10 block_kv, 2 PLE, 2 embedding, 1 lm_head, and a passing self-check
- **AND** it fails when the artifact is a mini, a Qwen3.6 build, or lacks the self-check

### Requirement: License and NOTICE are part of the artifact

Every staged repo SHALL include a `LICENSE` and `NOTICE`.  `LICENSE` SHALL be
the Apache-2.0 text for the distributed artifact.  `NOTICE` MUST name the source
model(s) and revisions, the quantization provenance, the `tpu_mlir`
BSD-2-Clause use, the vendored `libsophon` Apache-2.0 use, and the converter's
still-pending code license.  Upload SHALL remain gated on explicit operator
license/redistribution approval.

#### Scenario: License files are required

- **WHEN** staging is built without `LICENSE` or `NOTICE`
- **THEN** publication fails
- **AND** no upload-ready tree is produced

#### Scenario: NOTICE records the upstream licenses

- **WHEN** the NOTICE is generated
- **THEN** it names the Apache-2.0 Qwen3.6/Qwen4 source and quantization repos
- **AND** it records `tpu_mlir` as BSD-2-Clause and vendored `libsophon` as Apache-2.0
- **AND** it states that redistribution approval is still required

#### Scenario: Upload remains approval-gated

- **WHEN** `--upload` is supplied without an explicit `--approve-license` note
- **THEN** the command refuses even when a token is present
- **AND** the recorded `distribution.json.publication.license_approval` remains `pending`
- **AND** the implementation and test suite do not perform a real upload

### Requirement: ds4 metadata-only inspect is a documented follow-up, not runtime support

The distribution tooling SHALL document the exact current ds4 limitation and
the minimal follow-up without modifying `ds4.c`.  It MUST state that a compact
metadata GGUF (`n_tensors=0`, `qwen2`, `qwen35moe`, or an arbitrary `qwen4exp`
shape) is rejected by `config_validate_model()` when the architecture is
unknown (it falls through to DeepSeek validation) and known families require
exact shape metadata.  The follow-up SHALL skip family-specific validation for
metadata-only TPU inspect, print a generic GGUF/bmodel summary, and never open
an execution session.  Fetch and cards MUST NOT claim TPU inference, host PLE
gather, or KV payload support.

#### Scenario: The limitation is recorded with the artifact

- **WHEN** a repo with a compact tokenizer GGUF is staged or fetched
- **THEN** the model card and fetch output name the ds4 metadata-only limitation
- **AND** they record `ds4_metadata_mode_required=true` when the observed inspect was rejected
- **AND** they keep `config/` for converter/reproduction fallback, without implying it can replace ds4's `-m` GGUF

#### Scenario: The follow-up is specified, not implemented

- **WHEN** the M4 change is applied
- **THEN** `ds4.c`, `tpu/`, and `reference/` are unchanged
- **AND** a separate follow-up is named for the metadata-only inspect/load path
- **AND** no runtime weight support or inference is claimed

#### Scenario: Fetch does not imply execution

- **WHEN** `bmodel-fetch` prints the ds4 command
- **THEN** it uses `--inspect` and explicitly says the TPU executor is not implemented
- **AND** it does not print a generation command as a working path

### Requirement: Reproducibility metadata is published and verifiable

The staging tree SHALL record manifest hashes, source revision and shard
hashes, converter/tool version, Python and `tpu_mlir` versions, combine mode and
strategy, chip/context/chunk, exact commands, and artifact hashes.  A fetched
repo SHALL be usable without the original source weights for the bmodel, but the
card MUST state the remaining external requirements: the Qwen4 PLE table or
GGUF for host gather, and a compatible tokenizer GGUF for ds4 until the compact
metadata GGUF is accepted.  `config/` supports converter/reproduction fallback
but is not a ds4 `-m` substitute.

#### Scenario: Provenance is machine-readable and complete

- **WHEN** `distribution.json` is generated
- **THEN** it includes the source repo/revision/quantization, manifest hash, bmodel/tokenizer hashes, tool/Python/`tpu_mlir` versions, combine mode, chip/context, and net count
- **AND** the manifest retains the per-shard hashes and compile metadata

#### Scenario: A fetched bmodel does not need source weights

- **WHEN** a fetched repo is used
- **THEN** the bmodel, tokenizer, manifest, config, and comparison are available locally
- **AND** the card explains that the original source weights are not required to load the bmodel
- **AND** it separately states that ds4 still needs a compatible tokenizer GGUF until the compact metadata GGUF is accepted, and that the Qwen4 PLE table is an external prerequisite

#### Scenario: The remaining external requirement is not hidden

- **WHEN** a Qwen4 artifact is fetched
- **THEN** the card and fetch output state that the 40,960,917,504-byte PLE table is external and `included=false`
- **AND** they state that host gather and ds4 execution are not implemented
- **AND** they do not claim a standalone runtime

### Requirement: Distribution tests are network-free and mock the HF API

The unit test suite SHALL cover packaging, validation, dry-run, upload gating,
fetch verification, label refusal, and model-card content with temporary files
and mocked/injected HF functions.  It MUST NOT require network access, an HF
token, a device, `tpu_mlir`, or a multi-GB artifact.  A real upload SHALL NOT be
part of the automated suite.

#### Scenario: Dry-run and fetch tests use fakes

- **WHEN** the unit suite runs on a host with no network and no token
- **THEN** publish dry-run uses no HF API
- **AND** fetch tests inject a fake `snapshot_download` and assert the requested repo, revision, and allow patterns
- **AND** no live upload or download occurs

#### Scenario: Hash failures are tested

- **WHEN** a fixture contains a missing, truncated, pointer, or mismatched file
- **THEN** the test asserts a nonzero result and the expected/actual hash or size
- **AND** no ready-to-use artifact is reported

#### Scenario: Label refusal is tested

- **WHEN** a Qwen3.6 artifact is given a Qwen4/target label or a mini proof claims 35B quality
- **THEN** the test asserts publication is refused
- **AND** no model card with the false claim is written

#### Scenario: The full target is not faked in tests

- **WHEN** the suite runs without a full Qwen4 8K artifact
- **THEN** only the baseline and mini fixtures are published in tests
- **AND** the full-Qwen4 status is `not_available` with a reason
- **AND** no fake 95-net target or numeric result is produced
