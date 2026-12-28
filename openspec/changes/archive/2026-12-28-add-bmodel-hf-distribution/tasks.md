## 1. Distribution package and entry points

- [x] 1.1 Add `bmodel-tools/src/bmodel_tools/distribution/__init__.py`, `package.py`, `verify.py`, `model_card.py`, `publish.py`, `fetch.py`, and `errors.py`; keep them importable on host Python without `tpu_mlir`.
- [x] 1.2 Add thin `bmodel-tools/scripts/publish_hf.py` and `bmodel-tools/scripts/fetch_bmodel.py` wrappers plus `pyproject.toml` console scripts `bmodel-publish` and `bmodel-fetch`.
- [x] 1.3 Keep `bmodel-tools` at exactly three modes; add a test that the converter parser rejects `publish`/`fetch` flags and that the distribution modules are not imported by `bmodel_tools.cli`.
- [x] 1.4 Document the HF dependency as optional for publication only (`huggingface_hub` already in `requirements.txt`); no new compiler or device dependency.

## 2. Artifact contract and staging

- [x] 2.1 Define the required/optional/forbidden path sets and `kind` values (`public_analogue_baseline`, `converter_proof`, `target_model`) in one module used by publish and fetch.
- [x] 2.2 Implement manifest loading/validation via the existing `bmodel_tools.manifest.validate_manifest()` without rewriting or normalizing the manifest.
- [x] 2.3 Implement the bmodel hash cross-check order (`comparison.target.sha256`, `manifest.stages.<ctx>.bmodel_sha256`, explicit expected hash) and size/net-count checks; fail on missing or disagreeing values.
- [x] 2.4 Implement deterministic `distribution.json` v1 with artifact/source/provenance/labels/files sections and atomic sorted JSON output.
- [x] 2.5 Implement sorted `sha256sum`-compatible `CHECKSUMS.sha256` over every staged regular file except itself; add a verifier used by both publish and fetch.
- [x] 2.6 Implement staging-tree assembly: copy required files, copy optional `state.json`/logs when present, reject `layers/`, `tree/`, `combine-tmp/`, per-net bmodels, MLIR/npz, and `*.safetensors`.

## 3. Model card, NOTICE, and labels

- [x] 3.1 Implement the model-card generator with "What this is", "What this is not", artifact facts, provenance/reproduction, limitations, fetch/use, verification, and license sections.
- [x] 3.2 Implement the Qwen3.6 baseline card content: `public_analogue_baseline`, not Qwen4/target, 93 nets, 21,653,549,056 bytes, `cv84x6`, `ctx=8192`, GPTQ/`w4bf16`, tree-combine recovery, 32K/256K `not_attempted`.
- [x] 3.3 Implement the Qwen4 mini card content: `converter_proof`, 14 nets, 8,290,304 bytes, `ctx=128`, two PLE nets, one `block_kv`, synthetic-mini source (not Swift 35B), QSA dense fallback, MTP deferred, no table, no numeric/KLD.
- [x] 3.4 Implement the `target_model` gate: require the real 95-net inventory, `ctx=8192`, and a passing Qwen4 self-check before a Qwen4 target card can be written.
- [x] 3.5 Implement label refusal rules (Qwen3.6 as Qwen4/target, mini as 35B, numeric parity when comparison is skipped/error).
- [x] 3.6 Implement `LICENSE` (Apache-2.0) and `NOTICE` generation with source repos/revisions, `tpu_mlir` BSD-2-Clause, libsophon Apache-2.0, and the converter license-pending note.
- [x] 3.7 Record the full-Qwen4 `not_available` block with the measured 61.67 GiB / ~12.5 GiB reason and the >=160 GiB / >=32 GiB path in both cards and `distribution.json`.

## 4. Publish workflow

- [x] 4.1 Implement `bmodel-publish` argument parsing: `--input`, required `--repo-id`, `--kind`, `--staging`, `--revision`, `--source-repo`, `--expect-bmodel-sha256`, `--upload`, `--approve-license`, `--create-repo`, `--token`, `--model-name`, `--force`, `--print-plan`.
- [x] 4.2 Make dry-run the default: validate, stage, write metadata, print the file plan/total bytes/LFS note and exact upload command, and exit 0 without importing/uploading through a live HF call.
- [x] 4.3 Implement upload gating: require `--upload` + repo id + token + `--approve-license`, re-verify staged hashes, record the approval note in `distribution.json`/the card, and call a single `HfApi.upload_folder` path; never log the token.
- [x] 4.4 Make repo creation explicit via `--create-repo`; fail closed when the repo is absent/unwritable.
- [x] 4.5 Implement idempotent staging and `--force` semantics that only allow replacing a staging directory, never bypassing validation.
- [x] 4.6 Ensure no code path writes to the Sophgo git repository or `bmodel-tools/out/` except the explicit staging directory.

## 5. Fetch workflow

- [x] 5.1 Implement `bmodel-fetch` argument parsing: positional or `--repo`, `--revision`, `--local-dir`, `--from-dir`, `--ds4-gguf`, `--verify-only`, `--allow-partial`, `--json`.
- [x] 5.2 Implement a two-phase fetch: validate `distribution.json`/`CHECKSUMS.sha256`/README labels first, then `snapshot_download` the remaining allow patterns with `HF_HOME`; make `--from-dir` an offline path that never calls HF.
- [x] 5.3 Verify `distribution.json`, `CHECKSUMS.sha256`, required files, sizes, and SHA-256; reject missing, truncated, pointer, and mismatched files with expected/actual values.
- [x] 5.4 Cross-check manifest/comparison hashes and require `comparison.target.sha256 == distribution.artifact.bmodel.sha256` when present.
- [x] 5.5 Implement read-only snapshot mode and optional copy/hard-link staging into `--local-dir`; never mutate the HF cache.
- [x] 5.6 Print the exact `ds4 -m <dir>/tokenizer.gguf --tpu --bmodel <dir>/model.bmodel --inspect` command (or the `--ds4-gguf PATH` alternative), the compact-GGUF rejection warning, the `config/` converter fallback (not a ds4 `-m` substitute), the need for a compatible tokenizer GGUF until ds4 accepts the compact one, and the "TPU executor not implemented" note.
- [x] 5.7 Implement `--allow-partial` metadata-only staging that exits 2 and never reports a complete artifact.

## 6. ds4 limitation, follow-ups, and docs

- [x] 6.1 Finalize the existing `follow-ups.md` with the exact `config_validate_model()` dispatch/fall-through and `n_tensors=0` behavior, the minimal metadata-only inspect patch, and the explicit "no execution" boundary.
- [x] 6.2 Document the full-Qwen4 larger-host requirement, the authoritative `--tokenizer-gguf` path, the external PLE table/host-gather requirement, and the `qwen4exp` GGUF weight-reader follow-up.
- [x] 6.3 Update `bmodel-tools/README.md`, `docs/ARTIFACTS.md`, and `docs/ENVIRONMENT.md` with the distribution layout, publish/fetch commands, labels, checksum verification, and the no-upload/no-runtime status.
- [x] 6.4 Add a short `bmodel-tools/docs/DISTRIBUTION.md` with worked dry-run/fetch examples for the baseline, mini proof, and future full target.

## 7. Tests

- [x] 7.1 Add tiny synthetic artifact fixtures (small bmodel/tokenizer/manifest/config/comparison/state) and a fixture builder for baseline and mini labels.
- [x] 7.2 Add packaging tests for required/optional/forbidden files, deterministic JSON/checksums, and atomic writes.
- [x] 7.3 Add publish dry-run tests: no HF call, no token read, expected staging files, missing/forbidden/hash-mismatch failures, and idempotence.
- [x] 7.4 Add upload-gating tests with a fake `HfApi`: no `--upload` -> no call; missing token/repo -> fail; explicit upload -> one call with the expected repo/revision and no token in logs.
- [x] 7.5 Add fetch tests with a fake `snapshot_download`: allow patterns/revision, offline `--from-dir`, successful verification, and missing/truncated/pointer/tampered failures.
- [x] 7.6 Add model-card/label tests: baseline not Qwen4, mini not 35B, target gate, numeric parity refusal, QSA/MTP/PLE/full-Qwen4 limitation presence.
- [x] 7.7 Add a test that no network, token, device, `tpu_mlir`, or multi-GB file is required and that no real upload is attempted.
- [x] 7.8 Add integration-gated tests (skipped by default) for a local fake HF repo and an operator-gated real publish/fetch that never runs in CI.

## 8. Acceptance and real-artifact dry run

- [x] 8.1 Run `ruff check .` and the full host unit suite; record pass/skip counts and that no network or token was used.
- [x] 8.2 Run `bmodel-publish` in dry-run against the real Qwen3.6 8K output when readable; if filesystem permissions block it, record the exact permission and validate the same path with the synthetic fixture instead.
- [x] 8.3 Run `bmodel-publish` in dry-run against the real Qwen4 mini output when readable; record the 14-net/8,290,304-byte labels and checksums.
- [x] 8.4 Run `bmodel-fetch --from-dir` on both staging trees and record the verified hashes and printed ds4 command.
- [x] 8.5 Verify the staging trees contain no source shards, `layers/`, `tree/`, or per-net bmodels, and that `bmodel-tools/out/` is unchanged/gitignored.
- [x] 8.6 Run `openspec validate add-bmodel-hf-distribution --strict` and `openspec validate --all --strict`; fix any schema issue.
- [x] 8.7 Write an integration report recording the commands, pass/skip counts, dry-run results, permission limitations, the missing full Qwen4 8K, and the fact that no upload occurred and `ds4.c` was not modified.
- [x] 8.8 Do not run `--upload`; record that HF credentials, license approval, and the actual publication decision remain open gates.

## 9. Follow-up proposals (out of scope for this change)

- [x] 9.1 Draft (but do not apply) the separate `add-ds4-metadata-inspect` change for the minimal `inspect_only && TPU && n_tensors == 0` path.
- [x] 9.2 Draft (but do not apply) the full-Qwen4 8K larger-host run and the `qwen4exp` GGUF weight-reader follow-up.
