# M4 integration report — `add-bmodel-hf-distribution`

Status: **implementation, host tests, validation, local dry-run staging, and
offline fetch verification passed.**  No upload occurred, no token was read by
the dry-run, no network was used, and `ds4.c` / `tpu/` / `reference/` / the root
`Makefile` were not modified.  The real M2/M3 output directories could not be
read because their metadata files are root-owned mode `600`; the same artifact
paths were therefore validated with synthetic fixtures and the permission
limitation is recorded below.  The full Qwen4 8K artifact remains absent.

## Environment and commands

```bash
cd bmodel-tools
.venv/bin/ruff check .                       # All checks passed
.venv/bin/python -m pytest -q                # 354 passed, 17 skipped
.venv/bin/pip install -e . --no-deps         # console scripts generated
.venv/bin/bmodel-publish --help              # bmodel-publish
.venv/bin/bmodel-fetch --help                # bmodel-fetch

cd ..
openspec validate add-bmodel-hf-distribution --strict   # valid
openspec validate --all --strict                        # 5 passed, 0 failed
```

The distribution-specific subset also passed:

```text
tests/test_distribution_package.py
tests/test_publish.py
tests/test_fetch.py
tests/test_distribution_labels.py
tests/test_distribution_no_network.py
tests/test_distribution_integration.py
46 passed, 3 skipped
```

The 3 skipped tests are the opt-in integration tests (`BMODEL_TOOLS_RUN_DISTRIBUTION_INTEGRATION=1`
and `BMODEL_TOOLS_RUN_REAL_PUBLISH=1`).  They do not run in the default suite.
The 17 total host skips are the opt-in M1/M2/M3 integration tests plus these 3.
No test required a device, `tpu_mlir`, an HF token, network access, or a
multi-GB artifact.

## Real Qwen3.6 8K / Qwen4 mini dry-run: permission limitation

Commands (staging was placed outside the repository):

```bash
cd bmodel-tools
.venv/bin/python -m bmodel_tools.distribution.publish \
  --input out/qwen36-8k \
  --repo-id example/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline \
  --staging /tmp/opencode/m4-qwen36-stage
# EXIT=6

.venv/bin/python -m bmodel_tools.distribution.publish \
  --input out/qwen4-mini \
  --repo-id example/bmodel-qwen4-mini-128-cv84x6 \
  --kind converter_proof \
  --staging /tmp/opencode/m4-qwen4-mini-stage
# EXIT=6
```

Observed exact permission state and errors:

```text
-rw------- 600 root:root 127130 bmodel-tools/out/qwen36-8k/manifest.json
-rw------- 600 root:root   4234 bmodel-tools/out/qwen36-8k/comparison.json
-rw------- 600 root:root  87873 bmodel-tools/out/qwen36-8k/state.json
-rw------- 600 root:root  24450 bmodel-tools/out/qwen4-mini/manifest.json
-rw------- 600 root:root   2915 bmodel-tools/out/qwen4-mini/comparison.json
-rw------- 600 root:root  12542 bmodel-tools/out/qwen4-mini/state.json

bmodel-publish: error: cannot read manifest out/qwen36-8k/manifest.json
  (mode 0o600 0:0): permission denied
bmodel-publish: error: cannot read manifest out/qwen4-mini/manifest.json
  (mode 0o600 0:0): permission denied
```

No `sudo`, `chown`, or permission change was attempted, and nothing under
`bmodel-tools/out/` was modified.  The real `model.bmodel`/`tokenizer.gguf` are
world-readable, but publishing is refused without the unreadable
manifest/comparison/state rather than bypassing validation.

Recorded real-artifact hashes from the archived M2/M3 evidence (not re-read in
M4 because of the permissions):

| Artifact | Recorded SHA-256 |
|---|---|
| Qwen3.6 8K `model.bmodel` | `sha256:67bb0428aad5bb430680c2859d013fe7ef1df7a58ba503bf3f8439a5fd7a6d38` |
| Qwen4 mini `model.bmodel` | `sha256:ef582a4ddb0a93e98033fe2c03ae48bd00c145831f69833003f2f108465263be` |
| Qwen4 mini `tokenizer.gguf` | `sha256:fc635c9d6b2fc9996dbaecec345756db88d0e86b8072aeb77bca60e277fbaa70` |
| Qwen4 mini `manifest.json` | `sha256:caa8ecad733cc360eca7cee9f98358df1a1df5a10969c7614bc8b1c7df8b31e8` |
| Qwen4 mini `comparison.json` | `sha256:cc84aca76dfbeffc46e37b79f8ce2cc97fdc819d875619ab9dbd05e9b5f26cb2` |

## Synthetic fallback at the same artifact paths

Fixtures were written under `/tmp/opencode/m4-fixtures/out/qwen36-8k` and
`.../qwen4-mini` (same basenames) and staged under `/tmp/opencode/m4-fixtures/stage/`.
The baseline fixture has the real 93-net/`ctx=8192`/`qwen3_5_moe` inventory but a
tiny stand-in bmodel because the real 21,653,549,056-byte file could not be
validated.  The mini fixture uses the real 8,290,304-byte size and 14-net
inventory.

Baseline dry-run:

```bash
.venv/bin/bmodel-publish --input /tmp/opencode/m4-fixtures/out/qwen36-8k \
  --repo-id example/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline \
  --staging /tmp/opencode/m4-fixtures/stage/qwen36-8k
# EXIT=0
```

```text
kind: public_analogue_baseline
labels: {"full_qwen4_8k": "not_available", "is_full_qwen4": false,
         "is_target_model": false, "mtp": "not_applicable",
         "numeric_parity": "skipped", "ple_table": "not_applicable",
         "qsa": "not_applicable", "runtime_execution": "not_implemented"}
nets: 93; ctx: 8192; chip: cv84x6
bmodel: model.bmodel (17 bytes, sha256:5120cf0fb8749411825c11c71bff74af1444ee34a845773ed1c7e9efe9fd27a7)
files: 14; total bytes: 77,510
No Hugging Face API call was made; no token was read.
```

Mini dry-run:

```bash
.venv/bin/bmodel-publish --input /tmp/opencode/m4-fixtures/out/qwen4-mini \
  --repo-id example/bmodel-qwen4-mini-128-cv84x6 \
  --kind converter_proof \
  --staging /tmp/opencode/m4-fixtures/stage/qwen4-mini
# EXIT=0
```

```text
kind: converter_proof
labels: {"full_qwen4_8k": "not_available", "is_full_qwen4": false,
         "is_target_model": false, "mtp": "deferred",
         "numeric_parity": "skipped", "ple_table": "external_not_included",
         "qsa": "dense_fallback", "runtime_execution": "not_implemented"}
nets: 14; ctx: 128; chip: cv84x6
bmodel: model.bmodel (8,290,304 bytes, sha256:97daf677a8002616983c7e0097297649fa7cab10221ab2f36aac5f4b5ad0246d)
files: 14; total bytes: 8,328,468
No Hugging Face API call was made; no token was read.
```

Both staging trees contain only the allowlisted files:

```text
CHECKSUMS.sha256  comparison.json  config/config.json  config/tokenizer.json
distribution.json  LICENSE  logs/ds4_inspect.txt  logs/model_tool_info.txt
manifest.json  model.bmodel  NOTICE  README.md  state.json  tokenizer.gguf
```

A forbidden-path scan found no `*.safetensors`, `*.mlir`, `*.npz`, `layers/`,
`tree/`, `combine-tmp/`, per-net bmodels, or source shards.  `sha256sum -c
CHECKSUMS.sha256` passed in both trees.

## Offline fetch (`--from-dir`) on both staging trees

```bash
.venv/bin/bmodel-fetch --from-dir /tmp/opencode/m4-fixtures/stage/qwen36-8k
# EXIT=0
.venv/bin/bmodel-fetch --from-dir /tmp/opencode/m4-fixtures/stage/qwen4-mini
# EXIT=0
```

Verified hashes:

```text
baseline:
  bmodel          sha256:5120cf0fb8749411825c11c71bff74af1444ee34a845773ed1c7e9efe9fd27a7
  tokenizer_gguf  sha256:63b583c67c700990a01e9115c86a2ad371d2f533a38f44fea210724dbe08ec98
  manifest        sha256:c51c1a5c7c8b3279d16bda12607a809cb153cd19a077afd4632fc743c3950da6
  comparison      sha256:fab4cd04efc853f93a255a2664510f212e43669f6ffe6b47786deeb76ef95dd4
  distribution    sha256:51f4df87f79479fba3979527010e61ed4d026c1ea93658dfa6e490115c9f609c
  CHECKSUMS       sha256:73c7ecde87f11be30ad2b6ae1e305b43cdd4abf29402774570792f9f2fcf1362

mini:
  bmodel          sha256:97daf677a8002616983c7e0097297649fa7cab10221ab2f36aac5f4b5ad0246d
  tokenizer_gguf  sha256:63b583c67c700990a01e9115c86a2ad371d2f533a38f44fea210724dbe08ec98
  manifest        sha256:9ff76f3ecae1707fab5aa44a032e17cd044d4a9f7d4109d2a8cf4bbc7d96271f
  comparison      sha256:7c5b9ffb8f47fcbb302c20cb292f1b9b2046544a7bf3db160a24462248d79459
  distribution    sha256:16a2c6023afdf167ee888bbac47c4f8fb197c3c8a95ddd9a64d07ef346731218
  CHECKSUMS       sha256:9547b5c644e2ef030c1be5356e32989b7b4976aa9b70671a7c6dc0db7b0fca06
```

Printed ds4 command (both):

```bash
ds4 -m /tmp/opencode/m4-fixtures/stage/<artifact>/tokenizer.gguf \
  --tpu --bmodel /tmp/opencode/m4-fixtures/stage/<artifact>/model.bmodel --inspect
```

The fetch output also warns that current ds4 `config_validate_model()` is
expected to reject the compact metadata GGUF (`qwen2`/`qwen35moe` fall through to
`deepseek4.block_count`; `qwen4exp` requires exact HC/PLE/QSA/SSM metadata), that
`config/` is a converter/reproduction fallback rather than a ds4 `-m` substitute,
that a compatible tokenizer GGUF is still needed until the follow-up, and that
the TPU executor is not implemented.  No generation command was printed.

## Missing full Qwen4 8K

The full 95-net `ctx=8192` Qwen4 artifact is `not_available` on this host:

```text
free disk:        61.67 GiB
required disk:    128.23 GiB (>=160 GiB recommended)
available RAM:    ~12.5 GiB (>=32 GiB recommended)
```

Both M4 cards and `distribution.json` record `full_qwen4_8k.status=not_available`
with this reason.  No Qwen3.6 bmodel was relabeled as Qwen4, no 95-net target was
faked, and no numeric/KLD result was claimed.

## Repository / boundary checks

```text
git status --short -- ds4.c ds4*.c tpu reference Makefile   # empty
git check-ignore -v bmodel-tools/out/qwen36-8k/model.bmodel  # out/ ignored
git check-ignore -v bmodel-tools/out/qwen4-mini/model.bmodel # out/ ignored
```

The real `out/` files retain their original mtimes/sizes (`21,653,549,056`
bytes and `8,290,304` bytes).  The only tracked changes are under `bmodel-tools/`
and `openspec/changes/add-bmodel-hf-distribution/`.

## Open gates

1. **HF destination and token** — no org/repo was chosen and no token was read or
   used.  The recommended repo ids are `bmodel-qwen36-35b-a3b-8k-cv84x6` and
   `bmodel-qwen4-mini-128-cv84x6`, but M4 did not assume them.
2. **License/redistribution approval** — `distribution.json.publication.license_approval`
   remains `pending`; `--upload` was not run and no approval note was recorded.
3. **Real-artifact readability** — the real manifests/comparisons/states are
   `600 root:root`; an operator must make them readable to the publishing user
   (or run as the owning user) and then rerun the dry-run.  The real outputs also
   contain `layers/`/`tree/`/per-net scratch, so the operator must clean or stage
   from a cleaned copy before publication.
4. **Full Qwen4 8K** — needs a larger host and the authoritative `qwen4exp`
   tokenizer; the `qwen4exp` GGUF weight reader remains a follow-up.
5. **ds4 metadata-only inspect** — current ds4 rejects the compact metadata GGUF;
   the minimal `add-ds4-metadata-inspect` follow-up is drafted in `follow-ups.md`
   but not applied, and `ds4.c` is unchanged.
