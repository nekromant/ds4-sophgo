# Distribution (M4)

`bmodel-publish` and `bmodel-fetch` are separate console scripts. They do not add
a mode to `bmodel-tools`, and importing them does not import `tpu_mlir`, a
compiler, a device runtime, or the Hugging Face client.

**M4 status:** local dry-run/staging and offline verification are implemented and
tested. No upload was performed, no token was read by the dry-run, and no `ds4.c`
runtime execution is claimed. The two M4 artifacts are:

| Artifact | Kind | Expected identity |
|---|---|---|
| Qwen3.6 8K public analogue baseline | `public_analogue_baseline` | 93 nets, 21,653,549,056 bytes, `cv84x6`, `ctx=8192` |
| Qwen4 mini converter proof | `converter_proof` | 14 nets, 8,290,304 bytes, `cv84x6`, `ctx=128` |

The real full Qwen4 8K is **not published or claimed**: this host has 61.67 GiB
free disk and ~12.5 GiB RAM, versus ~128.23 GiB required (>=160 GiB recommended)
and >=32 GiB RAM recommended.

## Repository layout

Each bmodel gets its own explicit HF model repo. The root contains:

```text
README.md                 # generated model card
LICENSE                   # Apache-2.0 text
NOTICE                    # source/license attribution and limitations
CHECKSUMS.sha256          # sorted sha256sum-compatible hashes
distribution.json         # machine contract, version 1
model.bmodel
tokenizer.gguf
manifest.json
config/
comparison.json
state.json                # optional, copied when present
logs/model_tool_info.txt  # optional, copied when present
logs/ds4_inspect.txt      # optional, copied when present
```

Required/optional files are the only source files copied. `layers/`, `tree/`,
`combine-tmp/`, per-net bmodels, MLIR, npz, and `*.safetensors` are refused even
when they are under the output directory. A previous staging tree is skipped for
forbidden-path detection so an idempotent dry-run does not invalidate itself.

`distribution.json` records `distribution_version=1`, `kind`, `hf_repo`,
`created_at`, artifact identity/hashes/sizes, provenance, a mandatory `labels`
block, the full-Qwen4 `target_gap`, and a hashed file list. It does not hash
itself; `CHECKSUMS.sha256` does. Both are written atomically with sorted keys and
sorted file order.

## Labels

`kind` is exactly one of:

- `public_analogue_baseline` — Qwen3.6 35B-A3B public analogue, never Qwen4/target.
- `converter_proof` — the 14-net Qwen4 mini proof, never 35B quality/target.
- `target_model` — future full 95-net Qwen4 8K; requires `ctx=8192`,
  `chunk=2048`, the exact role inventory, and a passing Qwen4 plan self-check.

The generator refuses a Qwen3.6 artifact labeled Qwen4/target, a mini proof
claiming 35B quality, a target without the full inventory/self-check, or numeric
parity when `comparison.json` says numeric is skipped/error.

## Publish (dry-run by default)

The default is local staging only. It validates the manifest with
`validate_manifest()`, checks the bmodel against
`comparison.target.sha256` / `manifest.stages.<ctx>.bmodel_sha256` / an explicit
hash, verifies sizes/net counts, stages the allowlisted files, and writes the
card/NOTICE/LICENSE/distribution/checksums.

```bash
# Qwen3.6 8K public analogue baseline
bmodel-publish --input ./out/qwen36-8k \
  --repo-id <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline \
  --staging /tmp/bmodel-stage/qwen36-8k

# Qwen4 mini converter proof
bmodel-publish --input ./out/qwen4-mini \
  --repo-id <org>/bmodel-qwen4-mini-128-cv84x6 \
  --kind converter_proof \
  --staging /tmp/bmodel-stage/qwen4-mini
```

A dry-run prints the file plan, total bytes, LFS-sized files, labels, and the
exact upload command. It performs no HF API call and reads no token. Use
`--print-plan` to validate and print without creating the staging tree.

Upload is a separate approved operator action and is not run by M4:

```bash
HF_TOKEN=... bmodel-publish --input ./out/qwen36-8k \
  --repo-id <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --kind public_analogue_baseline \
  --staging /tmp/bmodel-stage/qwen36-8k \
  --upload --approve-license "written license/redistribution approval" \
  --create-repo
```

`--upload` requires a token (via `--token` or `HF_TOKEN`), a repo id, and the
approval note. `--create-repo` is explicit; without it the repo must already
exist. The tool re-verifies the staged hashes and calls one
`HfApi.upload_folder(...)`; the token is never logged or staged. `--force` only
replaces the staging tree and never bypasses validation.

## Fetch and verify

Online fetch validates `distribution.json`, `CHECKSUMS.sha256`, and the README
labels before requesting the multi-GB bmodel, then uses `snapshot_download` with
the published allow patterns. `--from-dir` is fully offline and never calls HF.

```bash
# Offline verify a local staging/snapshot tree
bmodel-fetch --from-dir /tmp/bmodel-stage/qwen36-8k

# Fetch and stage a verified local directory
bmodel-fetch <org>/bmodel-qwen36-35b-a3b-8k-cv84x6 \
  --local-dir ./bmodels/qwen36-8k

# Verify an already-fetched snapshot without copying
bmodel-fetch --from-dir ./bmodels/qwen36-8k --verify-only

# Metadata-only staging: exits 2 and never reports a complete artifact
bmodel-fetch --from-dir ./bmodels/qwen36-8k --allow-partial
```

Verification rejects missing, truncated, LFS-pointer, and mismatched files with
expected/actual hashes or sizes. It cross-checks the manifest and comparison
hashes against `distribution.json`, including
`comparison.target.sha256 == distribution.artifact.bmodel.sha256`, and rejects
mislabeled/tampered metadata before a large download. `--local-dir` hard-links or
copies verified files and never mutates the HF cache.

The printed command is an inspect command:

```bash
ds4 -m ./bmodels/qwen36-8k/tokenizer.gguf \
  --tpu --bmodel ./bmodels/qwen36-8k/model.bmodel --inspect
```

Current ds4 `config_validate_model()` is expected to reject the compact metadata
GGUF; `config/` is a converter/reproduction fallback, not a ds4 `-m` substitute.
Until ds4 accepts the compact GGUF, pass a compatible tokenizer with
`--ds4-gguf PATH`. The TPU executor is not implemented, so this is download +
parse/load/inspect, not inference. The minimal metadata-only inspect follow-up is
drafted in `openspec/changes/add-bmodel-hf-distribution/follow-ups.md`.

## Checksums

```bash
cd <staged-or-fetched-dir>
sha256sum -c CHECKSUMS.sha256
```

`CHECKSUMS.sha256` covers every published regular file except itself, including
`distribution.json`, with sorted POSIX paths and LF endings. `distribution.json`
also records the required artifact hashes so fetch does not trust the checksum
file alone.

## Full Qwen4 8K

`distribution.json` and both M4 cards record:

```text
full_qwen4_8k:
  status: not_available
  reason: needs ~128.23 GiB free disk (>=160 GiB recommended) and >=32 GiB RAM;
          host measured 61.67 GiB free and ~12.5 GiB available
  required: 95 nets, ctx=8192, plan self-check pass, authoritative qwen4exp tokenizer
```

A future `target_model` publication requires the real artifact, the full role
inventory, `ctx=8192`, `chunk=2048`, the plan self-check, the authoritative
`qwen4exp` tokenizer via `--tokenizer-gguf`, and recorded source/recipe. The
`qwen4exp` GGUF weight reader is a separate follow-up; no Qwen3.6 artifact is
relabeled as Qwen4.

## M4 limits

- No upload occurred; HF repo id/token and written license/redistribution
  approval remain open operator gates.
- No token is read or persisted by dry-run/staging.
- No TPU executor, host PLE gather, TP/PP, vision, SSD streaming, or numeric/KLD
  parity is implemented or claimed.
- `ds4.c`, `tpu/`, `reference/`, and the three-mode `bmodel-tools` CLI are
  unchanged.
