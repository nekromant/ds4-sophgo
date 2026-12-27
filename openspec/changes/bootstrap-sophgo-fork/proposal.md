## Why

The Sophgo TPU port needs a stable home. Today `/home/necromant/Projects/sophgo` is a loose, non-git directory mixing four unrelated trees (`LLM-TPU`, `onnx`, `sophon-demo`) with the project roadmap and OpenSpec workspace. The ds4 serving base has no fork here, and `nekromant/ds4` is ~740 commits behind `antirez/ds4` and branded as a CUDA performance fork, so it is the wrong base for TPU work.

This change establishes a clean ds4-sophgo repository at the workspace root so every later milestone (mock engine adapter, bmodel engine, KLD harness) has a single, reproducible source of truth.

## What Changes

- Reuse the existing `nekromant/ds4-sophgo` fork. GitHub permits only one fork per repository network, so a fresh fork of `antirez/ds4` is not possible; the existing fork's parent stays `Entrpi/ds4`. Import **`antirez/ds4`** at the pinned commit as branch `antirez-main`; keep that branch pristine and do all work on `sophgo-tpu`. The legacy CUDA `main` stays untouched.
- Move the unrelated reference trees (`LLM-TPU`, `onnx`, `sophon-demo`) into `reference/`, which becomes a gitignored local-only directory.
- Turn the workspace root itself into the ds4 working tree: `git init`, `origin` = the new fork, `upstream` = `antirez/ds4`.
- Create the `sophgo-tpu` branch from the pinned upstream `main` commit, imported to the fork as `antirez-main`.
- Commit the retained project scaffolding on `sophgo-tpu`: `.opencode/`, `openspec/`, `ROADMAP.md`, and a `.gitignore` entry for `/reference/`.
- Update `ROADMAP.md`'s file-layout section from the `ds4/` subdirectory sketch to the root-layout reality, and record the pinned upstream commit SHA for the reference oracle.

No application code is written in this change; it is repository and workspace bootstrapping only.

## Capabilities

### New Capabilities
- `fork-workspace`: Defines the fork's identity, remote topology (`origin`/`upstream`), branch policy (`main` pristine, `sophgo-tpu` for work), root directory layout, and the `reference/` isolation rule.

### Modified Capabilities
<!-- None. No existing specs in openspec/specs/. -->

## Impact

- **Repository**: existing `nekromant/ds4-sophgo` fork reused; local `/home/necromant/Projects/sophgo` becomes a git working tree; `antirez-main` and `sophgo-tpu` branches added.
- **Local filesystem**: `LLM-TPU/`, `onnx/`, `sophon-demo/` relocated to `reference/` (same filesystem, no copy); ~14 GB stays out of git.
- **Tracking docs**: `ROADMAP.md` layout section and a recorded base commit SHA; `.opencode/` and `openspec/` enter version control.
- **Non-goals**: no engine adapter, no bmodel, no build changes, no changes to `nekromant/ds4` or `batched-serving`.
- **Untouched**: the dirty checkout at `~/Projects/dgx/ds4` is not used, cloned, or modified.
