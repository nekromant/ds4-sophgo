## Context

`/home/necromant/Projects/sophgo` is currently a non-git working directory containing three unrelated trees and the project artifacts:

```
LLM-TPU/      872M   git repo (sophgo/LLM-TPU)
onnx/         4.5G   plain directory (export venv + cache)
sophon-demo/  9.0G   git repo (sophgo/sophon-demo)
.opencode/           openspec skills + commands
openspec/            config.yaml only
ROADMAP.md           ds4 B-lane plan
```

The roadmap settles on ds4 as the serving base. An existing `nekromant/ds4-sophgo` fork already occupies the target name, and GitHub's one-fork-per-network rule prevents creating a fresh fork from `antirez/ds4`. Fork topology and staleness matter:

- `antirez/ds4` — real upstream, MIT, pushed 2026-12-27, head `859d538`.
- `Entrpi/ds4` — GitHub reports 0 commits ahead / 568 behind `antirez/main`; it is a stale mirror, not a substantive fork.
- `nekromant/ds4-sophgo` (formerly `nekromant/ds4`) — fork of `Entrpi`, ~740 commits behind `antirez/main`, one CUDA/llama-swap commit, branded as a CUDA performance fork; its working checkout at `~/Projects/dgx/ds4` is dirty and on `batched-serving`.

All relevant paths share one filesystem (`stat -c %d` = 29), so relocating ~14 GB is a rename, and 112 G is free.

## Goals / Non-Goals

**Goals:**

- One authoritative git working tree for the ds4-sophgo port at the workspace root.
- A fork whose working history is anchored to the real upstream (`antirez/ds4`), with a pristine `antirez-main` and an isolated `sophgo-tpu` work branch.
- Reference material kept locally and invisible to git via `reference/`.
- Reproducible base: the `sophgo-tpu` branch starts from a recorded upstream SHA.
- Roadmap layout text matches the new root layout.

**Non-Goals:**

- No engine adapter, bmodel, compiler, or build-system work.
- No changes to the legacy `main`/`batched-serving` refs or `~/Projects/dgx/ds4`.
- No git submodules for reference trees (they stay plain local directories).
- No attempt to sync or resurrect the Entrpi mirror.

## Decisions

### D1: Reuse the existing `nekromant/ds4-sophgo` fork and anchor it to `antirez/ds4`

GitHub allows only one fork per repository network per account. `nekromant/ds4-sophgo` already exists in the `antirez/ds4` network with parent `Entrpi/ds4`, so a fresh fork from `antirez/ds4` cannot be created without deleting or detaching the existing repository. Keep the existing fork and import the real upstream history as `antirez-main`.

- **Why not delete/recreate:** preserves the legacy CUDA `main`/`batched-serving` refs and avoids destructive history loss.
- **Why not fork `Entrpi/ds4`:** no change; the work base is the pinned `antirez/ds4` commit imported as `antirez-main`, not the Entrpi mirror.
- **Consequence:** the GitHub parent link stays `Entrpi/ds4`; fork lineage is documented by the `antirez-main` branch and pinned SHA rather than the parent metadata.

### D2: `antirez-main` mirrors upstream; work lives on `sophgo-tpu`

Push the pinned upstream `main` commit `859d5381b8071de3f6f1fb922bc196d2ab804a39` to the fork as `antirez-main`, then branch `sophgo-tpu` from it. Do not put project scaffolding on `antirez-main` or on the legacy `main`. Keeping `antirez-main` pristine allows future upstream rebases; the legacy `main` remains at `49d357ecb1f7` and is not the base for TPU work.

Alternative considered: scaffold directly on `main` — rejected because the project would immediately diverge from upstream and overwrite the legacy CUDA branch.

### D3: Root-directory layout, `reference/` ignored

The workspace root becomes the ds4 working tree; the three unrelated trees move to `reference/`. Rationale: a single `cd` into the project, and the roadmap's target tree sits beside its references instead of nested under an extra `ds4/`.

`reference/` is added to `.gitignore` **before** any staging. Alternative considered: `ds4/` subdirectory per the current roadmap sketch — rejected as needless nesting; the roadmap will be updated instead.

### D4: `git init` in place rather than clone-then-move

Because the directory is non-empty but has no `.git`, initialize in place, add remotes, fetch, then check out. This avoids moving dotfiles and large trees out of and back into place.

- `origin` = `git@github.com:nekromant/ds4-sophgo.git`
- `upstream` = `https://github.com/antirez/ds4.git`

Alternative considered: clone into a temp dir and merge `.git` — more steps and more ways to lose the untracked scaffolding.

### D5: Reference tree provenance is recorded, not tracked

`reference/` holds `LLM-TPU`, `onnx`, `sophon-demo` as-is. Their own remotes/venvs remain intact. The root repo does not track them; provenance is documentation, not submodules.

## Risks / Trade-offs

- **Large accidental stage of `reference/`** → write `/reference/` into `.gitignore` before `git add`; verify with `git status --porcelain | grep reference` returns nothing.
- **Upstream moves daily** → pin commit `859d538` in `ROADMAP.md`/design and note it as the reference-oracle base; later rebases are deliberate.
- **Checkout onto non-empty tree** → upstream tracks no `ROADMAP.md`, `.opencode/`, or `openspec/` (verified against `antirez` and `Entrpi` top-level trees), so no collision with retained files.
- **Accidentally cloning the dirty `~/Projects/dgx/ds4`** → bootstrap fetches from GitHub only; that checkout is untouched.
- **Fork identity drift** → `antirez-main` and the legacy `main` must not receive project commits; all scaffolding goes to `sophgo-tpu`.
- **GitHub one-fork-per-network** → the existing `ds4-sophgo` fork (parent `Entrpi/ds4`) is reused; upstream lineage is carried by `antirez-main` instead of the parent link.
- **Legacy CUDA history** → `main` and `batched-serving` remain at their original commits; the new work does not rewrite or delete them.

## Migration Plan

1. Reuse the existing `nekromant/ds4-sophgo` fork (GitHub blocks a second fork in the same network).
2. Move `LLM-TPU`, `onnx`, `sophon-demo` into `reference/` (same-FS rename).
3. `git init`; add `origin` and `upstream`; fetch.
4. Push the pinned upstream commit to `origin` as `antirez-main`; `git checkout -b sophgo-tpu antirez-main`.
5. Append `/reference/` to `.gitignore`.
6. Add `.opencode/`, `openspec/`, `ROADMAP.md`; commit on `sophgo-tpu`.
7. Push `sophgo-tpu`.
8. Update `ROADMAP.md` layout section + pinned SHA as part of the same commit.

Rollback: the moves are reversible with `mv`; if git init goes wrong, remove `.git` and retry. The fork can be deleted without affecting `antirez/ds4` or `nekromant/ds4`.

## Open Questions

- Should `openspec/config.yaml` gain project context (ds4 / Sophgo / conventional-commit style) in this change or a follow-up?
- Should the fork's `main` be protected or simply left as a manual mirror?
- Branch naming: `sophgo-tpu` is assumed; confirm if a milestone prefix (e.g. `sophgo/b-lane`) is preferred.
