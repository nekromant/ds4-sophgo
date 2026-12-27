## 1. Establish the fork

- [x] 1.1 Retain the existing `nekromant/ds4-sophgo` fork (GitHub one-fork-per-network blocks a fresh fork); do not create a second fork of the `antirez/ds4` network
- [x] 1.2 Verify the fork is MIT-licensed and record its actual parent (`Entrpi/ds4`) as a documented deviation from the original plan

## 2. Relocate reference trees

- [x] 2.1 Create `reference/` at the workspace root
- [x] 2.2 Move `LLM-TPU/`, `onnx/`, and `sophon-demo/` into `reference/` (same-filesystem rename)
- [x] 2.3 Confirm the three trees remain intact (spot-check their remotes and venvs)

## 3. Initialize the working tree

- [x] 3.1 `git init` in `/home/necromant/Projects/sophgo`
- [x] 3.2 Add `origin` = `git@github.com:nekromant/ds4-sophgo.git` and `upstream` = `https://github.com/antirez/ds4.git`
- [x] 3.3 Fetch both remotes and confirm commit `859d5381b8071de3f6f1fb922bc196d2ab804a39` is available
- [x] 3.4 Push the pinned upstream commit to `origin` as branch `antirez-main`
- [x] 3.5 Check out `sophgo-tpu` from `antirez-main`; confirm upstream ds4 files populate the root without colliding with `.opencode/`, `openspec/`, or `ROADMAP.md`

## 4. Scaffolding commit

- [x] 4.1 Append `/reference/` to `.gitignore` and confirm `git status --porcelain` shows no path under `reference/`
- [x] 4.2 Update `ROADMAP.md`: root layout section (fork at root, `reference/` gitignored) and record the pinned base SHA
- [x] 4.3 Stage `.opencode/`, `openspec/`, `ROADMAP.md`, and the `.gitignore` change only
- [x] 4.4 Commit on `sophgo-tpu` with a message describing the fork bootstrap (e.g. `sophgo: bootstrap TPU fork with roadmap and OpenSpec workspace`)

## 5. Publish and verify

- [x] 5.1 Push `sophgo-tpu` to `origin`
- [x] 5.2 Verify `antirez-main` on the fork equals upstream at the pinned commit; note that `main` remains the legacy CUDA branch (documented deviation)
- [x] 5.3 Verify `git remote -v`, `git branch -vv`, and that `git ls-files reference` is empty
- [x] 5.4 Confirm `~/Projects/dgx/ds4` is unmodified and the legacy `main`/`batched-serving` refs on the fork are unchanged
