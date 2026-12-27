## ADDED Requirements

### Requirement: Fork lineage points at real upstream

The project SHALL be developed in a GitHub fork whose parent is `antirez/ds4`, so upstream history and licensing (MIT) are inherited directly.

#### Scenario: Fork parent is verified

- **WHEN** the fork is created
- **THEN** its GitHub parent is `antirez/ds4`
- **AND** the repository is not forked from `Entrpi/ds4`

#### Scenario: Stale mirror is not used as base

- **WHEN** selecting the base repository
- **THEN** `Entrpi/ds4` is rejected because it has no commits ahead of upstream
- **AND** `nekromant/ds4` is not reused because its `main` is far behind upstream and carries CUDA-specific work

### Requirement: Branch policy keeps `main` pristine

The fork SHALL keep `main` as an unmodified mirror of upstream and SHALL place all project scaffolding and future work on the `sophgo-tpu` branch.

#### Scenario: Project commits stay off `main`

- **WHEN** scaffolding (`.opencode/`, `openspec/`, `ROADMAP.md`, `.gitignore` change) is committed
- **THEN** the commit exists only on `sophgo-tpu`
- **AND** `main` matches upstream at the pinned commit

#### Scenario: Work branch starts from pinned upstream

- **WHEN** `sophgo-tpu` is created
- **THEN** it is based on upstream commit `859d5381b8071de3f6f1fb922bc196d2ab804a39`
- **AND** that SHA is recorded in `ROADMAP.md`

### Requirement: Reference material is isolated from version control

Unrelated reference trees SHALL live under `reference/`, and `reference/` SHALL be excluded from git.

#### Scenario: Reference trees relocated

- **WHEN** the workspace is restructured
- **THEN** `LLM-TPU/`, `onnx/`, and `sophon-demo/` are under `reference/`
- **AND** they remain functional in their new location

#### Scenario: Reference is never staged

- **WHEN** scaffolding is committed
- **THEN** `git status` reports no tracked paths under `reference/`
- **AND** `.gitignore` contains a `/reference/` entry

### Requirement: Workspace root is the fork working tree

The project root SHALL be a valid git working tree of the fork, containing the ds4 source plus the retained project artifacts.

#### Scenario: Root repository is initialized in place

- **WHEN** the workspace is set up
- **THEN** `/home/necromant/Projects/sophgo` contains `.git`
- **AND** `origin` points to the Sophgo fork
- **AND** `upstream` points to `antirez/ds4`

#### Scenario: Retained artifacts are committed

- **WHEN** the bootstrap commit is made on `sophgo-tpu`
- **THEN** `.opencode/`, `openspec/`, and `ROADMAP.md` are tracked
- **AND** the ds4 upstream files from the pinned commit are present in the working tree

### Requirement: Roadmap reflects root layout

`ROADMAP.md` SHALL describe the fork at the workspace root with a sibling `reference/` directory, not a nested `ds4/` tree.

#### Scenario: Layout section is updated

- **WHEN** the bootstrap commit is made
- **THEN** the roadmap file-layout section shows the fork at the root
- **AND** it documents `reference/` as gitignored local material
