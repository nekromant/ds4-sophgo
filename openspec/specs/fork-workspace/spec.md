# fork-workspace Specification

## Purpose

Define the ds4-sophgo fork's identity, upstream lineage, branch policy, root directory layout, and the isolation rule for local-only reference material.

## Requirements

### Requirement: Fork lineage remains anchored to real upstream

The project SHALL be developed in the `nekromant/ds4-sophgo` fork, and its working history SHALL include `antirez/ds4` at the pinned commit. The fork's GitHub parent remains `Entrpi/ds4` because GitHub permits only one fork per repository network per account and the existing fork cannot be re-parented; the parent link is therefore not the source of truth for the base.

#### Scenario: Upstream history is present in the fork

- **WHEN** the fork is prepared
- **THEN** branch `antirez-main` equals `antirez/ds4` `main` at commit `859d5381b8071de3f6f1fb922bc196d2ab804a39`
- **AND** `sophgo-tpu` is based on that commit

#### Scenario: Stale mirror is not used as the working base

- **WHEN** selecting the base for TPU work
- **THEN** work branches start from `antirez-main` (the real upstream history), not from `Entrpi/ds4`
- **AND** the legacy CUDA `main` branch is not used as the base

### Requirement: Branch policy keeps the upstream mirror pristine

The fork SHALL keep `antirez-main` as an unmodified mirror of upstream at the pinned commit and SHALL place all project scaffolding and future work on the `sophgo-tpu` branch. The legacy `main` branch SHALL remain untouched and is not the upstream mirror.

#### Scenario: Project commits stay off the upstream mirror

- **WHEN** scaffolding (`.opencode/`, `openspec/`, `ROADMAP.md`, `.gitignore` change) is committed
- **THEN** the commit exists only on `sophgo-tpu`
- **AND** `antirez-main` matches upstream at the pinned commit
- **AND** `main` still points at the legacy CUDA commit `49d357ecb1f7`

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
