---
description: Sync specs, archive a completed change, commit, and push to GitHub
---

Finish a completed OpenSpec change end-to-end: sync delta specs into the main
specs, archive the change, commit the result, and push the branch to GitHub.

**Input**: Optionally specify a change name after `/finish` (e.g.,
`/finish add-auth`). If omitted:

- If exactly one active change exists, use it.
- If multiple active changes exist, run `openspec list --json` and ask the user
  to choose with the **AskUserQuestion** tool.
- If no active change exists, skip sync/archive and ask whether to commit and
  push the current work only.

Never guess between multiple active changes.

**Steps**

1. **Resolve the change and verify readiness**

   Run:

   ```bash
   openspec list --json
   openspec status --change "<name>" --json
   ```

   Parse the status JSON for `schemaName`, `changeRoot`, `planningHome`,
   `actionContext`, `artifactPaths`, and `artifacts`.

   - If `actionContext.mode` is `workspace-planning`, explain that workspace
     finish/archive is not supported and STOP before editing or moving files.
   - If any artifact is not `done`, list it and ask the user to confirm before
     continuing.
   - Read the tasks file and count `- [ ]` vs `- [x]`. If incomplete tasks
     exist, list them and ask the user to confirm before continuing.
   - Do not continue past an explicit "no".

2. **Sync delta specs into main specs**

   Use `artifactPaths.specs.existingOutputPaths` as the delta spec list. If
   there are no delta specs, skip to step 3 and note "No delta specs".

   For each delta spec:

   a. Read the delta spec.
   b. Read the main spec at `openspec/specs/<capability>/spec.md` (it may not
      exist yet).
   c. Apply the delta intelligently:
      - `## ADDED Requirements`: add new requirements; if a requirement
        already exists, update it as if it were MODIFIED.
      - `## MODIFIED Requirements`: update only the requirement description
        and/or scenarios named in the delta. Preserve all other content.
      - `## REMOVED Requirements`: remove the whole requirement block.
      - `## RENAMED Requirements`: rename the `FROM` requirement to `TO`.
   d. If the capability has no main spec yet, create
      `openspec/specs/<capability>/spec.md` with a short `## Purpose` section
      followed by `## Requirements` containing the added requirements.

   Preserve unrelated requirements and scenarios. The operation must be
   idempotent: running it twice must not duplicate content.

   Then validate:

   ```bash
   openspec validate --all --strict
   ```

   If validation fails, STOP and report the failing spec. Do not archive.

3. **Archive the change**

   ```bash
   mkdir -p "<planningHome.changesDir>/archive"
   ```

   Compute the target as `YYYY-MM-DD-<change-name>` using the current date and
   `<planningHome.changesDir>/archive/`.

   - If the target already exists, STOP and report the collision. Do not
     overwrite, merge, or delete the existing archive.
   - Otherwise move `changeRoot` to the target:

   ```bash
   mv "<changeRoot>" "<planningHome.changesDir>/archive/YYYY-MM-DD-<name>"
   ```

   The change's `.openspec.yaml` moves with the directory.

4. **Review, stage, and commit**

   Check the current branch first:

   ```bash
   git rev-parse --abbrev-ref HEAD
   ```

   If the branch is `main` or `antirez-main`, STOP. Those are mirror/legacy
   branches in this repository. Ask the user to switch to the work branch
   (normally `sophgo-tpu`) before finishing.

   Review the working tree next:

   ```bash
   git status --short
   ```

   If the status shows files that are clearly unrelated to this change, pause
   and ask whether to include them. Never stage ignored material such as
   `reference/`.

   Stage everything that remains (`.gitignore` keeps local-only files out):

   ```bash
   git add -A
   ```

   If nothing is staged, skip the commit and continue to the push check.

   Commit with a concise message. Default subject:

   ```text
   openspec: finish <change-name>
   ```

   Add a short body listing the synced capabilities and the archive path if it
   helps. Do not use `--no-verify` unless the user explicitly asks.

5. **Push to GitHub**

   Determine the branch and its upstream:

   ```bash
   git rev-parse --abbrev-ref HEAD
   git rev-parse --abbrev-ref --symbolic-full-name '@{u}'
   ```

   - If an upstream exists, run `git push`.
   - If there is no upstream, run `git push -u origin HEAD`.
   - Never force-push, rewrite history, or delete remote branches.
   - If the push fails, keep the commit and report the exact error. Do not
     retry destructively.

6. **Verify and summarize**

   Run:

   ```bash
   git status --short --branch
   openspec list --json
   ```

   Confirm:

   - The working tree is clean.
   - The branch is up to date with its upstream.
   - No active changes remain.

   If the repository is intentionally dirty after the commit, list the
   remaining paths and explain why.

**Output On Success**

```text
## Finish Complete

**Change:** <change-name>
**Schema:** <schema-name>
**Specs:** ✓ Synced to main specs / No delta specs
**Archived to:** <planningHome.changesDir>/archive/YYYY-MM-DD-<name>/
**Commit:** <short-sha> <subject>
**Push:** origin/<branch> ✓

All tasks complete. Working tree clean.
```

**Output On Pause**

```text
## Finish Paused

**Change:** <change-name>
**Progress:** N/M tasks complete

### Issue Encountered
<description>

**Options:**
1. <option 1>
2. <option 2>
3. Other approach

What would you like to do?
```

**Guardrails**

- Do not archive a change whose spec validation fails.
- Do not commit or push on `main` or `antirez-main`; those are mirror/legacy branches.
- Do not overwrite or delete an existing archive directory.
- Do not force-push, skip hooks, or rewrite history.
- Do not stage ignored paths such as `reference/`.
- Pause and ask before including unrelated working-tree changes.
- If the user declines any prompt, stop without making further changes.
