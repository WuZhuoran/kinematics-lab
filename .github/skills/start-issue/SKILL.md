---
name: start-issue
description: Find or create a GitHub issue for Kinematics Lab, set its labels and project fields, and create the working branch. Use before starting any meaningful piece of work.
---

# Start work from an issue

1. **Look for existing work.**

   ```sh
   gh issue list -R WuZhuoran/kinematics-lab --state all --search "<keywords>"
   ```

   If an issue exists, read it and its linked issues, then comment that you
   are starting. If the work is still a question or idea without an agreed
   scope, start a thread in Discussions (Ideas or Q&A) instead.

2. **Choose the template.** Use the [experiment template](../../ISSUE_TEMPLATE/experiment.md)
   for hardware, accuracy or performance checks, and the
   [change template](../../ISSUE_TEMPLATE/change.md) for proposals and
   reproducible problems.

3. **Write the issue.**
   - **Goal or problem:** one or two sentences on why the work matters.
   - **Acceptance criteria:** checkboxes that can each be verified by a
     command, a file or a measurement with units.
   - **Out of scope:** what this issue deliberately leaves out.
   - **Trace:** phase, parent epic and related issues.

4. **Label it** with one `type:*` label, one or more `area:*` labels and a
   `phase:*` label when it belongs to a plan phase.

   ```sh
   gh issue create -R WuZhuoran/kinematics-lab --title "<summary>" \
     --body-file issue.md --label "type:feature" --label "area:capture" --label "phase:1"
   ```

5. **Add it to the [project board](https://github.com/users/WuZhuoran/projects/1)**
   and set **Status**, **Phase**, **Priority**, **Workstream**, **Sprint** and
   **Estimate (days)**. Look up field and option IDs with
   `gh project field-list 1 --owner WuZhuoran --format json`.

   ```sh
   gh project item-add 1 --owner WuZhuoran --url <issue-url>
   gh project item-edit --project-id <project-id> --id <item-id> \
     --field-id <field-id> --single-select-option-id <option-id>
   ```

6. **Connect large work.** Make the issue a sub-issue of its epic, and set
   **Blocked by** in the issue sidebar for issues that must finish first. Don't
   describe ordering only in prose.

7. **Assign yourself and branch from `main`.**

   ```sh
   gh issue edit <number> -R WuZhuoran/kinematics-lab --add-assignee "@me"
   git fetch origin
   git switch -c <type>/<short-description> origin/main
   ```

   Branch types are `feat`, `fix`, `docs`, `exp`, `chore` and `release`. Move
   the board Status to **In progress**.
