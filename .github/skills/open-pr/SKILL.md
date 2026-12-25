---
name: open-pr
description: Prepare, check and open a pull request for Kinematics Lab that follows the repository's template and merge rules. Use when work on an issue branch is ready for review.
---

# Open a pull request

1. **Update the branch.**

   ```sh
   git fetch origin
   git rebase origin/main
   ```

2. **Run the checks, from narrowest to widest.**
   - Always: `git diff --check origin/main...HEAD`, and confirm that changed
     Markdown links and heading anchors resolve.
   - Python, once the package exists: `uv run ruff format --check`,
     `uv run ruff check`, `uv run mypy kinematics_lab` and
     `uv run pytest -m "not hardware"`.
   - Hardware behaviour: follow the `jetson-validation` skill, or say that
     you didn't run it.

3. **Update the records.**
   - Fill in the Changelog section of the pull request description: one
     `- <Category>: <text>` bullet per change users or contributors would
     notice, or `None`. Don't edit `CHANGELOG.md` directly; shared edits make
     pull requests conflict.
   - Add a [decision record](../../../docs/decisions/README.md) with the
     `write-adr` skill for architectural, contract, tooling or licensing
     decisions.
   - Update the docs that describe the changed behaviour.

4. **Check for data and secrets.** Run `git status` and review the full staged
   diff. Remove recordings, frames, participant data, weights, engines and
   credentials.

5. **Open a draft pull request against `main`.** Title it `<area>: <summary>`,
   for example `docs: Add the data policy`. For code, use the branch type
   with an optional scope, for example `feat(capture): Add the Nicla Vision source`.
   Fill in the [template](../../pull_request_template.md):
   - **Change and rationale:** what changed and why, and `Closes #<issue>`.
   - **Verification:** the commands run and where (x86, replay, Jetson, live
     camera), with results and units. End with `Not validated on: …`.
   - **Data handling:** tick the checkbox only after step 4.

   ```sh
   git push -u origin HEAD
   gh pr create -R WuZhuoran/kinematics-lab --draft --base main \
     --title "<area>: <summary>" --body-file pr.md
   ```

   Add labels such as `breaking-change` if they apply.

6. **Mark it ready** with `gh pr ready` once checks pass, and move the issue's
   board Status to **In review**.

7. **Respond to review** with new commits; don't force-push during review
   unless asked. Resolve every review thread; the `main` ruleset requires it.
   The pull request is squash-merged, the branch is deleted, and the linked
   issue closes.
