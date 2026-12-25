---
name: triage
description: Triage new Kinematics Lab issues and discussions by finding duplicates, applying labels, setting project fields and moving items between Discussions and Issues. Use for items labeled status:needs-triage or new discussion threads.
---

# Triage issues and discussions

1. **List untriaged issues.**

   ```sh
   gh issue list -R WuZhuoran/kinematics-lab --label "status:needs-triage"
   ```

2. **Check for exposed data first.** If an issue or comment contains
   recordings, frames showing participants or names, hide the content and
   follow the [security policy](../../../SECURITY.md).

3. **Look for duplicates** with `gh issue list --state all --search
   "<keywords>"`. Close a duplicate with a link to the original.

4. **Decide where it belongs.**
   - A question or an idea without agreed scope: convert it to a discussion
     (**Convert to discussion** in the issue sidebar).
   - A choice between concrete options that needs the maintainer: make sure it
     follows the Decision form, with `status:needs-decision`, as in the
     `request-decision` skill.
   - A discussion that has reached agreed scope: open an issue with the
     `start-issue` skill and link the discussion.

5. **Label it** with one `type:*` label, `area:*` labels and a `phase:*` label.
   Bugs also get `severity:1`, `severity:2` or `severity:3`. Add
   `status:blocked` or `status:needs-decision` if it can't proceed. Then
   remove `status:needs-triage`.

6. **Set its project fields:** Status (Backlog or Ready), Phase, Priority and
   Workstream.

7. **Mark open work.** Add `good first issue` only when the issue includes a
   "Where to start" note that names the files and the first step. Add
   `help wanted` when outside help is welcome.
