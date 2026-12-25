---
name: write-adr
description: Write an architecture or workflow decision record for Kinematics Lab. Use for decisions that are hard to reverse, such as contracts, data formats, tooling, licenses or workflow.
---

# Write a decision record

Write a record when a decision is hard to reverse or would puzzle a future
contributor: a change to `CameraSource`, `FramePacket` or the session format,
a new tool or framework, a copyleft license, or a workflow rule. Don't write
one for small choices that a code comment can explain.

1. **Find the next number** in the table in
   [docs/decisions/README.md](../../../docs/decisions/README.md).

2. **Create `docs/decisions/NNNN-short-title.md`** in the format from the
   README, filling in:
   - **Context:** the problem, the constraints and the options considered
   - **Decision:** what was chosen, in one or two sentences
   - **Consequences:** what becomes easier and harder, and what must change

3. **Set `Status: Proposed`** in the pull request, and change it to
   `Accepted` before merge, once review agrees. If the maintainer already
   chose in a Decision issue, set `Accepted` and `Decided in: #<issue>`, keep
   the options that weren't chosen under **Context**, and write
   `Closes #<issue>` in the pull request.

4. **Add the record to the table** in the README.

5. **To change an earlier decision,** add a new record and mark the old one
   `Superseded by NNNN`. Don't rewrite accepted records.
