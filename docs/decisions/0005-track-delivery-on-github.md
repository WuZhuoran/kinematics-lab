# 0005: Track delivery with milestones, sub-issues and a project board

- Status: Accepted
- Date: 2026-12-18

## Context

Phases 0–2 span about 26 weeks and roughly 45 work items with hardware
dependencies. Requirements and test cases are specified in `docs/specs`. The
plan needs to show progress toward each gate, what blocks what, and which
requirement each issue verifies, without a separate tracking tool.

## Decision

- Each phase gate is a GitHub milestone whose title ends with its release tag.
- Each phase has one epic issue (`type:epic`); work items are its sub-issues.
- Real prerequisites are recorded as blocked-by relationships.
- The project board adds Status, Priority, Sprint, Workstream, Estimate,
  Start date, Target date and Trace fields.
- Labels describe type, area, phase, waiting status, defect severity,
  evidence source and scope. Project fields, not labels, hold priority and
  sprint.

The [delivery plan](../delivery-plan.md) describes the conventions.

## Consequences

- Issues are the single source of truth for status; the delivery plan links
  to them instead of copying their state.
- Sprint and date fields must be updated when work moves between sprints.
- Requirement changes update the specs and the Trace field of affected issues.
