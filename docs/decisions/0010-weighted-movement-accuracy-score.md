# 0010: Score movements with weighted metrics and tolerances

- Status: Accepted
- Date: 2026-12-25
- Decided in: [#96](https://github.com/WuZhuoran/kinematics-lab/issues/96)

## Context

Comparing a recorded movement with a reference video
([#94](https://github.com/WuZhuoran/kinematics-lab/issues/94)) gives several
measurements. Users also want one accuracy number from 0 to 100 %, and will read
it as a judgement, so everyone must be able to see where it comes from.

These options were not chosen:

- **One distance converted to a percentage**, such as the remaining dynamic time
  warping distance. It is hard to explain, warping hides timing errors, and the
  conversion is arbitrary.
- **A score learned from instructor ratings.** There is no labelled data, and
  training needs separate consent.
- **Metrics without an overall score.** It leaves out the number users asked for.

## Decision

Give each metric 100 % up to a tolerance, 0 % from a limit, and a straight line in
between. The movement accuracy score is the weighted mean of the metric scores.

| Metric | Weight | 100 % at or below | 0 % at or above |
| --- | --- | --- | --- |
| Joint-angle path | 40 % | 5? | 30? |
| Key positions | 30 % | 5? | 30? |
| Phase timing | 15 % | 3 percentage points | 20 percentage points |
| Foot path | 15 % | 0.05 leg lengths | 0.40 leg lengths |

The weights, tolerances and limits live in a versioned scoring profile per movement.
[Architecture ?5.7](../specs/05-architecture.md#57-reference-comparison-result-phase-4-proposed)
defines each metric.

## Consequences

- Every lost point leads back to a metric and its frames, and the same tolerances
  can drive the improvement hints
  ([#95](https://github.com/WuZhuoran/kinematics-lab/issues/95)).
- An average can hide one serious fault, so the score is always shown with the
  metric scores.
- The numbers are starting values, not measurements. The score stays labelled
  experimental until BM-06 compares it with instructor ratings. Poor agreement
  changes the weights first.
- Changing a number needs a new profile version. Scores from different profile
  versions can't be compared.
