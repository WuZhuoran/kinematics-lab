# Decision records

Short records of decisions that shape the architecture or workflow. Each one
explains the context, the decision and its consequences, so later changes can
revisit the reasoning instead of rediscovering it.

| ID | Decision | Status |
| --- | --- | --- |
| [0001](0001-local-first-edge-processing.md) | Process data locally on the Jetson | Accepted |
| [0002](0002-replay-before-camera-drivers.md) | Build file replay before camera drivers | Accepted |
| [0003](0003-separate-2d-and-calibrated-3d.md) | Keep image-plane and calibrated 3D measurements separate | Accepted |
| [0004](0004-allow-ultralytics-yolo-pose.md) | Allow Ultralytics YOLO-pose as a candidate model | Accepted |
| [0005](0005-track-delivery-on-github.md) | Track delivery with milestones, sub-issues and a project board | Accepted |
| [0006](0006-use-python-3-14.md) | Use Python 3.14 as the main Python version | Superseded by 0008 |
| [0007](0007-host-monotonic-frame-contract.md) | Define the frame contract around the host monotonic clock | Accepted |
| [0008](0008-jetpack-7-python-3-12-container.md) | Run on JetPack 7.2 with Python 3.12 in NVIDIA's PyTorch container | Proposed |
| [0009](0009-changelog-in-pull-requests-and-restacking.md) | Keep dependent pull requests free of merge conflicts | Proposed |
| [0010](0010-weighted-movement-accuracy-score.md) | Score movements with weighted metrics and tolerances | Accepted |
| [0011](0011-raw-frames-in-chunk-files.md) | Record raw frames in chunk files and transcode afterwards | Accepted |
| [0012](0012-instanthmr-for-single-camera-3d.md) | Use InstantHMR for 3D angles from a single camera | Accepted |
| [0014](0014-monocular-3d-models-and-files.md) | Register monocular 3D models and store their results in separate files | Proposed |

Proposed decisions `ADR-001` … `ADR-008` in the
[architecture specification](../specs/05-architecture.md#10-architecture-decision-records-adrs)
become numbered records here once accepted.

## Adding a record

Copy the format below into `NNNN-short-title.md` with the next number and add
it to the table. Propose it in a pull request. To change a decision, add a new
record and mark the old one `Superseded by NNNN`. When the maintainer made the
decision in a [Decision issue](../development/collaboration.md#decisions), the
record is `Accepted`, links that issue and closes it.

```markdown
# NNNN: Title

- Status: Proposed | Accepted | Superseded by NNNN
- Date: YYYY-MM-DD
- Decided in: #NNN (when a Decision issue settled it)

## Context

## Decision

## Consequences
```
