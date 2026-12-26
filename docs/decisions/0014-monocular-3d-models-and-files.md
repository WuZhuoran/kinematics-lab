# 0014: Register monocular 3D models and store their results in separate files

- Status: Proposed
- Date: 2026-12-26

## Context

[Decision 0012](0012-instanthmr-for-single-camera-3d.md) chose InstantHMR for 3D angles
from a single camera. The model registry only accepted 2D pose models and person
detectors, and the session files only had a place for 2D poses and, reserved for
Phase 3, triangulated joints
([#122](https://github.com/WuZhuoran/kinematics-lab/issues/122)).

These options were not chosen:

- **Use the reserved `JOINTS3D` table.** It needs a calibration ID and a reprojection
  error. A model's estimate has neither, and filling them with placeholders would make
  it look like a measurement.
- **Add the 3D angles to the `angles__*` files.** Programs that read those files today,
  such as repetition counting and scoring, would mix the two kinds of angles.

## Decision

- **Registry:** two more tasks. `monocular-3d-pose` models have the 70-keypoint skeleton
  `MHR-70`. `body-model` files turn a model's parameters into joints; they have no
  skeleton and no input size.
- **Files:** an analysis run with `--model-3d` also writes `monocular3d__<model_id>.parquet`
  (joints in metres, camera axes) and `monocular_angles__<model_id>.parquet`. Every row
  says `space = monocular_estimate`. The session manifest names the 3D model of the run
  in `monocular_model_id`.
- **Angles:** convention `angles-3d-v0.1`. Knee flexion is defined as in 2D. Hip flexion is
  the angle between trunk and thigh from 0° to 180°, without a sign, as in the
  benchmarks that led to decision 0012.

## Consequences

- The 2D files and their readers don't change, and old session manifests still load.
  Versions before this one can't load a manifest that has `monocular_model_id`.
- The 2D hip angle has a sign and the 3D one doesn't. A leg swung backwards has a negative
  2D angle and a positive 3D angle, so the two can't be compared there.
- The model reports no confidence. A 3D angle is only invalid if joints coincide, so
  `valid` does not mean that the estimate is good.
- Without a calibrated focal length, 1.05 image diagonals are assumed. The run summary
  says so.
- **Licence of the weights.** The [SAM License](https://github.com/Naturalpad-studio/InstantHMR/blob/6b187ea/LICENSE-SAM)
  allows commercial use. Anyone who passes the weights on must include its text.
  Publications must acknowledge the SAM Materials. Military, weapons, nuclear and espionage uses, and reverse
  engineering, are not allowed. The weights stay out of Git.
