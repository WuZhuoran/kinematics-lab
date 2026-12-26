# 0012: Use InstantHMR for 3D angles from a single camera

- Status: Accepted
- Date: 2026-12-26
- Decided in: [#118](https://github.com/WuZhuoran/kinematics-lab/issues/118)

## Context

Image-plane angles are only accurate for front kicks filmed within about 15° of
side-on. Until two calibrated cameras are triangulated in Phase 3, other kicks and
dance have no usable angles.
[Specification 10](../specs/10-monocular-3d-benchmarks.md) compared the
alternatives on public data with motion capture and body-worn sensors
([#99](https://github.com/WuZhuoran/kinematics-lab/issues/99)). InstantHMR was the
best single-camera method. On the MADS dataset its median knee error, with joint
offsets removed, was 7.1°, against 7.0–7.2° for triangulation from two or three
cameras.

These options were not chosen:

- **Image-plane angles only until Phase 3.** No new model, but no usable angles for
  roundhouse, side and spinning kicks from one camera.
- **InstantHMR `medium-fit1`.** About 0.5° better on the knee, but its weights are
  limited to non-commercial use.
- **Wait for our own Taekwondo and two-camera recordings.** It would rest on our own
  data, but delays any 3D feedback by one or two phases.

## Decision

- For a single camera, measure 3D knee and hip angles with InstantHMR
  `medium-commercial-fit1`, on the person box of the RTMPose detector.
- Store its output as `monocular_estimate`, never as `metric_3d`
  ([0003](0003-separate-2d-and-calibrated-3d.md)).
- Keep RTMPose-m Halpe-26 for the 2D overlay, feet and repetition counting.
- In Phase 3, triangulate RTMPose-m, and keep InstantHMR per view as a cross-check
  and fallback.

## Consequences

- The backend is optional, and the 2D path stays as it is, so the choice is easy to
  reverse. [#122](https://github.com/WuZhuoran/kinematics-lab/issues/122) adds it.
- The model registry must accept a 3D model and its 70-keypoint skeleton. That
  contract change gets its own decision record.
- The weights are under the SAM License, so its terms must be checked before use.
- The model relies on a learned body shape and may swap the left and right leg in
  side-on views.
- None of this was measured on Taekwondo or on our cameras. Don't use these angles for
  coaching until they have been compared with triangulated Taekwondo kicks. Errors
  above about 10° there would reopen this decision.
