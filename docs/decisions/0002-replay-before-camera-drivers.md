# 0002: Build file replay before camera drivers

- Status: Accepted
- Date: 2026-12-18

## Context

The project uses three capture paths: recorded files, Arduino Nicla Vision
and Teledyne FLIR cameras via Spinnaker. Camera compatibility is not yet
verified, and physical cameras make tests slow and hard to repeat.

## Decision

All capture paths implement one `CameraSource` interface that yields
`FramePacket` objects with `camera_id`, `frame_id`, `timestamp_ns`,
`timestamp_source` and `image`. Implement `VideoFileSource` first, then
Nicla Vision, then FLIR.

## Consequences

- Pose estimation and analysis can be developed and tested on identical
  recorded clips without hardware.
- Changing cameras must not require changes to pose or analysis code.
- Replay must preserve the original capture timestamps and frame IDs.
- Replay results do not verify hardware; live measurements are reported
  separately.
