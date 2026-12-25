# 0007: Define the frame contract around the host monotonic clock

- Status: Accepted
- Date: 2026-12-19

## Context

Every source, the recorder and every pose estimator depend on one frame
contract ([architecture §5.1–5.2](../specs/05-architecture.md#5-interfaces-and-data-contracts)).
Sources disagree on time: the Nicla Vision has no shared clock, FLIR cameras
have a device clock, and video files carry presentation timestamps. Phase 3
needs one timeline to compare cameras. The specifications call the replay
source `FileReplaySource`, while [decision 0002](0002-replay-before-camera-drivers.md)
calls it `VideoFileSource`. This record settles the proposed `ADR-004` and the
name ([#22](https://github.com/WuZhuoran/kinematics-lab/issues/22)).

## Decision

- Live sources stamp `timestamp_ns` with the host monotonic clock
  (`time.monotonic_ns()`, `CLOCK_MONOTONIC` on Linux) when the frame is
  received, and set `timestamp_source = "host_monotonic"`. Device frame
  counters and timestamps go in `device_frame_id` and `device_timestamp_ns`,
  never in place of the host values.
- Replay re-emits the original `frame_id`, `timestamp_ns` and
  `timestamp_source` of a recorded session. A plain video file has no host
  timestamps, so its frames use the frame index as `frame_id` and the
  container's presentation time as `timestamp_ns`, with
  `timestamp_source = "replay_original"`.
- `frame_id` strictly increases per camera within a session. A gap is logged
  and counted as a drop event with the missing IDs; an ID that does not
  increase raises `FrameOrderError`.
- `CameraSource.read()` returns `None` on timeout, raises `EndOfStream` when a
  finite source is exhausted and raises `CaptureError` on failure.
- The replay source is named `VideoFileSource`. It reads plain video files now
  and recorded sessions once the recorder exists.

## Consequences

- All sources share one timeline on the Jetson, so latency and cross-camera
  offsets can be measured without trusting device clocks.
- Host stamps include transport delay, such as Wi-Fi jitter from the Nicla.
  Device timestamps are kept so Phase 3 can estimate that delay.
- Monotonic time has no wall-clock meaning and resets at boot; the session
  manifest records the wall-clock start separately.
- The specifications use `VideoFileSource` from now on.
