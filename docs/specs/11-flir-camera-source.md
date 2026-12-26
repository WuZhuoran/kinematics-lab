# 11 – FLIR camera source: design

Status: Proposed. The maintainer accepted the design on 2026-12-26; it is not implemented yet ([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45)). The measurements below are from the
Jetson Orin Nano Super with both cameras, JetPack 7.2.2, Spinnaker 4.4.0.246, 2026-12-25, in runs of 4 to 10 s.

**Goal:** make a FLIR camera a `CameraSource`, so `kinlab record --camera flir` works and pose, angles and the viewer
don't change. It covers SRS-CAP-007 and SRS-CAP-010.

**Not included:** saved settings profiles ([#46](https://github.com/WuZhuoran/kinematics-lab/issues/46)), the wired
trigger ([#47](https://github.com/WuZhuoran/kinematics-lab/issues/47)), the 10-minute recording test
([#48](https://github.com/WuZhuoran/kinematics-lab/issues/48)) and calibration.

## Decisions

| Question | Decision | Issue |
| --- | --- | --- |
| One camera per session first, or both together? | One at a time, using either camera. Recording both together comes next | [#131](https://github.com/WuZhuoran/kinematics-lab/issues/131) |
| How does Spinnaker get into the container? | An extra image, built only on the Jetson from the downloaded files ([decision 0013](../decisions/0013-spinnaker-in-a-local-image.md)) | [#132](https://github.com/WuZhuoran/kinematics-lab/issues/132) |

The two changes in [Contract and requirement changes](#contract-and-requirement-changes) were accepted with the design.

## What the cameras showed

| Finding | Consequence |
| --- | --- |
| After the reader paused for 2 s, 60 frames were lost. The SDK's frame ID and the camera's own frame counter both showed **no gap**. The camera's timestamps did | Detect lost frames from the camera's timestamps, never from the frame ID |
| Two cameras at 2448 × 2048 and 60 FPS deliver 30 FPS each, also without a gap in the IDs | The same check reports this as lost frames instead of hiding it |
| `VideoMode` `Mode1` gives 1224 × 1024 with the full field of view. Both cameras reached 120 FPS each without losses | Use it as the default size |
| The cameras are monochrome. `BalanceRatio` and `BalanceWhiteAuto` don't exist | White balance is recorded as absent |
| Each frame can carry its own exposure, gain and timestamp | Fill `exposure_us` and `gain_db` from the frame, not from the settings |
| With 60 driver buffers, a 0.5 s pause of the reader lost nothing. With the default it lost about 20 frames | Set the buffers explicitly |
| Copying a full-size frame takes 1.7 ms | Copying in `read()` is affordable |

## Design

```mermaid
flowchart LR
    C[FLIR camera] -->|USB 3| B[Driver buffers, 1 s]
    B --> S["SpinnakerSource.read()"]
    S -->|FramePacket, Mono8| R[Recorder]
    S --> Q[Live queue] --> P["Pose: packet.bgr()"]
    R --> T["MP4: packet.bgr()"]
```

### Opening a camera

- `SpinnakerSource(serial, camera_id, session_id)` in `kinematics_lab/capture/spinnaker_source.py`. `PySpin` is
  imported when the camera is opened, so the package still works without it.
- Cameras are chosen by **serial number**, because the order in which drivers list them is not fixed. With one camera
  connected the number is optional. With several, the error lists them.
- The default `camera_id` is `flir-<serial>`. Manifests stay local, so the number isn't published.
- Trigger mode is switched off and every setting is written, then read back into `CameraInfo.applied_settings`. A
  camera keeps settings from earlier programs until it loses power, so nothing is assumed.

### Settings

| Setting | Values | Default |
| --- | --- | --- |
| Size | 1224 × 1024 or 2448 × 2048, both with the full field of view. Other sizes are refused until #46 | 1224 × 1024 |
| Frame rate | Up to the camera's limit for the size; a higher value is refused | 60 FPS |
| Exposure | Fixed value in µs, or automatic | Automatic |
| Gain | Fixed value in dB, or automatic | Automatic |
| Pixel format | `Mono8` | `Mono8` |

Pose models scale a person down to a few hundred pixels, so half size should be enough. That is an assumption to check
with BM-03. The sizes need this much recording speed and space:

| Size and rate | Data rate | 10 minutes |
| --- | --- | --- |
| **1224 × 1024, 60 FPS (default)** | 75 MB/s | 45 GB |
| 1224 × 1024, 120 FPS | 150 MB/s | 90 GB |
| 2448 × 2048, 30 FPS | 150 MB/s | 90 GB |
| 2448 × 2048, 60 FPS | 301 MB/s | 180 GB |

The recorder is proven for 10 minutes at 124 MB/s ([decision 0011](../decisions/0011-raw-frames-in-chunk-files.md)).
Higher rates are for #48 to test.

Automatic exposure can be as long as the frame time, 16 ms at 60 FPS, which blurs a fast kick. Use a fixed short
exposure for kicks. That needs much more light than the test room had, where the cameras chose 52 ms at 10 FPS and
about 29 dB of gain.

### Frame identity and lost frames

- `timestamp_ns` is the host monotonic time when `read()` receives the frame ([decision 0007](../decisions/0007-host-monotonic-frame-contract.md)).
  The camera's time goes in `device_timestamp_ns` and the SDK's ID in `device_frame_id`.
- `frame_id` starts at 0 and advances by the number of frame periods between two camera timestamps, rounded, and by at
  least 1. A skipped period becomes a gap, which the existing `FrameIdGapDetector` logs and counts.
- Frames the SDK marks as incomplete are never passed on. They count in `incomplete_frames` and leave a gap.
- Driver buffers hold one second of frames, at most 256 MB, oldest first. The recorder has its own 256 MB after that.

### Failures

- No frame within the timeout: `read()` returns `None`.
- No frame for 3 s, or an SDK error: close the camera, find it again by serial number and restore the settings. Five
  attempts with doubling delays from 0.5 s, as for the Nicla. Frames missed meanwhile are estimated from host time and
  recorded as a gap.
- All attempts fail: `CaptureError`. The session is saved as `failed` with everything recorded so far.
- `close()` is safe to call twice. The SDK is released when the last open camera closes, so two sources can run in one
  program later.

### Commands

```sh
kinlab flir --seconds 10                       # rate, losses and applied settings, like `kinlab nicla`
kinlab record --camera flir --serial <number> --size 1224x1024 --fps 60 --exposure-us 2000 ...
```

`scripts/jetson/kinlab-docker.sh` passes connected FLIR cameras into the container, as it does for the Nicla.

## Contract and requirement changes

1. **New method `FramePacket.bgr()`.** Pose models, the MP4 copy and snapshots need three channels and refuse anything
   but `BGR8` today. The method returns the image unchanged for `BGR8`, repeats the grey channel for `Mono8`, and
   raises an error for other formats. Fields and stored data stay the same. Converting in the source instead would
   triple the recorded data.
2. **SRS-CAP-007 and #45:** white balance applies to colour cameras only. **#48:** `Mono8` instead of raw Bayer.
   **[Architecture §5.2](05-architecture.md#52-camerasource):** frame IDs come from the camera's timestamps, not its
   `FrameID`.

## Tests

| Level | What it checks |
| --- | --- |
| Unit, with a simulated `PySpin` | Source conformance suite (TC-U-005); lost frames found from timestamps while the IDs have no gap; incomplete frames; choosing by serial number; refused settings; reconnect; release after an error |
| Unit | `bgr()` for each format; a `Mono8` session is recorded, replayed identically and converted to MP4 |
| Hardware, both cameras in turn | Settings read back (TC-H-005); 60 FPS for 60 s without losses; a deliberate pause is reported as lost frames |
| Hardware, by hand | Unplug a camera during a run and plug it in again |

Pose accuracy on monochrome images has not been measured. It can be checked without new lenses by converting the public
benchmark clips ([09](09-public-dataset-benchmarks.md)) to grey and comparing the results.

## Order of work

1. `FramePacket.bgr()` and `Mono8` through pose, replay and MP4. Needs no camera.
2. `SpinnakerSource`, its simulated tests and `kinlab flir`.
3. The container (#132), `kinlab record --camera flir` and the hardware tests.
