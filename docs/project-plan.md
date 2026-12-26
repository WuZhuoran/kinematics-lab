# Kinematics Lab engineering plan

Version 0.1 · Proposed design and acceptance criteria

Build one local motion-analysis engine for Taekwondo and dance. First establish
that a recorded frame can be traced to a pose and a measurement. Then validate
3D reconstruction before using it to give technique feedback.

The [delivery plan](delivery-plan.md) schedules Phases 0–2 into sprints and
milestones. Detailed requirements and test cases are in the
[specifications](specs/README.md).

## Hardware checklist

**Phase 0: verify the equipment.** Record versions, settings and measured results
in a hardware inventory. Treat compatibility as an open question until tested.

- [ ] Check Jetson Orin Nano power, JetPack, CUDA, TensorRT and free space.
- [ ] Mount the 500 GB SSD. Record and replay a test video on the Jetson;
      measure sustained writes and check for storage errors.
- [ ] Confirm image capture in OpenMV IDE. Run the official Nicla Vision Wi-Fi
      example and receive the stream on the Jetson over the local network.
- [ ] Identify both Teledyne FLIR models, interfaces, sensor formats, shutter
      types, trigger support, resolutions and frame rates.
- [ ] Verify Spinnaker support for the selected JetPack and ARM64 Linux versions.
      Test camera control on Linux and record any compatibility blockers.
- [ ] Choose lenses for the front and side views and measure full-body coverage
      at the intended working distance. The Edmund 50 mm lenses are
      [too narrow](hardware.md#flir-lens-coverage) for this.

## Capture and replay

**Phase 1: one camera, one person.** The first demo is five Taekwondo front
kicks. A user should be able to pause on any kick and inspect the skeleton and
hip and knee angles for that frame.

Build the first prototype in this order:

1. Define the frame contract and implement recorded-file replay. Use the same
   input path for offline experiments and live processing.
2. Record source video and a session manifest. Add the Nicla adapter after
   verifying its stream. Keep recording independent of inference.
3. Run pretrained person detection and 2D pose estimation. Benchmark RTMPose
   and Ultralytics YOLO-pose on identical clips before selecting a model
   ([decision 0004](decisions/0004-allow-ultralytics-yolo-pose.md)). Start with
   the runtime each library provides; compare ONNX Runtime and TensorRT in the
   benchmark, and defer further optimization until profiling.
4. Draw a skeleton, calculate image-plane angles and save timestamped keypoints.
   Check a T-pose, walking, squats, a front kick and a simple dance movement.
5. Segment the five repetitions, replay the session and compare two recordings.
   Add a simple viewer before investing in a full dashboard.

**Acceptance:** record continuously for 10 minutes without application failure.
Verify the frame-to-pose mapping during replay, including when inference is
deliberately slowed. Report capture and inference FPS separately, dropped frames,
latency and whether the skeleton stays usable during each movement.

## Calibrated 3D

**Phase 2: one FLIR camera.** Implement a Spinnaker adapter. Compare exposure,
gain, white balance, sharpness, field of view, sustained recording rate and pose
quality with Nicla. Save reusable settings. Switching cameras must preserve
frame IDs and timestamps without changing pose estimation.

**Phase 3: two FLIR cameras.** Establish overlapping front and side views.
Calibrate intrinsics, distortion and extrinsics using a ChArUco board. Measure
synchronization error, associate the same person and landmarks across views,
then triangulate with OpenCV, reject low-confidence outliers and filter over time.

**Acceptance:** repeat calibration and quantify 3D position and joint-angle
errors against independently measured landmarks or a validation rig. Report
reprojection error as a separate diagnostic. A plausible skeleton or low
reprojection error alone does not establish metric accuracy.

## Practice feedback

**Phase 4: shared motion analysis.** Define axes, landmarks, angle conventions,
units and handling of missing observations. Derive orientation, range of motion,
velocity, acceleration, trajectories, symmetry, smoothness and repetition
consistency. Recognize repetitions and phases with explicit state transitions.
Separately, align sequences with dynamic time warping and compare normalized
angles and trajectories against a reference.

Two proposed features turn that comparison into something a student can use:

1. **Score against a reference video**
   ([#94](https://github.com/WuZhuoran/kinematics-lab/issues/94)). The user picks
   a video of the right movement and records an attempt with a camera. The
   application aligns the repetitions and reports joint angles, key positions,
   phase timing and foot path. It combines them into a movement accuracy score
   from 0 to 100 %.
2. **Show the differences and how to improve**
   ([#95](https://github.com/WuZhuoran/kinematics-lab/issues/95)). The viewer shows
   both movements at the same point, highlights the largest differences and
   suggests what to change, such as "Chamber: bend the right knee 12° more".

Both work with one camera, so they can start after Phase 1 without waiting for
calibrated 3D. Until then they compare image-plane angles, and both videos need
the same camera view. The score measures similarity to one reference; it is not
an instructor's grade. It is a weighted mean of the metric scores
([decision 0010](decisions/0010-weighted-movement-accuracy-score.md)).

**Acceptance for both features:** a clip compared with itself scores 100 %, and
larger synthetic errors never raise the score. Every score and hint leads back to
a measurement and its frames. Report how the score agrees with instructor ratings
before removing the experimental label.

**Phase 5: instructor-reviewed modules.**

| Module | Initial focus | Feedback to validate |
| --- | --- | --- |
| Martial arts | Taekwondo stance, front, roundhouse and side kicks | Phase timing, balance, posture, hip and knee angles, foot trajectory |
| Dance | Short reference routines | Alignment, rhythm, symmetry, smoothness and consistency |

Check repetition counts, phase boundaries, agreement with instructor ratings
and repeatability of scores. Explain deviations with measurements and
instructor-approved rules. Consider learned classifiers only when labeled data
supports them.

**Phase 6: real-time practice.** Add live feedback, session history, comparison
reports and system health monitoring. Profile on the Jetson before optimizing
inference. NFC identification, Stream Deck controls and a Raspberry Pi remote
are later options.

## Proposed architecture

Use one modular Python application (`kinematics_lab`). Acquisition and inference
run independently on the Jetson. Both practice modules consume the same motion
features; neither needs camera SDKs or model-specific output formats.

```text
File replay / Nicla / FLIR
          |
     FramePacket ----> recorder ----> video + frame metadata
          |
     bounded queue
          |
   2D pose + tracking ----> optional calibrated multi-view reconstruction
          |                                      |
          +------------> motion features <-------+
                              |
                 recognition and comparison
                              |
                  Taekwondo / dance rules
```

- **Capture:** `CameraSource` exposes `open`, `read` and `close`. Each
  `FramePacket` carries `camera_id`, `frame_id`, `timestamp_ns`,
  `timestamp_source` and `image`. Keep the original capture time through replay.
- **Recording:** use a dedicated queue. Only the bounded live inference queue
  may discard stale frames to reduce latency. Account for drops explicitly.
- **Pose:** a common estimator returns people, 2D keypoints and confidence.
  Keep screen coordinates and monocular depth estimates distinct from metric 3D.
- **Geometry:** use NumPy and OpenCV. Each 3D observation needs a named joint,
  coordinates in metres, reference frame, confidence and reprojection error in
  pixels. Require calibration identity and validity metadata before coaching.
- **Application:** a local FastAPI service can expose sessions and stream live
  metrics over WebSocket to a React/TypeScript dashboard. Keep video on disk
  and index sessions locally.

## Session data and permissions

Preserve one original MP4 per camera. Keep frame IDs, timestamps and clock
sources alongside the video. A JSON manifest links camera settings, calibration
IDs, session configuration and derived data. Store 2D and 3D poses separately
in Parquet, with analysis results in JSON. Join by camera and frame identity,
not by position in an inference output list.

Keep raw recordings, instructor annotations and derived poses separate. School
phone videos are demonstrations, not 3D ground truth. Label movement, instructor
demonstration ID, time boundaries, phases, expected posture and angles, common
mistakes, quality and instructor comments.

Confirm permission for recording, analysis and any training use separately.
For minors, obtain school and parent or guardian consent. Restrict local access
and define retention before processing. Keep datasets, recordings and model
weights outside Git. Track model versions, checksums, licenses and manifests.

## Validation

Use replayable clips for repeatable comparisons before live tests. Plan for
pytest coverage of frame mapping, geometry, motion features and integration.

- **2D:** annotate sample frames. Measure per-joint localization error, PCK or
  OKS, confidence, stability and behavior under occlusion.
- **3D:** report calibration repeatability, synchronization offset, reprojection
  error and independent measurement errors with units.
- **Edge performance:** report end-to-end latency, p50/p95 processing times,
  CPU/GPU utilization, memory, temperature, throttling and SSD write throughput.

## Technical references

- [JetPack setup](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/setup_jetpack.html)
  and [Nicla Vision live streaming](https://docs.arduino.cc/tutorials/nicla-vision/live-streaming)
- [FLIR Spinnaker SDK](https://www.teledynevisionsolutions.com/products/spinnaker-sdk)
  and [MMPose deployment](https://mmpose.readthedocs.io/en/latest/user_guides/how_to_deploy.html)
- [Pose2Sim](https://github.com/perfanalytics/pose2sim) for multi-view geometry
  and [OpenCap](https://opencap.ai/) for video-based movement analysis
