# 05 – Architecture & Interface Specification

**Version:** 0.1 (draft) · **Implements:** `04-srs.md` (Phases 0–2; §5.7 proposed for Phase 4) · **Design horizon:** Phase 3 compatible

## 1. Architecture principles

1. **Frame identity is sacred.** Every derived record joins back to (`session_id`, `camera_id`, `frame_id`).
2. **Recording never waits for inference.** Separate queues; only the live inference queue may drop.
3. **Same path for offline and live.** File replay and cameras implement one `CameraSource` interface.
4. **Model-agnostic downstream.** Features and coaching logic never see model-specific formats.
5. **2D ≠ 3D.** Image-plane, monocular-estimate and metric-3D data live in different, labelled fields.
6. **Raw data is immutable.** Derived data can always be regenerated from raw data + manifest + model registry.

## 2. Context

```text
 ┌──────────────┐   Wi-Fi (MJPEG/TCP)   ┌──────────────────────────────────────────┐
 │ Nicla Vision │ ───────────────────► │                                          │
 └──────────────┘                       │      Jetson Orin Nano (kinematics_lab)   │
 ┌──────────────┐   USB3 / GigE (PySpin)│                                          │──► Local display (viewer)
 │ FLIR camera  │ ───────────────────► │                                          │
 └──────────────┘                       │                                          │──► SSD: /data/kinlab
 ┌──────────────┐   files               │                                          │
 │ Recorded clip│ ───────────────────► │                                          │
 └──────────────┘                       └──────────────────────────────────────────┘
```

## 3. Component view

```text
 CameraSource (File | Nicla | Spinnaker)
        │  FramePacket
        ▼
   FrameDispatcher ──────────────► RecordQueue (unbounded-with-alarm) ──► Recorder ──► raw frames + frames.parquet
        │
        └──────────► LiveQueue (bounded, drop-oldest, counted)
                              │
                              ▼
                       PoseEstimator (rtmlib RTMPose | YOLO-pose)  ── ModelRegistry
                              │  PoseFrame
                              ▼
                       SubjectSelector / Tracker
                              │
                              ▼
                       Geometry (angles, validity, smoothing)
                              │  FeatureFrame
                              ▼
                 ┌────────────┴─────────────┐
           RepetitionSegmenter        Viewer / Comparison
                 │                          │
                 └──────► PoseStore (Parquet) / Results (JSON)
 HealthMonitor (tegrastats, disk, queues) ──► health.jsonl
```

### 3.1 Package layout

```text
kinematics_lab/
  capture/        base.py (CameraSource, FramePacket), file_source.py, session_source.py, nicla_source.py, spinnaker_source.py
  recording/      session.py (capture loop, fan-out), recorder.py, raw_frames.py, live_queue.py, manifest.py, disk_space.py, transcode.py
  pose/           base.py (PoseEstimator, PoseFrame), rtmlib_backend.py, yolo_backend.py, registry.py, benchmark.py
  tracking/       subject_selector.py
  geometry/       conventions.py, angles.py, filters.py
  analysis/       repetitions.py, comparison.py, dtw.py (experimental)
  storage/        schemas.py, pose_store.py, session_layout.py, consent.py, retention.py
  viewer/         frames.py, player.py (OpenCV/Qt), overlay.py
  monitoring/     health.py, performance.py, session_log.py
  config/         defaults.yaml, camera_profiles/*.yaml
  cli.py          kinlab record | replay | analyze | view | compare | benchmark | health | retention
tests/            unit/, integration/, hardware/ (marked), data/ (small synthetic fixtures)
docs/             this document set
```

## 4. Runtime and concurrency model

| Thread / process | Responsibility | Queue in | Queue out | Drop policy |
|---|---|---|---|---|
| Capture thread (per camera) | `read()` from source; stamp `timestamp_ns` | — | Dispatcher | Never drops; device drops detected via frame counter |
| Dispatcher | Fan-out to recorder and live queues | Capture | RecordQueue, LiveQueue | LiveQueue: drop-oldest, counted |
| Recorder process | Write raw frames + metadata | RecordQueue | Disk | Never drops; overrun alarm at high-water mark |
| Inference worker | Pose estimation | LiveQueue | Feature pipeline | N/A |
| Feature/analysis | Angles, validity, segmentation | Pose results | Store, viewer | N/A |
| Health monitor | 1 Hz system metrics | — | health.jsonl | N/A |

- The recorder runs in a **separate process** (multiprocessing with shared-memory frame buffers) to avoid GIL contention with inference.
- LiveQueue default size: 2 frames (provisional) → favours freshness.
- Offline `analyze` mode reads `VideoFileSource` with LiveQueue replaced by a blocking queue (no drops).

## 5. Interfaces and data contracts

### 5.1 `FramePacket`

```python
@dataclass(frozen=True)
class FramePacket:
    session_id: str
    camera_id: str                  # e.g. "nicla-01", "flir-21345678"
    frame_id: int                   # strictly increasing per camera
    timestamp_ns: int               # host CLOCK_MONOTONIC at frame receipt
    timestamp_source: Literal["host_monotonic", "device", "replay_original"]
    image: np.ndarray               # HxWx3 uint8 BGR, or HxW raw Bayer (pixel_format says which)
    pixel_format: str               # "BGR8", "BayerRG8", "Mono8", ...
    device_frame_id: int | None = None
    device_timestamp_ns: int | None = None
    exposure_us: float | None = None
    gain_db: float | None = None
```

### 5.2 `CameraSource`

```python
class CameraSource(Protocol):
    camera_id: str
    def open(self, settings: CameraSettings) -> CameraInfo: ...   # returns applied (read-back) settings
    def read(self, timeout_s: float = 1.0) -> FramePacket | None: ...  # None = timeout; EndOfStream when a file ends; CaptureError on fatal
    def close(self) -> None: ...
    def stats(self) -> CaptureStats: ...   # frames, device drops, incomplete frames, reconnects
```

| Implementation | Transport | Frame ID source | Notes |
|---|---|---|---|
| `VideoFileSource` | Video files | Frame index | Optional real-time pacing using the container's timestamps |
| `RecordedSessionSource` | Sessions made by `kinlab record` | Original recorded IDs, with the original drops | Original timestamps, clock name and pixels; optional real-time pacing |
| `NiclaSource` | USB serial by default, or TCP over Wi-Fi as a backup, with `scripts/nicla/main.py` on the board ([guide](../development/nicla-vision.md)) | Host counter offset by the frame counter the Nicla script sends | Reconnect with logged gap |
| `SpinnakerSource` | PySpin USB3/GigE | Device `FrameID` + host counter | Read-back of ExposureTime, Gain, BalanceRatio, AcquisitionFrameRate, TriggerMode |

### 5.3 `CameraSettings` profile (YAML)

```yaml
profile: flir_front_dojang_v1
camera_model: "TBD (Phase 0)"
pixel_format: BayerRG8
width: 1440
height: 1080
offset_x: 0
offset_y: 0
acquisition_frame_rate: 60.0     # provisional
exposure_us: 1500                # short exposure to limit motion blur (provisional)
gain_db: 6.0
white_balance: {mode: off, red: 1.45, blue: 1.80}
trigger: {mode: off, source: Line0, activation: RisingEdge}   # Phase 3 ready
```

### 5.4 `PoseEstimator` and `PoseFrame`

```python
class PoseEstimator(Protocol):
    model_entry: ModelRegistryEntry
    def warmup(self, n: int = 20) -> None: ...
    def infer(self, frame: FramePacket) -> PoseFrame: ...

@dataclass
class PersonPose:
    person_id: int                  # local to frame; tracker assigns track_id
    bbox_xyxy: tuple[float, float, float, float]
    keypoints_px: np.ndarray        # (K, 2) float32, image pixels
    scores: np.ndarray              # (K,) float32 in [0, 1]
    skeleton: str                   # "halpe26" | "coco17" | "wholebody133"

@dataclass
class PoseFrame:
    session_id: str
    camera_id: str
    frame_id: int
    timestamp_ns: int               # copied from FramePacket
    persons: list[PersonPose]
    model_id: str                   # registry key
    inference_ms: float
    space: Literal["image_plane"] = "image_plane"
```

Backends: `RtmlibBackend` (RTMPose/RTMO via ONNX Runtime CPU/CUDA or TensorRT) and `YoloPoseBackend`
(Ultralytics YOLO11/YOLO26-pose, PyTorch or TensorRT export; allowed by decision 0004). Backend-specific keypoint orders are mapped to the
named-skeleton definitions in `geometry/conventions.py`.

### 5.5 Feature records

```python
@dataclass
class AngleValue:
    name: str                       # "hip_flexion_R"
    value_deg: float | None
    valid: bool
    reason: str | None              # "low_conf:knee_R", "missing", ...
    space: Literal["image_plane", "monocular_estimate", "metric_3d"]
    convention_version: str         # e.g. "angles-v0.1"
```

### 5.6 Reserved 3D observation (Phase 3, not populated in Phases 1–2)

| Field | Type | Unit |
|---|---|---|
| joint | str | — |
| x, y, z | float | metres |
| reference_frame | str | e.g. `world_charuco_v1` |
| confidence | float | 0–1 |
| reprojection_error_px | float | pixels |
| calibration_id | str | — |
| n_views | int | — |

### 5.7 Reference comparison result (Phase 4, proposed)

Status: Proposed. The scoring method is set by [decision 0010](../decisions/0010-weighted-movement-accuracy-score.md); its
numbers are starting values that have not been measured. Requirements: SRS-CMP-003 to SRS-CMP-009.

```mermaid
flowchart LR
    R[Reference video] --> A[Pose, angles and phases]
    B[Attempt: camera or file] --> A
    A --> C{Comparable?}
    C -- no --> N[Reason, no score]
    C -- yes --> D[Align phase by phase]
    D --> M[Metrics and coverage]
    M --> S[Score 0–100 %]
    M --> H[Differences and hints]
```

The comparison and the score are implemented in `kinematics_lab/analysis/scoring.py` for front kicks
([#94](https://github.com/WuZhuoran/kinematics-lab/issues/94)), and the hints in `kinematics_lab/analysis/hints.py`
([#95](https://github.com/WuZhuoran/kinematics-lab/issues/95)).

The reference is an ordinary session, so it uses the same analysis, storage, consent and retention rules as the
attempt. One repetition of it is chosen as the reference repetition.

There is a reason instead of a score in these cases:

| Reason | When |
|---|---|
| `movement_mismatch`, `model_mismatch`, `convention_mismatch` | The sessions differ in movement, pose model (and so skeleton) or angle convention. The runtime may differ |
| `view_mismatch`, `view_not_side` | The operator stated different views with `kinlab segment --view`, or a view other than `side` |
| `side_mismatch` | The other leg kicks, and mirroring is off |
| `visible_side_mismatch`, `facing_unknown` | The camera sees the other side of the body, or the facing direction is unclear |
| `low_coverage` | Fewer than 80 % of the needed samples are valid |

The stated view is not checked against the image, so a camera that is 30° off but called `side` still gives a score.

Each metric difference `d` becomes a metric score. It is 100 % up to a tolerance `T`, 0 % from a limit `L`, and linear
in between: `100 × clamp((L − d) / (L − T), 0, 1)`. The repetition score is the weighted mean of the metric scores,
and the session score is the mean of the scored repetitions.

| Metric | Difference `d` | Weight | `T` | `L` |
|---|---|---|---|---|
| Joint-angle path | Mean absolute hip and knee flexion difference of the kicking leg over the aligned repetition | 40 % | 5° | 30° |
| Key positions | Mean absolute hip and knee flexion difference at chamber and peak extension | 30 % | 5° | 30° |
| Phase timing | Mean absolute difference in each phase's share of the repetition duration | 15 % | 3 percentage points | 20 percentage points |
| Foot path | Mean distance between the kicking leg's ankle positions, relative to the hips and divided by leg length | 15 % | 0.05 | 0.40 |

For example, differences of 12°, 10°, 8 percentage points and 0.12 give metric scores of 72 %, 80 %, 71 % and 80 %,
and a repetition score of 75 %.

- **Profiles:** weights, tolerances and limits live in a versioned profile per movement. Scores from different profile
  versions, pose models or references are not comparable.
- **Coverage:** the share of the samples needed by the metrics that are valid. A metric without valid samples is left
  out and the remaining weights are rescaled. Below the minimum coverage there is no score.
- **Reported, not scored:** total duration and the spread between repetitions.
- **Hints:** fixed templates turn up to three differences per repetition into text, the largest loss first. No language
  model is involved. They use the hip and knee at the chamber, at the peak and on average during the retraction, and the
  phase with the largest timing difference. A difference within its metric's tolerance, a missing measurement and a
  repetition without a score give no hint. The foot path gives none, because it follows from the hip and knee.

- **Sampling:** the reference repetition is sampled at 101 evenly spaced times, and the attempt at the same share of the
  same phase. Angles are the smoothed ones. The ankle is used for the foot because every skeleton has it.

`kinlab differences` shows one attempt next to the reference (`kinematics_lab/viewer/differences.py`). Both sides show the
same one of the 101 aligned steps, each with the frame and skeleton of its own `frame_id`. The ghost is the reference
skeleton, scaled by the ratio of the leg lengths, moved to the attempt's mid-hip and flipped if the attempt is mirrored.
A joint is marked where its angle differs by more than the tolerance of the joint-angle path at that step.

The result is stored in `derived/comparison__<run_id>.json` of the attempt session. It holds the reference session and
repetition, profile version, model ID, angle convention, `space`, mirroring, metric values with frame IDs, coverage,
scores and hints.

## 6. Storage layout and schemas

```text
/data/kinlab/                         (outside Git; group-restricted 0750)
  registry/models.json                (model registry)
  consent/consent_register.csv        (data steward only, §6.4)
  consent/deletions.jsonl             (audit log of deleted sessions)
  sessions/<session_id>/
    manifest.json
    raw/<camera_id>/chunk-000000.raw  (uncompressed frames, decision 0011)
    raw/<camera_id>/frames.parquet    (frame metadata)
    derived/<camera_id>/video.mp4     (post-session transcode, for viewing)
    derived/<camera_id>/pose2d__<model_id>.parquet
    derived/<camera_id>/angles__<model_id>.parquet
                                      (live results end in __live; they lack the skipped frames)
    derived/<camera_id>/monocular3d__<model_id>.parquet, monocular_angles__<model_id>.parquet
                                      (3D estimates from one camera, decision 0014)
    derived/<camera_id>/repetitions__<model_id>.json (key frames, automatic and corrected)
    derived/results__<run_id>.json    (repetitions, summaries)
    derived/comparison__<run_id>.json (reference comparison; Phase 4, proposed)
    annotations/                      (instructor labels; never overwritten by software)
    logs/app.jsonl, logs/health.jsonl, logs/performance.json
```

### 6.1 `manifest.json` (example)

Schema version 0.1, written by `kinematics_lab/recording/manifest.py`:

```json
{
  "session_id": "2027-02-20T10-15-03Z_taekwondo-front_kick",
  "created_utc": "2027-02-20T10:15:03+00:00",
  "status": "complete",
  "consent": {"consent_id": "C-0007", "subject_is_minor": false, "uses": ["recording", "analysis"],
              "guardian_consent_id": null, "school_consent_id": null},
  "retention_until": "2028-02-20",
  "movement": {"discipline": "taekwondo", "label": "front_kick", "planned_reps": 5},
  "software": {"kinematics_lab": "0.3.0", "git_commit": "abc1234", "l4t": "R39.2.2"},
  "cameras": [{"camera_id": "nicla-01", "model": "Arduino Nicla Vision", "width": 640, "height": 480,
               "frame_rate": 17.3, "pixel_format": "BGR8", "applied_settings": {},
               "settings_profile": null, "calibration_id": null, "distance_m": 3.5, "height_m": 1.0, "frames": 178, "dropped_frames": 2,
               "incomplete_frames": 2, "reconnects": 0, "missing_frame_ids": [41, 90]}],
  "stop_reason": "duration",
  "files": [{"path": "raw/nicla-01/frames.parquet", "sha256": "…"}],
  "runs": [{"run_id": "20270220T102000Z", "model_id": "rtmpose-m-halpe26-4d3e73dd@tensorrt-cuda",
            "manifest": "rtmpose-m-halpe26-4d3e73dd", "mode": "offline"}],
  "schema_version": "0.1"
}
```

- `status` is `recording` while frames arrive, then `complete` or `failed`. A manifest that still says `recording`
  belongs to a session that was cut short.
- `runs[].manifest` is the model registry entry the run used. `l4t` is the Jetson Linux release; it identifies the
  JetPack version. Unknown values are null.
- The manifest holds consent IDs, never names.

### 6.2 Parquet schemas

| File | Key columns | Other columns |
|---|---|---|
| `frames.parquet` | session_id, camera_id, frame_id | timestamp_ns, timestamp_source, device_frame_id, device_timestamp_ns, exposure_us, gain_db, drop_before (int), file_ref, byte_offset, height, width, channels, pixel_format |
| `pose2d__*.parquet` | session_id, camera_id, frame_id, track_id, keypoint | x_px, y_px, score, model_id, inference_ms, discarded_live (bool) |
| `angles__*.parquet` | session_id, camera_id, frame_id, track_id, angle | value_deg, valid, reason, space, convention_version, smoothed (bool) |
| `monocular3d__*.parquet` | session_id, camera_id, frame_id, track_id, joint | timestamp_ns, x_m, y_m, z_m (camera axes: x right, y down, z forward), space, skeleton, focal_px, model_id, inference_ms |
| `monocular_angles__*.parquet` | As `angles__*.parquet` | The same columns, with `space = monocular_estimate` and convention `angles-3d-v0.1` |

### 6.3 Model registry entry

```json
{"model_id": "rtmpose-m-halpe26@onnx-trt-fp16", "family": "RTMPose", "variant": "m", "skeleton": "halpe26",
 "input_size": [192, 256], "runtime": "tensorrt-fp16", "file": "rtmpose-m_halpe26.onnx",
 "sha256": "…", "source_url": "…", "licence": "Apache-2.0", "training_data_terms": "TBC", "added": "2027-02-10"}
```

### 6.4 Consent register, retention and access

The data steward keeps `consent/consent_register.csv` by hand under the data root. It holds one row per consent and no
names; the signed forms that link an ID to a person are stored elsewhere.

| Column | Value |
|---|---|
| `consent_id` | For example `C-0007` |
| `subject_is_minor` | `yes` or `no` |
| `uses` | Agreed uses separated by spaces: `recording`, `analysis`, `training`, `sharing` |
| `retention_until` | Last day the data may be kept, as `YYYY-MM-DD` |
| `guardian_consent_id`, `school_consent_id` | Both required for a minor, otherwise empty |
| `withdrawn_on` | Date consent was withdrawn, otherwise empty |

- Recording is refused, with the reason, unless the row exists, covers `recording`, is not withdrawn and its retention
  date has not passed. The consent and the retention date are copied into the session manifest.
- `kinlab retention --data-root <dir>` lists sessions past their retention date. `--delete` deletes them and adds an
  entry to `consent/deletions.jsonl`. Sessions without a manifest are listed but never deleted.
- `kinlab` creates files with mode 0640 and directories with 0750 at most, so only the owner and the owner's group can
  read them.

## 7. Angle conventions (v0.1, image plane)

| Angle | Definition | 0° | Positive |
|---|---|---|---|
| Knee flexion (L/R) | 180° − ∠(hip, knee, ankle) | Straight leg | Flexion |
| Hip flexion (L/R) | Signed angle between trunk line (mid-shoulder → mid-hip, reversed) and thigh (hip → knee) | Thigh aligned with trunk | Thigh forward of trunk (camera side view) |
| Foot height (L/R) | Vertical pixel distance of big-toe/heel above stance-foot heel, normalised by leg length in px | — | Up |

Side (sagittal) camera view is required for valid hip/knee flexion in Phases 1–2. Front view supports alignment checks only.

Implementation notes for `angles-v0.1` (`kinematics_lab/geometry/angles.py`):

- Knee flexion ranges over 0°–180°. Hip flexion ranges over (−180°, 180°]; negative values are hip extension.
- "Forward" is the side of the trunk line that the nose is on. If the nose lies on the trunk line, hip flexion is invalid with reason `facing_unknown`.
- Reason codes: `missing:<keypoint>`, `low_conf:<keypoint>` (score below the threshold, default 0.3), `degenerate:<joint>` (coincident keypoints) and `facing_unknown`. Invalid angles are stored as null, never NaN.
- Hip flexion wraps from +180° to −180° when the thigh passes straight up along the trunk, as in high and axe kicks or a front view ([#80](https://github.com/WuZhuoran/kinematics-lab/issues/80)). Raw values keep the (−180°, 180°] range. The smoothed copy is folded into [−90°, 270°) before filtering, so it stays continuous and may exceed 180° (for example 185° after 178°).
- Foot height is not implemented in v0.1.

### 7.1 Front-kick repetitions (`front_kick-v0.1`)

`kinematics_lab/analysis/repetitions.py` runs each leg through `rest → chamber → extension → retraction → rest` on
its smoothed hip and knee flexion.

| Key frame | Definition |
|---|---|
| Start | Last frame at rest: hip and knee flexion both ≤ 45° |
| Chamber | Deepest knee flexion before the extension, at least 60° |
| Peak | Straightest knee, at most 45°, while hip flexion is ≥ 45° |
| End | First frame back at rest after the peak |

- A leg that returns to rest without extending is a partial kick and is not counted. Neither is a kick cut off by the
  end of the clip, or one with more than 0.25 s of invalid angles.
- If both legs seem to kick at once, only the one with the higher hip counts, because pose models sometimes place the
  hidden leg on the kicking leg.
- The rules are for front kicks filmed side-on. Shield kicks that stop with the knee bent more than 45°, and kicks with
  the thigh below 45°, are missed. A squat with a forward lean can be counted by mistake.
- `kinlab correct` stores corrected key frames next to the automatic ones, and `kinlab segment` refuses to overwrite a
  file that has corrections.

## 8. Deployment

| Item | Choice |
|---|---|
| OS / SDK | JetPack 7.2.2 (L4T R39.2.2, Ubuntu 24.04, CUDA 13.2, TensorRT 11.4.1), recorded in [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) |
| Python | 3.12 in a project image built from `nvcr.io/nvidia/pytorch` (PyTorch 2.8 for CUDA 13), with JetPack's TensorRT 11.4 mounted; 3.12 and 3.14 tested in CI; lock file committed ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)) |
| Inference | PyTorch on CUDA, and TensorRT engines built on the device with JetPack's TensorRT; engines cached per TensorRT version |
| Camera SDK | Spinnaker + PySpin ARM64 wheel matching SDK version |
| Power | 25 W or MAXN SUPER mode; active cooling; mode logged per session |
| Storage | NVMe SSD mounted at `/data`, ext4, `noatime` |
| Services | CLI first; FastAPI/WebSocket service deferred to Phase 6 |

## 9. Error handling

| Condition | Behaviour |
|---|---|
| Camera disconnect | Log, attempt reconnect (N tries); gap recorded as drop event; session continues or stops per config |
| Record queue high-water | Alarm in UI + log; recording continues; if hard limit reached, stop recording cleanly and finalise manifest |
| Disk below threshold | Refuse start; if during recording, stop cleanly before full |
| Inference exception | Log, mark frame as `pose_failed`; pipeline continues |
| Thermal throttle detected | Logged in health; flagged in session report |
| Missing consent | Recording refused |

## 10. Architecture decision records (ADRs)

| ADR | Decision | Rationale | Status |
|---|---|---|---|
| ADR-001 | RTMPose via `rtmlib` and Ultralytics YOLO-pose are co-candidates; BM-01 selects the default | RTMPose: Halpe-26 foot keypoints, ONNX/TensorRT without mmcv. YOLO: fast TensorRT export on Jetson, COCO-17 unless retrained with feet | Proposed (licence constraint lifted by [decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)) |
| ADR-002 | Default skeleton Halpe-26 | Foot keypoints needed for kicks | Proposed |
| ADR-003 | Capture to raw/lossless, transcode to MP4 after session | Avoid CPU encoder bottleneck on Orin Nano; preserve original | Settled in [decision 0011](../decisions/0011-raw-frames-in-chunk-files.md) |
| ADR-004 | Host `CLOCK_MONOTONIC` as primary timestamp; device timestamps stored too | One clock across sources; Phase 3 sync analysis | Proposed |
| ADR-005 | Recorder in separate process | Avoid GIL contention, isolate failures | Settled in [decision 0011](../decisions/0011-raw-frames-in-chunk-files.md) |
| ADR-006 | Parquet for poses/angles, JSON for manifest/results | Columnar, typed, joinable by frame identity | Accepted (from plan) |
| ADR-007 | CLI + OpenCV/Qt viewer in Phases 1–2; web dashboard deferred | Fastest path to traceable demo | Proposed |
| ADR-008 | Pose2Sim used as offline reference for Phase 3, not as runtime dependency | Independent check of own triangulation | Proposed |
