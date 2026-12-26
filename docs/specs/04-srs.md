# 04 – Software Requirements Specification (SRS)

**Version:** 0.1 (draft) · **System:** `kinematics_lab` · **Scope:** Phases 0–2; §2.9 is proposed for Phase 4

Verification methods: **T** = test, **A** = analysis, **I** = inspection, **D** = demonstration.
Values marked **(provisional)** are confirmed after Phase 0 measurements and Phase 1 benchmark.

## 1. System overview

`kinematics_lab` is a modular Python application running on a Jetson Orin Nano (JetPack 7.2, Ubuntu 24.04,
Python 3.12 or newer per [decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)). It acquires frames from a camera source, records them independently of inference, runs 2D pose
estimation, computes image-plane joint angles, segments repetitions and provides replay and comparison.
Architecture details: `05-architecture.md`.

## 2. Functional requirements

### 2.1 Capture (CAP)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-CAP-001 | The system shall provide a `CameraSource` interface with `open()`, `read()` and `close()` used by all sources. | URS-007 | I, T | 1 |
| SRS-CAP-002 | Each frame shall be emitted as a `FramePacket` containing `camera_id`, `frame_id`, `timestamp_ns`, `timestamp_source`, `image`, and optional `device_timestamp_ns` and `exposure_us`. | URS-013 | T | 1 |
| SRS-CAP-003 | `frame_id` shall be strictly increasing per camera within a session; gaps reported by the device or detected by the adapter shall be logged as drop events. | URS-003 | T | 1 |
| SRS-CAP-004 | `timestamp_ns` shall come from a single host monotonic clock (`CLOCK_MONOTONIC`) for all sources; device timestamps, when available, shall be stored in addition. | URS-013 | T | 1 |
| SRS-CAP-005 | The system shall provide a `VideoFileSource` that re-emits recorded frames with their **original** `frame_id` and `timestamp_ns`. | URS-010, URS-025 | T | 1 |
| SRS-CAP-006 | The system shall provide a `NiclaSource` that receives the Nicla Vision stream over USB by default, and over Wi-Fi on the local network as a backup. | URS-004 | T, D | 1 |
| SRS-CAP-007 | The system shall provide a `SpinnakerSource` (PySpin) supporting continuous acquisition, exposure, gain, white balance, pixel format, ROI and frame rate. | URS-005 | T | 2 |
| SRS-CAP-008 | `SpinnakerSource` shall support hardware-trigger mode configuration (for Phase 3), even if only tested with one camera. | URS-F01 | T | 2 |
| SRS-CAP-009 | Camera settings shall be saved to and loaded from named settings profiles (YAML); the applied (read-back) values shall be stored in the session manifest. | URS-006 | T | 2 |
| SRS-CAP-010 | The live pipeline shall be identical for all sources downstream of `CameraSource`. | URS-007 | I, T | 1–2 |
| SRS-CAP-011 | The system shall provide a framing check that reports whether all keypoints of the subject (incl. feet, and a raised kicking foot) stay inside the image with a configurable margin, and log the camera distance/height entered by the operator. | URS-008 | T, D | 1–2 |

### 2.2 Recording (REC)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-REC-001 | Recording shall consume frames from a dedicated, non-dropping queue separate from the inference queue. | URS-001 | I, T | 1 |
| SRS-REC-002 | If the recording queue exceeds its high-water mark, the system shall raise a recording-overrun alarm and log it; it shall not silently discard frames. | URS-003 | T | 1 |
| SRS-REC-003 | The recorder shall store frames losslessly or as raw sensor data during capture; MP4 shall be produced by a post-session transcode step (see ADR-003). | URS-001 | T | 1 |
| SRS-REC-004 | The recorder shall write per-frame metadata (`frame_id`, `timestamp_ns`, `timestamp_source`, device timestamp, drop flags) to `frames.parquet`. | URS-003, URS-013 | T | 1 |
| SRS-REC-005 | Each session shall have a JSON manifest containing session ID, consent ID, camera IDs, settings, software version, model registry entries, calibration IDs (null in Phases 1–2), and file checksums. | URS-040, URS-045 | T, I | 1 |
| SRS-REC-006 | The system shall record continuously for ≥ 10 minutes with no application failure. | URS-002 | T | 1 |
| SRS-REC-007 | The system shall refuse to start a recording if free disk space is below the space needed for the configured maximum duration plus 10 % margin. | URS-032 | T | 1 |

### 2.3 Pose estimation (POSE)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-POSE-001 | The system shall provide a `PoseEstimator` interface returning, per frame, a list of persons with 2D keypoints (pixels), per-keypoint confidence, bounding box and skeleton name. | URS-007 | I, T | 1 |
| SRS-POSE-002 | The default skeleton shall include foot keypoints (Halpe-26: big toe, small toe, heel per foot). | URS-022 | T | 1 |
| SRS-POSE-003 | At least two backends shall be implemented: RTMPose via `rtmlib` and Ultralytics YOLO-pose. | URS-024 | T | 1 |
| SRS-POSE-004 | Every pose result shall carry the input `camera_id` and `frame_id`; results shall be joined to frames by identity, never by list position. | URS-013 | T | 1 |
| SRS-POSE-005 | Inference shall read from a bounded live queue that may discard stale frames; every discard shall be counted with frame IDs. | URS-003, URS-030 | T | 1 |
| SRS-POSE-006 | An offline mode shall process every recorded frame (no discards). | URS-025 | T | 1 |
| SRS-POSE-007 | The backend runtime shall be configurable (ONNX Runtime CPU, ONNX Runtime CUDA, TensorRT FP16). | URS-030 | T | 1 |
| SRS-POSE-008 | Offline re-processing of the same session with the same model, runtime and configuration shall produce identical keypoints within 1e-3 px (provisional; GPU nondeterminism to be characterised). | URS-025 | T | 1 |
| SRS-POSE-009 | The system shall select the main subject when multiple persons are detected (largest/most central box, then track continuity) and log the choice. | URS-016 | T | 1 |

### 2.4 Geometry, angles and features (GEO)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-GEO-001 | Angle conventions (definition, joints, range, sign, units in degrees) shall be documented and versioned; Phase 1 angles: left/right hip flexion (image plane) and left/right knee flexion (image plane). | URS-020 | I | 1 |
| SRS-GEO-002 | All Phase 1–2 angles shall be labelled `space = image_plane` in data and UI, except single-camera 3D estimates, which shall be labelled `monocular_estimate` and stored in separate files ([decision 0014](../decisions/0014-monocular-3d-models-and-files.md)). | URS-021 | T, I | 1 |
| SRS-GEO-003 | An angle shall be marked invalid if any contributing keypoint is below the confidence threshold (default 0.3, provisional) or missing; invalid values shall be stored as null with a reason code. | URS-016 | T | 1 |
| SRS-GEO-004 | Temporal smoothing (e.g. One-Euro or Butterworth, configurable) shall be applied to a copy; raw keypoints shall always be preserved. | URS-025 | T | 1 |
| SRS-GEO-005 | Angle computation shall be verified against synthetic keypoints with known angles to within 0.01°. | URS-020 | T | 1 |
| SRS-GEO-006 | The data model shall reserve fields for 3D joints (metres, reference frame, confidence, reprojection error px, calibration ID) without populating them in Phases 1–2. | URS-F01 | I | 1 |

### 2.5 Repetition segmentation and comparison (SEG / CMP)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-SEG-001 | The system shall segment front-kick repetitions using an explicit state machine on knee/hip angle signals (e.g. rest → chamber → extension → retraction → rest), with documented thresholds. | URS-014 | T | 1 |
| SRS-SEG-002 | Each repetition shall store start/end frame IDs, peak frame ID, peak angles and the state-transition frames. | URS-014 | T | 1 |
| SRS-SEG-003 | The system shall allow manual correction of repetition boundaries and keep both automatic and corrected values. | URS-014 | D | 1 |
| SRS-CMP-001 | The system shall compare two sessions by plotting time-normalised angle curves per repetition and reporting summary statistics (peak, range, duration, repetition-to-repetition SD). | URS-015 | T | 1 |
| SRS-CMP-002 | DTW alignment may be provided as an experimental option, labelled as such. | URS-F03 | D | 1 (C) |

### 2.6 Viewer (VIEW)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-VIEW-001 | The viewer shall play, pause and step ±1 frame and jump to repetition start/peak/end. | URS-010, URS-014 | D, T | 1 |
| SRS-VIEW-002 | The viewer shall display, for the current frame: frame ID, timestamp, skeleton overlay, hip and knee angles, confidence and validity flags. | URS-011, URS-012, URS-016 | D, T | 1 |
| SRS-VIEW-003 | The overlay shall be drawn from the pose record whose `frame_id` equals the displayed frame's `frame_id`. | URS-013 | T | 1 |
| SRS-VIEW-004 | During live operation the viewer shall show capture FPS, inference FPS, dropped/discarded counts and latency. | URS-031 | D | 1 |

### 2.7 Monitoring and logging (MON)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-MON-001 | The system shall log at ≥ 1 Hz: CPU/GPU utilisation, memory, temperatures, clock/throttle state, power mode, disk free space and write throughput. | URS-032 | T | 1 |
| SRS-MON-002 | The system shall report capture FPS, inference FPS, end-to-end latency p50/p95/p99, recorder queue depth, inference discards and capture drops per session. | URS-031 | T | 1 |
| SRS-MON-003 | Logs shall be structured (JSON lines) and stored with the session. | URS-034 | I | 1 |

### 2.8 Data management and governance (DATA)

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-DATA-001 | Sessions shall follow the directory layout in Architecture §6 with raw, derived and annotation data in separate subfolders. | URS-046 | I | 1 |
| SRS-DATA-002 | 2D poses shall be stored in Parquet keyed by (`session_id`, `camera_id`, `frame_id`, `person_id`, `keypoint`). | URS-023 | T | 1 |
| SRS-DATA-003 | A model registry shall record model name, version, file SHA-256, runtime, input size, skeleton and licence; each analysis run shall reference the registry entry. | URS-045 | T | 1 |
| SRS-DATA-004 | Recording shall not start without a valid consent ID; for subjects flagged as minors, guardian and school consent fields shall be required. | URS-040, URS-041 | T | 1 |
| SRS-DATA-005 | Each session shall carry a retention date; a tool shall list and delete expired sessions with an audit log. | URS-043 | T | 1 |
| SRS-DATA-006 | The data root shall be outside the Git repository and `.gitignore` shall exclude media, datasets and weights. | URS-044 | I | 1 |
| SRS-DATA-007 | Session data shall be readable only by an authorised local group (POSIX permissions 0750/0640 or stricter). | URS-042 | T | 1 |
| SRS-DATA-008 | CSV export of keypoints and angles shall be available. | URS-023 | T | 1 |

### 2.9 Reference comparison and improvement feedback (CMP / VIEW), Phase 4

Status: Implemented for front kicks. SRS-CMP-003 to 008 are verified on replay of motion-capture kicks; the hints and
the difference view (SRS-CMP-009, SRS-VIEW-005 and 006) only on synthetic kicks.
These requirements are outside the committed Phase 0–2 scope. They cover
[#94](https://github.com/WuZhuoran/kinematics-lab/issues/94) (score) and [#95](https://github.com/WuZhuoran/kinematics-lab/issues/95) (differences and hints). The method is in architecture §5.7.

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-CMP-003 | The system shall compare an attempt, recorded with any `CameraSource` or loaded from a file, with a selected reference video. Both shall be analysed with the same pose model, angle convention and smoothing settings. | URS-F06 | T | 4 |
| SRS-CMP-004 | The system shall refuse to score, and state the reason, if the movement label, camera view, kicking side or skeleton of the two videos do not match. Mirroring the attempt shall be an explicit option stored with the result. | URS-F06 | T | 4 |
| SRS-CMP-005 | The system shall align each attempt repetition with the reference repetition phase by phase on normalised time (0–100 %). Timing metrics shall use the original timestamps, not the aligned time. | URS-F06, URS-F03 | T | 4 |
| SRS-CMP-006 | The system shall report joint-angle path, key positions, phase timing and foot path per repetition, each with its unit, reference value, attempt value, difference and frame IDs. | URS-F06 | T | 4 |
| SRS-CMP-007 | The system shall calculate a movement accuracy score from 0 to 100 % per repetition and per session from a versioned scoring profile, and show it together with the metric scores. Identical input shall score 100 %. | URS-F06 | T | 4 |
| SRS-CMP-008 | Invalid measurements shall be left out of the score and reported as coverage. Below 80 % coverage (provisional) the system shall give no score. Results shall be labelled `space = image_plane` and experimental until BM-06 is accepted. | URS-F06, URS-016 | T | 4 |
| SRS-CMP-009 | The system shall give up to three improvement hints, ordered by lost score, each naming the body part, phase, direction and amount and linking to its frames. It shall give no hint for an invalid measurement or a difference within tolerance. Hints shall be labelled experimental until an instructor approves them. | URS-F07 | T | 4 |
| SRS-VIEW-005 | The viewer shall show the reference and the attempt side by side at the same aligned point, each with the skeleton for its own `frame_id`, and shall optionally draw the reference skeleton over the attempt, scaled to the attempt and aligned at the hips. | URS-F07 | D, T | 4 |
| SRS-VIEW-006 | The viewer shall highlight joints and time ranges outside the tolerance and jump to the frames behind each difference and hint. | URS-F07 | D | 4 |

## 3. Non-functional requirements

| ID | Requirement | Trace | Ver. | Phase |
|---|---|---|---|---|
| SRS-NFR-001 | Runs offline on Jetson Orin Nano 8 GB, JetPack 7.2, Python 3.12 in NVIDIA's PyTorch container ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)). | URS-033 | T | 1 |
| SRS-NFR-002 | Live inference with the selected default model shall achieve ≥ 15 FPS at 640 px input and end-to-end latency p95 ≤ 150 ms on Nicla input (provisional). | URS-030 | T | 1 |
| SRS-NFR-003 | Offline processing shall process every frame; throughput reported but no minimum required. | URS-025 | T | 1 |
| SRS-NFR-004 | FLIR recording shall sustain the configured rate (target ≥ 60 FPS at a full-body ROI, provisional) for 10 min with zero capture drops. | URS-002, URS-005 | T | 2 |
| SRS-NFR-005 | Application shall run for ≥ 10 min with no crash, memory growth < 5 % after warm-up (provisional), and no thermal shutdown. | URS-002 | T | 1 |
| SRS-NFR-006 | Unit tests for geometry, frame mapping and data schemas shall run on x86 CI without GPU or camera. | URS-034 | T | 1 |
| SRS-NFR-007 | Installation shall be reproducible from a setup script and pinned dependency lock file. | URS-034 | D | 0–1 |
| SRS-NFR-008 | Code shall pass linting and type checks (ruff, mypy) in CI. | URS-034 | I | 1 |

## 4. Constraints

- Prefer permissive licences (Apache-2.0/BSD/MIT). Ultralytics YOLO (AGPL-3.0) is allowed for Phases 0?2 ([decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)). Non-commercial components remain offline references only. Record every model's licence in the model registry.
- Monocular 3D outputs, if produced, shall never be stored in metric-3D fields.
- School phone videos may be used as demonstrations only, not ground truth.

## 5. Out of scope for this SRS version

Multi-camera calibration and triangulation, metric 3D accuracy, DTW-based scoring, instructor rule engines,
FastAPI/React dashboard, NFC, Stream Deck, Raspberry Pi remote (Phases 3–6). Reference comparison (§2.9) is
specified in advance but not committed.
