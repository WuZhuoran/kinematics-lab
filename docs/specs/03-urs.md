# 03 – User Requirements Specification (URS)

**Version:** 0.1 (draft) · **Scope:** Phases 0–2 (committed); later phases listed for design awareness.

## 1. Purpose

This URS states what users need from Kinematics Lab in their own terms. It is the parent of the SRS
(`04-srs.md`). Each requirement has an ID, priority (M/S/C), target phase and acceptance intent.

## 2. Users and stakeholders

| ID | User group | Needs |
|---|---|---|
| UG-1 | Practitioner (student, dancer) | See own movement, key angles and repetitions; compare sessions |
| UG-2 | Instructor | Define correct technique; review measurements; trust that numbers are explainable |
| UG-3 | Engineer / operator | Set up cameras, record sessions, run analysis, diagnose failures |
| UG-4 | Data steward | Control consent, access and retention of recordings |
| UG-5 | Researcher / validator | Reproduce results, compare models, measure accuracy |

## 3. Operating context

- Indoor training space (dojang or studio), one person in the capture area for Phases 1–2.
- Local processing on a Jetson Orin Nano; no cloud upload of recordings.
- Camera sources: recorded files, Arduino Nicla Vision (USB; Wi-Fi as a backup), Teledyne FLIR (USB3/GigE, model TBC).
- First movement: Taekwondo front kick (5 repetitions). Further checks: T-pose, walking, squats, simple dance step.

## 4. User requirements

### 4.1 Capture and recording

| ID | Requirement | Prio | Phase | Acceptance intent |
|---|---|---|---|---|
| URS-001 | The operator needs to record a practice session from one camera without the recording being affected by analysis speed. | M | 1 | Recording complete even when analysis is slow |
| URS-002 | The operator needs to record continuously for at least 10 minutes without the application failing. | M | 1 | 10-min soak test passes |
| URS-003 | The operator needs to know if any frames were lost and where. | M | 1 | Dropped frames reported with frame IDs |
| URS-004 | The operator needs to use the Nicla Vision camera as a first live source. | M | 1 | Nicla stream recorded and analysed |
| URS-005 | The operator needs to use a FLIR machine-vision camera with controllable exposure, gain and white balance. | M | 2 | FLIR session recorded with chosen settings |
| URS-006 | The operator needs to save and reuse camera settings. | S | 2 | Settings profile reloads identically |
| URS-007 | The operator needs to switch cameras without changing how analysis works or how results are stored. | M | 2 | Same outputs format for Nicla and FLIR |
| URS-008 | The operator needs to know whether the person is fully in view at the chosen distance. | S | 0–2 | Framing check / FOV report |

### 4.2 Replay and review

| ID | Requirement | Prio | Phase | Acceptance intent |
|---|---|---|---|---|
| URS-010 | The practitioner and instructor need to replay a recorded session, pause on any frame and step frame by frame. | M | 1 | Viewer supports pause/step |
| URS-011 | Users need to see the skeleton overlaid on the video for the displayed frame. | M | 1 | Overlay matches displayed frame |
| URS-012 | Users need to see hip and knee angles for the displayed frame. | M | 1 | Angles displayed per frame |
| URS-013 | Users need confidence that the skeleton shown belongs to the exact frame shown, also when analysis ran slower than capture. | M | 1 | Frame-to-pose mapping verified |
| URS-014 | Users need to see each repetition (e.g. each of 5 kicks) separately. | M | 1 | 5 kicks segmented |
| URS-015 | Users need to compare two recordings of the same movement. | S | 1 | Side-by-side or overlaid angle curves |
| URS-016 | Users need to know when the measurement is unreliable (e.g. occluded joint, low confidence). | M | 1 | Low-confidence frames flagged |

### 4.3 Analysis and measurements

| ID | Requirement | Prio | Phase | Acceptance intent |
|---|---|---|---|---|
| URS-020 | Instructors need angles defined with clear, documented conventions (which joint, which plane, sign, units). | M | 1 | Angle convention document |
| URS-021 | Users need to know that Phase 1–2 angles are image-plane (2D) measurements, not true 3D angles. | M | 1 | UI and data label 2D vs 3D |
| URS-022 | Instructors need foot position tracked, because kick technique depends on foot trajectory. | M | 1 | Foot keypoints available |
| URS-023 | Users need time-stamped keypoints and angles exported for further analysis. | M | 1 | Export to Parquet/CSV |
| URS-024 | Researchers need to compare pose models on the same clips before one is chosen. | M | 1 | Benchmark report |
| URS-025 | Users need repeated analysis of the same recording to give the same result. | M | 1 | Deterministic re-run |

### 4.4 Performance and operation

| ID | Requirement | Prio | Phase | Acceptance intent |
|---|---|---|---|---|
| URS-030 | The operator needs live skeleton feedback fast enough to be useful while practising. | S | 1 | Live latency target met (provisional) |
| URS-031 | The operator needs capture rate and analysis rate reported separately. | M | 1 | Both FPS values reported |
| URS-032 | The operator needs to see system health (temperature, throttling, storage, CPU/GPU use). | S | 1–2 | Health log available |
| URS-033 | The system needs to run entirely on the local Jetson without internet. | M | 1 | Offline operation test |
| URS-034 | Engineers need to install or rebuild the system reproducibly. | S | 0–1 | Setup script + version lock |

### 4.5 Data protection, consent and governance

| ID | Requirement | Prio | Phase | Acceptance intent |
|---|---|---|---|---|
| URS-040 | The data steward needs consent recorded before a person is recorded, separately for recording, analysis and training use. | M | 1 | Consent ID required in manifest |
| URS-041 | For minors, school and parent/guardian consent is needed before recording. | M | 1 | Consent type enforced |
| URS-042 | Access to recordings needs to be restricted to authorised local users. | M | 1 | File permissions/access test |
| URS-043 | Retention periods need to be defined and applied before processing. | M | 1 | Retention field + deletion tool |
| URS-044 | Recordings, datasets and model weights need to be kept out of the source-code repository. | M | 1 | Repo check |
| URS-045 | Model versions, checksums and licences need to be recorded for every analysis. | M | 1 | Model registry entry in outputs |
| URS-046 | Raw recordings, instructor annotations and derived poses need to be stored separately. | M | 1 | Directory layout check |

## 5. Future-phase user needs (informational, not in committed scope)

| ID | Need | Phase |
|---|---|---|
| URS-F01 | Metric 3D joint positions and angles from two or more calibrated cameras | 3 |
| URS-F02 | Calibration identity and validity shown before any coaching feedback | 3 |
| URS-F03 | Phase detection (chamber, extension, retraction) and DTW comparison to instructor reference | 4 |
| URS-F04 | Instructor-approved feedback rules for Taekwondo kicks and dance routines | 5 |
| URS-F05 | Live practice feedback, session history and reports | 6 |
| URS-F06 | Practitioners need to compare a camera recording of their movement with a reference video of the right movement, and see several metrics and one accuracy score from 0 to 100 % | 4 |
| URS-F07 | Practitioners need to see where their movement differs from the reference and what to change to improve | 4 |

## 6. Glossary

| Term | Meaning |
|---|---|
| Frame ID | Monotonic per-camera counter assigned at acquisition |
| Image-plane angle | Angle computed from 2D pixel coordinates; depends on camera viewpoint |
| Session | One continuous recording with one manifest |
| Repetition | One execution of a movement (e.g. one front kick) |
| Reference video | Recording of the right movement, such as an instructor's demonstration, that an attempt is compared with |
| Attempt | The practitioner's recording that is compared with a reference video |
| Movement accuracy score | 0–100 % similarity between an attempt and one reference video; not the accuracy of the pose measurement and not an instructor's grade |
