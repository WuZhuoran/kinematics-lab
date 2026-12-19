# 01 – Project Plan

> **Superseded for scheduling.** This draft is kept for reference. The
> [delivery plan](../delivery-plan.md) is authoritative for sprints, milestones,
> risks and GitHub tracking.

**Project:** Kinematics Lab · **Version:** 0.1 (draft) · **Duration:** 3–6 months (26 weeks proposed)

## 1. Goal

Build one local, modular motion-analysis engine (`kinematics_lab`) that records movement, estimates pose and
derives explainable measurements for Taekwondo and dance coaching. The first priority is **traceability**:
any displayed angle must be traceable to a frame, a timestamp, a camera and a model version.

## 2. Scope

### In scope (committed)

| Phase | Outcome | Target |
|---|---|---|
| **0 – Equipment verification** | Hardware inventory with measured results; compatibility blockers known | Month 1 |
| **1 – One camera, one person** | Record → replay → 2D pose → angles → repetition segmentation → viewer; first demo: 5 Taekwondo front kicks | Month 3 (must) |
| **2 – One FLIR camera** | Spinnaker adapter, camera settings comparison vs Nicla, reusable settings, camera-agnostic pipeline | Month 5–6 (stretch to must) |

### Out of scope (roadmap only)

| Phase | Content | Why deferred |
|---|---|---|
| 3 | Two FLIR cameras, calibration, triangulation, metric 3D | Needs Phase 2 adapter and sync work |
| 4 | Full motion-feature library, DTW comparison | Started as a prototype in Phase 1 (front kick only) |
| 5 | Instructor-reviewed Taekwondo/dance modules | Needs labelled data and instructor time |
| 6 | Real-time practice, dashboards, NFC/Stream Deck | Needs stable Phases 1–4 |

Design decisions in Phases 1–2 **shall not block** Phase 3 (multi-camera frame identity, calibration metadata, 3D schema reserved).

## 3. Assumptions and constraints

- Hardware available: Jetson Orin Nano 8 GB dev kit, 500 GB SSD, Arduino Nicla Vision, two Teledyne FLIR cameras (models to be confirmed in Phase 0), Edmund 50 mm lenses.
- Single developer (lead) with part-time support from a reviewer and an instructor contact. Adjust the schedule if staffing differs.
- All processing is local; no cloud services for recordings.
- Recording of people requires documented consent before any session (see URS-040 to URS-044).
- 50 mm lenses are expected to be too narrow for full-body capture (see Research §6); shorter lenses may need to be procured in Month 1.

## 4. Schedule (proposed, 2-week sprints from 2027-01-04)

| Sprint | Dates (2027) | Phase | Main deliverables | Exit check |
|---|---|---|---|---|
| S1 | Jan 04 – Jan 15 | 0 | Jetson bring-up (JetPack 6.2.x, CUDA, TensorRT, SSD mount), repo skeleton, CI, docs baseline | HW inventory v0.1 |
| S2 | Jan 18 – Jan 29 | 0 | Nicla Wi-Fi stream to Jetson; FLIR model identification; PySpin import on ARM64; SSD sustained-write test; lens FOV test | **M0: Phase 0 report** |
| S3 | Feb 01 – Feb 12 | 1 | Frame contract (`FramePacket`), file replay source, recorder + session manifest | Replay round-trip tests pass |
| S4 | Feb 15 – Feb 26 | 1 | Nicla adapter; pose estimator interface; RTMPose (rtmlib) + YOLO-pose (Ultralytics) | First skeleton overlay |
| S5 | Mar 01 – Mar 12 | 1 | Model benchmark on reference clip set; select default model; ONNX Runtime GPU / TensorRT FP16 path | Benchmark report |
| S6 | Mar 15 – Mar 26 | 1 | Angles (hip, knee), Parquet keypoint store, smoothing, simple viewer (pause/step) | **M1a: front-kick demo** |
| S7 | Mar 29 – Apr 09 | 1 | Repetition segmentation, session comparison, 10-min soak test, Phase 1 acceptance | **M1: Phase 1 accepted** |
| S8 | Apr 12 – Apr 23 | 2 | Spinnaker adapter (acquisition, settings, timestamps, hardware trigger prep) | FLIR frames in pipeline |
| S9 | Apr 26 – May 07 | 2 | Settings profiles (exposure, gain, WB), raw capture + post-transcode, sustained-rate test | Sustained recording report |
| S10 | May 10 – May 21 | 2 | Nicla vs FLIR comparison study (image quality, FOV, pose quality, jitter) | Comparison report |
| S11 | May 24 – Jun 04 | 2 | Camera-switch invariance tests; performance profiling on Jetson; fixes | **M2a: Phase 2 feature complete** |
| S12 | Jun 07 – Jun 18 | 2 | Phase 2 acceptance; documentation update; Phase 3 readiness review (calibration board, 2nd camera trigger wiring) | **M2: Phase 2 accepted** |
| S13 | Jun 21 – Jul 02 | Buffer | Buffer / Phase 3 spike (ChArUco intrinsics on one FLIR) | Final report |

**3-month checkpoint (end of S7, 2027-04-09):** Phase 0 and Phase 1 accepted.
**6-month checkpoint (end of S13, 2027-07-02):** Phase 2 accepted, Phase 3 readiness confirmed.

## 5. Milestones and deliverables

| ID | Milestone | Deliverables | Acceptance reference |
|---|---|---|---|
| M0 | Equipment verified | Hardware inventory (versions, settings, measured throughput), blocker list | Test plan §7.1 |
| M1a | Front-kick demo | Recorded 5-kick session, replay with skeleton and hip/knee angles | TC-P1-DEMO |
| M1 | Phase 1 accepted | Phase 1 test report, model benchmark report, user guide v0.1 | Test plan §7.2 |
| M2a | Phase 2 feature complete | Spinnaker adapter, settings profiles | TC-P2-* |
| M2 | Phase 2 accepted | Phase 2 test report, Nicla vs FLIR comparison, Phase 3 readiness note | Test plan §7.3 |

## 6. Work breakdown

| WBS | Work package | Phase | Key outputs |
|---|---|---|---|
| 1 | Platform & tooling | 0 | JetPack setup script, environment lockfile, CI (lint, unit tests on x86) |
| 2 | Capture & recording | 1–2 | `CameraSource` adapters (file, Nicla, FLIR), recorder, manifest |
| 3 | Pose | 1 | Estimator interface, rtmlib RTMPose backend, Ultralytics YOLO-pose backend, benchmark harness |
| 4 | Geometry & features | 1 | Angle conventions, smoothing, repetition segmentation |
| 5 | Viewer & comparison | 1 | Frame-stepping viewer, two-session comparison report |
| 6 | Data management | 1–2 | Session layout, Parquet schemas, model registry (version, checksum, licence) |
| 7 | Verification | 0–2 | Reference clip set, annotations, test reports |
| 8 | Governance | 0–2 | Consent forms, retention policy, licence register |

## 7. Roles (proposed)

| Role | Responsibility |
|---|---|
| Technical lead / developer | Architecture, implementation, test execution |
| Reviewer | Design and code review, test report review |
| Instructor / domain expert | Movement definitions, demonstrations, plausibility review of angles |
| Data steward | Consent records, access control, retention |

## 8. Risks

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | 50 mm lenses cannot frame full body at usable distance | High | High | FOV test in S2; order 8–16 mm class lenses early |
| R2 | Nicla rolling shutter and Wi-Fi jitter distort fast kicks | High | Medium | Use Nicla for pipeline bring-up only; frame counters; move to FLIR in Phase 2 |
| R3 | Software video encoding on Orin Nano limits recording rate | Medium | High | Record raw/lossless frames to SSD, transcode after session; measure in Phase 0 |
| R4 | PySpin/Spinnaker incompatibility with chosen JetPack | Low–Medium | High | Verify ARM64 wheel in S2; pin versions; fallback GenICam driver |
| R5 | AGPL (Ultralytics) or non-commercial model licences conflict with a later intended use | Low (Phases 0?2) | Medium | Accepted for Phases 0?2 ([decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)); licence register kept; revisit before distributing binaries or weights |
| R6 | Pose accuracy on feet during fast kicks is poor | Medium | High | Halpe-26 foot keypoints; higher frame rate and short exposure; benchmark on kick clips |
| R7 | Consent for minors delays data collection | Medium | Medium | Start consent process in Month 1; use adult volunteers first |
| R8 | Thermal throttling on Jetson during soak tests | Medium | Medium | Active cooling; log temperature and clocks; test in 25 W / MAXN SUPER modes |
| R9 | Single-developer capacity | Medium | High | Buffer sprint; Phase 2 treated as stretch if M1 slips >2 weeks |

## 9. Governance and reviews

- Sprint review every 2 weeks with demo on recorded clips.
- Design review before S3 (frame contract) and before S8 (Spinnaker adapter).
- Phase gate reviews at M0, M1, M2 using the Test & Validation Plan acceptance criteria.
- Change control: requirement changes update URS/SRS version and traceability matrix.
