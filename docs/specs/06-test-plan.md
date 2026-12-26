# 06 – Test & Validation Plan

**Version:** 0.1 (draft) · **Covers:** Phases 0–2; Phase 4 reference comparison proposed · **Verifies:** `04-srs.md` · **Validates:** `03-urs.md`

## 1. Objectives

1. **Verify** that each SRS requirement is implemented (unit, integration, hardware-in-loop tests).
2. **Validate** that the system meets user needs on real movements (front-kick demo, instructor review).
3. **Characterise** performance and pose quality on the Jetson so model and camera choices are evidence-based.
4. Produce phase-gate evidence for M0, M1 and M2.

## 2. Test levels

| Level | Prefix | What | Where |
|---|---|---|---|
| Unit | TC-U | Pure logic: frame contract, mapping, geometry, schemas, governance rules | x86 CI (no GPU/camera) |
| Integration | TC-I | Pipelines on recorded clips, runtimes, storage, monitoring | Jetson (some also CI-CPU) |
| Hardware-in-loop | TC-H | Real cameras, sustained rates, triggers, soak | Jetson + Nicla / FLIR |
| Validation | TC-V / TC-P1 | User workflows, demo, instructor plausibility | Jetson in training space |
| Setup / quality | TC-S | Reproducible install, CI gates | Fresh Jetson, CI |
| Characterisation | BM | Model benchmark, accuracy, camera comparison (reports, not pass/fail) | Jetson |

## 3. Test environments

| ID | Environment | Use |
|---|---|---|
| ENV-CI | GitHub/Azure pipeline, x86 Linux, Python 3.12 and 3.14 | Unit tests, lint, type checks |
| ENV-DEV | Developer PC (optional NVIDIA GPU) | Fast iteration, offline benchmark pre-runs |
| ENV-JET | Jetson Orin Nano 8 GB, JetPack 7.2, NVMe SSD, active cooling; power mode recorded | Integration, performance |
| ENV-HIL-N | ENV-JET + Nicla Vision on dedicated 2.4 GHz network | Phase 1 HIL |
| ENV-HIL-F | ENV-JET + FLIR camera + selected lens + (Phase 2) function generator or GPIO pulse source | Phase 2 HIL |
| ENV-SPACE | Training space with marked floor positions, measured camera distance/height, controlled lighting | Validation |

## 4. Test data

### 4.1 Reference clip set (version-controlled by manifest, stored outside Git)

| Clip ID | Content | Camera / view | Purpose |
|---|---|---|---|
| CLIP-01 | Static T-pose, 10 s | Front + side | Keypoint stability, jitter baseline |
| CLIP-02 | Walking across field of view | Side | Tracking, occlusion of far limbs |
| CLIP-03 | 10 bodyweight squats | Side | Knee/hip angle range, repetitions |
| CLIP-04 | 5 Taekwondo front kicks (right), 5 (left) | Side | Primary Phase 1 movement |
| CLIP-05 | Simple dance step sequence, 30 s | Front | Robustness, arm motion |
| CLIP-06 | Front kick with bystander entering | Side | Subject selection |
| CLIP-07 | Static poses held at goniometer-measured knee angles (e.g. ~0°, 45°, 90°) | Side, camera perpendicular | Image-plane angle accuracy |
| CLIP-08 | Synthetic sequences (generated) | — | Unit tests (geometry, segmentation, gaps) |
| CLIP-09 | Phase 4, proposed: reference front kick by an instructor, and attempts by at least 5 adults, including deliberate faults (low chamber, bent knee at extension, slow retraction) | Side, same view for all | Reference comparison, BM-06 |

Each clip is recorded with Nicla in Phase 1 and re-recorded with FLIR in Phase 2 (same subject, positions, lighting).
Adult volunteers first; minors only after consent process (URS-041).

### 4.2 Annotations

- 2D ground truth: ≥ 200 frames sampled across CLIP-01…06 (oversample kick peaks), annotated in Halpe-26 format
  (e.g. CVAT), two annotators on a 20 % overlap subset to estimate inter-annotator error.
- Repetition ground truth: start/peak/end frame per repetition in CLIP-03/04, marked by instructor or trained annotator.
- Static angle reference: goniometer readings for CLIP-07, recorded with uncertainty.

## 5. Metrics and definitions

| Metric | Definition |
|---|---|
| Capture FPS | Frames acquired / wall time (host timestamps) |
| Inference FPS | Pose results / wall time (live mode) |
| Capture drops | Device-reported or frame-ID gaps before the dispatcher |
| Inference discards | Frames dropped from bounded LiveQueue (counted, with IDs) |
| End-to-end latency | Pose-result time − `timestamp_ns` of its frame; report p50/p95/p99 |
| Per-joint error | Euclidean px error vs annotation; also normalised by torso length |
| PCK@0.05 / PCKh | % keypoints within threshold of annotation |
| OKS-AP | COCO-style AP using Halpe-26 sigmas (feet sigmas per Halpe definition) |
| Jitter | RMS of frame-to-frame keypoint acceleration on static CLIP-01 (px/frame²) |
| Angle error | Image-plane angle − goniometer reference (deg), CLIP-07, camera perpendicular to motion plane |
| Repetition accuracy | Count error; boundary error in frames |
| Frame-mapping integrity | % pose records whose frame_id matches displayed/recorded frame (target 100 %) |

## 6. Model benchmark protocol (BM-01, Phase 1 S5)

**Candidates:** RTMPose-m Halpe-26 (rtmlib), RTMPose-s Halpe-26, RTMO-s, YOLO11n/s-pose or YOLO26n/s-pose,
MediaPipe Pose (CPU floor). Optional offline teacher: RTMW-l or ViTPose.

**Runtimes:** ONNX Runtime CPU, ONNX Runtime CUDA, TensorRT FP16 (where supported).

**Procedure:**
1. Fix power mode (record it), warm-up 200 frames, then run CLIP-01…06 offline (all frames) and live replay.
2. Record accuracy metrics (§5) on annotated frames, separately for kick-peak frames and foot keypoints.
3. Record latency p50/p95, GPU/CPU utilisation, memory, temperature.
4. Note licence and training-data terms per model.

**Selection rule (proposed):** choose the most accurate model on **foot and knee keypoints at kick peaks** that meets
SRS-NFR-002 on TensorRT FP16. Licence is recorded but is not a selection criterion for Phases 0?2
([decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)). A COCO-17 model without foot keypoints qualifies only
if foot trajectory is obtained another way (for example a YOLO-pose model retrained with foot keypoints). Record the decision
in `docs/decisions`.

## 7. Phase acceptance criteria

### 7.1 Phase 0 – Equipment verified (M0)

| # | Criterion | Evidence |
|---|---|---|
| 0.1 | JetPack, CUDA, TensorRT, cuDNN versions, power mode and free space recorded | Hardware inventory |
| 0.2 | SSD mounted; sustained sequential write ≥ 2× planned peak recording rate for 10 min, no errors (provisional) | fio/dd log, dmesg |
| 0.3 | Test video recorded and replayed on Jetson; software encode CPU load at 1080p30 measured | Measurement log |
| 0.4 | Nicla image confirmed in OpenMV IDE; official Wi-Fi streaming example received on Jetson; FPS and jitter measured | Log + screenshot |
| 0.5 | Both FLIR models identified: interface, sensor, shutter type, trigger support, resolutions, max FPS | Inventory table |
| 0.6 | Spinnaker + PySpin installed on Jetson; camera control (exposure/gain) works; blockers listed | Script output |
| 0.7 | At least 2.4 m vertical coverage measured at the working distance (3–4 m planned) with the lens chosen for each view; lens decision recorded. The 50 mm lenses are ruled out by [calculation](../hardware.md#flir-lens-coverage) | FOV photos + calc |

### 7.2 Phase 1 – One camera, one person (M1)

| # | Criterion | Test(s) |
|---|---|---|
| 1.1 | Continuous 10-min recording without application failure | TC-H-002 |
| 1.2 | Frame-to-pose mapping 100 % correct on replay, including with deliberately slowed inference | TC-I-001, TC-U-006 |
| 1.3 | Capture FPS and inference FPS reported separately; drops and discards accounted with frame IDs | TC-I-010, TC-H-002 |
| 1.4 | Latency p50/p95/p99 reported; live target met (provisional ≥15 FPS, p95 ≤150 ms) | TC-H-003 |
| 1.5 | Skeleton usable during each reference movement (CLIP-01…05), judged against annotations and instructor review | BM-01, TC-V-001 |
| 1.6 | 5 front kicks segmented; user can pause on any kick and see skeleton + hip/knee angles | TC-P1-DEMO |
| 1.7 | Two recordings compared | TC-I-011 |
| 1.8 | Model benchmark report complete; default model ADR recorded | BM-01 |
| 1.9 | Static image-plane knee angle error vs goniometer reported (target ≤ 5° mean absolute, provisional) | BM-02 |
| 1.10 | All Phase 1 SRS tests pass; open defects have no severity-1 items | Test report |
| 1.11 | Governance: consent, retention, access control and licence register in place | TC-U-013/014, TC-I-012/013 |

### 7.3 Phase 2 – One FLIR camera (M2)

| # | Criterion | Test(s) |
|---|---|---|
| 2.1 | Spinnaker adapter acquires frames with applied settings read back and stored | TC-H-005 |
| 2.2 | Sustained recording at target rate for 10 min, zero device drops | TC-H-007 |
| 2.3 | Settings profiles saved and reused | TC-H-005 |
| 2.4 | Switching Nicla ↔ FLIR preserves frame IDs, timestamps and output schemas without pose-stage changes | TC-H-008 |
| 2.5 | Hardware trigger configured and frame count matches pulse count | TC-H-006 |
| 2.6 | Nicla vs FLIR comparison report: exposure, gain, WB, sharpness, FOV, sustained rate, motion blur at kick peak, pose accuracy and jitter on CLIP-01…07 | BM-03 |
| 2.7 | Phase 3 readiness note: lens choice, mounting, ChArUco board, trigger wiring, second-camera bandwidth estimate | Review |

## 8. Characterisation studies

| ID | Study | Output |
|---|---|---|
| BM-01 | Pose model × runtime benchmark (§6) | Benchmark report + ADR-001 update |
| BM-02 | Image-plane angle accuracy vs goniometer (CLIP-07), including effect of camera misalignment (0°, 15°, 30° off-perpendicular) | Angle accuracy report; documents limits of 2D angles |
| BM-03 | Nicla vs FLIR camera comparison | Comparison report |
| BM-04 | Exposure/frame-rate sweep on FLIR for kick-peak blur and foot keypoint confidence | Recommended capture settings |
| BM-05 | Thermal/power: 30-min run in 25 W and MAXN SUPER modes | Throttling report |
| BM-06 | Phase 4, proposed: movement accuracy score vs instructor ratings on CLIP-09. Includes rank correlation, spread when the same person repeats the movement, and the effect of a camera 15° and 30° off the reference view | Score validity report; scoring profile confirmed or changed |

## 9. Test cases

| TC ID | Title | Verifies | Level | Env | Phase | Procedure | Pass criteria |
|---|---|---|---|---|---|---|---|
| TC-U-001 | FramePacket fields and types | SRS-CAP-002 | Unit | CI | 1 | Construct packets from each source mock; validate schema | All mandatory fields present; types correct |
| TC-U-002 | Frame ID monotonicity and gap detection | SRS-CAP-003 | Unit | CI | 1 | Feed synthetic sequence with injected gaps (IDs 10→13) | Drop event logged with missing IDs 11,12; no false positives on clean sequence |
| TC-U-003 | Monotonic host clock | SRS-CAP-004 | Unit | CI | 1 | Stamp 10k packets; inspect timestamps | Strictly non-decreasing; source = host_monotonic |
| TC-U-004 | Replay preserves identity | SRS-CAP-005 | Unit | CI | 1 | Record synthetic session, replay, compare frames.parquet | 100 % frame_id and timestamp_ns equality; pixel-identical (lossless) |
| TC-U-005 | Interface conformance | SRS-CAP-001, SRS-CAP-010, SRS-POSE-001 | Unit | CI | 1 | Run conformance suite against every CameraSource and PoseEstimator implementation (mocked hardware) | All implementations pass the same suite |
| TC-U-006 | Pose joined by identity | SRS-POSE-004, SRS-VIEW-003 | Unit | CI | 1 | Shuffle pose result order; delay random frames; join to frames | Every pose joined to correct frame_id; mismatches = 0 |
| TC-U-007 | Angle math on synthetic skeletons | SRS-GEO-005, SRS-GEO-001 | Unit | CI | 1 | Generate keypoints at known angles 0–180° (step 5°), incl. degenerate cases | |error| ≤ 0.01°; degenerate inputs flagged, no NaN propagation |
| TC-U-008 | Validity rules | SRS-GEO-003 | Unit | CI | 1 | Vary keypoint scores around threshold; remove keypoints | Angles null with correct reason code below threshold |
| TC-U-009 | Raw preserved after smoothing | SRS-GEO-004 | Unit | CI | 1 | Apply filters; compare raw columns before/after | Raw unchanged; smoothed stored with smoothed=true |
| TC-U-010 | Space labelling | SRS-GEO-002, SRS-GEO-006 | Unit + Inspection | CI | 1 | Inspect schemas and outputs | All Phase 1–2 angles space=image_plane; 3D fields present and empty |
| TC-U-011 | Repetition state machine | SRS-SEG-001, SRS-SEG-002 | Unit | CI | 1 | Synthetic knee-angle signals with 5 kicks, noise, partial kick, pause | Exactly 5 reps; boundaries within ±2 frames of ground truth; partial kick rejected |
| TC-U-012 | Schemas and model registry | SRS-DATA-002, SRS-DATA-003, SRS-REC-005 | Unit | CI | 1 | Validate Parquet/JSON against schemas; checksum verification | Schemas valid; SHA-256 matches; every run references registry entry |
| TC-U-013 | Consent enforcement | SRS-DATA-004 | Unit | CI | 1 | Attempt recording without consent / minor without guardian+school consent | Recording refused with clear message |
| TC-U-014 | Retention tool | SRS-DATA-005 | Unit | CI | 1 | Create sessions with past/future retention; run tool | Only expired listed/deleted; audit log written |
| TC-U-015 | CSV export | SRS-DATA-008 | Unit | CI | 1 | Export session; compare to Parquet | Values identical; headers documented |
| TC-I-001 | Recording independent of inference | SRS-REC-001, SRS-POSE-005 | Integration | Jetson + file source | 1 | Replay 30 FPS clip live; artificially slow inference to 5 FPS (sleep injection) | Recorder writes 100 % of frames; discards counted with IDs; recorded = source frames |
| TC-I-002 | Recorder overrun alarm | SRS-REC-002 | Integration | Jetson | 1 | Throttle disk writes (cgroup io limit) during recording | Alarm raised and logged; no silent loss; manifest finalised |
| TC-I-003 | Raw capture + post transcode | SRS-REC-003, SRS-REC-004 | Integration | Jetson | 1 | Record 2 min; transcode; compare frame counts | frames.parquet rows = raw frames = MP4 frames |
| TC-I-004 | Offline mode processes all frames | SRS-POSE-006, SRS-NFR-003 | Integration | Jetson / CI-CPU | 1 | Analyze recorded session offline | Pose rows for 100 % of frames; throughput reported |
| TC-I-005 | Deterministic re-run | SRS-POSE-008 | Integration | Jetson | 1 | Run offline analysis 3× same config | Max keypoint diff ≤ 1e-3 px (provisional) or documented GPU nondeterminism bound |
| TC-I-006 | Runtime selection | SRS-POSE-007, SRS-POSE-003 | Integration | Jetson | 1 | Run both backends on CPU ORT, CUDA ORT, TensorRT FP16 | All combos run; outputs in common format; registry updated |
| TC-I-007 | Foot keypoints | SRS-POSE-002 | Integration | Jetson | 1 | Run default model on kick clip | Halpe-26 incl. toes/heels emitted |
| TC-I-008 | Subject selection | SRS-POSE-009 | Integration | Jetson | 1 | Clip with bystander entering frame | Main subject track kept; choice logged |
| TC-I-009 | Disk space guard | SRS-REC-007 | Integration | Jetson | 1 | Fill disk to below threshold; start recording | Refused; message shows required vs free |
| TC-I-010 | Health and performance metrics | SRS-MON-001, SRS-MON-002, SRS-MON-003 | Integration | Jetson | 1 | Run 5-min live session | health.jsonl at ≥1 Hz with all fields; session report has FPS, p50/p95/p99 latency, drops, discards |
| TC-I-011 | Session comparison | SRS-CMP-001, SRS-CMP-002 | Integration | Jetson / CI | 1 | Compare two front-kick sessions | Time-normalised curves + statistics produced; DTW (if present) labelled experimental |
| TC-I-012 | Directory layout and repo hygiene | SRS-DATA-001, SRS-DATA-006 | Inspection | Jetson + repo | 1 | Inspect data root and repository; run git check for media/weights | Layout matches §6; no media/weights in Git |
| TC-I-013 | Access control | SRS-DATA-007 | Integration | Jetson | 1 | Attempt read as non-member user | Access denied |
| TC-H-001 | Nicla stream on Jetson | SRS-CAP-006 | Hardware-in-loop | Jetson + Nicla | 1 | Receive with NiclaSource for 10 min over USB, and again over Wi-Fi | Stream received; reconnects/gaps logged; measured FPS and jitter reported |
| TC-H-002 | 10-minute soak (Nicla) | SRS-REC-006, SRS-NFR-005 | Hardware-in-loop | Jetson + Nicla | 1 | Record + live inference 10 min; inference slowed in second 5 min | No crash; memory growth <5 % (provisional); all drops accounted; mapping verified on replay |
| TC-H-003 | Live performance | SRS-NFR-002, SRS-VIEW-004 | Hardware-in-loop | Jetson + Nicla | 1 | Live session with default model, TensorRT FP16 | ≥15 FPS inference, p95 latency ≤150 ms (provisional); values displayed |
| TC-H-004 | Offline-only operation | SRS-NFR-001 | Hardware-in-loop | Jetson | 1 | Disable network; run record/analyze/view | All functions work |
| TC-H-005 | Spinnaker acquisition and settings | SRS-CAP-007, SRS-CAP-009 | Hardware-in-loop | Jetson + FLIR | 2 | Open camera, apply profile, read back; record 1 min | Read-back equals requested within camera increments; stored in manifest |
| TC-H-006 | Hardware trigger configuration | SRS-CAP-008 | Hardware-in-loop | Jetson + FLIR + function generator | 2 | Configure trigger on Line0; drive 30/60 Hz pulses | Frame count equals pulse count ±0; intervals match pulse period |
| TC-H-007 | FLIR sustained rate | SRS-NFR-004 | Hardware-in-loop | Jetson + FLIR | 2 | Record 10 min at target rate and ROI | Zero device drops/incomplete frames; SSD throughput logged |
| TC-H-009 | Framing check | SRS-CAP-011 | Hardware-in-loop | Jetson + camera, ENV-SPACE | 1–2 | Subject performs high front kick at marked distance; run framing check | Out-of-frame keypoints reported with frame IDs; margin warning shown; distance/height logged |
| TC-H-008 | Camera-switch invariance | SRS-CAP-010 | Hardware-in-loop | Jetson + Nicla + FLIR | 2 | Record same movement with each camera; run identical pipeline | Same output schemas; frame_id/timestamps preserved; no code/config change in pose stage |
| TC-V-001 | Viewer functions | SRS-VIEW-001, SRS-VIEW-002, SRS-SEG-003 | Demonstration | Jetson | 1 | User walkthrough with checklist | All controls work; frame ID, angles, flags shown; manual boundary edit kept separately |
| TC-P1-DEMO | Five front kicks demo | SRS-SEG-001, SRS-VIEW-001, SRS-VIEW-002 | System / acceptance | Jetson + Nicla (or FLIR) | 1 | Record 5 front kicks (side view); replay, pause at each peak | 5 reps detected; skeleton usable at peak (instructor visual check); hip/knee angles shown |
| TC-S-001 | Setup reproducibility | SRS-NFR-007 | Demonstration | Fresh Jetson | 0–1 | Flash, run setup script, run smoke tests | Pass without manual fixes |
| TC-S-002 | CI quality gates | SRS-NFR-006, SRS-NFR-008 | Inspection | CI | 1 | Run CI pipeline | Unit tests, ruff, mypy pass on x86 without GPU/camera |
| TC-U-016 | Movement accuracy score | SRS-CMP-006, SRS-CMP-007 | Unit | CI | 4 | Score synthetic repetitions: identical, within tolerance, growing error, beyond every limit | 100 % for identical and within tolerance; score never rises as the error grows; 0 % beyond every limit; metric scores and profile version stored |
| TC-U-017 | Phase alignment and timing | SRS-CMP-005 | Unit | CI | 4 | Compare a synthetic repetition with a copy whose extension phase is stretched | Angle-path difference ≤ 0.5° (provisional); timing metric equals the known change in phase shares |
| TC-U-018 | Comparability and coverage | SRS-CMP-004, SRS-CMP-008 | Unit | CI | 4 | Mismatch movement, view, side and skeleton one at a time; invalidate samples to just above and just below the minimum coverage | Refused with the right reason; mirrored attempt scored when the option is set; no score below the minimum; results labelled image_plane and experimental |
| TC-U-019 | Improvement hints | SRS-CMP-009 | Unit | CI | 4 | Inject known differences, a difference within tolerance and an invalid joint | At most 3 hints, ordered by lost score, with the right body part, phase, direction and amount; none for the last two cases |
| TC-I-014 | Reference comparison end to end | SRS-CMP-003, SRS-CMP-007 | Integration | Jetson + camera | 4 | Analyse a reference video, record an attempt with a camera, compare them; also compare the reference with itself | Metrics, coverage and score stored; self-comparison gives 100 %; both runs use the same model and settings |
| TC-V-002 | Difference view | SRS-VIEW-005, SRS-VIEW-006 | Demonstration | Jetson | 4 | User compares an attempt that has a deliberate fault and follows each hint to its frames | Both skeletons match their own frames; the fault is highlighted; user can say what to change |

## 10. Traceability matrix (SRS → URS → TC)

| SRS ID | Parent URS | Test cases |
|---|---|---|
| SRS-CAP-001 | URS-007 | TC-U-005 |
| SRS-CAP-002 | URS-013 | TC-U-001 |
| SRS-CAP-003 | URS-003 | TC-U-002 |
| SRS-CAP-004 | URS-013 | TC-U-003 |
| SRS-CAP-005 | URS-010, URS-025 | TC-U-004 |
| SRS-CAP-006 | URS-004 | TC-H-001 |
| SRS-CAP-007 | URS-005 | TC-H-005 |
| SRS-CAP-008 | URS-F01 | TC-H-006 |
| SRS-CAP-009 | URS-006 | TC-H-005 |
| SRS-CAP-010 | URS-007 | TC-U-005, TC-H-008 |
| SRS-CAP-011 | URS-008 | TC-H-009 |
| SRS-REC-001 | URS-001 | TC-I-001 |
| SRS-REC-002 | URS-003 | TC-I-002 |
| SRS-REC-003 | URS-001 | TC-I-003 |
| SRS-REC-004 | URS-003, URS-013 | TC-I-003 |
| SRS-REC-005 | URS-040, URS-045 | TC-U-012 |
| SRS-REC-006 | URS-002 | TC-H-002 |
| SRS-REC-007 | URS-032 | TC-I-009 |
| SRS-POSE-001 | URS-007 | TC-U-005 |
| SRS-POSE-002 | URS-022 | TC-I-007 |
| SRS-POSE-003 | URS-024 | TC-I-006 |
| SRS-POSE-004 | URS-013 | TC-U-006 |
| SRS-POSE-005 | URS-003, URS-030 | TC-I-001 |
| SRS-POSE-006 | URS-025 | TC-I-004 |
| SRS-POSE-007 | URS-030 | TC-I-006 |
| SRS-POSE-008 | URS-025 | TC-I-005 |
| SRS-POSE-009 | URS-016 | TC-I-008 |
| SRS-GEO-001 | URS-020 | TC-U-007 |
| SRS-GEO-002 | URS-021 | TC-U-010 |
| SRS-GEO-003 | URS-016 | TC-U-008 |
| SRS-GEO-004 | URS-025 | TC-U-009 |
| SRS-GEO-005 | URS-020 | TC-U-007 |
| SRS-GEO-006 | URS-F01 | TC-U-010 |
| SRS-SEG-001 | URS-014 | TC-U-011, TC-P1-DEMO |
| SRS-SEG-002 | URS-014 | TC-U-011 |
| SRS-SEG-003 | URS-014 | TC-V-001 |
| SRS-CMP-001 | URS-015 | TC-I-011 |
| SRS-CMP-002 | URS-F03 | TC-I-011 |
| SRS-CMP-003 | URS-F06 | TC-I-014 |
| SRS-CMP-004 | URS-F06 | TC-U-018 |
| SRS-CMP-005 | URS-F06, URS-F03 | TC-U-017 |
| SRS-CMP-006 | URS-F06 | TC-U-016 |
| SRS-CMP-007 | URS-F06 | TC-U-016, TC-I-014, BM-06 |
| SRS-CMP-008 | URS-F06, URS-016 | TC-U-018 |
| SRS-CMP-009 | URS-F07 | TC-U-019 |
| SRS-VIEW-001 | URS-010, URS-014 | TC-V-001, TC-P1-DEMO |
| SRS-VIEW-002 | URS-011, URS-012, URS-016 | TC-V-001, TC-P1-DEMO |
| SRS-VIEW-003 | URS-013 | TC-U-006 |
| SRS-VIEW-004 | URS-031 | TC-H-003 |
| SRS-VIEW-005 | URS-F07 | TC-V-002 |
| SRS-VIEW-006 | URS-F07 | TC-V-002 |
| SRS-MON-001 | URS-032 | TC-I-010 |
| SRS-MON-002 | URS-031 | TC-I-010 |
| SRS-MON-003 | URS-034 | TC-I-010 |
| SRS-DATA-001 | URS-046 | TC-I-012 |
| SRS-DATA-002 | URS-023 | TC-U-012 |
| SRS-DATA-003 | URS-045 | TC-U-012 |
| SRS-DATA-004 | URS-040, URS-041 | TC-U-013 |
| SRS-DATA-005 | URS-043 | TC-U-014 |
| SRS-DATA-006 | URS-044 | TC-I-012 |
| SRS-DATA-007 | URS-042 | TC-I-013 |
| SRS-DATA-008 | URS-023 | TC-U-015 |
| SRS-NFR-001 | URS-033 | TC-H-004 |
| SRS-NFR-002 | URS-030 | TC-H-003 |
| SRS-NFR-003 | URS-025 | TC-I-004 |
| SRS-NFR-004 | URS-002, URS-005 | TC-H-007 |
| SRS-NFR-005 | URS-002 | TC-H-002 |
| SRS-NFR-006 | URS-034 | TC-S-002 |
| SRS-NFR-007 | URS-034 | TC-S-001 |
| SRS-NFR-008 | URS-034 | TC-S-002 |
## 11. Entry / exit criteria and defect handling

| Item | Rule |
|---|---|
| Entry (per phase) | Requirements baselined; test environment ready; clip set recorded and annotated for that phase |
| Exit (per phase) | All acceptance criteria in §7 met or formally waived; test report reviewed |
| Severity 1 | Data loss, wrong frame-to-pose mapping, crash during recording, consent bypass → blocks phase gate |
| Severity 2 | Wrong value with workaround, performance target missed → needs plan before gate |
| Severity 3 | Cosmetic / usability → backlog |
| Regression | Unit + integration suites run on every merge; HIL suites before each sprint review and phase gate |

## 12. Reporting

Each test report contains: software version and Git commit, JetPack version, power mode, model registry IDs,
clip manifest versions, results per TC, metric tables (§5), deviations, defects and sign-off. Store reports with
the release tag; link raw evidence (logs, Parquet) by session ID.

## 13. Validation limits (to state in every report)

- Phase 1–2 angles are **image-plane** measurements; they depend on viewpoint and are valid only for motion
  close to the plane perpendicular to the camera axis.
- A plausible skeleton does not prove accurate joint positions; accuracy claims require annotated frames or a reference instrument.
- A movement accuracy score (Phase 4, proposed) is similarity to one reference in one camera view. It is neither
  measurement accuracy nor an instructor's grade.
- Metric 3D accuracy is out of scope until Phase 3 (calibration repeatability, sync offset, reprojection error,
  and independent measurement errors with units).
