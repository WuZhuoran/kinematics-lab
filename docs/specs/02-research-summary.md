# 02 – Research Summary (2020–2026)

**Scope:** public, usable tools and research from 2020–2026 for markerless motion analysis aimed at
coaching martial arts and dance. Single RGB camera first; 3D (multi-view or depth camera) as the target.
Sources were checked in December 2026. Licences can change: re-check before release.

## 1. Bottom line

| Layer | Primary choice | Alternatives / baselines | Reason |
|---|---|---|---|
| 2D pose (Phase 1) | **RTMPose via `rtmlib`**, Halpe-26 body-with-feet model | YOLO11/YOLO26-pose (co-candidate, see [decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)), RTMO (one-stage, multi-person), RTMW / ViTPose (offline pre-labelling), MediaPipe (CPU floor) | `rtmlib` runs RTMPose/DWPose/RTMO/RTMW/ViTPose without mmcv/mmpose; needs numpy, OpenCV, onnxruntime; optional TensorRT; Apache-2.0 |
| Single-camera angles | Own implementation, cross-checked with **Sports2D** | — | Sports2D computes 2D joint/segment angles from video; valid only when motion lies in the sagittal or frontal plane |
| Multi-view 3D (Phase 3) | Own OpenCV triangulation (live) + **Pose2Sim** (offline reference) | FreeMoCap (AGPL), OpenCap core | Pose2Sim: calibration, pose, motion-based sync, person association, weighted triangulation, filtering, OpenSim IK; BSD-3; local |
| Monocular 3D | Near-real-time candidates on the Orin Nano: FMPose3D and MotionAGFormer-XS (2D→3D lifting), InstantHMR (mesh), BodyPose3DNet ([07](07-3d-pose-options.md)) | Offline: SAM 3D Body, GVHMR, MotionBERT | Not metric; never used as coaching ground truth |
| Coaching logic | Phase state machines + DTW vs instructor references | Learned proficiency models later | Explainable feedback first |

**Key model decision:** COCO-17 has no foot keypoints. Kicks need foot trajectory, so use **Halpe-26 (body + feet)** or 133-keypoint whole-body models.

## 2. 2D human pose estimation

| Model / tool | Year | Type | Notes | Licence |
|---|---|---|---|---|
| RTMPose | 2023 | Top-down | RTMPose-m 75.8% AP COCO, 90+ FPS on i7-11700 CPU, 430+ FPS on GTX 1660 Ti; RTMPose-s 72.2% AP at 70+ FPS on Snapdragon 865 | Apache-2.0 (MMPose) |
| RTMO | 2023–24 | One-stage | Detection + pose in one pass; faster end-to-end for multi-person | Apache-2.0 |
| RTMW | 2024 | Whole-body | RTMW-l 70.2 mAP COCO-WholeBody; 2D and monocular 3D whole-body | Apache-2.0 (check weights' training data) |
| DWPose | 2023 | Whole-body (distilled) | 133 keypoints | Apache-2.0 |
| `rtmlib` | 2023–26 | Runtime | Lightweight runner; ONNX Runtime / OpenVINO / TensorRT; `PoseTracker` with `det_frequency` | Apache-2.0 |
| Ultralytics YOLO11-pose / YOLO26-pose | 2024 / Jan 2026 | One-stage | YOLO26 adds optional NMS-free end-to-end head; simple export to TensorRT | **AGPL-3.0** or Enterprise licence |
| ViTPose / ViTPose++ | 2022–23 | Top-down (transformer) | Higher accuracy, heavier; good offline teacher | Apache-2.0 |
| MediaPipe Pose (BlazePose) | 2020 | Single-person | 33 landmarks, fast on CPU | Apache-2.0 |
| Sapiens (Meta) | 2024 | Foundation model | High accuracy, very heavy for Jetson | Non-commercial (check) |

**Jetson evidence.** A public Orin Nano study (JetPack 6.2.1, USB camera 1280×720 @ 30 FPS, YOLO11n-pose):
OpenCV + PyTorch: 215 ms latency, max 20.9 FPS; DeepStream: 55 ms p50 latency; OpenCV + TensorRT on recorded
file: 63 FPS. Another benchmark: YOLO11n detection on Orin Nano Super, TensorRT FP16 ≈ 52.6 FPS vs PyTorch FP32
≈ 22.9 FPS. **Implication:** measure on ONNX Runtime GPU / TensorRT early; PyTorch latency mostly reflects runtime overhead.

## 3. Monocular 3D (single RGB camera)

| Method | Year | Output | Notes | Licence |
|---|---|---|---|---|
| MotionBERT | ICCV 2023 | 3D joints (H36M-17) from 2D sequences | Pretrained motion encoder, ≤243 frames | Apache-2.0 |
| MotionAGFormer | WACV 2024 | 3D joints | 38.4 mm MPJPE Human3.6M (B); XS/S variants faster | Apache-2.0 |
| WHAM | CVPR 2024 | World-grounded SMPL | Used by OpenCap Monocular | SMPL non-commercial |
| GVHMR | SIGGRAPH Asia 2024 | World-grounded SMPL | Gravity-view coordinates; ~280 ms for 1430 frames on RTX 4090 (excl. preprocessing) | arXiv: CC BY-NC-SA; SMPL terms |
| SAM 3D Body | Nov 2025 | Full-body mesh incl. feet/hands (MHR) | Promptable with 2D keypoints/masks; gated weights | SAM Licence |
| SAM-Body4D | Dec 2025 | Temporally consistent 3DB on video | Training-free | Check repo |
| OpenCap Monocular | Mar 2026 | OpenSim kinematics + kinetics | 4.8° MAE rotational DOF (walking, squat, sit-to-stand) | PolyForm Noncommercial |

The [3D and 6D pose options](07-3d-pose-options.md) page adds 2025–2026 models (FMPose3D, InstantHMR,
SAM3DBody-cpp, BodyPose3DNet, RTMW3D) and their model-only latency measured on the Orin Nano Super.

**Use in this project:** offline visualisation and hypothesis generation only. Fast kicks are outside the validated
task range, depth is ambiguous, and outputs are not metric. Store as `monocular_estimate`, never as `metric_3d`.

## 4. Multi-view 3D (Phase 3 preparation)

| Tool | Notes | Licence |
|---|---|---|
| Pose2Sim | Full pipeline; validation: mean joint-angle errors 3.0°, 4.1°, 4.0° (walking, running, cycling, 2022); project claims 2–6° | BSD-3 (some whole-body models flagged non-commercial) |
| FreeMoCap + SkellyCam | Multi-USB-camera sync recording, ChArUco calibration; recommends ≥3 cameras | AGPL-3.0 |
| OpenCap core | 2+ iPhones, cloud pipeline; local reprocessing possible | Apache-2.0 |
| Anipose | Multi-view calibration/triangulation (2020–21) | BSD-2 |

**Recommendations:** hardware-trigger the FLIR cameras (PySpin supports hardware triggering); ChArUco calibration;
plan for a third camera because two views give no redundancy when a leg occludes one view.

## 5. 3D / depth cameras (target option)

| Camera | Notes | Caveats |
|---|---|---|
| Stereolabs ZED 2i / ZED X (+ ZED SDK) | Body tracking 18/34/38 keypoints, 3D + bone rotations; SDK supports JetPack 6.2.2; SDK 5.5 GEN_2 body tracking | Requires IMU-equipped model; proprietary SDK |
| Orbbec Femto Bolt | Azure Kinect replacement; ToF 640×576 @ 30 fps (NFOV), 1024×1024 @ 15 fps (WFOV); K4A wrapper enables Azure Kinect Body Tracking SDK | Indoor 10–25 °C; ARM64/Jetson body tracking not verified; 30 fps coarse for kicks |
| Calibrated FLIR pair/triple | Global shutter (verify model), hardware trigger, high frame rate | Requires calibration and own pipeline |

## 6. Hardware facts relevant to the plan

| Item | Verified fact | Implication |
|---|---|---|
| Jetson Orin Nano 8 GB | 1024 CUDA cores, 32 Tensor Cores, 8 GB unified LPDDR5; JetPack 6.2: Ubuntu 22.04, CUDA 12.6, TensorRT 10.3; latest JetPack 6 = 6.2.3 | Use nano/small models; TensorRT FP16 |
| Video encoding | Orin Nano has no NVENC hardware encoder (encoding uses CPU) — **verify in Phase 0** | Record raw/lossless frames, transcode after session |
| Nicla Vision | GC2145 2 MP colour **rolling shutter**, 80° DFOV, 2.2 mm lens; MicroPython via OpenMV IDE; 2.4 GHz Wi-Fi only | Pipeline bring-up only; expect skew on fast kicks |
| Spinnaker / PySpin | ARM64 Linux supported; PySpin 4.4 for ARM64 supports Ubuntu 24.04 + Python 3.12 | Works in the project's Python 3.12 container ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)); measurements in the [hardware inventory](../hardware.md#flir-cameras) |
| Storage | Uncompressed 1080p RGB @ 30 fps ≈ 187 MB/s ≈ 112 GB per 10 min (calculation) | Prefer raw Bayer 8-bit (≈62 MB/s @ 30 fps, 1080p) or lossless compression |
| Lens FOV | Coverage ≈ sensor dimension × distance / focal length. 50 mm on 1″ (12.8 × 9.6 mm) at 3 m ≈ 0.77 × 0.58 m. Our 50 mm lenses (Edmund #59-873) only cover 2/3″: ≈ 0.52 × 0.39 m at 3 m | Need ≈ 11 mm (2/3″) or ≈ 16 mm (1″) for 2.4 m vertical coverage at 4 m; see [lens coverage](../hardware.md#flir-lens-coverage) |

## 7. Coaching, quality assessment and datasets

| Resource | Year | Relevance | Licence / access |
|---|---|---|---|
| Ego-Exo4D | 2023–25 | Skilled activities incl. dance, basketball, soccer; multi-view; expert commentary; proficiency estimation benchmark | Licence agreement |
| Ego-Exo4D proficiency annotations | — | Timestamped `good_executions` and `tips_for_improvement` per expert → template for instructor labels | — |
| SkillFormer / PATS / ProfVLM | 2025–26 | Proficiency estimation and generated expert-style feedback | Research |
| AIST++ | ICCV 2021 | Dance: 10.1M frames, 9 views, 3D keypoints, 1,408 sequences, 10 genres | API Apache-2.0; AIST terms; SMPL licence |
| Taekwondo poomsae (Luo et al., Sensors) | 2023 | Viewpoint-agnostic recognition by projecting mocap 3D skeletons to synthetic 2D views | Paper |
| Taekwondo poomsae classification (Heo & Choi) | 2024 | 902,306 frames, 48 participants, 62 movements; LSTM 0.81 accuracy | Paper |
| Sensor-fusion kick classification | 2025 | IMU/impact-sensor kick classification (complementary to vision) | arXiv |

No public dataset covers Taekwondo kicks with metric 3D ground truth → collect own data with consent.

## 8. Licensing register (initial)

| Component | Licence | Status for internal/closed use |
|---|---|---|
| rtmlib, MMPose/RTMPose code | Apache-2.0 | OK; verify training-data terms of each weight file |
| Pose2Sim, Sports2D | BSD-3 | OK (check per-model flags) |
| OpenCV, NumPy, PyArrow, FastAPI | Apache/BSD/MIT | OK |
| MotionBERT, MotionAGFormer | Apache-2.0 | OK (training data terms apply to weights) |
| Ultralytics YOLO | AGPL-3.0 | Allowed as a full candidate for Phases 0?2 ([decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)); revisit before distributing binaries or weights |
| FreeMoCap / SkellyCam | AGPL-3.0 | Reference only |
| SMPL-based (WHAM, GVHMR), OpenCap Monocular, VideoPose3D | Non-commercial | Research/offline only |
| SAM 3D Body | SAM Licence | Review terms before use |

## 9. Corrections to the earlier draft research

| Draft claim | Correction |
|---|---|
| Ultralytics AGPL is "open use" | AGPL requires releasing full application source incl. network use; internal/closed tools need Enterprise licence; trained models remain AGPL |
| YOLO26 is a YOLOv8/v9 variant | Separate family released Jan 2026 |
| VideoPose3D is MIT | CC BY-NC 4.0; archived Oct 2023; 2019 (outside 2020–2026 scope) |
| Pose2Sim by Kidziński | By Pagnon et al. (Kidziński is OpenCap) |
| Orin Nano ~2 GB GPU, CUDA 11, TensorRT 8 | 8 GB unified; CUDA 12.6, TensorRT 10.3 |
| Nicla: OV9655 global shutter 8 MP | GC2145 2 MP rolling shutter |
| Spinnaker ARM64 limited | ARM64 Linux supported; PySpin ARM64 wheels |
| 10 min 1080p uncompressed ≈ 6 GB | ≈ 112 GB |
| 50 mm on 1″ at 3 m ≈ 64 cm | ≈ 0.77 × 0.58 m (conclusion unchanged: too narrow) |

## 10. References

- JetPack 6.2 / 6.2.3: https://developer.nvidia.com/embedded/jetpack-sdk-62 · https://developer.nvidia.com/embedded/jetpack-sdk-623
- Jetson Orin Nano setup: https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/setup_jetpack.html
- Jetson pose pipelines study: https://github.com/murilobby/jetson-pose-pipelines
- Jetson Orin Nano benchmarks: https://github.com/hokwangchoi/jetson-orin-nano-benchmarks
- Nicla Vision live streaming: https://docs.arduino.cc/tutorials/nicla-vision/live-streaming
- Nicla Vision user manual: https://docs.arduino.cc/tutorials/nicla-vision/user-manual/
- Spinnaker SDK: https://www.teledynevisionsolutions.com/products/spinnaker-sdk · PySpin: https://softwareservices.flir.com/spinnaker/4.4/getting-started/python.html
- RTMPose: https://arxiv.org/abs/2303.07399 · https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose
- RTMW: https://arxiv.org/abs/2407.08634 · rtmlib: https://github.com/Tau-J/rtmlib
- MMPose deployment: https://mmpose.readthedocs.io/en/latest/user_guides/how_to_deploy.html
- Ultralytics YOLO26: https://docs.ultralytics.com/models/yolo26 · Licence: https://www.ultralytics.com/license
- Sports2D: https://davidpagnon.github.io/Sports2D/ · Pose2Sim: https://github.com/perfanalytics/pose2sim · https://www.pose2sim.com/
- Pose2Sim accuracy: https://www.mdpi.com/1424-8220/22/7/2712
- OpenCap core: https://github.com/opencap-org/opencap-core · OpenCap Monocular: https://arxiv.org/abs/2603.24733
- FreeMoCap: https://docs.freemocap.org/ · SkellyCam: https://github.com/freemocap/skellycam
- MotionBERT: https://github.com/Walter0807/MotionBERT · MotionAGFormer: https://github.com/TaatiTeam/MotionAGFormer
- GVHMR: https://zju3dv.github.io/gvhmr/ · SAM 3D Body: https://github.com/facebookresearch/sam-3d-body · SAM-Body4D: https://arxiv.org/abs/2512.08406
- ZED body tracking: https://docs.stereolabs.com/docs/development/zed-sdk/modules/body-tracking
- Orbbec Femto Bolt: https://www.orbbec.com/products/tof-camera/femto-bolt/
- Ego-Exo4D: https://ego-exo4d-data.org/ · Proficiency: https://docs.ego-exo4d-data.org/benchmarks/proficiency_estimation/
- AIST++: https://google.github.io/aistplusplus_dataset/
- Taekwondo viewpoint-agnostic recognition: https://www.mdpi.com/1424-8220/23/19/8049
- Poomsae classification: http://jiaptr.org/journal/article.php?code=92362
