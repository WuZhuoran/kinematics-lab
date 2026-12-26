# 07 – 3D and 6D pose options for the Jetson (2024–2026)

Status: Model-only latency verified on the Jetson Orin Nano Super, JetPack
7.2.2, 2026-12-24 ([#79](https://github.com/WuZhuoran/kinematics-lab/issues/79)).
Complete pipelines, accuracy and live cameras are not validated. Other
figures are published by the authors on other hardware.

YOLO-pose and RTMPose give image-plane 2D keypoints. This page surveys models
that add a third dimension from one RGB camera and rates whether they run
close to real time on the Jetson Orin Nano Super 8 GB. It also checks whether
6D object pose, such as FoundationPose, helps this project. It extends
[research summary §3](02-research-summary.md#3-monocular-3d-single-rgb-camera).

## 1. Summary

- **Every model here produces a monocular estimate.** Store its output as
  `monocular_estimate`, never as `metric_3d`
  ([decision 0003](../decisions/0003-separate-2d-and-calibrated-3d.md)).
  Depth comes from learned priors, so fast kicks toward the camera are the
  hardest case. Triangulation from two calibrated cameras stays the path to
  metric 3D.
- **Three model families run in near real time on the Orin Nano.** Each one's
  network takes 3–15 ms per person with TensorRT 11, so the person detector
  and 2D pose, already 23–26 ms per frame, set the frame rate.
  - **2D→3D lifting** on the keypoints we already compute: FMPose3D
    (3.6 ms per frame) and MotionAGFormer-XS (5.6 ms per 27-frame window).
  - **Body mesh from a crop:** InstantHMR (November 2026), 70 keypoints
    including toes and heels, in metres in the camera frame
    (2.9–4.6 ms per person with the FP16 fit graphs, plus 8.7 ms on the CPU
    for the body model).
  - **Direct 3D keypoints:** NVIDIA BodyPose3DNet (34 joints with toes and
    heels, 14.5 ms) and RTMW3D-x (133 whole-body keypoints with relative
    depth, 11.9 ms in FP16).
- **SAM 3D Body is offline on this board.** Its smallest backbone has
  631 million parameters. With the C++ port's FP16 graphs, the backbone alone
  takes 238 ms per person on the Orin Nano (about 4 per second), and memory
  use reached 6.7 GB of 7.4 GB. Use it for offline reference reconstructions,
  not live feedback.
- **6D object pose doesn't estimate human joints.** FoundationPose tracks
  rigid objects from RGB-D with a mesh or reference views. Use ChArUco for
  camera calibration and AprilTag if a kick target needs tracking.

## 2. Measured on the Jetson

**Setup:** Jetson Orin Nano Super Developer Kit 8 GB, JetPack 7.2.2 (L4T
R39.2.2), TensorRT 11.4.1, `MAXN_SUPER` with clocks locked (GPU 1020 MHz,
CPU 1728 MHz, memory 3199 MHz), active cooling. `trtexec`, batch 1, random
inputs, 2 s warm-up and 15 s of timing. Values are GPU compute time per call.

These numbers cover the network alone. They exclude decoding, cropping,
detection, pre- and post-processing and copies between CPU and GPU.

TensorRT 11 builds a network at the precision of its ONNX file. **FP32** is
the published FP32 file, with TF32 allowed. **FP16** is either a graph
published in FP16 or a copy converted with `onnxconverter-common`. That
conversion produced an invalid graph for BodyPose3DNet, MotionAGFormer-XS,
FMPose3D and the InstantHMR network graphs, so only their FP32 times are
listed.

| Model | Input | Precision | Mean | 99th percentile |
| --- | --- | --- | --- | --- |
| PeopleNet 2.3.4 (person detector for BodyPose3DNet) | 960 × 544 | FP32 | 12.0 ms | 12.0 ms |
| BodyPose3DNet performance | 192 × 256 crop | FP32 | 14.5 ms | 14.6 ms |
| BodyPose3DNet accuracy | 192 × 256 crop | FP32 | 17.2 ms | 17.2 ms |
| RTMW3D-x | 288 × 384 crop | FP32 | 30.1 ms | 30.4 ms |
| RTMW3D-x | 288 × 384 crop | FP16 (converted) | 11.9 ms | 11.9 ms |
| MotionAGFormer-XS | 27 frames × 17 joints | FP32 | 5.6 ms | 5.6 ms |
| FMPose3D, 3 sampling steps | 1 frame × 17 joints | FP32 | 3.6 ms | 3.6 ms |
| InstantHMR nano | 288 × 288 crop | FP32 | 3.6 ms | 3.6 ms |
| InstantHMR nano, fit 1 | 288 × 288 crop | FP16 (published) | 2.9 ms | 2.9 ms |
| InstantHMR medium | 288 × 288 crop | FP32 | 7.1 ms | 7.1 ms |
| InstantHMR medium, fit 1 | 288 × 288 crop | FP16 (published) | 4.6 ms | 4.6 ms |
| SAM 3D Body decoder (C++ port) | 32 × 32 features | FP16 (published) | 6.5 ms | 7.1 ms |
| SAM 3D Body backbone (C++ port) | 512 × 512 crop | FP16 (published) | 237.9 ms | 241.1 ms |

Two further results:

- **InstantHMR MHR body graph.** It turns the network's parameters into 70
  3D keypoints and an 18,439-vertex mesh. Its TensorRT engine didn't finish
  building within 30 minutes. With ONNX Runtime 1.32 on the CPU, in the
  project container, it takes 8.7 ms per person (mean of 200 calls). InstantHMR
  needs this step for 3D keypoints, because its network graphs output only
  body-model parameters and 2D keypoints.
- **Memory.** Building and running the SAM 3D Body backbone raised system
  memory use to 6.7 GB of 7.4 GB (`tegrastats`). Every other model stayed
  below 5 GB, including the memory used by the system and the desktop.

For comparison, the 2D pipelines measured end to end on the same board run
RTMPose-s with YOLOX-tiny at 44.2 FPS (22.6 ms per frame) and YOLO11n-pose
at 53.7 FPS ([#77](https://github.com/WuZhuoran/kinematics-lab/pull/77)).

**Estimated, not measured.** A lifter after RTMPose-s adds about 4–6 ms per
frame, which would give roughly 35–38 FPS. InstantHMR on YOLOX-tiny boxes
needs about 3–5 ms on the GPU plus 8.7 ms on the CPU per person; the two can
overlap with the next frame. PeopleNet with BodyPose3DNet needs about 27 ms
of network time per frame, at most about 37 FPS before pre- and
post-processing. SAM 3D Body can't exceed about 4 FPS on this board, because
its backbone alone takes 238 ms.

### Visual check on a replay clip

Status: Verified on replay on the Jetson Orin Nano Super, 2026-12-24
([#79](https://github.com/WuZhuoran/kinematics-lab/issues/79)). No accuracy
reference was used; the rendered videos stay local because they show the clip.

FMPose3D, MotionAGFormer-XS, InstantHMR `medium-commercial-fit1` and RTMW3D-x
ran on 410 frames around four kicks of the single-person poomsae test clip.
The lifters used the stored RTMPose-m Halpe-26 keypoints.

- **Lifters inherit 2D errors.** In one kick, RTMPose put the standing leg's
  knee and ankle on the kicking leg, and both lifters lost the standing leg.
  InstantHMR and RTMW3D read the image and placed both legs.
- **Side-on kicks are ambiguous.** In another kick, InstantHMR labelled the
  kicking leg left and placed the foot about 0.8 m closer to the camera, while
  the other three labelled it right and kept it near the image plane.
- **Use InstantHMR's fit graphs.** Without the in-graph kinematic fit, the
  projected mesh missed the raised leg; with `fit1` it followed it.
- MotionAGFormer-XS showed less knee extension than FMPose3D at a kick peak,
  probably from its 27-frame window.

## 3. Candidates

**Rating:** *realtime* means 25 FPS or more is plausible for the whole
pipeline. *Near* means 10–25 FPS. *Offline* means slower than 10 FPS, or that
a component is too large for 8 GB of shared memory. Ratings without a
measurement in §2 are engineering estimates.

### 2D→3D lifting (uses our 2D keypoints)

| Model | Year | Output | Size | Published speed | Orin Nano | Licence | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FMPose3D | CVPR 2026 | H36M-17, root-relative | 16.0 M params | 160 FPS lifter, RTX 4090 | Realtime (3.6 ms) | Code Apache-2.0; weights CC BY-NC-ND 4.0 | Single frame, so no future frames are needed; flow matching with 3 steps can sample several hypotheses |
| MotionAGFormer-XS | WACV 2024 | H36M-17, root-relative | 2.2 M params, 1.0 G MACs per window | – | Realtime (5.6 ms per window) | Code Apache-2.0; weights trained on Human3.6M | A 27-frame window centred on the frame adds 13 frames (433 ms at 30 FPS) of delay; using the last frame instead is untested |
| MotionBERT-Lite | ICCV 2023 | H36M-17 | 61 MB checkpoint | – | Near, not measured | Code Apache-2.0 | Up to 243 frames; offline smoothing reference |
| PoseFormerV2, KTPFormer, TCPFormer, MixSTE, D3DP, HoT | 2023–2025 | H36M-17 | 77–117 MFLOPs per frame (PoseFormerV2) | – | Near to offline | MIT or unverified | Long windows (27–243 frames) need future frames; use offline |

Lifters expect the Human3.6M 17-joint skeleton. MotionBERT publishes a
Halpe-26 → H36M-17 mapping that synthesises the spine and **drops the toes
and heels**. Foot trajectory then still comes from the 2D Halpe-26 keypoints.

### Direct 3D keypoints and body mesh from an image

| Model | Year | Output | Size | Published speed | Orin Nano | Licence | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| InstantHMR | Nov 2026 | 70 keypoints incl. toes, heels and hands, in metres in the camera frame; MHR mesh | 20.0–32.2 M params | 0.70–0.98 ms per person, RTX 4070 TensorRT | Realtime (2.9–7.1 ms) | Code Apache-2.0; weights SAM License; nano–medium also non-commercial; `medium-commercial` has no non-commercial limit | Needs person boxes; one-step kinematic fit in the graph; distilled from SAM 3D Body annotations |
| BodyPose3DNet (NVIDIA TAO) | 2022–24 | 34 joints incl. toes and heels; pelvis-relative and camera-frame mm | 38.5 MB ONNX | – | Realtime (14.5 ms) | NVIDIA Open Model License | Needs camera intrinsics and assumed limb lengths; DeepStream reference app now targets DeepStream 9 |
| RTMW3D-x (MMPose) | 2024 | 133 whole-body keypoints with root-relative depth | 369 MB ONNX | – | Near (11.9 ms FP16) | Code Apache-2.0; weight terms unverified | Image-plane XY with relative Z, not metric XYZ; `rtmlib` `Wholebody3d` runs it |
| MediaPipe Pose Landmarker (BlazePose GHUM 3D) | 2020–23 | 33 landmarks in metres around the hip centre | 5.8 / 9.4 / 30.7 MB (lite, full, heavy) | 22.0 FPS lite on CPU, earlier Orin Nano at 720p | Near on CPU | Apache-2.0 | aarch64 wheels have no GPU delegate; useful as a CPU floor |
| NLF | NeurIPS 2024 | Any 3D point; SMPL fit optional | EfficientNetV2-S/L | 79 / 41 FPS, RTX 3090 | Near at best, not measured | Code MIT; weights research only | |
| MeTRAbs | 2020–23 | 3D keypoints | MobileNetV3, EfficientNetV2 | – | Unknown | Code MIT; weights non-commercial | |
| SMPLer-X-S32 | NeurIPS 2023 | SMPL-X | 32 M params | 36 FPS, V100 | Near at best | S-Lab non-commercial; SMPL-X | |
| Multi-HMR | ECCV 2024 | SMPL-X, multi-person | ViT-S/B/L | 29–74 ms, V100 | Offline | NAVER non-commercial | |
| SAM 3D Body (+ SAM3DBody-cpp) | Nov 2025 | MHR mesh incl. hands and feet | 631–840 M backbone | 5.9 FPS end to end, RTX 1000 Ada laptop (C++ port) | Offline (238 ms backbone, §2) | SAM License; gated weights; port code MIT | The port's FP16 graphs build with TensorRT 11.4 on the Orin; best image-based reference for offline review |
| SAM-Body4D | Dec 2025 | Video-consistent SAM 3D Body | Several large models | 86 s per 100 frames, H800 | Offline | Check repository | |
| CameraHMR, PromptHMR, HMR2.0, GVHMR, TRAM, WHAM | 2024–25 | SMPL or SMPL-X, some world-grounded | ViT-H class | WHAM about 9 FPS, A100 | Offline | Non-commercial, or SMPL terms | Offline analysis only |

## 4. 6D object pose

FoundationPose and its successors estimate the position and orientation of
a **rigid object**. They don't estimate human joints. A neural network's
"6D rotation representation" is a way to encode a joint's rotation, not an
object pose model.

| Method | Inputs | Published speed | Orin Nano | Licence |
| --- | --- | --- | --- | --- |
| FoundationPose (NVlabs, CVPR 2024) | RGB-D, intrinsics, object mask, and a CAD mesh or reference views | 0.89 FPS first estimate at 720p, AGX Orin (Isaac ROS 5.2) | Offline to start; the FP32 tutorial peaks near 7 GB of GPU memory | NVlabs code non-commercial; Isaac ROS weights under a model EULA |
| foundationpose_cpp | As above | 0.6 FPS registration, 100 FPS tracking, Orin NX 16 GB (FP16, about 5.6 GB) | Unverified, tight on 8 GB | Apache-2.0 port |
| GigaPose, MegaPose, FoundPose, GoTrack, PicoPose, Co-op | RGB with a CAD model | 0.05–1.7 s per object on desktop GPUs | Offline | MIT to CC BY-NC |
| SAM-6D, FreeZeV2, Any6D, One2Any, BundleSDF | RGB-D | 0.09–1.5 s per frame on desktop GPUs | Offline; we have no depth camera | Mostly non-commercial |
| CenterPose (Isaac ROS) | RGB, category level | 35.0 FPS on Orin Nano Super | Realtime, but only for trained categories and up to scale | Isaac ROS model terms |
| AprilTag (Isaac ROS, CUDA) | RGB, printed tag | 118 FPS at 720p, Orin Nano Super | Realtime | Apache-2.0 |
| ArUco / ChArUco (OpenCV) | RGB, printed markers | Not measured | Realtime expected, on the CPU | Apache-2.0 |

**Verdict:** 6D pose may help with props, kick targets and camera
calibration. Use ChArUco boards for calibration in Phase 3. For a kick paddle
or target, an AprilTag gives its pose without training. FoundationPose would
need a depth camera, a mesh of the target and most of the board's memory.

## 5. Models on the Jetson

Candidate weights are kept on the Jetson's NVMe drive in the models directory
(`KINLAB_MODELS_DIR`, `~/kinlab/models`, mounted at `/data/models` in the
container), apart from the registered models:

```text
~/kinlab/models/
  <registered weights>             files named in models/*.json
  engines/trt-<TensorRT version>/  engines built by kinlab --tensorrt
  candidates/<task>/<name>-<version>/
    source.json                    URL, licence, SHA-256, size, download date
    <original file>                as downloaded
    <name>-*.onnx                  local exports and FP16 copies
```

`<task>` is `pose3d`, `pose3d-lifting`, `mesh` or `person-detection`. The
registry doesn't load candidates. A candidate becomes a registered model when
its backend lands, with a manifest in `models/` as described in
[models/README.md](../../models/README.md). The candidates downloaded for
[#79](https://github.com/WuZhuoran/kinematics-lab/issues/79), all outside
Git, are:

| Folder | File | SHA-256 (first 12) |
| --- | --- | --- |
| `pose3d/bodypose3dnet-performance-1.0` | `bodypose3dnet_performance.onnx` | `3baf1f39b522` |
| `pose3d/bodypose3dnet-accuracy-1.0` | `bodypose3dnet_accuracy.onnx` | `0452b785a70f` |
| `person-detection/peoplenet-2.3.4-int8` | `resnet34_peoplenet_int8.onnx` | `2f0b7e5e2af5` |
| `pose3d/rtmw3d-x-b0a0eab7` | `rtmw3d-x_384x288.onnx` | `4a289c0e99d4` |
| `pose3d/mediapipe-pose-landmarker-{lite,full,heavy}` | `pose_landmarker_*.task` | `59929e1d1ee9`, `4eaa5eb7a983`, `64437af838a6` |
| `pose3d-lifting/motionagformer-xs-h36m` | `motionagformer-xs-h36m.pth.tr` | `7abb32ea4a4b` |
| `pose3d-lifting/fmpose3d-humans` | `fmpose3d_humans.pth` | `ded072003847` |
| `mesh/instanthmr-{nano,medium,medium-commercial}[-fit1]-v1.1` | `instanthmr-*.onnx` | in each `source.json` |
| `mesh/instanthmr-mhr-body-v1.1` | `mhr-body.onnx` | `eca2224d724f` |
| `mesh/sam3dbody-cpp-trt-onnx` | `SAM3DBody-cpp-trt-models.zip` (1.37 GB) | `806a1d2dc1c5` |

## 6. Next steps

Step 3 was done on public data in [10](10-monocular-3d-benchmarks.md):
InstantHMR matched multi-camera triangulation on the knee angle, and the
lifters didn't, so InstantHMR replaces lifting as the first 3D backend to add.

1. **Lifting first.** Add a lifter after RTMPose-s on the replay clips and
   measure the complete pipeline's FPS, with and without the lifter. Try
   FMPose3D and MotionAGFormer-XS. Decide whether FMPose3D's CC BY-NC-ND
   weights are acceptable before using it beyond research.
2. **InstantHMR next.** Run `medium-commercial-fit1` (or `nano-fit1` for
   research) on YOLOX-tiny boxes. It is the only fast candidate that keeps
   toes and heels in 3D, and it doesn't depend on the 2D model's mistakes.
3. **Check against a reference.** Compare knee and hip angles from each
   candidate with the image-plane angles and, in Phase 3, with triangulated
   angles. Until then, label them as estimates in the viewer.
4. **Register before integrating.** The registry accepts only the COCO-17 and
   Halpe-26 skeletons. A 3D backend needs H36M-17, MHR-70 or
   BodyPose3DNet-34 skeletons and results labelled with the architecture's
   `space` field (`monocular_estimate`). This changes a contract and needs a
   decision record.

## 7. Sources

- FMPose3D: https://github.com/AdaptiveMotorControlLab/FMPose3D · https://arxiv.org/abs/2602.05755
- MotionAGFormer: https://github.com/TaatiTeam/MotionAGFormer · https://arxiv.org/abs/2310.16288
- MotionBERT (Halpe-26 → H36M mapping in `lib/data/dataset_wild.py`): https://github.com/Walter0807/MotionBERT
- PoseFormerV2: https://github.com/QitaoZhao/PoseFormerV2 · HoT: https://github.com/NationalGAILab/HoT · TCPFormer: https://github.com/AsukaCamellia/TCPFormer · KTPFormer: https://github.com/JihuaPeng/KTPFormer · MixSTE: https://github.com/JinluZhang1126/MixSTE · D3DP: https://github.com/paTRICK-swk/D3DP
- InstantHMR: https://github.com/Naturalpad-studio/InstantHMR · https://hal.science/hal-05854387 · https://huggingface.co/momolesang/InstantHMR
- BodyPose3DNet: https://catalog.ngc.nvidia.com/orgs/nvidia/tao/models/bodypose3dnet · https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps/tree/master/deepstream-bodypose-3d
- RTMW3D / RTMPose3D: https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d · https://github.com/Tau-J/rtmlib · ONNX mirror: https://huggingface.co/Soykaf/RTMW3D-x
- MediaPipe Pose Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker · Orin Nano CPU benchmark: https://github.com/munjkim/orin-human-sensing-bench
- NLF: https://github.com/isarandi/nlf · MeTRAbs: https://github.com/isarandi/metrabs · SMPLer-X: https://github.com/MotrixLab/SMPLer-X · Multi-HMR: https://github.com/naver/multi-hmr
- SAM 3D Body: https://github.com/facebookresearch/sam-3d-body · SAM3DBody-cpp: https://github.com/AmmarkoV/SAM3DBody-cpp · SAM-Body4D: https://github.com/gaomingqi/sam-body4d
- CameraHMR: https://github.com/pixelite1201/CameraHMR · PromptHMR: https://github.com/yufu-wang/PromptHMR · 4DHumans: https://github.com/shubham-goel/4D-Humans · GVHMR: https://github.com/zju3dv/GVHMR · TRAM: https://github.com/yufu-wang/tram · WHAM: https://github.com/yohanshin/WHAM
- FoundationPose: https://github.com/NVlabs/FoundationPose · Isaac ROS pose estimation: https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_pose_estimation · foundationpose_cpp: https://github.com/zz990099/foundationpose_cpp
- GigaPose: https://github.com/nv-nguyen/gigapose · MegaPose: https://github.com/megapose6d/megapose6d · FoundPose: https://github.com/facebookresearch/foundpose · GoTrack: https://github.com/facebookresearch/gotrack · PicoPose: https://github.com/foollh/PicoPose · SAM-6D: https://github.com/JiehongLin/SAM-6D · Any6D: https://github.com/taeyeopl/Any6D · One2Any: https://github.com/lmy1001/One2Any · BundleSDF: https://github.com/NVlabs/BundleSDF
- Isaac ROS AprilTag: https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_apriltag · OpenCV ChArUco: https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html
- 6D rotation representation: https://arxiv.org/abs/1812.07035
