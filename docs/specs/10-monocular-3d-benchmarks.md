# 10 – Choosing a kinematics method: 2D, monocular 3D or triangulation

Status: Verified on replay on the Jetson Orin Nano Super, JetPack 7.2.2,
2026-12-25 ([#99](https://github.com/WuZhuoran/kinematics-lab/issues/99)).
No live camera was used. The datasets are described in
[08](08-public-datasets.md), the 2D and triangulation results in
[09](09-public-dataset-benchmarks.md) and the 3D candidates in
[07](07-3d-pose-options.md).

The pipeline measures hip and knee flexion. This page compares the ways we can
get those angles: from the image plane of one camera, from a monocular 3D
model on one camera, or by triangulating two or three cameras. Every method
was scored on the same frames against motion capture or IMU-fitted bodies.
It then recommends which method to use for each job.

## 1. Summary

- **InstantHMR is the best single-camera method.** From one view on MADS, its
  knee flexion is within 6.7° (median, `medium`) or 7.1°
  (`medium-commercial`) of motion capture once joint definitions are aligned,
  the same as triangulating RTMPose-m from two or three calibrated cameras
  (7.0–7.2°). On karate kata it beats triangulation, 8.6° against 11.9°.
  On 3DPW it halves the image-plane knee error, to 5.2–5.7°. It is also the fastest 3D
  candidate on the Orin Nano (2.9–4.6 ms per person, plus 8.7 ms on the CPU).
- **Triangulation is still the most accurate overall.** It has the lowest
  hip error (4.3° against 5.1°) and joint position error (72 mm PA-MPJPE
  against 79 mm), and only it is metric and independent of learned body
  priors. It remains the Phase 3 target.
- **2D-to-3D lifting does not solve the single-camera problem.** FMPose3D and
  MotionAGFormer-XS take only our 2D keypoints, so they inherit 2D errors and
  can't recover depth the image doesn't show. On MADS their knee errors are
  18.0° and 12.6°. On 584 motion-capture kicks, MotionAGFormer-XS softens the worst camera angles (front kicks seen from the front: 53° to 28°), but its error still grows from 5–13° side-on to 17–28° at 90°, while two cameras 60° apart stay at 2.7–3.5°.
- **Image-plane angles stay limited to front kicks filmed side-on.** Against
  3D on MADS, a single view's image-plane knee angle is off by 28.8° (median);
  spec 09 shows it is accurate only within about 15° of side-on.
- **RTMW3D-x is not worth its cost.** It is slower than InstantHMR and less
  accurate (9.4° knee, 124 mm), and its depth needs an assumed body size to be
  converted to metres.

**Recommendation** (decision requested in [#118](https://github.com/WuZhuoran/kinematics-lab/issues/118)):

| Job | Method |
| --- | --- |
| Single camera now (Nicla, one FLIR): 3D knee and hip angles | **InstantHMR `medium-commercial-fit1`** on the RTMPose detector's person box, stored as `monocular_estimate` |
| Single camera: 2D overlay, feet, repetition counting | RTMPose-m Halpe-26 (unchanged, spec 09) |
| Single camera: image-plane angles | Only for front kicks within about 15° of side-on (spec 09) |
| Two FLIR cameras (Phase 3): metric angles | Triangulate RTMPose-m from cameras 60–120° apart; keep InstantHMR per view as a fallback and a cross-check |
| Offline review and reference reconstructions | InstantHMR `medium-fit1` (research licence), or SAM 3D Body offline (spec 07) |
| Not recommended | FMPose3D, MotionAGFormer-XS, RTMW3D-x |

## 2. Setup

Jetson Orin Nano Super Developer Kit 8 GB, JetPack 7.2.2 (L4T R39.2.2),
TensorRT 11.4.1, `MAXN_SUPER`, run in the `kinlab:jetson` container through
`scripts/benchmarks/run-on-jetson.sh`, at commit `6b56de2`. These runs measure
accuracy, not speed; latency is in [07](07-3d-pose-options.md#2-measured-on-the-jetson).

| Method | What it gets | How it ran |
| --- | --- | --- |
| Image plane | RTMPose-m Halpe-26 keypoints with YOLOX-tiny | TensorRT engines from the model registry; the package's `compute_angles` |
| FMPose3D | The same keypoints, converted to H36M-17 with FMPose3D's own converter, undistorted | PyTorch on the GPU, 3 sampling steps with flip averaging, seed 0, as its `pose_3d` API |
| MotionAGFormer-XS | The same, with a centred 27-frame window | TensorRT engine of the ONNX export (spec 07), flip averaged; matches PyTorch within 0.2° of knee angle |
| InstantHMR `medium-commercial-fit1`, `medium-fit1` | The RTMPose detector's person box and the camera's focal length | TensorRT engine of the fit graph; MHR body model on the CPU; upstream `InstantHMR.predict` |
| RTMW3D-x | The same box and the camera intrinsics | TensorRT engine through rtmlib; image keypoints back-projected with the intrinsics, root depth fitted to typical adult limb lengths |
| Triangulation | The same RTMPose-m keypoints from two or three views, undistorted | Weighted DLT, keypoints below 0.3 dropped, as in spec 09 |

Upstream code: FMPose3D `cdf9159`, MotionAGFormer `4756fd1`, InstantHMR
`6b187ea`, rtmlib 0.0.16. Weights are the candidates of
[07 §5](07-3d-pose-options.md#5-models-on-the-jetson).

**Scores.** All methods give the same 12 joints (hips, knees, ankles,
shoulders, elbows, wrists).

- *Knee* and *hip* are the absolute errors of 3D knee flexion and of the 3D
  angle between trunk and thigh, per leg, in degrees. *Image plane* compares
  the 2D angle with the 3D angle.
- *Offsets removed* takes out each joint's mean offset over a category after a
  per-frame similarity alignment, because motion-capture joint centres, SMPL
  joints and image keypoints mark different points (spec 09 §3.2). The offset
  is fitted on the same frames, so these values are optimistic; compare
  methods with each other, not with an external number.
- *PA-MPJPE* is the mean joint error after a similarity alignment, in mm.
- Medians, with the 90th percentile in brackets.

## 3. Results

### 3.1 Martial arts and dance against motion capture (MADS)

All 30 sequences, every 5th frame with valid motion capture: 9,332 frames,
scored in each of the three 512 × 384 views at 15 FPS (27,996 single-view
frames). Lifters and image models run on one view at a time; triangulation
uses the same keypoints from two or three views.

All categories:

| Method | Views | Knee | Knee, offsets removed | Hip | Hip, offsets removed | PA-MPJPE |
| --- | --- | --- | --- | --- | --- | --- |
| Image plane (RTMPose-m) | 1 | 28.8° (49.8) | – | 11.6° (31.4) | – | – |
| FMPose3D | 1 | 20.8° (43.0) | 18.0° (38.1) | 13.0° (31.1) | 10.3° (28.0) | 110 mm (158) |
| MotionAGFormer-XS | 1 | 16.6° (34.1) | 12.6° (29.4) | 10.5° (24.1) | 8.9° (22.3) | 99 mm (132) |
| RTMW3D-x | 1 | 23.0° (39.3) | 9.4° (27.6) | 9.8° (26.5) | 7.5° (21.3) | 124 mm (203) |
| InstantHMR `medium-commercial-fit1` | 1 | 15.6° (27.4) | 7.1° (18.8) | 8.5° (18.8) | 5.7° (16.5) | 82 mm (113) |
| InstantHMR `medium-fit1` | 1 | **13.6°** (25.2) | **6.7°** (17.4) | 7.6° (18.0) | 5.1° (15.9) | 79 mm (100) |
| Triangulated, best pair (views 0 and 1) | 2 | 21.8° (30.1) | 7.0° (18.1) | 7.5° (16.8) | 4.9° (13.0) | 75 mm (92) |
| Triangulated | 3 | 21.3° (28.8) | 7.1° (17.7) | 7.5° (15.6) | **4.3°** (12.2) | **72 mm** (85) |

Knee flexion with offsets removed, by category:

| Method | Kata (karate) | Tai chi | Hip hop | Jazz | Sports |
| --- | --- | --- | --- | --- | --- |
| FMPose3D | 14.7° | 13.1° | 25.0° | 21.2° | 15.1° |
| MotionAGFormer-XS | 11.5° | 14.6° | 13.4° | 13.8° | 10.3° |
| RTMW3D-x | 13.7° | 11.6° | 7.6° | 9.2° | 7.4° |
| InstantHMR `medium-commercial-fit1` | 9.1° | 9.6° | 5.3° | 7.9° | 5.8° |
| InstantHMR `medium-fit1` | **8.6°** | 7.9° | 5.2° | **7.6°** | 5.9° |
| Triangulated, 3 views | 11.9° | **6.8°** | **4.9°** | 8.3° | **5.4°** |

- **One view of InstantHMR matches two or three triangulated views on the
  knee.** It is within 0.4° on all categories together and ahead on kata and
  jazz. Triangulation is better on the hip (4.3° against 5.1–5.7°) and on
  joint positions (72 mm against 79–82 mm).
- **On karate kata a model of the whole body beats triangulated keypoints.**
  The kata video is 15 FPS and blurs fast techniques; RTMPose's keypoints
  suffer, and triangulation carries their errors into 3D, while InstantHMR
  fits a body to the whole person. This is the closest public data to our
  kicks.
- **InstantHMR's raw errors are lower** (13.6° against 21.3° on the knee)
  because its joints sit closer to motion-capture joint centres than image
  keypoints do. For coaching, the offset-removed column is the fairer
  comparison, since a constant offset per athlete cancels in comparisons with
  a reference.
- **Lifters trail.** MotionAGFormer-XS beats FMPose3D, helped by its 27-frame
  window, but both are about twice InstantHMR's error. RTMW3D-x lies between
  them, and its 90th percentile is poor (27.6°).
- The three views of MADS are 109–132° apart, so every pair behaves almost the
  same; spec 09 §3.7 covers closer pairs.
- The commercial-use InstantHMR model is 0.4° behind the non-commercial one.

### 3.2 Everyday scenes with a moving camera (3DPW)

The 24 test sequences, every 10th frame: 3,548 people matched to an RTMPose
detection (the same frames as spec 09 §3.4), 7,096 knees and hips. 3DPW films
outdoors with a moving phone camera at 1080p; the reference is SMPL fitted
with body-worn IMUs, compared in the camera frame. There is one camera, so
there is no triangulation.

| Method | Knee | Knee, offsets removed | Hip | Hip, offsets removed | PA-MPJPE |
| --- | --- | --- | --- | --- | --- |
| Image plane (RTMPose-m) | 10.1° (31.9) | – | 7.6° (25.5) | – | – |
| FMPose3D | 10.1° (49.5) | 9.9° (46.4) | 7.4° (32.6) | 7.3° (31.3) | 80 mm (157) |
| MotionAGFormer-XS | 9.2° (51.5) | 9.0° (44.5) | 8.5° (25.9) | 8.5° (26.3) | 91 mm (140) |
| RTMW3D-x | 9.0° (34.5) | 9.4° (32.8) | 7.1° (20.5) | 6.8° (19.8) | 101 mm (176) |
| InstantHMR `medium-commercial-fit1` | 5.7° (19.6) | 6.2° (20.4) | 5.0° (13.0) | 4.8° (12.9) | 49 mm (89) |
| InstantHMR `medium-fit1` | **5.2°** (16.6) | **5.4°** (17.6) | **4.2°** (11.1) | **4.4°** (11.7) | **44 mm** (70) |

- **InstantHMR halves the image-plane error** and cuts its 90th percentile
  from 32° to 17–20°. Its PA-MPJPE on our 12 joints (44 and 49 mm) is close to
  the 39 and 48 mm its authors report on 3DPW, which checks our wrapper.
- **The lifters are no better than the image plane at the median and much
  worse in the tail** (44–50° at the 90th percentile): when the 2D keypoints
  are wrong or a limb is hidden, they produce a confident wrong pose.
- Everyday poses are mostly upright and seen from the front, so the image
  plane does better here than on MADS; spec 09 explains why.

### 3.3 Kicks: does lifting remove the view dependence?

No public dataset has kicks on video with a 3D reference, so this test uses
motion capture. Kyokushin kicks (every third file: 196 files, 584 kicks) are
projected into the virtual 1080p camera of spec 09 §3.5, from side-on (yaw
0°) to straight at the kick (yaw 90°), with 5 px of Gaussian noise on every
keypoint, about RTMPose-m's median error at 1080p. Inputs are sampled at
50 Hz, and every second frame inside the kick is scored (3,295–4,075 frames
per kick type). The image-based models can't run here, because there are no
images.

Knee flexion error, median, for the image plane, FMPose3D and
MotionAGFormer-XS on the same noisy points, and for two cameras 60° apart
(side-on and yaw 60°) triangulated with the same noise:

| Kick | Method | Yaw 0° | 30° | 45° | 60° | 90° | Two cameras, 60° apart |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Front (mae-geri) | Image plane | 3.4° | 4.8° | 9.3° | 18.0° | 53.0° | **2.7°** |
| | FMPose3D | 11.1° | 14.1° | 20.0° | 26.0° | 33.0° | |
| | MotionAGFormer-XS | 5.3° | 8.0° | 10.9° | 14.9° | 28.4° | |
| Roundhouse, high (jodan) | Image plane | 8.8° | 14.1° | 19.2° | 26.0° | 27.2° | **3.1°** |
| | FMPose3D | 17.5° | 18.8° | 21.7° | 26.7° | 33.8° | |
| | MotionAGFormer-XS | 7.9° | 9.9° | 12.6° | 16.1° | 21.6° | |
| Roundhouse, low (gedan) | Image plane | 9.6° | 13.1° | 17.0° | 21.2° | 26.7° | **3.1°** |
| | FMPose3D | 19.7° | 19.3° | 21.2° | 22.3° | 24.6° | |
| | MotionAGFormer-XS | 9.5° | 11.4° | 13.8° | 15.7° | 20.0° | |
| Spinning back | Image plane | 10.5° | 13.0° | 13.7° | 14.4° | 13.6° | **3.5°** |
| | FMPose3D | 18.1° | 18.0° | 19.1° | 19.8° | 21.4° | |
| | MotionAGFormer-XS | 13.0° | 13.8° | 14.2° | 14.7° | 17.2° | |

The hip behaves the same way: two cameras get 2.3–2.6°, MotionAGFormer-XS
3.5–7.5° side-on rising to 14–29° at 90°, and FMPose3D 9–24°.

- **Lifting softens the worst views but doesn't remove the view
  dependence.** MotionAGFormer-XS halves the image-plane error for front kicks
  seen from the front (53° to 28°) and cuts roundhouse errors by a fifth to a
  third at 45–60°, but its error still grows with the view angle, from 5–13° side-on
  to 17–28° at 90°. Depth that the image doesn't show can't be recovered from
  2D keypoints alone.
- **Two cameras remove it.** Two views 60° apart stay at 2.7–3.5° for every
  kick, as spec 09 §3.7 found.
- **FMPose3D is worse than the image plane** whenever the image plane is
  usable, and only helps straight at a front kick.
- These are joint centres plus noise, cleaner than real detections; on real
  video (§3.1, §3.2) the lifters do relatively worse, because detector errors
  aren't Gaussian.

## 4. What this means for the next steps

- **Add InstantHMR as a 3D backend** for single-camera sessions, with
  `medium-commercial-fit1` as the default. It needs the RTMPose detector's
  box, the camera's focal length (from calibration, or a default for the
  Nicla) and the MHR body model on the CPU. Its output is a
  `monocular_estimate`, and the registry needs the MHR-70 skeleton; that is a
  contract change for its own issue and decision record
  ([07 §6](07-3d-pose-options.md#6-next-steps)).
- **Keep triangulation as the Phase 3 method**
  ([#56](https://github.com/WuZhuoran/kinematics-lab/issues/56)), with
  cameras 60–120° apart (spec 09). Compare InstantHMR per view with the
  triangulated angles on our own recordings; if they agree, InstantHMR can
  fill in when one camera loses the athlete.
- **Drop the lifters and RTMW3D-x** from further work.
- **Confirm on Taekwondo.** None of these datasets has Taekwondo kicks on
  video with a 3D reference. The reference clip set
  ([#30](https://github.com/WuZhuoran/kinematics-lab/issues/30)) and a
  two-camera recording are the next checks.

**Not validated:** our cameras, lenses and athletes; live capture; Taekwondo
with a 3D reference; complete-pipeline speed with a 3D model; InstantHMR on
the Nicla's rolling shutter.

## 5. Reproduce

**Prerequisites:** the datasets from [08](08-public-datasets.md#2-fetch-the-datasets-again);
the registered weights and the 3D candidates of
[07 §5](07-3d-pose-options.md#5-models-on-the-jetson) under `~/kinlab/models`;
the upstream code checked out at the commits above under `~/kinlab/src`
(`FMPose3D`, `MotionAGFormer`, `InstantHMR`); the `kinlab:jetson` image.

```sh
R=scripts/benchmarks/run-on-jetson.sh
$R mono3d_mads  python mono3d_mads.py --step 5
$R mono3d_3dpw  python mono3d_3dpw.py --frame-step 10
$R mono3d_kicks python mono3d_kicks.py --file-step 3 --noise 5
```

**Expected result:** each run ends with a line such as
`exit 0, wall 4426 s, RAM peak 3759 MB, GPU load mean 42%, junction peak 66.3 C, VDD_IN mean 11.5 W`
and writes `<name>.json` to `~/kinlab/bench/public-datasets/`. The first run
builds TensorRT engines for the candidates under
`~/kinlab/models/engines/trt-<version>/candidates/` (about 5 minutes each).
Intermediate results are cached under `cache/`, so an interrupted run resumes;
delete the cache after changing a model. `--quick` (MADS), `--max-sequences`
(3DPW) and `--max-files` (kicks) make short runs.
