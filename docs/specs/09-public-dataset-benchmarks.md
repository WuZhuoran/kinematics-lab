# 09 – Benchmarks on public datasets

Status: Verified on replay on the Jetson Orin Nano Super, JetPack 7.2.2,
2026-12-24 ([#90](https://github.com/WuZhuoran/kinematics-lab/issues/90)).
No live camera was used. The datasets are described in
[08](08-public-datasets.md).

These benchmarks run the pipeline's models and geometry on public data. They
show how accurate the 2D models are, how far image-plane angles can be trusted,
how fast kicks are and what a second camera would gain. They don't measure our
cameras, our lighting or our athletes.

## 1. Summary

- **RTMPose-m is the most accurate 2D model.** On Halpe it scores 0.725 COCO
  AP on the body and puts 86 % of foot keypoints within 0.1 of the person's
  size. YOLO26s is the best YOLO model at 0.619 AP, without feet. The ranking
  holds on karate (MADS) and in poomsae, where RTMPose also gives a valid hip
  angle in 99 % of frames against about 80 % for YOLO.
- **Image-plane knee angles are only trustworthy for front kicks filmed
  side-on.** Over 1,755 Kyokushin kicks, a side-on camera gets the front-kick
  knee angle within 0.7° (median), but the error reaches 9° when the camera is
  45° off and 55° from the front. Roundhouse and spinning kicks are out of any
  single camera's plane: 8–9° median and 35–43° at the 90th percentile even
  from the best side. In real poomsae video, the front and side cameras
  disagree on the same knee by 10–11° (median) and 34–42° (90th percentile),
  depending on the model.
- **Kicks need a short exposure and more than 30 FPS.** Toe speed peaks at
  8–10.5 m/s (median). The extension from chamber to full kick lasts
  0.16–0.18 s, about 5 frames at 30 FPS. At 4 m and 1080p the toe moves
  23–31 px during a 1/120 s exposure and 3–4 px during 1/1000 s.
- **Two calibrated cameras 60–120° apart are the target for Phase 3.** With
  real detections (AIST++), a camera pair 60–120° apart triangulates the
  limbs to 24–25 mm of a nine-camera reference and the knee angle to 3°.
  Pairs closer than 30° are two to three times worse. In motion-capture
  simulations, two cameras 60–90° apart cut the roundhouse knee-angle error
  from 8–9° to 1.2–1.3° at 2 px of keypoint noise. On MADS, triangulating our
  keypoints gets the knee within 5–8° of motion capture once joint
  definitions are aligned, against 24–30° for the best single camera (kata:
  12° against 17°).

## 2. Setup

Jetson Orin Nano Super Developer Kit 8 GB, JetPack 7.2.2 (L4T R39.2.2),
TensorRT 11.4.1, `MAXN_SUPER` (clock locking not checked), developer-kit fan. Models
run in the `kinlab:jetson` container as TensorRT engines built on the device
from FP32 graphs (TF32 allowed), batch 1, with the manifests in
[models](../../models/README.md). RTMPose models use the YOLOX-tiny person
detector. Each benchmark ran alone on the board through
`scripts/benchmarks/run-on-jetson.sh`, which waits for other containers to
finish and logs `tegrastats`. Code: [PR #91](https://github.com/WuZhuoran/kinematics-lab/pull/91),
commit `265a398` (`3f5d881` for `mocap_kicks`).

| Run | Wall time | Peak RAM | Mean GPU load | Peak junction temperature | Mean board power |
| --- | --- | --- | --- | --- | --- |
| `halpe_2d` (6 models) | 22 min | 6.4 GB¹ | 39 % | 63.8 °C | 11.0 W |
| `mads` (4 models) | 43 min | 3.8 GB | 28 % | 61.2 °C | 10.1 W |
| `poomsae` (4 models) | 38 min | 3.2 GB | 40 % | 64.8 °C | 11.7 W |
| `threedpw` | 5 min | 2.9 GB | 37 % | 62.5 °C | 9.9 W |
| `aist_views` (CPU) | 10 min | 2.3 GB | 0 % | 57.3 °C | 7.5 W |
| `mocap_kicks` (CPU, 6 processes) | 2 min | 2.2 GB | 0 % | 58.4 °C | 10.9 W |
| `tkd_imu` (CPU) | 2 min | 1.9 GB | 0 % | 55.3 °C | 7.4 W |

¹ Includes building TensorRT engines for YOLO11s, YOLO26n and YOLO26s.
RAM is the whole board's, including the desktop.

## 3. Results

### 3.1 2D keypoints on Halpe-FullBody

All 5,000 validation images (COCO val2017) and their 11,004 annotated people.
*Body AP* is COCO keypoint AP on the 17 body keypoints, from `pycocotools`
with COCO's sigmas. *Feet* is the share of annotated toe and heel keypoints
within 0.05 or 0.1 of √(person area), for people matched to a prediction with
body OKS ≥ 0.5. Time is per image, from the image in memory to keypoints,
including the person detector for RTMPose.

| Model | Body AP | AP50 | AP75 | AR | Feet PCK@0.05 | Feet PCK@0.1 | Mean time | 90th pct. time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RTMPose-m Halpe-26 + YOLOX-tiny | **0.725** | 0.871 | 0.796 | 0.762 | 0.586 | **0.855** | 33.4 ms | 81.8 ms |
| RTMPose-s Halpe-26 + YOLOX-tiny | 0.671 | 0.862 | 0.746 | 0.711 | 0.506 | 0.812 | 27.9 ms | 64.9 ms |
| YOLO26s-pose | 0.619 | 0.839 | 0.684 | 0.683 | – | – | 18.8 ms | 21.3 ms |
| YOLO11s-pose | 0.578 | 0.829 | 0.648 | 0.655 | – | – | 18.5 ms | 21.2 ms |
| YOLO26n-pose | 0.544 | 0.792 | 0.597 | 0.618 | – | – | 12.4 ms | 15.0 ms |
| YOLO11n-pose | 0.483 | 0.774 | 0.518 | 0.567 | – | – | 14.5 ms | 15.7 ms |

RTMPose's time grows with the number of people, because it runs once per
detected person; the 90th percentile comes from crowded images. YOLO's time
is nearly constant. The median foot error of RTMPose-m is 3.8 px on these
640-pixel images.

### 3.2 Martial arts and dance against motion capture (MADS)

All 30 sequences (karate kata, tai chi, hip hop, jazz and sports; 6 each),
every 5th frame of three synchronized 512 × 384 views at 15 FPS: 4,666 frames
and 14,000 images per model. The ground truth is motion capture (15 joints,
mm), projected into each view with its calibration and lens distortion. The
three cameras are 109–132° apart. The subject is the detection that best
overlaps the projected ground truth, so subject selection isn't tested.

*2D error* compares 12 limb keypoints with the projected joints: median pixel
error and PCK@0.2 (within 0.2 of the projected torso length). *Triangulated*
uses our 2D keypoints from all three views (DLT, weighted by score, keypoints
below 0.3 dropped). Motion-capture joint centres and image keypoints mark
different points, so the table also gives each error after subtracting each
joint's mean offset over the category, as MADS's own evaluation code does.
That offset is fitted on the same frames, so those values are optimistic.

RTMPose-m results; the other three models follow the table.

| Category | Frames | 2D median error | 2D PCK@0.2 | MPJPE | MPJPE, offsets removed | 3D knee error | 3D knee error, offsets removed | Single-view knee error (best view) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kata (karate) | 700 | 8.0 px | 0.65 | 83 mm | 67 mm | 13.3° | 11.9° | 17.1° |
| Tai chi | 935 | 10.0 px | 0.77 | 105 mm | 54 mm | 16.7° | 6.8° | 24.3° |
| Hip hop | 1,090 | 8.0 px | 0.80 | 87 mm | 44 mm | 26.7° | 4.9° | 29.7° |
| Jazz | 936 | 6.6 px | 0.70 | 72 mm | 41 mm | 21.8° | 8.3° | 24.7° |
| Sports | 1,005 | 7.7 px | 0.83 | 81 mm | 43 mm | 22.9° | 5.4° | 26.6° |

Errors are medians over frames (MPJPE) or over knees (angles).

- **Model ranking holds on fast motion.** On kata, PCK@0.2 is 0.65 for
  RTMPose-m, 0.65 for RTMPose-s, 0.63 for YOLO26s and 0.49 for YOLO11n; the
  three-view knee error with offsets removed is 11.9°, 12.1°, 13.0° and 15.3°.
- **Three views beat one by three to six times** once the joint definitions
  are aligned: 5–8° against 24–30° for the best single view. Kata is the
  exception, at 12° against 17°. Any single pair of the three cameras is
  within 1° of all three, because they are all 109–132° apart.
- **Joint definitions dominate a raw comparison with motion capture.** The
  knee error falls from 17–27° to 5–8° when the constant offsets are removed.
  An accuracy check against motion capture or a marker rig needs the
  reference points defined the way our keypoints are.
- **Single views are poor even with perfect keypoints.** Projecting the
  ground truth itself gives a median image-plane knee error of 4–27° per view,
  depending on the camera; our keypoints add another 10–25°.
- Kata stays at about 12° after offset removal. Its 15 FPS video blurs fast
  techniques, and its motion-capture joints may be less well aligned with the
  video; we haven't separated the two.

### 3.3 Poomsae replay at 1080p (Mendeley)

All 16 videos through the same path as `kinlab analyze` (video decoding,
model, subject selection and angles): 8,664 front and 8,676 side frames per
model. *Valid* is the share of frames with a valid hip or knee angle (mean of
left and right). *MediaPipe agreement* is the share of the 12 shared keypoints
within 0.1 of torso length of the dataset's MediaPipe keypoints; MediaPipe is
another model, so this is agreement, not accuracy. *Front vs side* compares the
right knee's image-plane flexion from the two cameras at the same frame, for
the six forms whose two videos have the same length (Taegeuk 4 and 5 differ by
4 and 40 frames).

| Model | Throughput, front / side | Valid hip, front / side | Valid knee, front / side | MediaPipe agreement, front / side | Front vs side knee, median (90th pct.) |
| --- | --- | --- | --- | --- | --- |
| RTMPose-m + YOLOX-tiny | 23.1 / 33.4 FPS | 99.6 / 99.6 % | 98.6 / 99.1 % | 0.83 / 0.78 | 10.6° (40.3°) |
| RTMPose-s + YOLOX-tiny | 24.4 / 32.7 FPS | 99.3 / 99.4 % | 98.1 / 98.8 % | 0.83 / 0.77 | 10.5° (39.4°) |
| YOLO26s-pose | 33.2 / 33.3 FPS | 78.7 / 78.4 % | 92.8 / 99.6 % | 0.84 / 0.77 | 10.7° (41.9°) |
| YOLO11n-pose | 41.3 / 41.2 FPS | 82.5 / 79.9 % | 96.2 / 99.9 % | 0.65 / 0.60 | 10.1° (34.3°) |

- Throughput includes decoding 1080p H.264 on the CPU. RTMPose is slower on
  the front view, probably because it finds more people there and runs once
  per person; we haven't counted them. YOLO's speed doesn't depend on the view.
- YOLO models give a valid hip angle in only about 80 % of frames. The hip
  angle also needs the nose and both shoulders above the confidence threshold;
  we haven't checked which keypoint fails.
- No frame lost its subject with any model.

### 3.4 Everyday scenes with a moving camera (3DPW)

The 24 test sequences. *Geometry only* projects the ground-truth SMPL joints
into the image and compares their image-plane knee flexion with the 3D
flexion, for all 35,515 person-frames. *Model* uses RTMPose-m keypoints on
every 10th frame (3,548 people matched, 14 missed). Pixel errors are against
the projected SMPL joints on 1080p frames and include the difference between
SMPL joints and image keypoints.

| Measure | Median | 90th percentile |
| --- | --- | --- |
| Image-plane knee error, geometry only | 5.2° | 27.0° |
| Image-plane knee error, RTMPose-m keypoints | 10.1° | 31.9° |
| Pixel error: knees / ankles / elbows / wrists | 12 / 10 / 11 / 9 px | 30–33 / 34–35 / 30–36 / 40–43 px |

Half of everyday poses look much the same in the image as in 3D, but one in
ten is off by more than 27° from projection alone. Keypoint error then doubles
the median.

### 3.5 Single camera: how the view angle changes image-plane angles

Exact 3D joint centres from motion capture, projected into a virtual 1080p
camera 4 m from the pelvis at 1 m height (focal length 1400 px, about 69°
horizontal field of view), then measured with the package's
`compute_angles`. Yaw 0° looks at the kick from the side of the kicking leg,
perpendicular to the kick direction; 90° looks straight at the kick. Every
frame from foot lift to landing, sampled at 50 Hz. There is no keypoint error
here, only projection.

Image-plane knee-flexion error, median (90th percentile):

| Kick | Kicks | Yaw 0° | 15° | 30° | 45° | 60° | 90° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Front (Kyokushin mae-geri) | 447 | 0.7° (3.6°) | 1.0° (5.7°) | 3.2° (11.6°) | 8.9° (22.1°) | 19.0° (38.9°) | 54.5° (107.9°) |
| Front (CMU) | 51 | 0.9° (5.0°) | 0.8° (7.3°) | 2.4° (10.7°) | 6.7° (18.6°) | 14.7° (31.4°) | 42.5° (94.9°) |
| Roundhouse, high (jodan) | 447 | 7.8° (34.7°) | 9.8° (38.4°) | 14.0° (47.0°) | 19.2° (60.1°) | 25.5° (71.8°) | 27.8° (76.6°) |
| Roundhouse, low (gedan) | 444 | 8.5° (43.0°) | 9.5° (41.9°) | 12.4° (45.0°) | 16.8° (50.8°) | 21.4° (58.4°) | 26.8° (80.3°) |
| Spinning back (ushiro-mawashi) | 417 | 9.2° (42.0°) | 11.0° (47.6°) | 12.9° (53.5°) | 14.4° (58.2°) | 14.4° (56.8°) | 13.6° (53.7°) |

The hip angle behaves the same way: for front kicks the median error is 0.5°
side-on, 7.3° at 45° and 32° from the front. As a check of the geometry, the
3D knee flexion computed from the joint centres agrees with Vicon's own
Plug-in Gait knee angle to within 0.7–0.9° (median) for every kick type.

### 3.6 Kick timing and motion blur

Kyokushin kicks at 200–250 Hz. A kick lasts from the moment the ankle rises
5 cm above its standing height until it is back down; the extension runs from
the deepest knee chamber to the highest ankle position. Blur is the toe's
travel during one exposure at the median peak speed, for the virtual camera of
§3.5 (350 px per metre at 4 m).

| Kick | Kick duration | Extension | Peak toe speed, median (90th pct.) | Frames in extension at 30 / 60 / 120 FPS | Blur at 1/1000, 1/500, 1/250, 1/120 s |
| --- | --- | --- | --- | --- | --- |
| Front | 0.97 s | 0.18 s | 8.0 m/s (10.3) | 5.3 / 10.6 / 21.1 | 2.8, 5.6, 11.2, 23.3 px |
| Roundhouse, high | 1.05 s | 0.18 s | 9.7 m/s (13.1) | 5.5 / 11.0 / 22.1 | 3.4, 6.8, 13.5, 28.2 px |
| Roundhouse, low | 0.96 s | 0.16 s | 10.5 m/s (15.8) | 4.9 / 9.7 / 19.4 | 3.7, 7.4, 14.7, 30.6 px |
| Spinning back | 0.88 s | 0.16 s | 8.3 m/s (10.8) | 4.8 / 9.6 / 19.2 | 2.9, 5.8, 11.7, 24.3 px |

The Taekwondo IMU recordings (398 side and turning kicks) agree on timing:
the faster of the foot and shank sensors stays above half its peak speed for
0.20–0.24 s (median), with peak accelerations of 48–84 g. Their speeds, which
the dataset authors integrated from the accelerometers, read 10–19 m/s, above
the optical 8–10.5 m/s; integrating accelerometers drifts, so we take speeds
from Kyokushin. In many turning-kick files the foot sensor is almost flat, so
the shank sensor was used.

### 3.7 Two cameras

**Camera spacing with real detections (AIST++).** 141 dance sequences, every
10th frame (11,257 frames). For every pair of the nine cameras, the pair's own
2D detections are triangulated and compared with the reference built from all
nine. The reference uses the same detections, so this measures how much worse
two views are than nine, not absolute accuracy. Nine views reproduce the
reference to 10.6 mm (median), which checks our triangulation and camera
handling.

| Angle between the two cameras | Limb MPJPE, median (90th pct.) | Knee error, median (90th pct.) |
| --- | --- | --- |
| 0–30° | 63 mm (104) | 9.5° (26.7) |
| 30–60° | 32 mm (57) | 3.7° (10.0) |
| 60–90° | **24 mm (44)** | **3.0° (7.9)** |
| 90–120° | 25 mm (50) | 3.0° (8.1) |
| 120–180° | 42 mm (232) | 5.1° (20.3) |
| One camera, image-plane knee | – | 8.3° (33.8) |

Close cameras give poor depth. Nearly opposite cameras see mirror images, so
a few frames confuse left and right, which shows in the 90th percentile.

**Keypoint noise (motion-capture simulation).** The cameras of §3.5, with
Gaussian noise of standard deviation 2, 5 or 10 px added to each projected
coordinate (seed per trial). One camera sits side-on; the second is 30–90°
around towards the front of the kick. Knee-flexion error, median:

| Kick | Noise | One camera, side-on | Two cameras, 30° | 45° | 60° | 90° |
| --- | --- | --- | --- | --- | --- | --- |
| Front | 2 px | 1.7° | 1.2° | 1.1° | 1.1° | 1.1° |
| Front | 10 px | 6.4° | 6.6° | 5.8° | 5.6° | 5.3° |
| Roundhouse, high | 2 px | 8.1° | 1.9° | 1.5° | 1.3° | 1.2° |
| Roundhouse, high | 10 px | 11.5° | 9.2° | 7.3° | 6.5° | 5.8° |
| Spinning back | 2 px | 9.4° | 2.1° | 1.6° | 1.4° | 1.2° |
| Spinning back | 10 px | 12.9° | 10.1° | 7.9° | 6.7° | 6.1° |

For front kicks a side-on camera is nearly as good as two. For every other
kick a second camera removes the projection error, and what remains scales
with keypoint noise, so better 2D keypoints pay off directly in 3D.

### 3.8 Front-kick segmentation and movement accuracy scores

`front_kicks.py` runs the package's angles, smoothing, segmentation
(`front_kick-v0.1`, [#39](https://github.com/WuZhuoran/kinematics-lab/issues/39))
and scoring (`front_kick-v1`,
[#94](https://github.com/WuZhuoran/kinematics-lab/issues/94)) on the 147
Kyokushin front-kick recordings, projected into the side camera of §3.5. This run
was on x86, from joint centres extracted from the C3D files. It uses exact 3D
joints with simulated noise, not video.

Segmentation, against kicks found from the 3D ankle height. *Peak offset* is the
time between the straightest knee and the highest ankle, median (90th
percentile), so it isn't zero for a perfect result.

| Frame rate | Noise | Camera off side-on | Kicks found | Extra | Exact count | Peak offset |
| --- | --- | --- | --- | --- | --- | --- |
| 60 FPS | none | 0° | 440 of 447 | 1 | 140 of 147 | 33 ms (150) |
| 60 FPS | 8 px | 0° | 441 of 447 | 4 | 138 of 147 | 50 ms (150) |
| 30 FPS | 3 px | 0° | 437 of 447 | 0 | 139 of 147 | 33 ms (167) |
| 60 FPS | 3 px | 30° | 438 of 447 | 1 | 139 of 147 | 33 ms (150) |
| 60 FPS | 3 px | 45° | 433 of 447 | 0 | 137 of 147 | 33 ms (150) |

The missed kicks are mostly kicks at a shield that stop with a bent knee, and very
low kicks.

Movement accuracy score of the kicks in the air (73 recordings), against a clean
side-on reference:

| Attempt | Kicks scored | Median score | 10th percentile |
| --- | --- | --- | --- |
| The same kick | 222 | 100 % | 100 % |
| The same kick, 60 FPS, 8 px noise | 222 | 99 % | 95 % |
| The same kick, 30 FPS, 3 px noise | 221 | 100 % | 97 % |
| The same kick, 3 px noise, camera 15° off | 222 | 100 % | 99 % |
| The same kick, 3 px noise, camera 30° off | 222 | 99 % | 90 % |
| The same kick, 3 px noise, camera 45° off | 221 | 84 % | 66 % |
| The same athlete's later kicks | 149 | 96 % | 85 % |
| Other athletes' kicks | 12,978 | 70 % | 45 % |

The score hardly reacts to frame rate, noise or a camera up to 15° off, and it
separates one athlete's repetitions from other athletes' kicks. A camera 45° off
costs about as much as a real difference in technique, so the same view matters.
This doesn't show that a higher score means a better kick: that needs instructor
ratings (BM-06).

## 4. What this means for the next steps

- **2D model (BM-01, [#32](https://github.com/WuZhuoran/kinematics-lab/issues/32)).**
  Start from RTMPose-m with YOLOX-tiny: the best accuracy, the only feet, and
  valid hip angles in almost every poomsae frame, at 23–33 FPS on 1080p
  replay. RTMPose-s is the faster fallback, and YOLO26s the fastest model with
  acceptable accuracy if feet aren't needed. Confirm on annotated frames of our
  own kicks ([#30](https://github.com/WuZhuoran/kinematics-lab/issues/30)).
- **Single-camera use (Phase 1).** Report image-plane angles only for front
  kicks filmed within about 15° of side-on, and say so in the viewer. The
  framing check ([#49](https://github.com/WuZhuoran/kinematics-lab/issues/49))
  should also check the camera's angle to the kick direction. Roundhouse,
  side and spinning kicks need 3D.
- **Exposure and frame rate ([#53](https://github.com/WuZhuoran/kinematics-lab/issues/53)).**
  Plan for 1/500 s or shorter (about 6–7 px of blur at 4 m and 1080p) and
  60 FPS or more, which gives about 10 frames per extension; 120 FPS gives
  about 20 for phase timing. At 30 FPS, as on the Nicla, an extension spans
  only about 5 frames: enough to count kicks, not to time their phases.
- **Two FLIR cameras (Phase 3, [#56](https://github.com/WuZhuoran/kinematics-lab/issues/56)).**
  Place them 60–90° apart, for example one side-on and one in front of the
  athlete at an angle; avoid pairs closer than 30° or facing each other.
  When validating against a marker rig or motion capture, define the reference
  points as the model sees them: centimetre offsets between joint centres and
  keypoints move a nearly straight knee's angle by 10–20°.
- **Monocular 3D ([#79](https://github.com/WuZhuoran/kinematics-lab/issues/79)).**
  Done in [10](10-monocular-3d-benchmarks.md): on MADS single views, InstantHMR
  matches three-view triangulation on the knee angle, and 2D-to-3D lifting
  doesn't.

**Not validated:** our cameras, lenses and lighting; live capture; Taekwondo
with an independent 3D reference; monocular 3D models; Fit3D and HumanSC3D,
which need an approved account. All results are replay on public data.

## 5. Reproduce

**Prerequisites:** the datasets from [08](08-public-datasets.md#2-fetch-the-datasets-again),
the model weights in `~/kinlab/models`, and the `kinlab:jetson` image.

```sh
R=scripts/benchmarks/run-on-jetson.sh
$R halpe_2d    python halpe_2d.py
$R mads        python mads.py --step 5 --models rtmpose-m-halpe26-4d3e73dd \
  rtmpose-s-halpe26-7f134165 yolo11n-pose-8.4.0 yolo26s-pose-8.4.0
$R poomsae     python poomsae.py --models rtmpose-m-halpe26-4d3e73dd \
  rtmpose-s-halpe26-7f134165 yolo11n-pose-8.4.0 yolo26s-pose-8.4.0
$R threedpw    python threedpw.py --frame-step 10
$R aist_views  python aist_views.py --every 10 --frame-step 10
$R mocap_kicks python mocap_kicks.py
$R tkd_imu     python tkd_imu.py
$R front_kicks python front_kicks.py
```

**Expected result:** each run ends with a line such as
`exit 0, wall 2579 s, RAM peak 3842 MB, GPU load mean 28%, junction peak 61.2 C, VDD_IN mean 10.1 W`,
and writes `<name>.json`, `<name>.log`, `<name>.env.txt` and
`<name>.tegrastats.log` to `~/kinlab/bench/public-datasets/`. The wrapper waits
until no other container is running, so a soak test or another benchmark on
the board isn't disturbed. Every script has a quick mode for a first check
(`--max-images`, `--quick`, `--forms 1st`, `--max-files`, `--every 100`).
