# 08 – Public datasets for verification

Status: Downloaded and checked on the Jetson Orin Nano Super, JetPack 7.2.2,
2026-12-24 ([#90](https://github.com/WuZhuoran/kinematics-lab/issues/90)).
Benchmark results are in [09](09-public-dataset-benchmarks.md).

Public datasets let us test the pipeline before the reference clip set
([#30](https://github.com/WuZhuoran/kinematics-lab/issues/30)) exists. They
don't replace it: none of them shows Taekwondo on our cameras with an
independent 3D reference. This page lists what is on the Jetson, how to fetch
it again and which dataset to use for each future check.

The datasets stay on the Jetson under `~/kinlab/datasets` (mounted at
`/data/datasets` in the container). Nothing here goes into Git, issues or pull
requests, as the [data policy](../../DATA_POLICY.md) requires; that includes
frames, crops and derived poses of the people in them.

## 1. What is on the Jetson

Sizes are measured on the Jetson in decimal gigabytes. *Download* is the
archives as fetched; *on disk* is the archives plus the extracted files. The
archives can be deleted after extraction to save about 43 GB.

| Dataset | Contents | Licence and access | Download | On disk |
| --- | --- | --- | --- | --- |
| [Taekwondo poomsae (Mendeley)](https://data.mendeley.com/datasets/bjy7vr4xkt/1) | Taegeuk 1–8, front and side views, 1920 × 1080 at 30 FPS, 16 videos (4.8 min per view). 12 MediaPipe keypoints per frame (no feet, no head) | CC BY 4.0 | 0.29 GB | 0.58 GB |
| [Taekwon-do kick IMU and force (Zenodo 10895669)](https://zenodo.org/records/10895669) | 9 ITF athletes; side and turning kicks from sport and traditional stances; foot, shank and thigh accelerometers at 2 kHz and force plates; 398 kicks cut to 0.4 s | CC BY 4.0 | 0.09 GB | 0.18 GB |
| [CMU Graphics Lab motion capture](http://mocap.cs.cmu.edu/) (BVH [mirror](https://github.com/una-dinosauria/cmu-mocap)) | 2,548 trials at 120 Hz; kicks in subjects 135 (front, mawashi and yoko geri), 144 (front kicks), 74, 86, 88 and 90 | Free to use, including in products; don't resell the data | 4.42 GB (git checkout) | 4.42 GB |
| [Kyokushin karate motion capture](https://doi.org/10.6084/m9.figshare.c.4981073) | 37 athletes from 9th kyu to 4th dan; 1,411 C3D files at 200 Hz with Plug-in Gait joint centres and joint angles; front, low and high roundhouse and spinning back kicks and a reverse punch, in the air, at a shield and against an opponent | CC0 | 10.0 GB | 25.0 GB |
| [Halpe-FullBody](https://github.com/Fang-Haoshu/Halpe-FullBody) | Validation: 5,000 COCO val2017 images, 11,004 people with 136 keypoints, including toes and heels. Training annotations only (HICO-DET training images not fetched) | Annotations published without a licence; COCO images under Flickr terms | 0.82 GB | 1.76 GB |
| [MADS](https://visal.cs.cityu.edu.hk/research/mads/) | Kata (karate), tai chi, hip hop, jazz and sports, 6 sequences each; 3 calibrated 512 × 384 views at 15 FPS, plus a stereo depth set; 15 motion-capture joints in mm | © City University of Hong Kong, for research; cite the paper | 25.2 GB | 50.6 GB |
| [AIST++](https://google.github.io/aistplusplus_dataset/) (annotations only) | 1,408 dance sequences, 10 genres; 9 calibrated 1080p cameras; 2D COCO-17 detections, 3D keypoints and SMPL motion at 60 FPS. Videos not fetched | Annotations CC BY 4.0; videos need the AIST Dance DB terms | 2.27 GB | 5.81 GB |
| [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) | 60 outdoor sequences from a moving phone camera; SMPL bodies fitted with IMUs; camera pose per frame | Non-commercial research | 4.89 GB | 10.33 GB |
| **Total** | | | **48 GB** | **99 GB** |

Not fetched:

- **Fit3D** (19.4 GB) and **HumanSC3D** (8.7 GB): four calibrated 50 FPS
  views with motion capture. Downloads need an account approved for an academic
  e-mail address. Once someone has an account, put the archives in
  `~/kinlab/datasets/fit3d/raw/` and `~/kinlab/datasets/humansc3d/raw/`.
- **TUAD-3D** ([Sensors 23(19):8049](https://doi.org/10.3390/s23198049)):
  the authors state that the data can't be provided. Contact them to ask.
- **AIST++ videos**: needed only to run our own 2D models on dance; fetch a
  subset with the official `downloader.py` after accepting the AIST terms.

## 2. Fetch the datasets again

**Prerequisites:** the Jetson host (not the container), about 100 GB free,
`wget`, `curl`, `zip` and `unzip`. Kyokushin also needs Playwright with
Chromium, because figshare blocks scripted downloads:

```sh
pipx install playwright
~/.local/share/pipx/venvs/playwright/bin/playwright install chromium
```

**Steps:**

```sh
scripts/datasets/fetch-public-datasets.sh                  # everything, about 1 hour
scripts/datasets/fetch-public-datasets.sh halpe tkd_imu    # or selected datasets
```

The names are `poomsae`, `tkd_imu`, `cmu`, `kyokushin`, `halpe`, `mads`,
`aist` and `3dpw`. Each run appends to
`~/kinlab/datasets/_logs/status.log` and writes a log per dataset.

**Expected result:** one `ok` line per dataset and a size summary such as
`25G  /home/<user>/kinlab/datasets/kyokushin-karate/`.

**Troubleshooting:**

| Symptom | Cause and fix |
| --- | --- |
| `wget` sits at 0 bytes | It stalls on an IPv6 route on this network; the script uses `wget -4`. |
| figshare returns HTTP 202 and no file | A bot challenge; the script downloads through headless Chromium (`figshare_download.py`). |
| "Too many users have viewed or downloaded this file recently" | Google Drive's quota for the Halpe annotations; the script falls back to a [Hugging Face copy](https://huggingface.co/datasets/ayh015/HICO-Det_Halpe_HAKE). |
| MADS folder returns 401 | The shared folder needs resource keys; the script lists it and fetches each part directly. |
| Mendeley returns an empty `Data.zip` | Download it from the dataset page in a browser and copy it to `~/kinlab/datasets/tkd-poomsae-mendeley/`; the script checks its SHA-256. |

## 3. Layout

```text
~/kinlab/datasets/
├── _logs/                     status.log and one log per dataset
├── tkd-poomsae-mendeley/Data/ video/Taegeuk_<n>/<view>/*.mp4, annotations/…/*.csv
├── tkd-kick-imu/extracted/    zenodo_<kick>_<stance>/…/participant_<n>_<kick>_<leg>_event_<k>.xlsx
├── cmu-mocap/data/<subject>/  <subject>_<trial>.bvh
├── kyokushin-karate/extracted/<athlete>/<date>-<athlete>-S0<technique>/…-E0<condition>-T0<trial>.c3d
├── halpe-fullbody/            annotations/halpe_{val,train}_v1.json, images/val2017/
├── mads/multiview/MADS/multi_view_data/<category>/  <category>_<seq>_C<view>.avi, _GT.mat, Calib_Cam<view>.mat
├── aistplusplus/annotations/  keypoints2d/, keypoints3d/, motions/, cameras/
└── 3dpw/                      imageFiles/<sequence>/, sequenceFiles/{train,validation,test}/
```

Kyokushin technique codes: S01 reverse punch (gyaku-zuki), S02 front kick
(mae-geri), S03 low roundhouse kick (mawashi-geri gedan), S04 high roundhouse
kick (jodan), S05 spinning back kick (ushiro-mawashi-geri). Conditions: E01
air, E02 shield, E03 attacker and E04 defender.

## 4. Which dataset for which check

Use the public data to choose settings and catch errors early, then confirm on
our own recordings. A result on these datasets is replay evidence about the
model or the geometry, not about our cameras or our athletes.

| Future check | Best dataset | Why | Then confirm with |
| --- | --- | --- | --- |
| 2D model choice and accuracy, including feet (BM-01, [#32](https://github.com/WuZhuoran/kinematics-lab/issues/32)) | **Halpe-FullBody val** | Human-labelled Halpe-26 keypoints with toes and heels, scored with COCO tools | ≥ 200 annotated frames of our clips, oversampling kick peaks ([#30](https://github.com/WuZhuoran/kinematics-lab/issues/30)) |
| 2D accuracy during fast martial-arts motion | **MADS Kata** | Karate projected from motion capture into calibrated views | Our kicks at the target frame rate and exposure |
| Frame rate, exposure and motion blur for kicks (BM-04, [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53)) | **Kyokushin**, then **Taekwondo IMU** | Measured toe speed and kick timing from 37 athletes; IMU foot and shank speeds of Taekwondo kicks | FLIR exposure sweep on real kicks |
| Where to put one camera and how far image-plane angles can be trusted (BM-02, [#41](https://github.com/WuZhuoran/kinematics-lab/issues/41); framing, [#15](https://github.com/WuZhuoran/kinematics-lab/issues/15), [#49](https://github.com/WuZhuoran/kinematics-lab/issues/49)) | **Kyokushin** and **CMU** projected into virtual cameras; **3DPW** for everyday scenes | Exact 3D angles, so the projection error can be separated from model error | Goniometer poses (CLIP-07) |
| Kick detection, repetition counting and phase boundaries ([#39](https://github.com/WuZhuoran/kinematics-lab/issues/39)) | **Kyokushin** | About three kicks per file with motion-capture start, peak and end; four kick types; air and shield | Instructor-marked boundaries on CLIP-04 |
| Comparing a session with a reference ([#40](https://github.com/WuZhuoran/kinematics-lab/issues/40)) | **Kyokushin** (beginners to 4th dan), **AIST++** for dance | Same technique by many athletes of known grade; same choreography by many dancers | Instructor demonstrations under `datasets/reference/` |
| Calibration, synchronization and triangulation (Phase 3, [#56](https://github.com/WuZhuoran/kinematics-lab/issues/56), [#57](https://github.com/WuZhuoran/kinematics-lab/issues/57)) | **MADS** (with independent motion capture), **AIST++** (camera spacing) | Real calibrated views; MADS measures metric error against motion capture | Our two FLIR cameras against a measured rig |
| Monocular 3D lifting and body-mesh candidates ([#79](https://github.com/WuZhuoran/kinematics-lab/issues/79)) | **MADS** (martial arts), **3DPW** (in the wild); Fit3D once accessible | 3D references from motion capture or IMUs | Triangulated FLIR recordings |
| Subject selection with other people in view (TC-I-008) | **3DPW**, **MADS Sports**, **Halpe** | Several people, moving camera and crowded images | CLIP-06 (bystander) |
| Replay throughput and long runs on 1080p Taekwondo | **Mendeley poomsae** | Real poomsae from two views at 1080p and 30 FPS | Nicla and FLIR soak runs ([#42](https://github.com/WuZhuoran/kinematics-lab/issues/42), [#48](https://github.com/WuZhuoran/kinematics-lab/issues/48)) |
| Dance module (Phase 5) | **AIST++**, **MADS Jazz and Hip hop** | Ten genres with music and nine views; dance with motion capture | Instructor reference routines |
| Kick force feedback (later) | **Taekwondo IMU** | Force plates together with leg accelerations | — |
| Synthetic inputs for unit tests (CLIP-08) | **CMU** | Free to use; project its joints to make 2D sequences with known angles at test time | — |

Keep these limits in mind:

- **No dataset combines Taekwondo video with a measured 3D reference.** The
  Mendeley videos have no 3D; the motion-capture sets have no video.
- **Some references are themselves estimates.** The Mendeley keypoints are
  MediaPipe output, AIST++ 3D was triangulated from detections, and 3DPW is a
  fitted body model. Use them for agreement and relative comparisons.
- **Joint definitions differ.** Motion-capture joint centres and SMPL joints
  are not the hip, knee and ankle keypoints a 2D model marks; expect a
  constant offset, largest at the hips.
