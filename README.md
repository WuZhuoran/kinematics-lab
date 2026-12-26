# Kinematics Lab

Kinematics Lab is a planned, local-first tool for studying human movement.
The goal is to let a Taekwondo student replay a kick or a dancer compare a
routine with an instructor's demonstration and see **what changed, and when**.

**Status: early development.** Start with the [engineering plan](docs/project-plan.md)
and the [delivery plan](docs/delivery-plan.md), which targets Phase 1 by April
2027 and Phase 2 by June 2027.
The replay pipeline runs on recorded clips, on a laptop and on the Jetson Orin
Nano with TensorRT. The Arduino Nicla Vision streams live frames to the Jetson
over USB; recording and analysing live sessions come next.

## The first demo: five front kicks

1. Stream video from an Arduino Nicla Vision to an NVIDIA Jetson Orin Nano.
2. Overlay a 2D skeleton, count five kicks and show hip and knee angles.
3. Replay the recording and inspect the measurements at the corresponding frames.

The first demo uses a pretrained pose model. Its angles describe the camera view,
not a calibrated 3D measurement.

## Try the replay pipeline

Status: Verified on replay on Windows x86-64 without a GPU
([#37](https://github.com/WuZhuoran/kinematics-lab/issues/37)). This does not
verify the Jetson or a camera.

The pipeline reads a video file, estimates 2D poses, picks the main subject,
computes image-plane hip and knee angles and replays them frame by frame. Keep
clips and results outside the repository, as the [data policy](DATA_POLICY.md)
requires. Download a model listed in [models](models/README.md) first.

```sh
uv sync --extra yolo
uv run kinlab analyze clip.mp4 --model yolo11n-pose-8.4.0 \
  --weights-dir ~/kinlab/models --data-root ~/kinlab
uv run kinlab render clip.mp4 --out ~/kinlab/clip-review.mp4 \
  --poses ~/kinlab/sessions/clip/derived/file-01/pose2d__yolo11n-pose-8.4.0@torch-cpu.parquet \
  --angles ~/kinlab/sessions/clip/derived/file-01/angles__yolo11n-pose-8.4.0@torch-cpu.parquet
```

`kinlab analyze` prints the share of valid frames per angle and writes Parquet
files and a run summary. `kinlab render` writes the clip with the skeleton and
an angle panel; `kinlab view` takes the same arguments without `--out` and
opens a window where space plays or pauses, `a` and `d` step one frame and `q`
quits.

### Count front kicks

Status: Verified on replay of motion-capture kicks
([#39](https://github.com/WuZhuoran/kinematics-lab/issues/39)). This does not
verify video of real kicks.

Film the kicks from the side. Then find them in the analysed clip,
or in a recorded session with `kinlab segment <session directory> --view side`:

```sh
D=~/kinlab/sessions/clip/derived/file-01; M=yolo11n-pose-8.4.0@torch-cpu
uv run kinlab segment --view side \
  --poses $D/pose2d__$M.parquet --angles $D/angles__$M.parquet
```

It prints the start, chamber, peak and end frame of each kick and writes
`repetitions__$M.json` next to the angles. Pass that file to `kinlab view` with
`--repetitions` to jump between key frames with `n` and `p`. If a frame is
wrong, correct it; the automatic value is kept:

```sh
uv run kinlab correct $D/repetitions__$M.json --rep 2 --start 118
```

To see what changed between two sessions, compare their repetitions files:

```sh
uv run kinlab compare before.json after.json --out ~/kinlab/curves.png
```

It prints the mean and spread of peak, range and duration for each session, and
draws the hip and knee curves of every kick on a 0–100 % time axis
([#40](https://github.com/WuZhuoran/kinematics-lab/issues/40)).

### Score against a reference video

Status: Verified on replay of motion-capture kicks
([#94](https://github.com/WuZhuoran/kinematics-lab/issues/94)). The score is
experimental: it has not been compared with instructor ratings.

Analyse a video of the right movement and your own attempt with the same model.
Film both from the same side. Run `kinlab segment` on each, then score the
attempt:

```sh
uv run kinlab score reference/repetitions__$M.json attempt/repetitions__$M.json
```

Each kick gets a movement accuracy score from 0 to 100 %, with a score for the
joint angles, key positions, phase timing and foot path. The values and frames
behind them go into `comparison__<run>.json` in the attempt's session. Up to three
hints per kick say what to change, for example `Chamber: bend the right knee 20°
more`, with the frame to look at. An instructor has not reviewed them yet. Use
`--reference-rep 2` to compare with another reference kick, and `--mirror` to
compare a left kick with a right one.

To see the differences, show a kick next to the reference:

```sh
uv run kinlab differences reference/repetitions__$M.json attempt/repetitions__$M.json \
  --rep 1 --ghost --reference-video reference.mp4 --attempt-video attempt.mp4
```

Both sides show the same point of the kick. `--ghost` draws the reference
skeleton over yours, joints outside the tolerance are circled, and the hints are
listed below. `n` and `p` jump between the differences, `a` and `d` step, `g`
toggles the ghost and `q` quits. Add `--out differences.mp4` to write a video
instead. Sessions made with `kinlab record` don't need the video options.

The score says how closely a kick matches that one reference. It is not a grade.

Use an RTMPose model for kicks. On a stored poomsae clip, RTMPose-s and RTMPose-m
both found the same five kicks, while YOLO11n lost the raised leg and found none.

## Run on the Jetson

Status: Verified on replay on the Jetson Orin Nano Super, JetPack 7.2.2,
2026-12-24 ([#76](https://github.com/WuZhuoran/kinematics-lab/pull/76),
[#77](https://github.com/WuZhuoran/kinematics-lab/pull/77)). No live camera yet.

On the Jetson the pipeline runs in a Docker image built from NVIDIA's PyTorch
container, with Python 3.12 and JetPack's TensorRT
([decision 0008](docs/decisions/0008-jetpack-7-python-3-12-container.md)). The
[Jetson guide](docs/development/jetson.md#run-kinematics-lab-in-docker) covers
setup; in short:

```sh
scripts/jetson/kinlab-docker.sh build
scripts/jetson/kinlab-docker.sh test
scripts/jetson/kinlab-docker.sh run kinlab analyze /data/clips/clip.mp4 \
  --model rtmpose-m-halpe26-4d3e73dd --detector yolox-tiny-humanart-6f3252f9 \
  --weights-dir /data/models --data-root /data --device cuda:0 --tensorrt
```

Throughput on a 1800-frame, 540×960 clip at 30 FPS, from decoding to angles,
with TensorRT engines built on the device:

| Model | MAXN SUPER, clocks locked | 25 W |
| --- | --- | --- |
| YOLO11n-pose (COCO-17, no feet) | 53.7 FPS | 33.8 FPS |
| RTMPose-s with YOLOX-tiny (Halpe-26, with feet) | 44.2 FPS | 35.6 FPS |
| RTMPose-m with YOLOX-tiny (Halpe-26, with feet) | 39.2 FPS | 31.5 FPS |

These are replay results: live capture, latency and long runs are measured in
later issues. Peak RAM stayed below 3.2 GB and the junction temperature below
59 °C.

## Stream from the Nicla Vision

Status: Verified on the Jetson Orin Nano Super, JetPack 7.2.2, with a Nicla
Vision on OpenMV firmware 4.3.3 over USB, 2026-12-24
([#26](https://github.com/WuZhuoran/kinematics-lab/issues/26)).

Install the stream script on the board, and stream for 10 seconds:

```sh
python3 scripts/nicla/install.py
scripts/jetson/kinlab-docker.sh run kinlab nicla --seconds 10
```

The command prints the frame rate, frame intervals and any dropped frames. At
640 × 480 the Nicla delivers about 18 FPS. The
[Nicla Vision guide](docs/development/nicla-vision.md) has the full steps and
troubleshooting.

## Record from a FLIR camera

Teledyne FLIR cameras on USB 3 are recorded one at a time, in monochrome. They need
FLIR's Spinnaker software, which you download yourself. After setting it up with the
[FLIR camera guide](docs/development/flir-cameras.md), check a camera with:

```sh
scripts/jetson/kinlab-docker.sh flir kinlab flir --seconds 10
```

## From poses to feedback

Status: These steps work for front kicks, with experimental tolerances and hints.
Instructor-approved rules follow in Phase 5.

A recording is judged against a reference, such as the instructor performing
the same technique with the same camera setup:

1. Segment each repetition into phases, such as chamber, extension and retraction.
2. Measure each repetition: peak height, timing, posture and joint angles.
3. Align it with the reference by normalizing time to 0–100 %, or with dynamic
   time warping as an experimental option.
4. Compare each measurement with a tolerance the instructor sets, and show the
   frame and value behind every finding.
5. Combine the metrics into a movement accuracy score from 0 to 100 %, shown
   next to the metrics it comes from.
6. Show both movements side by side, highlight the largest differences and
   suggest what to change.

The score says how closely a movement matches one reference from the same camera
view. It does not say how accurate the pose measurement is.

Tolerances and rules are checked against instructor ratings before they are
used for feedback.

## Roadmap

| Stage | What we want to prove |
| --- | --- |
| [Capture and replay](docs/project-plan.md#capture-and-replay) | Video and pose data stay aligned even when inference falls behind. |
| [Calibrated 3D](docs/project-plan.md#calibrated-3d) | Two synchronized FLIR cameras can measure movement against an independent reference. |
| [Practice feedback](docs/project-plan.md#practice-feedback) | Taekwondo and dance can share measurements while using different instructor-approved rules. |

## How to contribute now

Pick a check from the [hardware checklist](docs/project-plan.md#hardware-checklist)
or an issue on the [project board](https://github.com/users/WuZhuoran/projects/1).
Issues are grouped under one epic per phase and scheduled in two-week sprints;
the [delivery plan](docs/delivery-plan.md#how-the-plan-maps-to-github) explains
milestones, labels and board fields.
Ask questions in [Discussions](https://github.com/WuZhuoran/kinematics-lab/discussions).
The [contributing guide](CONTRIBUTING.md) explains the issue and pull request
workflow.

Video of real people, including minors, stays out of GitHub. Read the
[data policy](DATA_POLICY.md) before recording or sharing anything.

| Document | Purpose |
| --- | --- |
| [Engineering plan](docs/project-plan.md) | Phases, architecture and acceptance criteria |
| [Delivery plan](docs/delivery-plan.md) | Sprints, milestones, risks and how work is tracked on GitHub |
| [Specifications](docs/specs/README.md) | User and software requirements, architecture, test plan and research |
| [Decision records](docs/decisions/README.md) | Why key choices were made |
| [Hardware inventory](docs/hardware.md) | Equipment and versions verified so far |
| [Changelog](CHANGELOG.md) and [releasing](RELEASING.md) | What changed and how releases work |
| [Security policy](SECURITY.md) | Private reporting of vulnerabilities and data exposure |

## Citing

If you use Kinematics Lab in research or a report, cite it using
[CITATION.cff](CITATION.cff), or use **Cite this repository** on GitHub.

## License

[MIT](LICENSE)
