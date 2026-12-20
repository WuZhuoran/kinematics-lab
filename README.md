# Kinematics Lab

Kinematics Lab is a planned, local-first tool for studying human movement.
The goal is to let a Taekwondo student replay a kick or a dancer compare a
routine with an instructor's demonstration and see **what changed, and when**.

**Status: early development.** Start with the [engineering plan](docs/project-plan.md)
and the [delivery plan](docs/delivery-plan.md), which targets Phase 1 by April
2027 and Phase 2 by June 2027.
The replay pipeline runs on recorded clips; the cameras, Jetson and storage are
being verified.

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
