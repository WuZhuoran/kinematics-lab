# Changelog

All notable changes to Kinematics Lab are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). No version has been
released yet; see [RELEASING.md](RELEASING.md).

Pull requests don't edit this file. Each one lists its user-visible changes in
the Changelog section of its description, and
[`scripts/collect_changelog.py`](scripts/collect_changelog.py) gathers them
here when a version is released.

## [Unreleased]

### Added

- Project README and staged engineering plan.
- Issue and pull request templates, Copilot and agent guidance.
- Data policy, dataset layout and model manifest format.
- Contribution guide, code of conduct, security policy and maintainers list.
- Release process, citation metadata, decision records and hardware inventory.
- Development guidance: engineering principles for people and coding agents,
  path-specific instructions for Python, tests, docs, workflows and
  hardware code, agent skills, and collaboration and Jetson guides.
- Decision to use Python 3.14 as the main Python version.
- Delivery plan for Phases 0–2 with sprints, milestones, risks and GitHub
  tracking conventions.
- Reference specifications: user and software requirements, architecture,
  test and validation plan, and research summary.
- Decision records allowing Ultralytics YOLO-pose as a candidate model and
  describing how delivery is tracked on GitHub.
- Feature or task issue form and label-based release note categories.
- `kinematics_lab` package skeleton with the `kinlab` command, a `uv` lockfile
  for Python 3.14, and a CI workflow that runs ruff, mypy and pytest.
- `FramePacket` and `CameraSource` frame contract with frame-ID gap detection
  and a reusable conformance test suite, and a decision record for host
  monotonic timestamps.
- `VideoFileSource` replays video files through the capture path with
  optional real-time pacing; `kinlab replay` summarises a file's frames.
- `PoseEstimator`, `PoseFrame` and `PersonPose` contract, named `coco17` and
  `halpe26` skeletons, and a model registry that validates manifests and
  checks weights against their SHA-256.
- Ultralytics YOLO-pose backend (optional `yolo` extra) with manifests for
  YOLO11 and YOLO26 n and s pose models.
- RTMPose backend via `rtmlib` (optional `rtmpose` extra) with Halpe-26 foot
  keypoints and YOLOX person detectors, and `kinlab overlay` to draw skeletons
  on a video.
- Image-plane hip and knee flexion (`angles-v0.1`) with validity flags and
  reason codes, One-Euro smoothing that keeps raw values, and a reserved 3D
  joint record.
- Offline analysis that runs every frame through pose estimation, main-subject
  selection and angles, marks inference errors `pose_failed` and continues;
  `kinlab analyze` prints a per-angle summary.
- Parquet storage of 2D poses and raw and smoothed angles keyed by frame
  identity, with a schema version, CSV export and a reserved 3D joint schema;
  `kinlab analyze --data-root` writes them with a run summary. Smoothed hip
  flexion is unwrapped, so it stays continuous through ±180°.

[Unreleased]: https://github.com/WuZhuoran/kinematics-lab/commits/main
