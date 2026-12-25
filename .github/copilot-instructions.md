# Kinematics Lab

The repository is in planning. [README](../README.md) describes the first demo;
the [engineering plan](../docs/project-plan.md) defines phases and acceptance
criteria, and the [delivery plan](../docs/delivery-plan.md) defines sprints,
milestones and issue conventions. Cite requirement and test IDs from
[docs/specs](../docs/specs/README.md) in issues and pull requests.
Keep proposed capabilities distinct from measurements made on hardware.
Do not scaffold the application as part of a planning or documentation change.

## Repository checks

Run `git diff --check` for unstaged edits and `git diff --cached --check` for
staged edits. When renaming plan headings, check the README's roadmap links.
For data exclusions, use `git check-ignore -v --no-index` with a representative
session path and verify that model manifests remain trackable. Validate
`CITATION.cff` edits with `cffconvert --validate`.

## Workflow

Follow [CONTRIBUTING.md](../CONTRIBUTING.md): link an issue, branch as
`<type>/<short-description>`, title pull requests `<area>: <summary>` and
squash-merge into `main`. Base every pull request on `main`; do not stack
branches. List user-visible changes in the Changelog section of the pull
request description, not in `CHANGELOG.md`; record
architectural decisions in
[docs/decisions](../docs/decisions/README.md) and follow
[RELEASING.md](../RELEASING.md) for versions. Release workflows are planned
but not yet added. Engineering principles and agent rules are in
[AGENTS.md](../AGENTS.md); path-specific conventions are in
[instructions](instructions) and procedures in [skills](skills).

## Planned architecture

- Build a single local Python application (`kinematics_lab`) on the Jetson.
  Implement `VideoFileSource` before Nicla Vision, then FLIR Spinnaker.
  All three use `CameraSource`; changing camera must not change pose code.
- A `FramePacket` feeds independent recording and inference queues. Preserve
  `camera_id`, `frame_id`, `timestamp_ns` and `timestamp_source` through replay.
  Live inference may drop stale frames; recording must not wait for inference.
  Join poses to original frames by identity, not inference order.
- Start with pretrained 2D pose on identical replay clips. The first demo
  counts five front kicks and replays hip and knee angles. Check frame alignment
  during a 10-minute recording with slowed inference.
- Share tracking, geometry and motion features between Taekwondo and dance.
  Separate movement and phase recognition from instructor-approved scoring.
  The later dashboard consumes session data and live metrics via FastAPI and
  WebSocket; it does not own capture or scoring.

## Measurement and data conventions

- Label image-plane angles and monocular depth separately from calibrated 3D.
  Only pass synchronized, triangulated measurements to 3D coaching with a
  calibration ID, reference frame, units, validity, confidence and reprojection
  error in pixels. Validate accuracy against an independent reference.
- Keep original video, annotations and derived pose data separate and local.
  School footage is reference material, not 3D ground truth. Confirm permissions
  for each use, including school and guardian consent for minors.
- Keep recordings, participant data and model weights out of Git and GitHub
  attachments. Track model manifests, versions, checksums and licenses instead.
