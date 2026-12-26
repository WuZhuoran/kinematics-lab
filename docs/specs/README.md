# Kinematics Lab specifications (v0.2, draft for review)

Reference specifications for a local motion-analysis engine that coaches
Taekwondo and dance on an NVIDIA Jetson Orin Nano. They cover **Phase 0
(equipment), Phase 1 (one camera, one person, 2D)** and **Phase 2 (one FLIR
camera)**, the committed scope for the first 3?6 months. Phases 3?6 appear only
as roadmap items and design constraints.

These documents are reference material. The [delivery plan](../delivery-plan.md)
is authoritative for schedule, milestones and GitHub tracking, and the
[engineering plan](../project-plan.md) for phase goals. Accepted decisions live
in [docs/decisions](../decisions/README.md).

| # | Document | Purpose |
|---|---|---|
| 01 | [Project plan (draft)](01-project-plan.md) | Original scope, schedule, roles and risks; superseded by the delivery plan |
| 02 | [Research summary](02-research-summary.md) | 2020?2026 landscape, shortlist, licences, corrections |
| 03 | [User requirements (URS)](03-urs.md) | What users need (`URS-xxx`) |
| 04 | [Software requirements (SRS)](04-srs.md) | What the software shall do (`SRS-xxx`), traced to URS |
| 05 | [Architecture and interfaces](05-architecture.md) | Modules, data contracts, interfaces, proposed ADRs |
| 06 | [Test and validation plan](06-test-plan.md) | Test levels, environments, test cases (`TC-xxx`), acceptance |
| 07 | [3D and 6D pose options](07-3d-pose-options.md) | Monocular 3D and 6D pose models, with latency measured on the Orin Nano |
| 08 | [Public datasets](08-public-datasets.md) | Public pose and motion-capture datasets on the Jetson, and which one to use for each check |
| 09 | [Public-dataset benchmarks](09-public-dataset-benchmarks.md) | 2D accuracy, image-plane angles, kick timing and triangulation measured on those datasets |
| 10 | [Choosing a kinematics method](10-monocular-3d-benchmarks.md) | Image-plane, monocular 3D and triangulated angles compared on the same data, and which to use |
| 11 | [FLIR camera source](11-flir-camera-source.md) | Proposed design for recording from the FLIR cameras ([#45](https://github.com/WuZhuoran/kinematics-lab/issues/45)) |

## Traceability chain

```text
URS-xxx  ???  SRS-xxx  ???  Architecture component / interface  ???  TC-xxx  ???  Test report evidence
```

Every SRS requirement lists its parent URS IDs and verification method. Every
test case lists the SRS IDs it verifies. The traceability matrix is in the
[test plan, ?10](06-test-plan.md#10-traceability-matrix-srs--urs--tc).
GitHub issues carry the same IDs in their **Trace** field so the board can be
filtered by requirement or test case.

## Conventions

- **Shall** = mandatory; **should** = recommended; **may** = optional.
- Priority: **M** (Must), **S** (Should), **C** (Could).
- Numeric targets marked **(provisional)** are engineering proposals to be
  confirmed after Phase 0 measurements.
- Dates are **proposed** planning dates, not delivery commitments.

## Differences from the repository documents

- [Decision 0007](../decisions/0007-host-monotonic-frame-contract.md) names
  the replay source `VideoFileSource`, as in
  [decision 0002](../decisions/0002-replay-before-camera-drivers.md); older
  drafts called it `FileReplaySource`.
- `ADR-001` ? `ADR-008` in the [architecture](05-architecture.md#10-architecture-decision-records-adrs)
  are proposals. When accepted, each becomes a numbered record in
  [docs/decisions](../decisions/README.md).
- The project supports Python 3.12 and newer and runs on JetPack 7.2 in
  NVIDIA's PyTorch container
  ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md),
  which replaces [decision 0006](../decisions/0006-use-python-3-14.md)).
  Mentions of JetPack 6.2 in the research summary describe the platform
  as it was surveyed.
- Ultralytics YOLO-pose is a full candidate model, not a benchmark-only
  baseline ([decision 0004](../decisions/0004-allow-ultralytics-yolo-pose.md)).

## Status

| Version | Date | Change |
|---|---|---|
| 0.1 | 2026-12-18 | Initial draft from engineering plan v0.1 and research review |
| 0.2 | 2026-12-18 | Added to the repository; YOLO-pose licence restriction lifted for Phases 0?2; schedule moved to the delivery plan; Python 3.14 |
| 0.3 | 2026-12-23 | Reference platform moved to JetPack 7.2 and Python 3.12 in NVIDIA's PyTorch container ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)); SRS-NFR-001, architecture §8 and test environments updated |
| 0.4 | 2026-12-24 | Proposed Phase 4 reference-video scoring and improvement hints added ([#93](https://github.com/WuZhuoran/kinematics-lab/issues/93)): URS-F06 and F07, SRS §2.9, architecture §5.7, TC-U-016 to 019, TC-I-014, TC-V-002 and BM-06; no change to Phases 0–2 |
