# Kinematics Lab delivery plan

Version 0.1 · 2026-12-18 · Covers Phases 0–2, January to July 2027

This plan turns the [engineering plan](project-plan.md) into dated sprints,
milestones and GitHub issues. The goal is to **accept Phase 1 within about
three months** and **Phase 2 within six**. Dates are planning targets, not
measured results. The [specifications](specs/README.md) hold the detailed
requirements (`URS`, `SRS`) and test cases (`TC`) that issues trace to.

## Outcomes

| Checkpoint | Date | Outcome | Commitment |
| --- | --- | --- | --- |
| M0 | 2027-01-29 | Equipment verified; skeleton, CI and setup script ready | Must |
| M1a | 2027-03-26 | Replay five front kicks with skeleton and hip and knee angles | Must |
| **3 months: M1** | **2027-04-09** | **Phase 1 accepted:** one camera, one person, end to end | **Must** |
| M2a | 2027-06-04 | FLIR source, settings profiles, trigger and camera switching work | Target |
| **6 months: M2** | **2027-06-18** | **Phase 2 accepted:** one FLIR camera compared with Nicla | **Target** |
| M3r | 2027-07-02 | Buffer; single-camera ChArUco calibration spike | Stretch |

Phases 3–6 stay in the engineering plan. Phase 1–2 work must not block them:
keep multi-camera frame identity, calibration fields and the reserved 3D schema
from [architecture §5.6](specs/05-architecture.md#56-reserved-3d-observation-phase-3-not-populated-in-phases-12).

### Planned after Phase 1, not scheduled

These Phase 4 features are specified but have no sprint. They need one camera and
the Phase 1 comparison, not calibrated 3D, so they can start after M1. The dates
for Phases 0–2 don't change. Decide when to schedule them at the M1 gate.

| Feature | Waits for | Estimate |
| --- | --- | --- |
| Score a recorded movement against a reference video [#94](https://github.com/WuZhuoran/kinematics-lab/issues/94) | Recorder [#24](https://github.com/WuZhuoran/kinematics-lab/issues/24) and session comparison [#40](https://github.com/WuZhuoran/kinematics-lab/issues/40) | 4 ideal days |
| Show differences from the reference and how to improve [#95](https://github.com/WuZhuoran/kinematics-lab/issues/95) | Viewer [#37](https://github.com/WuZhuoran/kinematics-lab/issues/37), scoring [#94](https://github.com/WuZhuoran/kinematics-lab/issues/94) | 3 ideal days |

The estimates leave out the BM-06 study, which also needs an instructor to rate
clips.

## Assumptions

- **Capacity.** One developer with about 8 focused days per two-week sprint,
  plus part-time review, an instructor contact and a data steward. Estimates
  are in ideal days. With less capacity, apply the slip rule earlier.
- **Hardware on hand.** Jetson Orin Nano 8 GB, 500 GB SSD, Nicla Vision, two
  Teledyne FLIR cameras and two Edmund 50 mm lenses (#59-873). The 50 mm lenses
  are [too narrow for full-body capture](hardware.md#flir-lens-coverage) with any
  camera. No other lenses will be bought for now ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)), so the FLIR cameras
  are used for camera and driver work, and Nicla Vision for full-body clips.
- **Replay first.** Pose, angles and the viewer are built on recorded clips
  ([decision 0002](decisions/0002-replay-before-camera-drivers.md)). The
  developer's own clips, kept local, unblock work before others give consent.
- **Models.** RTMPose (rtmlib) and Ultralytics YOLO-pose are both full
  candidates; the BM-01 benchmark picks the default
  ([decision 0004](decisions/0004-allow-ultralytics-yolo-pose.md)).
- **Adults first.** Phases 0–2 need no recordings of minors.

## Schedule

Two-week sprints start on Mondays. Each sprint ends with a review on the
recorded clips and a project status update. Issue numbers link to the work
items; their order is enforced by blocked-by relationships.

| Sprint | Dates | Phase | Work | Exit check |
| --- | --- | --- | --- | --- |
| S0 | Dec 21 – Jan 01 | Plan | Delivery plan, specs, GitHub setup [#8](https://github.com/WuZhuoran/kinematics-lab/issues/8) | Plan merged |
| S1 | Jan 04 – Jan 15 | 0 | Jetson bring-up [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10), SSD [#11](https://github.com/WuZhuoran/kinematics-lab/issues/11), encoding [#12](https://github.com/WuZhuoran/kinematics-lab/issues/12), FLIR identification and lens coverage calculation [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), Python skeleton and CI [#17](https://github.com/WuZhuoran/kinematics-lab/issues/17), consent forms [#19](https://github.com/WuZhuoran/kinematics-lab/issues/19) | Inventory v0.1 |
| S2 | Jan 18 – Jan 29 | 0 | Nicla stream [#16](https://github.com/WuZhuoran/kinematics-lab/issues/16), PySpin on ARM64 [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14), lens coverage [#15](https://github.com/WuZhuoran/kinematics-lab/issues/15), setup script [#18](https://github.com/WuZhuoran/kinematics-lab/issues/18), Phase 0 report [#20](https://github.com/WuZhuoran/kinematics-lab/issues/20) | **M0** |
| S3 | Feb 01 – Feb 12 | 1 | Frame contract [#22](https://github.com/WuZhuoran/kinematics-lab/issues/22), replay [#23](https://github.com/WuZhuoran/kinematics-lab/issues/23), recorder [#24](https://github.com/WuZhuoran/kinematics-lab/issues/24), session manifest [#25](https://github.com/WuZhuoran/kinematics-lab/issues/25) | Replay round trip passes |
| S4 | Feb 15 – Feb 26 | 1 | Nicla source [#26](https://github.com/WuZhuoran/kinematics-lab/issues/26), pose interface [#27](https://github.com/WuZhuoran/kinematics-lab/issues/27), RTMPose [#28](https://github.com/WuZhuoran/kinematics-lab/issues/28), YOLO-pose [#29](https://github.com/WuZhuoran/kinematics-lab/issues/29), clip set starts [#30](https://github.com/WuZhuoran/kinematics-lab/issues/30) | First skeleton overlay |
| S5 | Mar 01 – Mar 12 | 1 | Inference queues [#31](https://github.com/WuZhuoran/kinematics-lab/issues/31), BM-01 [#32](https://github.com/WuZhuoran/kinematics-lab/issues/32), health metrics [#33](https://github.com/WuZhuoran/kinematics-lab/issues/33), annotations finish [#30](https://github.com/WuZhuoran/kinematics-lab/issues/30) | Default model chosen |
| S6 | Mar 15 – Mar 26 | 1 | Angles [#34](https://github.com/WuZhuoran/kinematics-lab/issues/34), Parquet store [#35](https://github.com/WuZhuoran/kinematics-lab/issues/35), consent enforcement [#36](https://github.com/WuZhuoran/kinematics-lab/issues/36), viewer [#37](https://github.com/WuZhuoran/kinematics-lab/issues/37), demo [#38](https://github.com/WuZhuoran/kinematics-lab/issues/38) | **M1a** |
| S7 | Mar 29 – Apr 09 | 1 | Segmentation [#39](https://github.com/WuZhuoran/kinematics-lab/issues/39), comparison [#40](https://github.com/WuZhuoran/kinematics-lab/issues/40), BM-02 [#41](https://github.com/WuZhuoran/kinematics-lab/issues/41), soak test [#42](https://github.com/WuZhuoran/kinematics-lab/issues/42), acceptance [#43](https://github.com/WuZhuoran/kinematics-lab/issues/43) | **M1** |
| S8 | Apr 12 – Apr 23 | 2 | Spinnaker source [#45](https://github.com/WuZhuoran/kinematics-lab/issues/45); absorbs Phase 1 overrun | FLIR frames in the pipeline |
| S9 | Apr 26 – May 07 | 2 | Settings profiles [#46](https://github.com/WuZhuoran/kinematics-lab/issues/46), trigger [#47](https://github.com/WuZhuoran/kinematics-lab/issues/47), sustained rate [#48](https://github.com/WuZhuoran/kinematics-lab/issues/48), framing check [#49](https://github.com/WuZhuoran/kinematics-lab/issues/49) | Sustained recording report |
| S10 | May 10 – May 21 | 2 | FLIR clip set [#51](https://github.com/WuZhuoran/kinematics-lab/issues/51), BM-03 [#52](https://github.com/WuZhuoran/kinematics-lab/issues/52), BM-04 [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53) | Comparison report |
| S11 | May 24 – Jun 04 | 2 | Camera-switch invariance [#50](https://github.com/WuZhuoran/kinematics-lab/issues/50), BM-05 [#54](https://github.com/WuZhuoran/kinematics-lab/issues/54), fixes | **M2a** |
| S12 | Jun 07 – Jun 18 | 2 | Phase 2 acceptance and Phase 3 readiness note [#55](https://github.com/WuZhuoran/kinematics-lab/issues/55) | **M2** |
| S13 | Jun 21 – Jul 02 | 3 | Buffer; ChArUco intrinsics spike [#57](https://github.com/WuZhuoran/kinematics-lab/issues/57) | **M3r** |

```mermaid
gantt
    title Kinematics Lab, Phases 0–2
    dateFormat YYYY-MM-DD
    axisFormat %b %d
    section Phase 0
    Equipment, skeleton and CI       :p0, 2027-01-04, 26d
    M0 Equipment verified            :milestone, 2027-01-29, 0d
    section Phase 1
    Contract, replay and recorder    :p1a, 2027-02-01, 12d
    Nicla, pose backends, clip set   :p1b, 2027-02-15, 26d
    Angles, store and viewer         :p1c, 2027-03-15, 12d
    M1a Front-kick demo              :milestone, 2027-03-26, 0d
    Segmentation, soak, acceptance   :p1d, 2027-03-29, 12d
    M1 Phase 1 accepted              :milestone, 2027-04-09, 0d
    section Phase 2
    Spinnaker source and profiles    :p2a, 2027-04-12, 26d
    FLIR clips and comparison        :p2b, 2027-05-10, 12d
    Invariance and thermal profile   :p2c, 2027-05-24, 12d
    M2a Feature complete             :milestone, 2027-06-04, 0d
    Acceptance and readiness note    :p2d, 2027-06-07, 12d
    M2 Phase 2 accepted              :milestone, 2027-06-18, 0d
    section Buffer
    Buffer and calibration spike     :b, 2027-06-21, 12d
```

### Changes from the draft schedule

The [draft project plan](specs/01-project-plan.md) is the starting point.
This plan changes it in four ways:

1. **Long-lead items start in S1.** The 50 mm lenses are ruled out by
   calculation, and no replacement is planned for now
   ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)). Consent forms also start in S1.
2. **Consent enforcement lands before the demo.** The M1a demo records a real
   person, so consent checks ([#36](https://github.com/WuZhuoran/kinematics-lab/issues/36)) move from Phase 1 acceptance to S6.
3. **Kick counting is part of M1, not M1a.** M1a shows replay with skeleton and
   angles; segmentation and comparison follow in S7.
4. **Framing check moves to Phase 2** as a stretch item, since it matters most
   when choosing FLIR lenses and placement.

## Critical path

These are the longest chains of estimated work through the blocked-by
relationships, by gate:

```text
M0   Jetson #10 → PySpin #14 → lens coverage #15 → Phase 0 report #20
M1   CI #17 → frame contract #22 → pose interface #27 → angles #34 → viewer #37
       → segmentation #39 → comparison #40 → Phase 1 acceptance #43   (16 days)
M2a  PySpin #14 → Spinnaker source #45 → camera-switch test #50
M2   recorder #24 → reference clips #30 → BM-01 #32 → BM-03 #52 → Phase 2 acceptance #55
```

Items that wait on someone or something outside the project are added to the
critical path: the lens order ([#13](https://github.com/WuZhuoran/kinematics-lab/issues/13)),
consent forms ([#19](https://github.com/WuZhuoran/kinematics-lab/issues/19)) and the
Nicla stream and source ([#16](https://github.com/WuZhuoran/kinematics-lab/issues/16),
[#26](https://github.com/WuZhuoran/kinematics-lab/issues/26)), which the reference
clips need. On the [project board](https://github.com/users/WuZhuoran/projects/1),
critical-path issues have priority **P0**; the remaining gate requirements are
**P1**. Blocked-by relationships show what each issue waits for.

## Gates and decisions

| When | Decision | Input |
| --- | --- | --- |
| Before S3 | Frame contract and clock design review | [#22](https://github.com/WuZhuoran/kinematics-lab/issues/22) |
| M0 (Jan 29) | Phase 1 go/no-go; PySpin fallback if needed; lens choice | [#20](https://github.com/WuZhuoran/kinematics-lab/issues/20) |
| End of S5 | Default pose model, recorded in `docs/decisions` | [#32](https://github.com/WuZhuoran/kinematics-lab/issues/32) |
| M1 (Apr 9) | Phase 1 accepted; Phase 2 committed or stretch | [#43](https://github.com/WuZhuoran/kinematics-lab/issues/43) |
| M1 (Apr 9) | When to schedule reference scoring and improvement hints | [#94](https://github.com/WuZhuoran/kinematics-lab/issues/94), [#95](https://github.com/WuZhuoran/kinematics-lab/issues/95) |
| Before S8 | Spinnaker adapter design review | [#45](https://github.com/WuZhuoran/kinematics-lab/issues/45) |
| M2 (Jun 18) | Phase 2 accepted; Phase 3 readiness | [#55](https://github.com/WuZhuoran/kinematics-lab/issues/55) |

**Slip rule.** If M1 slips by more than two weeks (past 2027-04-23), Phase 2
becomes a stretch goal: the Spinnaker source and sustained-rate test stay
committed, and the comparison and thermal studies move to M3r. S8 carries
about four planned days, so it absorbs up to one sprint of Phase 1 overrun
before the rule applies. S5 and S6 are the most heavily loaded sprints.

A gate passes when its acceptance criteria in the
[test plan §7](specs/06-test-plan.md#7-phase-acceptance-criteria) are met or
formally waived, and no `severity:1` issue is open.

## Risks

| ID | Risk | Response | Tracked in |
| --- | --- | --- | --- |
| R1 | 50 mm lenses can't frame a full body at a usable distance. Confirmed by [calculation](hardware.md#flir-lens-coverage): 0.5 m high at 4 m, 2.4 m needed | Accepted for now: no lens purchase ([#126](https://github.com/WuZhuoran/kinematics-lab/issues/126)). Spinnaker work continues with the 50 mm lenses. Full-body FLIR work ([#15](https://github.com/WuZhuoran/kinematics-lab/issues/15), [#51](https://github.com/WuZhuoran/kinematics-lab/issues/51), [#52](https://github.com/WuZhuoran/kinematics-lab/issues/52), [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53)) waits for a shorter lens; test plan criteria 0.7 (M0) and 2.6 (M2) need a waiver at their gates without one | [#13](https://github.com/WuZhuoran/kinematics-lab/issues/13), [#15](https://github.com/WuZhuoran/kinematics-lab/issues/15) |
| R2 | Nicla rolling shutter and Wi-Fi jitter distort fast kicks | Use Nicla for bring-up only; frame counters; FLIR in Phase 2 | [#16](https://github.com/WuZhuoran/kinematics-lab/issues/16), [#52](https://github.com/WuZhuoran/kinematics-lab/issues/52) |
| R3 | Software video encoding limits the recording rate | Raw or lossless capture, transcode after the session | [#12](https://github.com/WuZhuoran/kinematics-lab/issues/12), [#24](https://github.com/WuZhuoran/kinematics-lab/issues/24) |
| R4 | PySpin is incompatible with the chosen JetPack | Resolved: Spinnaker 4.4.0.246 works on JetPack 7.2.2; Aravis works as a fallback | [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14) |
| R5 | A later use conflicts with model licences | Accepted for Phases 0–2; licences kept in the model registry | [0004](decisions/0004-allow-ultralytics-yolo-pose.md) |
| R6 | Foot keypoints are poor during fast kicks | Halpe-26 feet; short exposure and higher frame rate; benchmark at kick peaks | [#32](https://github.com/WuZhuoran/kinematics-lab/issues/32), [#53](https://github.com/WuZhuoran/kinematics-lab/issues/53) |
| R7 | Consent delays data collection | Start in S1; developer and adult volunteers first | [#19](https://github.com/WuZhuoran/kinematics-lab/issues/19) |
| R8 | The Jetson throttles during long runs | Active cooling; log clocks and temperature | [#33](https://github.com/WuZhuoran/kinematics-lab/issues/33), [#54](https://github.com/WuZhuoran/kinematics-lab/issues/54) |
| R9 | One developer's capacity | S8 slack, S13 buffer and the slip rule | This plan |
| R10 | No Jetson GPU runtime or PySpin wheel for the project's Python | GPU runtime resolved by running Python 3.12 in NVIDIA's PyTorch container; PySpin 4.4.0.246 works with it | [#10](https://github.com/WuZhuoran/kinematics-lab/issues/10), [#14](https://github.com/WuZhuoran/kinematics-lab/issues/14), [#18](https://github.com/WuZhuoran/kinematics-lab/issues/18), [#74](https://github.com/WuZhuoran/kinematics-lab/issues/74), [0008](decisions/0008-jetpack-7-python-3-12-container.md) |
| R11 | Users read the movement accuracy score as a precise grade, or a different camera view lowers it | Require the same view; always show the metrics; keep it experimental until compared with instructor ratings (BM-06) | [#94](https://github.com/WuZhuoran/kinematics-lab/issues/94), [0010](decisions/0010-weighted-movement-accuracy-score.md) |

## How the plan maps to GitHub

### Milestones and releases

Each gate is a [milestone](https://github.com/WuZhuoran/kinematics-lab/milestones)
whose title ends with the release it produces. Release tags follow
[RELEASING.md](../RELEASING.md).

| Milestone | Due | Release tag |
| --- | --- | --- |
| M0: Equipment verified | 2027-01-29 | `v0.1.0` |
| M1a: Front-kick replay demo | 2027-03-26 | `v0.2.0` |
| M1: Phase 1 accepted | 2027-04-09 | `v0.3.0` |
| M2a: Phase 2 feature complete | 2027-06-04 | `v0.4.0-rc.1` |
| M2: Phase 2 accepted | 2027-06-18 | `v0.4.0` |
| M3r: Phase 3 readiness (buffer) | 2027-07-02 | None |

### Issue hierarchy and relationships

- **Epics** (`type:epic`) are one parent issue per phase: [#9](https://github.com/WuZhuoran/kinematics-lab/issues/9), [#21](https://github.com/WuZhuoran/kinematics-lab/issues/21), [#44](https://github.com/WuZhuoran/kinematics-lab/issues/44) and
  [#56](https://github.com/WuZhuoran/kinematics-lab/issues/56). Work items are their **sub-issues**, so each epic shows progress.
- **Blocked-by relationships** record real prerequisites only, not sprint order.
  An issue is *Ready* when nothing blocks it.
- **Pull requests** close their issue with `Closes #N`. Experiments close when
  results are recorded and the [hardware inventory](hardware.md) is updated.
- **Trace IDs** (`SRS-…`, `TC-…`, `BM-…`) appear in each issue and in the
  project's **Trace** field, so the board can be filtered by requirement.

### Labels

| Group | Labels | Use |
| --- | --- | --- |
| Type | `type:epic`, `type:feature`, `type:experiment`, `type:test`, `type:change`, `type:bug`, `type:docs`, `type:chore` | Exactly one per issue |
| Area | `area:capture`, `area:pose`, `area:motion`, `area:geometry`, `area:viewer`, `area:coaching`, `area:app`, `area:platform`, `area:data`, `area:repo` | Parts of the system touched |
| Phase | `phase:0` … `phase:6` | Engineering plan phase |
| Status | `status:needs-triage`, `status:blocked`, `status:needs-decision` | Waiting states not shown by the board |
| Severity | `severity:1`, `severity:2`, `severity:3` | Defects, per [test plan §11](specs/06-test-plan.md#11-entry--exit-criteria-and-defect-handling); `severity:1` blocks a gate |
| Evidence | `evidence:hardware`, `evidence:replay` | Whether results come from a live camera or replayed clips |
| Scope | `scope:stretch`, `breaking-change` | Can slip without blocking a gate; changes data formats or contracts |

Labels also sort [generated release notes](../.github/release.yml).

### Project fields and views

| Field | Values |
| --- | --- |
| Status | Backlog → Ready → In progress → In review → Done |
| Priority | P0 gate-critical, P1 must, P2 should, P3 could, P4 later |
| Phase | 0 Hardware … 6 Real-time, Repo |
| Sprint | Two-week iterations S0–S13 |
| Workstream | Platform & tooling, Capture & recording, Pose, Geometry & analysis, Viewer & comparison, Data & governance, Verification, Planning |
| Estimate (days) | Ideal days |
| Start date, Target date | Sprint dates, used by the roadmap |
| Trace | Requirement, test case and benchmark IDs |

Views: **Board** (by status), **Current sprint**, **Sprint plan** (by sprint),
**Roadmap** (by phase), **Epics**, **Milestones**, **Experiments** and
**Gate-critical** (P0).

### Cadence

- **Sprint planning (Monday):** move *Ready* issues into the sprint; keep work in
  progress to two issues.
- **Sprint review (second Friday):** demo on recorded clips, post a project
  status update (on track, at risk or off track), and re-check the critical path.
- **Gate review:** at M0, M1 and M2, using the test plan acceptance criteria.
- **Change control:** requirement changes update the specification version and
  the [traceability matrix](specs/06-test-plan.md#10-traceability-matrix-srs--urs--tc).

### Definition of done

- Acceptance criteria in the issue are checked.
- Code changes pass CI (ruff, mypy, pytest) and fill in the pull request's
  Changelog section.
- Experiments state exact hardware and software versions, label results
  `evidence:hardware` or `evidence:replay`, and update the hardware inventory.
- No recordings, participant data or model weights in Git, issues or releases.
