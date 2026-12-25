# Contributing to Kinematics Lab

Thank you for helping. Kinematics Lab is in early development: the current
milestone is [hardware verification](docs/project-plan.md#hardware-checklist),
and the `kinematics_lab` package is being built issue by issue. Hardware
experiments, plan reviews, code for open issues and documentation improvements
are the most useful contributions right now.

By participating you agree to follow the [code of conduct](CODE_OF_CONDUCT.md).

## Protect participant data first

The project works with video of real people, including minors. Read the
[data policy](DATA_POLICY.md) before recording or sharing anything. Never put
recordings, frames showing participants, names or model weights in commits,
issues, pull requests or discussions. Report accidental exposure privately as
described in the [security policy](SECURITY.md).

## Where to start

- **Questions and ideas:** start a thread in
  [Discussions](https://github.com/WuZhuoran/kinematics-lab/discussions).
- **Hardware or accuracy results:** open an issue with the
  [experiment template](.github/ISSUE_TEMPLATE/experiment.md).
- **Proposed changes and reproducible problems:** open an issue with the
  [change template](.github/ISSUE_TEMPLATE/change.md).
- **Planned implementation or verification work:** use the
  [feature or task form](.github/ISSUE_TEMPLATE/task.yml) and give the
  requirement or test case IDs from the [specifications](docs/specs/README.md).
- **Picking up work:** look for issues labeled `good first issue` or
  `help wanted` on the
  [project board](https://github.com/users/WuZhuoran/projects/1), and comment on
  the issue before starting so work isn't duplicated.

## Workflow

1. **Issue first.** Every pull request links an issue, except typo fixes.
   New issues are added to the project board and triaged with labels.
2. **Branch** from `main` using `<type>/<short-description>`, for example
   `docs/data-policy` or `exp/nicla-wifi-stream`. Types: `docs`, `feat`,
   `fix`, `exp`, `chore`, `release`.
3. **Commit** one logical change at a time. Write an imperative subject of at
   most 72 characters, and explain *why* in the body when it isn't obvious.
   For AI-assisted commits, review every line and keep the `Co-authored-by`
   trailer the tool adds.
4. **Open a pull request** using the template. Title it
   `<area>: <summary>`, such as `docs: Add the data policy`, and include
   `Closes #<issue>`. For code, use the branch type with an optional scope,
   such as `feat(capture): Add the Nicla Vision source`. Keep pull requests
   small enough to review in one sitting.
5. **Merge.** Pull requests are squash-merged into `main` after review, and the
   branch is deleted. The pull request title becomes the commit subject.

Avoid stacked pull requests. If one change truly depends on another, base both
on `main` and say in the second one's description that it depends on the
first; its branch then carries the first one's commits. When the first is
squash-merged, the [restack workflow](.github/workflows/restack.yml) rebases
every open pull request built on it onto `main` without those commits, and
gets CI running on them. Don't use **Update branch** on a pull request that
others build on; a merge from `main` there gets in the way of the restack. If
a rebase hits a real conflict, the workflow comments on the pull request with
the command to run by hand.

## Development guidance

The engineering principles in [AGENTS.md](AGENTS.md) apply to everyone, not
only coding agents. Conventions for Python, tests, docs, workflows and
hardware code are in [`.github/instructions`](.github/instructions), and
step-by-step procedures are in [`.github/skills`](.github/skills). The
[collaboration guide](docs/development/collaboration.md) explains the issue,
board, discussion and review workflow, and the
[Jetson development guide](docs/development/jetson.md) covers working on the
hardware.

## Set up the development environment

Install [uv](https://docs.astral.sh/uv/), then create the locked environment
with Python 3.14 and run the same checks as CI. CI also runs them on Python
3.12, the Jetson's version:

```sh
uv sync --locked
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest -m "not hardware"
```

The last command ends with `passed`. Tests marked `hardware` need a Jetson or a
camera and are skipped in CI.

## Before requesting review

- Run `git diff --check` and check that Markdown links and heading anchors
  resolve. CI runs ruff, mypy and pytest on every pull request.
- For changes users or contributors would notice, fill in the Changelog
  section of the pull request description. Don't edit
  [CHANGELOG.md](CHANGELOG.md); it is assembled from those sections at release
  time, so pull requests don't conflict on it.
- Record architectural or workflow decisions in
  [docs/decisions](docs/decisions/README.md).
- If you edit [CITATION.cff](CITATION.cff), validate it with
  `cffconvert --validate`.

## Reporting experiments

State exact hardware, firmware, JetPack, CUDA, TensorRT and SDK versions.
Say whether results come from a live camera or a replayed recording; replay
results do not verify hardware. Give measurements with units and test
duration. When an experiment verifies equipment, update the
[hardware inventory](docs/hardware.md) with a link to the issue.

For 3D results, name the calibration, reference frame and the independent
reference used. Reprojection error alone does not show metric accuracy.

## Labels

Each issue has one `type:*` label, one or more `area:*` labels and a `phase:*`
label. Priority and sprint are project fields, not labels. The
[delivery plan](docs/delivery-plan.md#how-the-plan-maps-to-github) describes
milestones, epics, sub-issues, blocked-by relationships and board fields.

| Label | Use |
| --- | --- |
| `type:epic`, `type:feature`, `type:experiment`, `type:test`, `type:change`, `type:bug`, `type:docs`, `type:chore` | What kind of work the issue is |
| `area:capture`, `area:pose`, `area:motion`, `area:geometry`, `area:viewer`, `area:coaching`, `area:app`, `area:platform`, `area:data`, `area:repo` | Which part of the system it touches |
| `phase:0` … `phase:6` | Engineering plan phase |
| `status:needs-triage`, `status:blocked`, `status:needs-decision` | Waiting states |
| `severity:1`, `severity:2`, `severity:3` | Defect severity; `severity:1` blocks a phase gate |
| `evidence:hardware`, `evidence:replay` | Whether results come from a live camera or replayed clips |
| `scope:stretch`, `breaking-change` | Can slip without blocking a gate; changes data formats or contracts |
| `good first issue`, `help wanted` | Open for contributors |

Releases are tracked with milestones; see [RELEASING.md](RELEASING.md).

## License

Contributions are licensed under the project's [MIT License](LICENSE).
