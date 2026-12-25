# Kinematics Lab

Kinematics Lab is a Python application for the NVIDIA Jetson Orin Nano that
records movement with cameras and analyses it. It is in early development:
the `kinematics_lab` package and CI exist, and features land issue by issue.
Use the [README](README.md) for the current scope,
the [engineering plan](docs/project-plan.md) for proposed work and the
[delivery plan](docs/delivery-plan.md) for sprints, milestones and issue
conventions. Requirements and test cases are in [docs/specs](docs/specs/README.md).
The current milestone is [hardware verification](docs/project-plan.md#hardware-checklist).

This file sets out the engineering principles and the rules for coding agents.
Project rules, such as checks, frame contracts, measurement conventions and data
restrictions, are in the [shared repository instructions](.github/copilot-instructions.md).
The [contributing guide](CONTRIBUTING.md) and [data policy](DATA_POLICY.md)
apply to agents as well as people.

## Engineering principles

1. **Issue first.** Start meaningful work from an issue with acceptance
   criteria, and finish it with a pull request that says `Closes #<issue>`.
   Discuss open questions and design ideas in
   [Discussions](https://github.com/WuZhuoran/kinematics-lab/discussions), and
   open an issue once the scope is agreed. Put choices that need the
   maintainer in a [Decision issue](docs/development/collaboration.md#decisions).
2. **Keep changes focused.** Do what the issue asks and nothing else: no
   unrelated refactoring, speculative features or drive-by formatting. Record
   technical debt as a `type:chore` issue instead of a `TODO` comment.
3. **Prefer simple code.** Write direct code with plain functions. Add an
   abstraction only when a second real use exists, and use the project's
   existing tools and dependencies before adding new ones.
4. **Validate at the boundary and trust the inside.** Check configuration,
   files, device I/O and network input once, where they enter. Inside the
   package, rely on types and contracts, and let unexpected errors surface.
5. **Treat hardware as part of the system.** Passing on a laptop or in CI does
   not show that code works on the Jetson or with a camera. Consider memory,
   heat, power and USB or network bandwidth.
6. **Measure before optimizing.** Pipeline issues state a budget for frame rate,
   latency or memory. Pull requests that claim a speed-up include before-and-after
   numbers and the setup used.
7. **Ship docs and tests with the behaviour.** Update both in the same pull
   request. Every fixed bug gets a regression test; there is no coverage target.
8. **Report validation honestly.** State what ran and where: unit tests, replay,
   Jetson or live camera. Name what was not validated.
9. **Make results reproducible.** Record the parameters, random seed, model
   manifest and clip ID with every experiment result.

## Git and pull requests

- Use one short-lived branch per issue. Rebase it onto `origin/main` before
  review; don't merge `main` into it.
- Open a draft pull request early and mark it ready when checks pass. Aim for
  fewer than 400 changed lines; split larger work into sub-issues.
- Never force-push `main` or rewrite history others have pulled. Never commit
  generated files such as TensorRT engines, build output or caches.
- Label changes to session formats or the `CameraSource` and `FramePacket`
  contracts `breaking-change`, and record them in a
  [decision record](docs/decisions/README.md).

## How agents work

- **Before coding,** read the issue, its linked issues and the relevant plan
  sections. If the change touches more than three files or a contract, post a
  short plan on the issue first.
- **Autonomy:** you may pick up an issue, implement it, test it and open a pull
  request without asking. Ask instead of guessing when hardware behaviour, data
  permissions, a metric definition or a contract change is unclear. Ask
  through a Decision issue with the `request-decision` skill, giving the
  options, trade-offs, resources and your recommendation, and link the work it
  blocks. If the session can't continue without the answer, ask in the chat
  too.
- **Ask first** before adding a dependency or workflow, or changing a
  contract, unless the issue asks for it.
- **Keep data and secrets out.** Never commit recordings, participant data,
  model weights, engines or credentials. Read secrets such as Wi-Fi or stream
  credentials from environment variables or GitHub secrets, never from tracked
  config. Check `git status` and the staged diff before every commit.
- **Check from small to large.** Run the narrowest check first, such as one
  test file or `ruff check` on a module, then the wider suite.
- **Never claim validation you didn't run.** Pull requests list what was
  tested and end the verification section with `Not validated on: …`.

## Detailed guidance

| Topic | Where |
| --- | --- |
| Python, tests, docs, workflows and hardware code | [`.github/instructions`](.github/instructions) (applied by path) |
| Step-by-step procedures | [`.github/skills`](.github/skills): `start-issue`, `open-pr`, `request-decision`, `jetson-validation`, `add-model`, `add-dependency`, `write-adr`, `cut-release`, `triage` |
| Issues, board, Discussions and reviews | [Collaboration guide](docs/development/collaboration.md) |
| Jetson power, long runs and hardware CI | [Jetson development guide](docs/development/jetson.md) |
| Hardware and accuracy results | [Experiment template](.github/ISSUE_TEMPLATE/experiment.md) |
| Choices that need the maintainer | [Decision form](.github/ISSUE_TEMPLATE/decision.yml) |
| Proposals and reproducible problems | [Change template](.github/ISSUE_TEMPLATE/change.md) |
