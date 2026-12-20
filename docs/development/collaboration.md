# Collaboration guide

How work moves through GitHub in Kinematics Lab, and how reviews and
contributor onboarding work. The [contributing guide](../../CONTRIBUTING.md)
gives the rules; this page explains the workflow around them.

## How work flows

```mermaid
flowchart LR
    idea[Idea or problem] --> disc{Scope agreed?}
    disc -- No --> discussion[Discussion]
    discussion --> disc
    disc -- Yes --> issue[Issue with acceptance criteria]
    issue --> board[Project board]
    board --> branch[Branch from main]
    branch --> pr[Draft pull request]
    pr --> ci[Checks]
    ci --> review[Review and hardware validation]
    review --> merge[Squash merge, issue closes]
    merge --> release[Milestone release]
```

Not every step applies every time. A typo fix needs no issue, a settled task
needs no discussion, and not every merge leads to a release.

## Discussions

Use [Discussions](https://github.com/WuZhuoran/kinematics-lab/discussions) for
conversations that aren't yet work items:

| Category | Use |
| --- | --- |
| Q&A | Questions about setup, hardware or the code |
| Ideas | Proposals whose scope isn't agreed yet |
| Show and tell | Milestone summaries and hardware results, linking the experiment issues |
| Announcements | Releases and phase gates (maintainers) |
| Polls | Choices that need contributor input |
| General | Everything else |

Pin a **Roadmap** discussion in Announcements that links to the
[project board](https://github.com/users/WuZhuoran/projects/1) and the
milestones, and update it at each phase gate.

## Issues and the project board

- **Epics** (`type:epic`) track a phase or milestone. Split them into
  sub-issues that each fit in one pull request.
- **Order** is recorded with **Blocked by** relationships, not in prose, so
  the board shows what can start.
- **Board fields:** Status (Backlog, Ready, In progress, In review, Done),
  Phase, Priority (P0–P4), Workstream, Sprint, Estimate (days), Start date and
  Target date. Priority and sprint are fields, not labels.
- **Milestones** match releases, as described in [RELEASING.md](../../RELEASING.md).

The `start-issue` and `triage` skills in [`.github/skills`](../../.github/skills)
give the exact steps.

## Branch protection

The `main` ruleset blocks force pushes and branch deletion, requires a pull
request and linear history, allows only squash merges and requires every
review thread to be resolved. Planned changes:

- Make the CI check required once `ci.yml` exists
  ([#17](https://github.com/WuZhuoran/kinematics-lab/issues/17)).
- Require one approving review once there is a second maintainer. Until then,
  the maintainer reviews their own diff in the pull request before merging.

## Reviews

Reviewers focus on what tools can't check:

- Does the change do what the issue asks, and nothing more?
- Are the contracts, units and frame identity preserved?
- Do the tests show the behaviour, and would they fail without the change?
- Is the validation claim accurate: x86, replay, Jetson or live camera?
- Are data, weights and secrets kept out?

Formatting and lint are left to `ruff`. Write review comments that are
specific and kind. Explain the reason, suggest a change with GitHub's
suggestion blocks where possible, and mark optional points as "nit:".
Authors reply to each thread and resolve it once addressed.

## Welcoming contributors

- Label approachable issues `good first issue` only when they include a
  **Where to start** note naming the files and the first step.
- Answer first-time contributors' questions in the issue or a Q&A discussion,
  and link the relevant docs instead of only replying in comments.
- Thank contributors in release notes.

## Documentation site

The documentation will be published to GitHub Pages with MkDocs once a docs
workflow exists. See the [documentation instructions](../../.github/instructions/docs.instructions.md).
