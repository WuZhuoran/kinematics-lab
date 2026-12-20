---
applyTo: ".github/workflows/**,.github/dependabot.yml"
description: Conventions for GitHub Actions workflows and Dependabot.
---

# GitHub Actions

No workflows exist yet. Add them through issues such as
[#17](https://github.com/WuZhuoran/kinematics-lab/issues/17), and keep the set
small and readable.

## Planned workflows

| File | Trigger | Does |
| --- | --- | --- |
| `ci.yml` | Pull requests and pushes to `main` | `uv sync --locked`, `ruff format --check`, `ruff check`, `mypy`, `pytest -m "not hardware"` on `ubuntu-latest` with Python 3.10 |
| `docs.yml` | Pull requests touching docs; pushes to `main` | `mkdocs build --strict`, `lychee` and `codespell`; deploys to GitHub Pages from `main` |
| `pr-lint.yml` | Pull request opened, edited or synchronized | Checks the `<area>: <summary>` title and that the body links an issue |
| `codeql.yml` | Pull requests, `main` and weekly | CodeQL for Python and Actions |
| `dependency-review.yml` | Pull requests | Fails on new vulnerable dependencies or incompatible licenses |
| `release.yml` | `v*` tags | Builds the package, creates the release from the changelog and attaches an SBOM |
| `hardware.yml` | `workflow_dispatch` only | Hardware tests on a self-hosted Jetson runner; see the [Jetson development guide](../../docs/development/jetson.md#hardware-ci) |

Make `ci.yml` a required check in the `main` ruleset.

## Rules

- Pin every third-party action to a full commit SHA with the version in a
  comment, for example `uses: actions/checkout@<sha> # v4.2.2`.
- Set `permissions: contents: read` at the top level, and grant more only to
  the job that needs it.
- Add a `concurrency` group that cancels earlier runs for the same pull
  request, and set `timeout-minutes` on every job.
- Name every step. Move scripts longer than about ten lines into `scripts/`,
  where they can be run locally.
- Never print secrets or run self-hosted jobs for pull requests from forks.
- Release artifacts never include recordings, participant data or model
  weights.

## Dependabot

Check the `uv` and `github-actions` ecosystems weekly, and group updates into
one pull request per ecosystem.
