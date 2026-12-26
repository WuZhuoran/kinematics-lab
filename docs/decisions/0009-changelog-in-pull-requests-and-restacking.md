# 0009: Keep dependent pull requests free of merge conflicts

- Status: Proposed
- Date: 2026-12-24

## Context

Pull requests are squash-merged into `main`
([CONTRIBUTING.md](../../CONTRIBUTING.md)). When work is split into small
pull requests that depend on each other, each branch carries the commits of
the ones before it. After one is squash-merged, `main` holds the same change as
a new commit that Git doesn't recognize, so every remaining pull request shows
conflicts in each file it shares with the merged one. In the Phase 1 pipeline
series (#65 to #77) that happened after every merge. Most of the conflicts were
in `CHANGELOG.md`, which every pull request edited at the same place, and in
the README and specifications. Each one had to be rebased by hand
([#81](https://github.com/WuZhuoran/kinematics-lab/issues/81)).

## Decision

- **Changelog entries live in the pull request.** Pull requests don't edit
  `CHANGELOG.md`. Each lists its user-visible changes in a Changelog section
  of its description, one `- <Category>: <text>` bullet per change in the
  Keep a Changelog categories, or `None`. When a version is released,
  [`scripts/collect_changelog.py`](../../scripts/collect_changelog.py) reads
  the pull requests merged since the last tag with the GitHub CLI, groups
  their entries by category with a link to each pull request, and reports any
  pull request without a usable section. The release pull request writes the
  result into `CHANGELOG.md`, which stays the only changelog file.
- **Automatic restacking.** When a pull request is merged, the `restack.yml`
  workflow runs `scripts/restack.sh`. It finds open pull requests whose fork
  point with the merged pull request's head isn't on `main`, so they carry
  some of its commits, and rebases them onto `main` from that fork point. It
  uses `--update-refs`, so a whole stack moves at once, then pushes the stack
  with one atomic `--force-with-lease` push and gets CI running on the
  rebased branches. Rebased commits take their committer date from the
  author date, so two stacks that share commits still share them afterwards
  ([#120](https://github.com/WuZhuoran/kinematics-lab/issues/120)). If a rebase meets a real conflict, or the push is
  refused, it pushes nothing for that stack and comments on its pull requests
  with the cause and the command to run by hand
  ([#83](https://github.com/WuZhuoran/kinematics-lab/issues/83)).
- Dependent pull requests are still based on `main`, and state their
  dependency in the description.

## Consequences

- Pull requests don't touch any changelog file, so the most common conflict
  disappears and the branch holds only the change itself.
- After a merge, the remaining pull requests show only their own changes
  without anyone rebasing by hand. Genuine conflicts are still reported, as a
  comment on the pull request.
- The workflow rewrites pull request branches. Anyone with a local copy of
  such a branch must reset it to the remote after a restack.
- The pull request CI runs that the default workflow token's pushes start
  wait for a maintainer's approval, so the workflow approves them, and
  dispatches `ci.yml` if none appears. GitHub refuses that token's pushes
  that change a workflow file; a `RESTACK_TOKEN` secret with contents and
  workflows write permission lifts that limit, and its pushes start CI
  without approval.
- Updating a pull request branch on GitHub while a restack runs, for example
  with **Update branch**, makes the restack stop for that stack. Let the
  restack update dependent pull requests instead.
- Changelog entries are reviewed in the pull request description, not in the
  diff, and can still be corrected after merging. Collecting them needs the
  GitHub API; the entries are not in Git until the release pull request
  writes them to `CHANGELOG.md`.
- Releases have one extra step: running the collector and filling any gaps it
  reports.

## Alternatives considered

- **Changelog fragments** (one file per change in a `changelog.d/` directory,
  as with towncrier). Conflict-free and kept in Git, but every pull request
  adds a file and the directory has to be emptied at each release. It suits
  projects with many contributors; this one has few.
- **GitHub's generated release notes** from pull request titles and labels.
  No extra script, but titles such as `pose: Add TensorRT engines` are written
  for reviewers, not users, and one pull request can't give several entries.
- **A `merge=union` attribute on `CHANGELOG.md`.** It keeps both sides'
  lines without checking where they land, so entries can end up under the
  wrong heading, and it doesn't help with GitHub's mergeability check, which
  doesn't apply `.gitattributes` merge drivers.
