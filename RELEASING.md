# Releasing

Kinematics Lab has not published a release yet. This document defines how
releases will work so the first one follows the same process as later ones.
Release automation is planned; until then, the maintainer follows these steps
manually.

## Versioning

- Use [Semantic Versioning](https://semver.org/) with `v`-prefixed tags, such
  as `v0.1.0`.
- While the version is `0.x`, a minor version may include breaking changes.
  Patch versions contain fixes only. Releases stay at `0.x` until the
  `CameraSource` and `FramePacket` contracts and the session format are stable.
- Treat changes to the session data format (manifest, pose Parquet schemas)
  and to the `CameraSource` or `FramePacket` contracts as breaking. Describe
  how to migrate existing recordings.
- Pre-releases use suffixes such as `v0.1.0-rc.1`.
- Each release has a GitHub milestone whose title ends with the version, such
  as `M1: Phase 1 accepted (v0.3.0)`. The milestone defines its scope. The
  [delivery plan](docs/delivery-plan.md#milestones-and-releases) maps phase
  gates to versions.
- Generated release notes group pull requests by label, as configured in
  [.github/release.yml](.github/release.yml).

## What every release states

Release notes distinguish:

- **Verified on hardware:** measured results with the exact hardware, JetPack,
  CUDA, TensorRT, Spinnaker and firmware versions, linked to experiment issues.
- **Verified on replay:** results from recorded clips only.
- **Proposed or untested:** features that exist but have not been validated.

Also list the model manifests and checksums used. Never attach recordings,
participant data or model weights to a release.

## Steps

1. Close or move the remaining issues in the release milestone.
2. On a `release/vX.Y.Z` branch:
   - Collect the changelog with
     `python scripts/collect_changelog.py`, which prints the Changelog
     sections of the pull requests merged since the last tag, grouped by
     category, and lists any pull request without one on stderr. Write the
     missing entries by hand. For the first release, pass
     `--since fddcd87`: entries from earlier pull requests are already under
     `Unreleased`.
   - Move the `Unreleased` entries in [CHANGELOG.md](CHANGELOG.md) and the
     collected ones under a new `vX.Y.Z` heading with the release date, add a
     compare link and leave an empty `Unreleased` section.
   - Update `version` and `date-released` in [CITATION.cff](CITATION.cff).
   - Update the [hardware inventory](docs/hardware.md) with what this release
     was tested on, including a row under
     [Compatibility by release](docs/hardware.md#compatibility-by-release).
3. Open a pull request titled `release: vX.Y.Z`, then squash-merge it.
4. Tag the merge commit on `main` and push the tag:

   ```sh
   git switch main
   git pull --ff-only
   git tag -a vX.Y.Z -m "Kinematics Lab vX.Y.Z"
   git push origin vX.Y.Z
   ```

5. Create the GitHub release from the changelog section:

   ```sh
   gh release create vX.Y.Z --title "vX.Y.Z" --notes-file <notes.md> --verify-tag
   ```

   Add `--prerelease` for release candidates. `--generate-notes` drafts the
   label-grouped pull request list to merge into the changelog notes.
6. Close the milestone and announce the release in GitHub Discussions.
