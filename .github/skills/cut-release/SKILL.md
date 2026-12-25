---
name: cut-release
description: Prepare and publish a Kinematics Lab release following RELEASING.md, including the verified-hardware list. Use when a milestone is complete and ready to tag.
---

# Cut a release

[RELEASING.md](../../../RELEASING.md) is the authoritative procedure. This
skill adds the checks to make along the way.

1. **Check the milestone.**

   ```sh
   gh issue list -R WuZhuoran/kinematics-lab --milestone "<milestone>" --state open
   ```

   Close or move every open issue. Releases stay at `0.x` until the
   `CameraSource`, `FramePacket` and session formats are stable.

2. **Create `release/vX.Y.Z` from `origin/main`,** collect the pull requests'
   Changelog sections with `python scripts/collect_changelog.py` into
   [CHANGELOG.md](../../../CHANGELOG.md), writing entries by hand for any
   pull request it reports, and update
   [CITATION.cff](../../../CITATION.cff) and the
   [hardware inventory](../../../docs/hardware.md) as RELEASING.md
   describes. Validate the citation with `cffconvert --validate`.

3. **Write the release notes from the changelog section** in three groups:
   - **Verified on hardware:** each result, with its hardware and versions and
     a link to its `evidence:hardware` issue
   - **Verified on replay:** results with `evidence:replay` only
   - **Proposed or untested:** everything else that shipped

   List the model manifests and checksums used, and list the breaking changes
   with migration steps.

4. **Open the pull request** `release: vX.Y.Z` with the `open-pr` skill.
   After the squash merge, tag the merge commit and create the release as
   RELEASING.md describes. Use `--prerelease` for release candidates.

5. **Close the milestone and announce the release** in Discussions ›
   Announcements.
