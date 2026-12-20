---
name: add-dependency
description: Evaluate and add a Python dependency to Kinematics Lab, checking need, license, maintenance and Jetson support. Use before adding any runtime or development package.
---

# Add a dependency

1. **Confirm the need.** The issue must call for the capability. Check
   whether the standard library or an existing dependency already does it.

2. **Check the license.** Permissive licenses (MIT, BSD, Apache-2.0) are
   compatible with the project's MIT license. GPL, AGPL or custom licenses
   need a decision record; use the `write-adr` skill.

3. **Check maintenance.** Look for a release in the last 12 months, issues
   that get responses and more than one maintainer. Note any of these that
   are missing.

4. **Check Jetson support.** The package needs a `cp314` (or `abi3`) wheel
   for `aarch64`. For GPU packages such as `onnxruntime-gpu`, the wheel must
   also support the Jetson GPU; the general PyPI GPU wheels target server ARM.
   Record how to install them in the Jetson setup script
   ([#18](https://github.com/WuZhuoran/kinematics-lab/issues/18)).

5. **Add it with `uv`** and commit both files:

   ```sh
   uv add <package>          # runtime
   uv add --dev <package>    # development only
   git add pyproject.toml uv.lock
   ```

6. **Explain it in the pull request:** why it is needed, the alternatives
   considered, its license and its Jetson install path.
