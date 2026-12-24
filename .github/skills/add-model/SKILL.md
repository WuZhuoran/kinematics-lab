---
name: add-model
description: Add a pose or other machine-learning model to Kinematics Lab by checking its license and provenance and committing a manifest instead of the weights. Use when adopting, updating or converting a model.
---

# Add a model

Model weights and engines never go into Git; their manifests do. The format is
in [models/README.md](../../../models/README.md).

1. **Check the license and provenance.**
   - Record the license and its URL, and any limits on commercial use or
     redistribution.
   - Copyleft licenses such as AGPL-3.0 need a decision record before
     adoption; use the `write-adr` skill.
   - Note the training datasets and their licenses, from the model card or
     paper.

2. **Download the weights outside Git's tracked files** into `models/`, which
   ignores weight files, and compute the checksum:

   ```sh
   sha256sum models/<file>
   ```

3. **Write `models/<model>-<version>.json`** with the name, version, task,
   source URL, license, license URL, SHA-256, file name, keypoint format and
   input size. Put the training data and its restrictions in `notes`. Models
   trained or fine-tuned on participant data list the datasets and consent
   scope.

4. **For TensorRT engines,** don't add a manifest. On the Jetson, run the model
   with `--tensorrt`: the backend builds the engine, caches it under the
   weights directory and writes a build record with the TensorRT version, the
   GPU, the precision and the source model's checksum (see
   [models/README.md](../../../models/README.md#tensorrt-engines-on-the-jetson)).

5. **Check that Git ignores the weights and tracks the manifest.**

   ```sh
   git check-ignore -v --no-index models/<file>
   git status --short models/
   ```

   The first command must print the matching ignore rule; the second must
   show only the manifest.

6. **Reference the manifest** (name and version) in every benchmark or
   experiment that uses the model.
