# Models

Model weights and engines (`.pt`, `.pth`, `.onnx`, `.safetensors`, `.engine`,
`.plan`) are ignored by Git. Commit a manifest for each model instead so
anyone can obtain and verify the same file.

## Manifest format

Name the manifest `<model>-<version>.json`:

```json
{
  "name": "rtmpose-m",
  "version": "1.0.0",
  "task": "2d-pose",
  "source_url": "https://example.com/rtmpose-m.pth",
  "license": "Apache-2.0",
  "license_url": "https://example.com/LICENSE",
  "sha256": "<64 hex characters>",
  "file_name": "rtmpose-m.pth",
  "keypoint_format": "COCO-17",
  "input_size": [192, 256],
  "notes": "Pretrained; not fine-tuned on project data."
}
```

The values above are placeholders. Check the license before adding a model and
record any restrictions on commercial use or redistribution in `notes`.

`kinematics_lab.pose.registry` loads these manifests and checks them:

- The file name must be `<name>-<version>.json`.
- `keypoint_format` is `COCO-17` or `Halpe-26`, the named skeletons in
  `kinematics_lab.geometry.conventions`.
- `input_size` is `[width, height]` in pixels.
- Before a model is used, the weights file's SHA-256 must match `sha256`.

Results store a model ID made of the manifest name, version and runtime, for
example `rtmpose-m-1.0.0@onnx-cpu`.

Engines built with TensorRT depend on the JetPack and TensorRT versions.
Record those versions and the source model's checksum in the engine manifest.

Models trained or fine-tuned on participant data must list the datasets and
consent scope used. See the [data policy](../DATA_POLICY.md).
