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
- `task` is `2d-pose`, `monocular-3d-pose`, `person-detection` or `body-model`.
- `keypoint_format` is `COCO-17`, `Halpe-26` or, for 3D models, `MHR-70`, the named
  skeletons in `kinematics_lab.geometry.conventions`. Only pose models have one.
- `input_size` is `[width, height]` in pixels. A `body-model` has none.
- Before a model is used, the weights file's SHA-256 must match `sha256`.

Results store a model ID made of the manifest name, version and runtime, for
example `rtmpose-m-1.0.0@onnx-cpu`.

## Get the weights

Download each weights file from its manifest's `source_url` into a directory
outside the repository, and point `KINLAB_MODELS_DIR` at it. Integration tests
that need a model skip when the variable or the file is missing.

```sh
mkdir -p ~/kinlab/models
curl -L -o ~/kinlab/models/yolo11n-pose.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-pose.pt
export KINLAB_MODELS_DIR=~/kinlab/models
uv sync --extra yolo
uv run pytest tests/integration
```

The YOLO-pose backend needs the optional `yolo` extra, which installs
Ultralytics and PyTorch. The RTMPose backend needs the `rtmpose` extra, which
installs `rtmlib` and ONNX Runtime, and a person detector manifest
(`task: person-detection`, no `keypoint_format`). Its ONNX files come from
zips: extract `end2end.onnx` and save it under the manifest's `file_name`.

Draw skeletons on a clip to check a model:

```sh
uv sync --extra rtmpose
uv run kinlab overlay clip.mp4 --out overlay.mp4 \
  --model rtmpose-m-halpe26-4d3e73dd --detector yolox-m-humanart-c2c7a14a \
  --weights-dir "$KINLAB_MODELS_DIR"
```

## Estimate 3D joints from one camera

InstantHMR estimates the main subject's 3D joints on the person box of the 2D model
([decision 0012](../docs/decisions/0012-instanthmr-for-single-camera-3d.md)). It needs two
files, `instanthmr-medium-commercial-fit1.onnx` and `mhr-body.onnx`, from the
`source_url` of their manifests. Their SAM License is not an open-source licence; the
manifests list its conditions.

On the Jetson, add `--model-3d` to `kinlab analyze`:

```sh
scripts/jetson/kinlab-docker.sh run kinlab analyze /data/clips/clip.mp4 \
  --model rtmpose-m-halpe26-4d3e73dd --detector yolox-tiny-humanart-6f3252f9 \
  --model-3d instanthmr-medium-commercial-fit1-1.1 --focal-px 900 \
  --weights-dir /data/models --data-root /data --device cuda:0 --tensorrt
```

`--focal-px` is the camera's focal length in pixels. Without it, 1.05 image diagonals
are assumed. The joints and angles go into their own files, labelled
`monocular_estimate`: they come from what the model learned about bodies, not from a
measurement. `kinlab view` and `kinlab render` show the 3D angles of a session's latest run
below the 2D ones, with the same label; for a video, pass `--monocular-angles`.
**Don't use them for coaching or scores yet.** They have not been compared
with triangulated Taekwondo kicks.

## TensorRT engines on the Jetson

Engines depend on the GPU and the TensorRT version, so they are built on the
Jetson and never committed. With `--tensorrt`, the backends build an engine
from the registered weights on first use and cache it:

```text
$KINLAB_MODELS_DIR/engines/trt-<TensorRT version>/<name>-<version>.engine
$KINLAB_MODELS_DIR/engines/trt-<TensorRT version>/<name>-<version>.json
```

The JSON build record is the engine's manifest. It holds the source model's
key and SHA-256, the TensorRT version, the GPU, the precision and the build
time. An engine whose record doesn't match the current weights or TensorRT
version is rebuilt. TensorRT 11 builds the ONNX models at the precision they
were exported in (FP32, with TF32 allowed).

`yolox-m-humanart` doesn't build with TensorRT: its built-in non-maximum
suppression asks for the top 8400 candidates, and TensorRT allows at most
3840. Pair RTMPose with `yolox-tiny-humanart` under `--tensorrt`.

Models trained or fine-tuned on participant data must list the datasets and
consent scope used. See the [data policy](../DATA_POLICY.md).

## Candidate models

Models under evaluation that have no backend yet are kept outside the
repository, in `candidates/<task>/<name>-<version>/` under the weights
directory on the Jetson (`~/kinlab/models`). Each folder holds the downloaded
file and a `source.json` with the URL, licence, SHA-256 and download date. The
registry doesn't load candidates; add a manifest here when a backend uses one.
The current 3D pose candidates are listed in
[3D and 6D pose options](../docs/specs/07-3d-pose-options.md#5-models-on-the-jetson).
