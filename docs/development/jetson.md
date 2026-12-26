# Jetson development guide

Status: Proposed. These are the working practices for developing on the
Jetson Orin Nano. The exact hardware and software versions are recorded in the
[hardware inventory](../hardware.md) once verified by experiment issues.

## Reference platform

| Item | Choice |
| --- | --- |
| Board | NVIDIA Jetson Orin Nano Super Developer Kit (8 GB) |
| Software | JetPack 7.2.2: L4T R39.2.2, Ubuntu 24.04, CUDA 13.2, TensorRT 11.4.1, system Python 3.12 ([#10](https://github.com/WuZhuoran/kinematics-lab/issues/10)) |
| Python | 3.12 in the project image built from `nvcr.io/nvidia/pytorch:25.08-py3` ([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)) |
| Inference | The container's PyTorch 2.8 for CUDA 13; TensorRT engines built on the device with JetPack's TensorRT 11.4, mounted into the container |
| Cameras | Arduino Nicla Vision first, then Teledyne FLIR cameras through Spinnaker |
| Storage | NVMe SSD for recordings, datasets and models |

[#10](https://github.com/WuZhuoran/kinematics-lab/issues/10) records the
installed versions, and the setup script in
[#18](https://github.com/WuZhuoran/kinematics-lab/issues/18) rebuilds the
environment.

## Run Kinematics Lab in Docker

Status: Verified on replay on the Jetson Orin Nano Super, JetPack 7.2.2,
2026-12-23 ([#18](https://github.com/WuZhuoran/kinematics-lab/issues/18)).

The application runs in an image built from NVIDIA's PyTorch container, which
provides Python 3.12 and CUDA builds of PyTorch and TensorRT
([decision 0008](../decisions/0008-jetpack-7-python-3-12-container.md)).

**Prerequisites:** JetPack 7.2 and about 45 GB of free space.

**Steps:**

1. Run the setup script from the repository root. It prints the JetPack, CUDA
   and TensorRT versions, installs missing packages, builds the image, checks
   that PyTorch and TensorRT work on the GPU, and runs the tests:

   ```sh
   scripts/jetson/setup.sh
   ```

   It is safe to run again. `scripts/jetson/setup.sh --check` only reports
   versions and problems. The base image is pinned by digest in the Dockerfile.

   After dependencies change, rebuild with `scripts/jetson/kinlab-docker.sh
   build`. Code changes don't need a rebuild, because the repository is mounted
   over the image's editable install.

2. Put clips and model weights under `~/kinlab` (set `KINLAB_DATA` to use
   another directory). It is mounted at `/data`, outside Git:

   ```text
   ~/kinlab/clips/              input videos
   ~/kinlab/models/             weights named in models/*.json
   ~/kinlab/models/candidates/  models under evaluation (see models/README.md)
   ~/kinlab/sessions/           output of kinlab analyze
   ~/kinlab/datasets/           public datasets (see docs/specs/08-public-datasets.md)
   ~/kinlab/bench/              benchmark results and logs
   ```

3. Run the tests, then the pipeline on the GPU:

   ```sh
   scripts/jetson/kinlab-docker.sh test
   scripts/jetson/kinlab-docker.sh run kinlab analyze /data/clips/clip.mp4 \
     --model yolo11n-pose-8.4.0 --weights-dir /data/models \
     --data-root /data --device cuda:0
   ```

**Expected result:** the tests end with `passed`, and `kinlab analyze` prints
a model ID ending in `@torch-cuda` and writes Parquet files under
`~/kinlab/sessions`.

Add `--tensorrt` to run TensorRT engines instead. The first run builds and
caches them under `~/kinlab/models/engines/`, which takes a few minutes per
model; later runs load the cache. The model ID then ends in `@tensorrt-cuda`.
The base image's own TensorRT doesn't support the Orin GPU, so the script
mounts JetPack's TensorRT 11.4 and its Python 3.12 bindings into the
container. Check that engines match the reference runtimes with the hardware
tests:

```sh
KINLAB_TEST_CLIP=/data/clips/clip.mp4 \
  scripts/jetson/kinlab-docker.sh run python -m pytest -m hardware
```

The container runs as your user, so its output stays yours. `tegrastats`
runs on the host, not in the container. If an Arduino Nicla Vision is plugged
in, the script also passes its USB serial port into the container; the
[Nicla Vision guide](nicla-vision.md) explains how to stream from it.

To store what a camera delivers, see [Record a session](recording.md). To measure its focal
length and distortion, see [Calibrate a camera](calibration.md).

## Power and cooling

- Power the developer kit from its supplied adapter, and keep active cooling
  fitted during all measurements.
- Test in the 25 W or MAXN SUPER power mode, and record the mode with every
  result (`sudo nvpmodel -q`).
- Treat heat as a test condition: report peak temperatures and any clock drops
  during benchmarks and long runs.

## Long runs

Recording must work for whole training sessions, not just short tests. Any
run of 10 minutes or longer reports:

- frames received, recorded and dropped, with the cause of each drop
- memory at the start and end, and its growth as a percentage
- peak CPU, GPU and junction temperatures, and whether clocks dropped
- the power mode, the camera configuration and the commit

The `jetson-validation` skill in [`.github/skills`](../../.github/skills)
lists the commands.

## Compatibility matrix

Each release lists the hardware and software it was verified on in the
[hardware inventory](../hardware.md#compatibility-by-release), with a link to
the evidence. An entry without an `evidence:hardware` issue is not verified.

## Hardware CI

Pull request CI runs on GitHub-hosted x86 runners without a GPU or camera. A
self-hosted runner on the Jetson can be added later for hardware tests:

- Trigger it only manually (`workflow_dispatch`), never automatically for pull
  requests, and never for pull requests from forks.
- Register it with a `jetson` label, run it as a non-admin user, and give it
  no access to recordings or participant data.
- Run `pytest -m hardware` and publish the summary from `tegrastats` as a job
  summary.

Until then, hardware tests are run by hand and reported in experiment issues.
