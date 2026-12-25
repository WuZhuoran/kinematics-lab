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
