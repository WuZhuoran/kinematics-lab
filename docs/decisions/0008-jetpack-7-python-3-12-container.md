# 0008: Run on JetPack 7.2 with Python 3.12 in NVIDIA's PyTorch container

- Status: Proposed
- Date: 2026-12-23
- Supersedes: [0006](0006-use-python-3-14.md)

## Context

[Decision 0006](0006-use-python-3-14.md) chose Python 3.14 and assumed
JetPack 6.2, whose system Python is 3.10. The Jetson bring-up
([#10](https://github.com/WuZhuoran/kinematics-lab/issues/10)) found a newer
stack on the Jetson Orin Nano Super developer kit:

- JetPack 7.2.2 (L4T R39.2.2): Ubuntu 24.04, CUDA 13.2, cuDNN 9.20 and
  TensorRT 11.4.1, with system Python 3.12.3. The TensorRT Python bindings
  import with the system Python.
- NVIDIA's `nvcr.io/nvidia/pytorch:25.08-py3` container runs on the Jetson GPU
  through the NVIDIA container runtime. It provides Python 3.12.3 and PyTorch
  2.8 built for CUDA 13.0, and PyTorch runs on the Orin GPU. Its own TensorRT
  10.13 refuses to build engines for the Orin GPU (SM 8.7), but JetPack's
  TensorRT 11.4, mounted into the container, builds and runs them.
- NVIDIA's Jetson package index has GPU builds of `onnxruntime-gpu` and
  PyTorch for Python 3.10 only. No Jetson GPU build exists for Python 3.14
  (risk R10).

The only code change needed for Python 3.12 was a self-referencing annotation,
which 3.14 evaluates lazily and 3.12 does not.

## Decision

- Support Python 3.12 and newer: `requires-python = ">=3.12"`, with ruff and
  mypy targeting 3.12. CI runs the checks on Python 3.12 and 3.14.
- Keep Python 3.14 as the default for development on x86 (`.python-version`).
- On the Jetson, run the application inside a project image built from
  NVIDIA's PyTorch container. Use that container's CUDA build of PyTorch, and
  JetPack's TensorRT and its Python 3.12 bindings mounted from the host. Don't
  install GPU packages from PyPI. The image and its setup are
  tracked in [#18](https://github.com/WuZhuoran/kinematics-lab/issues/18).
- The reference platform is JetPack 7.2 on the Jetson Orin Nano Super
  developer kit. JetPack 6.2 is no longer the target.

## Consequences

- Code may use Python 3.12 syntax, such as `type` aliases and generic
  parameter lists, but must not rely on lazy annotation evaluation. Use
  `typing.Self` or quoted names for forward references.
- The container pins its own NumPy (1.26 in 25.08), so the package's lower
  dependency bounds must accept the versions in the container.
- Upgrading the container, JetPack or TensorRT is a recorded change.
  TensorRT engines are cached per TensorRT version and rebuilt after JetPack
  upgrades. The container depends on the host's TensorRT bindings matching its
  Python version.
- The PySpin wheel must match Python 3.12 on ARM64 and the Spinnaker SDK for
  Ubuntu 24.04 ([#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)).
- Revisit this decision when NVIDIA ships a Jetson container with a newer
  Python.
