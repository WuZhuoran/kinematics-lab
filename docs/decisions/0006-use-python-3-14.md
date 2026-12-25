# 0006: Use Python 3.14 as the main Python version

- Status: Superseded by [0008](0008-jetpack-7-python-3-12-container.md)
- Date: 2026-12-19

## Context

The application is new, so it can start on a current Python. Python 3.14
evaluates annotations lazily (PEP 649), has the `type` statement and
built-in generic syntax, and will receive security fixes until 2030. JetPack
6.2 on the Jetson Orin Nano ships Ubuntu 22.04 with Python 3.10 as its system
interpreter.

The `cp314` packages needed on `aarch64` are on PyPI, including NumPy, OpenCV
and ONNX Runtime. NVIDIA's JetPack 6 builds of `onnxruntime-gpu` and PyTorch,
which use the Jetson GPU, were published for Python 3.10 only when this was
checked. The general PyPI `aarch64` GPU wheels target server ARM, not Jetson.

## Decision

Use Python 3.14 for the `kinematics_lab` package, CI and development
(`requires-python = ">=3.14"`). On the Jetson, `uv` installs a separate Python
3.14 in the project environment. The system Python 3.10 stays untouched for
JetPack tools.

## Consequences

- Code can use 3.14 syntax and standard-library features, and doesn't need
  `from __future__ import annotations`.
- The Jetson setup ([#18](https://github.com/WuZhuoran/kinematics-lab/issues/18))
  must find a GPU inference runtime for Python 3.14: a `cp314` Jetson build,
  a source build of ONNX Runtime against JetPack's CUDA and TensorRT, or a
  newer JetPack. Hardware verification
  ([#10](https://github.com/WuZhuoran/kinematics-lab/issues/10)) records which
  one works, and the setup script records it.
- The PySpin wheel must exist for Python 3.14 on ARM64 for the installed
  Spinnaker version. Check this during the Spinnaker experiment
  ([#14](https://github.com/WuZhuoran/kinematics-lab/issues/14)).
- If no GPU runtime works with Python 3.14 on the Jetson, record the blocker
  and propose a superseding decision instead of quietly downgrading.
