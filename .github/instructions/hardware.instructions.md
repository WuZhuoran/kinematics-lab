---
applyTo: "kinematics_lab/capture/**,kinematics_lab/recording/**,kinematics_lab/monitoring/**,tests/hardware/**,scripts/**"
description: Rules for code that talks to cameras, the Jetson or other devices.
---

# Hardware-facing code

The [shared instructions](../copilot-instructions.md#planned-architecture)
define the `CameraSource` and `FramePacket` contracts. These rules cover the
code behind them.

## Keep SDKs at the edge

- Import device SDKs, such as `PySpin`, Nicla Vision transport code and
  GStreamer bindings, only inside the module that uses them, and do it lazily.
  The rest of the package and the unit tests must import on an x86 machine
  without any SDK.
- Pose, geometry and analysis code never imports anything from `capture`
  except `CameraSource` and `FramePacket`.

## Own resources explicitly

- Whoever opens a camera, file or process closes it. Use context managers, not
  `__del__`.
- Each thread or process has one owner and reads from one bounded queue.
  Document what happens when the queue is full. The recording queue never
  drops frames, and recording never waits for inference. The live inference
  queue keeps only the newest frame and counts every frame it drops.
- On `SIGINT` or `SIGTERM`, stop the sources, drain the recording queue,
  finalize the session manifest and release the devices, then exit.

## Devices fail; make it visible

- Retry a disconnected camera a limited number of times with increasing
  delays. Log every attempt and record the gap as a drop event.
- Timestamp frames with `time.monotonic_ns()` on the host, or with the device
  clock when available, and record which one was used in `timestamp_source`.
- Log the Jetson power mode and any thermal throttling with each session.

## Jetson packages

- Run the application with the Python 3.14 that `uv` installs in the project
  environment. Leave the JetPack system Python 3.10 untouched.
- Use GPU builds of `onnxruntime-gpu` or PyTorch that support both the Jetson
  GPU and Python 3.14. The general PyPI `aarch64` GPU wheels target server
  ARM, and NVIDIA's JetPack 6 builds target Python 3.10. Follow the runtime
  recorded by the Jetson setup
  ([#18](https://github.com/WuZhuoran/kinematics-lab/issues/18) and
  [decision 0006](../../docs/decisions/0006-use-python-3-14.md)).
- The `PySpin` wheel must match the installed Spinnaker SDK version and
  Python 3.14.
- Build TensorRT engines on the device and cache them per JetPack and TensorRT
  version. Never commit them; record the versions in the engine manifest
  (see [models](../../models/README.md)).

## Tests that need a device

Mark them `@pytest.mark.hardware`, and say in the docstring which device and
connection they need, for example "Nicla Vision over Wi-Fi" or "FLIR camera on
USB 3". Skip with a clear reason when the device is missing.
