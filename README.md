# Kinematics Lab

Kinematics Lab is a planned, local-first tool for studying human movement.
The goal is to let a Taekwondo student replay a kick or a dancer compare a
routine with an instructor's demonstration and see **what changed, and when**.

**Status: planning.** Start with the [engineering plan](docs/project-plan.md).
The first step is to verify the cameras, Jetson and storage before building the application.

## The first demo: five front kicks

1. Stream video from an Arduino Nicla Vision to an NVIDIA Jetson Orin Nano.
2. Overlay a 2D skeleton, count five kicks and show hip and knee angles.
3. Replay the recording and inspect the measurements at the corresponding frames.

The first demo uses a pretrained pose model. Its angles describe the camera view,
not a calibrated 3D measurement.

## Roadmap

| Stage | What we want to prove |
| --- | --- |
| [Capture and replay](docs/project-plan.md#capture-and-replay) | Video and pose data stay aligned even when inference falls behind. |
| [Calibrated 3D](docs/project-plan.md#calibrated-3d) | Two synchronized FLIR cameras can measure movement against an independent reference. |
| [Practice feedback](docs/project-plan.md#practice-feedback) | Taekwondo and dance can share measurements while using different instructor-approved rules. |

## How to contribute now

Pick a check from the [hardware checklist](docs/project-plan.md#hardware-checklist).
Report the hardware and software versions, what you tried and what you measured
in a [GitHub issue](https://github.com/WuZhuoran/kinematics-lab/issues/new/choose).
Keep student recordings and identifying information out of issues and Git.

## License

[MIT](LICENSE)
