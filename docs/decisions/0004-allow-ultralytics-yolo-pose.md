# 0004: Allow Ultralytics YOLO-pose as a candidate model

- Status: Accepted
- Date: 2026-12-18

## Context

The research summary treated Ultralytics YOLO-pose as a benchmark-only
baseline because it is licensed under AGPL-3.0. YOLO-pose exports easily to
TensorRT on the Jetson and is a strong speed candidate. Its pretrained models
use COCO-17 keypoints, which have no foot points; kicks need foot trajectories.

## Decision

For Phases 0–2, Ultralytics YOLO11 and YOLO26 pose models are full candidates
alongside RTMPose from `rtmlib`. Licence is not a selection criterion. The
BM-01 benchmark chooses the default model on accuracy at kick peaks, foot and
knee keypoints, and live performance.

A COCO-17 model qualifies as the default only if foot trajectories are
obtained another way, for example by retraining YOLO-pose with foot keypoints.

## Consequences

- Both backends implement the same `PoseEstimator` interface, so the choice can
  change without touching analysis code.
- The model registry still records each model's licence, source and checksum.
- Revisit this decision before distributing binaries, bundled weights or a
  hosted service.
