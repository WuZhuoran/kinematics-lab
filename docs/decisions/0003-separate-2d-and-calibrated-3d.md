# 0003: Keep image-plane and calibrated 3D measurements separate

- Status: Accepted
- Date: 2026-12-18

## Context

A single camera produces image-plane keypoints and, at best, estimated
monocular depth. Two synchronized, calibrated cameras can produce metric 3D
coordinates. Mixing them would make angles and distances look more accurate
than they are.

## Decision

Label every measurement as image-plane, monocular estimate or calibrated 3D.
Calibrated 3D observations carry a calibration ID, reference frame, units,
validity, confidence and reprojection error in pixels. Coaching logic only
treats measurements as metric 3D when that metadata is present.

## Consequences

- The first demo reports image-plane hip and knee angles, labeled as such.
- 3D accuracy claims require validation against an independent reference;
  a plausible skeleton or low reprojection error is not sufficient.
- Data formats need explicit fields for measurement type and calibration.
