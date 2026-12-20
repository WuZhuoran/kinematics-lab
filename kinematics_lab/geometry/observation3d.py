"""Reserved 3D joint observation (architecture §5.6).

Phases 1 and 2 never populate this record. It exists so that the data model
can hold calibrated, triangulated joints in Phase 3 without a schema change,
kept apart from image-plane values (decision 0003, SRS-GEO-006).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class JointObservation3D:
    """A triangulated joint position.

    Attributes:
        joint: Keypoint name, for example `right_knee`.
        x_m: Position along the reference frame's x axis, in metres.
        y_m: Position along the reference frame's y axis, in metres.
        z_m: Position along the reference frame's z axis, in metres.
        reference_frame: Calibrated frame, for example `world_charuco_v1`.
        confidence: Confidence in [0, 1].
        reprojection_error_px: Mean reprojection error in pixels.
        calibration_id: Calibration used to triangulate.
        n_views: Number of cameras that saw the joint.
    """

    joint: str
    x_m: float
    y_m: float
    z_m: float
    reference_frame: str
    confidence: float
    reprojection_error_px: float
    calibration_id: str
    n_views: int
