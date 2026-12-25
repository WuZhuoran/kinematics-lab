"""Image-plane hip and knee angles, convention `angles-v0.1` (architecture §7).

All values are 2D angles in the camera's image plane, valid only for a side
(sagittal) view. They are not 3D joint angles (decision 0003). An angle is
`None` with a reason code when a contributing keypoint is missing, below the
confidence threshold or degenerate; NaN never leaves this module.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose

CONVENTION_VERSION = "angles-v0.1"
DEFAULT_MIN_SCORE = 0.3
ANGLE_NAMES = ("hip_flexion_L", "hip_flexion_R", "knee_flexion_L", "knee_flexion_R")
WRAPPING_ANGLES = ("hip_flexion_L", "hip_flexion_R")
"""Angles in (-180°, 180°] that jump by 360° when the limb passes the wrap point."""

type Space = Literal["image_plane", "monocular_estimate", "metric_3d"]
type Point = tuple[float, float]


@dataclass(frozen=True)
class AngleValue:
    """One angle of one person in one frame (architecture §5.5).

    Attributes:
        name: For example `hip_flexion_R`.
        value_deg: Angle in degrees, or `None` when invalid.
        valid: Whether `value_deg` may be used.
        reason: Why the angle is invalid, for example `low_conf:right_knee`.
        space: Always `image_plane` in Phases 1 and 2.
        convention_version: Definition used, for example `angles-v0.1`.
    """

    name: str
    value_deg: float | None
    valid: bool
    reason: str | None
    space: Space = "image_plane"
    convention_version: str = CONVENTION_VERSION


class _Invalid(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason


def compute_angles(person: PersonPose, min_score: float = DEFAULT_MIN_SCORE) -> list[AngleValue]:
    """Compute left and right hip and knee flexion for one person.

    Knee flexion is 180° minus the angle at the knee between hip and ankle:
    0° for a straight leg. Hip flexion is the signed angle from the trunk line
    (mid-shoulder to mid-hip) to the thigh (hip to knee): 0° with the thigh in
    line with the trunk, positive with the thigh in front of the trunk, in
    (-180°, 180°]. The front is the side of the trunk the nose is on.

    Args:
        person: Keypoints in image pixels; y grows downwards.
        min_score: Keypoints below this confidence make an angle invalid.
    """
    points = _Points(person, min_score)
    results = []
    for name in ANGLE_NAMES:
        side = "left" if name.endswith("_L") else "right"
        try:
            if name.startswith("knee"):
                value = _knee_flexion(points, side)
            else:
                value = _hip_flexion(points, side)
        except _Invalid as invalid:
            results.append(AngleValue(name, None, valid=False, reason=invalid.reason))
        else:
            results.append(AngleValue(name, value, valid=True, reason=None))
    return results


def facing_direction(person: PersonPose, min_score: float = DEFAULT_MIN_SCORE) -> int | None:
    """1 if the person faces right in the image, -1 if left, `None` if unknown.

    Uses the same rule as hip flexion: the front is the side of the trunk the nose is on.
    """
    try:
        return 1 if _nose_side(_Points(person, min_score)) < 0 else -1
    except _Invalid:
        return None


def leg_geometry(
    person: PersonPose, side: Literal["L", "R"], min_score: float = DEFAULT_MIN_SCORE
) -> tuple[Point, float] | None:
    """Ankle position relative to the mid-hip and the hip-knee-ankle length, in pixels.

    `None` if a keypoint is missing or below `min_score`.
    """
    points = _Points(person, min_score)
    name = "left" if side == "L" else "right"
    try:
        hips = points.midpoint("left_hip", "right_hip")
        hip, knee, ankle = (points.get(f"{name}_{joint}") for joint in ("hip", "knee", "ankle"))
    except _Invalid:
        return None
    return (ankle[0] - hips[0], ankle[1] - hips[1]), math.dist(hip, knee) + math.dist(knee, ankle)


class _Points:
    def __init__(self, person: PersonPose, min_score: float) -> None:
        self._skeleton = SKELETONS[person.skeleton]
        self._xy = person.keypoints_px
        self._scores = person.scores
        self._min_score = min_score

    def get(self, keypoint: str) -> Point:
        if not self._skeleton.has(keypoint):
            raise _Invalid(f"missing:{keypoint}")
        i = self._skeleton.index(keypoint)
        x, y = float(self._xy[i, 0]), float(self._xy[i, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise _Invalid(f"missing:{keypoint}")
        if not self._scores[i] >= self._min_score:
            raise _Invalid(f"low_conf:{keypoint}")
        return (x, y)

    def midpoint(self, a: str, b: str) -> Point:
        (ax, ay), (bx, by) = self.get(a), self.get(b)
        return ((ax + bx) / 2, (ay + by) / 2)


def _vector(start: Point, end: Point, reason: str) -> np.ndarray:
    v = np.array([end[0] - start[0], end[1] - start[1]], dtype=np.float64)
    if float(np.hypot(v[0], v[1])) < 1e-6:
        raise _Invalid(reason)
    return v


def _knee_flexion(points: _Points, side: str) -> float:
    hip, knee, ankle = (points.get(f"{side}_{j}") for j in ("hip", "knee", "ankle"))
    thigh = _vector(knee, hip, f"degenerate:{side}_knee")
    shank = _vector(knee, ankle, f"degenerate:{side}_knee")
    cosine = float(np.dot(thigh, shank) / (np.linalg.norm(thigh) * np.linalg.norm(shank)))
    return 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _nose_side(points: _Points) -> float:
    """Signed offset of the nose from the trunk line; negative on the image's right."""
    mid_shoulder = points.midpoint("left_shoulder", "right_shoulder")
    mid_hip = points.midpoint("left_hip", "right_hip")
    nose = points.get("nose")
    trunk = _vector(mid_shoulder, mid_hip, "degenerate:trunk")
    # The nose lies in front of the trunk line in a side view.
    side = float(trunk[0] * (nose[1] - mid_hip[1]) - trunk[1] * (nose[0] - mid_hip[0]))
    if abs(side) < 1e-6:
        raise _Invalid("facing_unknown")
    return side


def _hip_flexion(points: _Points, side: str) -> float:
    mid_shoulder = points.midpoint("left_shoulder", "right_shoulder")
    mid_hip = points.midpoint("left_hip", "right_hip")
    hip, knee = points.get(f"{side}_hip"), points.get(f"{side}_knee")
    trunk = _vector(mid_shoulder, mid_hip, "degenerate:trunk")
    thigh = _vector(hip, knee, f"degenerate:{side}_hip")
    facing = _nose_side(points)
    cross = float(trunk[0] * thigh[1] - trunk[1] * thigh[0])
    signed = math.degrees(math.atan2(cross, float(np.dot(trunk, thigh))))
    value = signed if facing > 0 else -signed
    return value + 360.0 if value <= -180.0 else value
