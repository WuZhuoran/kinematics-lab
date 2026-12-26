"""Hip and knee angles from 3D joints of a single camera, convention `angles-3d-v0.1`.

The joints come from a model that has learned what bodies look like (decision 0012), not
from a measurement, so every value is labelled `monocular_estimate` (decision 0003).
"""

import math

import numpy as np

from kinematics_lab.geometry.angles import ANGLE_NAMES, AngleValue
from kinematics_lab.geometry.conventions import SKELETONS, SkeletonName

CONVENTION_3D_VERSION = "angles-3d-v0.1"


def compute_monocular_angles(joints_m: np.ndarray, skeleton: SkeletonName) -> list[AngleValue]:
    """Compute left and right hip and knee flexion from 3D joints.

    Knee flexion is 180° minus the angle at the knee between hip and ankle: 0° for a
    straight leg. Hip flexion is the angle between the trunk line (mid-shoulder to
    mid-hip) and the thigh (hip to knee), from 0° to 180°. Unlike the image-plane
    angle it has no sign, so a leg swung backwards counts like one raised forwards.

    Args:
        joints_m: (K, 3) joint positions in metres, in the order of `skeleton`.
        skeleton: Named skeleton with shoulders, hips, knees and ankles.
    """
    names = SKELETONS[skeleton]

    def joint(name: str) -> np.ndarray:
        position: np.ndarray = joints_m[names.index(name)].astype(np.float64)
        return position

    trunk = joint("left_hip") + joint("right_hip")
    trunk = (trunk - joint("left_shoulder") - joint("right_shoulder")) / 2
    results = []
    for name in ANGLE_NAMES:
        side = "left" if name.endswith("_L") else "right"
        hip, knee, ankle = (joint(f"{side}_{part}") for part in ("hip", "knee", "ankle"))
        if name.startswith("knee"):
            # The shank continues the thigh in a straight leg.
            value = _angle_between(knee - hip, ankle - knee)
        else:
            value = _angle_between(trunk, knee - hip)
        results.append(
            AngleValue(
                name,
                value,
                valid=value is not None,
                reason=None if value is not None else f"degenerate:{name}",
                space="monocular_estimate",
                convention_version=CONVENTION_3D_VERSION,
            )
        )
    return results


def _angle_between(a: np.ndarray, b: np.ndarray) -> float | None:
    lengths = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not lengths > 1e-9:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b)) / lengths))))
