"""Synthetic skeletons with known joint angles."""

import math

import numpy as np

from kinematics_lab.geometry.conventions import COCO17, HALPE26
from kinematics_lab.pose.base import PersonPose

THIGH = 80.0
SHANK = 75.0


def side_view_person(
    hip_deg: float, knee_deg: float, *, facing: int = 1, skeleton: str = "coco17"
) -> PersonPose:
    """A person seen from the side with both legs at the given flexion angles.

    `facing=1` faces +x (right in the image), `-1` faces left. Image y grows downwards.
    """
    names = (COCO17 if skeleton == "coco17" else HALPE26).keypoints
    points = {name: (0.0, 0.0) for name in names}
    hip = (300.0, 300.0)
    thigh_dir = (facing * math.sin(math.radians(hip_deg)), math.cos(math.radians(hip_deg)))
    shank_angle = math.radians(hip_deg - knee_deg)
    shank_dir = (facing * math.sin(shank_angle), math.cos(shank_angle))
    knee = (hip[0] + THIGH * thigh_dir[0], hip[1] + THIGH * thigh_dir[1])
    ankle = (knee[0] + SHANK * shank_dir[0], knee[1] + SHANK * shank_dir[1])
    for side in ("left", "right"):
        points[f"{side}_shoulder"] = (300.0, 180.0)
        points[f"{side}_hip"] = hip
        points[f"{side}_knee"] = knee
        points[f"{side}_ankle"] = ankle
    points["nose"] = (300.0 + facing * 15.0, 150.0)
    keypoints = np.array([points[name] for name in names], dtype=np.float32)
    return PersonPose(0, (0, 0, 600, 600), keypoints, np.ones(len(names), np.float32), skeleton)
