"""Synthetic skeletons with known joint angles."""

import math

import numpy as np

from kinematics_lab.geometry.conventions import COCO17, HALPE26, MHR70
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


def standing_joints_3d(right_hip_deg: float, right_knee_deg: float) -> np.ndarray:
    """(70, 3) MHR joints in metres of a person facing +x, with the right leg flexed.

    y points down as in camera axes. The left leg is straight.
    """
    joints = np.zeros((len(MHR70.keypoints), 3))
    hip_rad = math.radians(right_hip_deg)
    shank_rad = math.radians(right_hip_deg - right_knee_deg)
    for side, z in (("left", 0.1), ("right", -0.1)):
        thigh, shank = (hip_rad, shank_rad) if side == "right" else (0.0, 0.0)
        hip = np.array([0.0, 0.0, z])
        knee = hip + 0.42 * np.array([math.sin(thigh), math.cos(thigh), 0.0])
        joints[MHR70.index(f"{side}_shoulder")] = [0.0, -0.5, 1.8 * z]
        joints[MHR70.index(f"{side}_hip")] = hip
        joints[MHR70.index(f"{side}_knee")] = knee
        joints[MHR70.index(f"{side}_ankle")] = knee + 0.4 * np.array(
            [math.sin(shank), math.cos(shank), 0.0]
        )
    return joints
