import math

import numpy as np
import pytest

from kinematics_lab.geometry.angles_3d import compute_monocular_angles
from kinematics_lab.geometry.conventions import MHR70
from tests.support.skeletons import standing_joints_3d


def rotation(about_y_deg: float, about_x_deg: float) -> np.ndarray:
    y, x = math.radians(about_y_deg), math.radians(about_x_deg)
    about_y = [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]]
    about_x = [[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]]
    return np.array(about_x) @ np.array(about_y)


@pytest.mark.parametrize("turn_deg", [0, 45, 90, 200])
@pytest.mark.parametrize(("hip_deg", "knee_deg"), [(0, 0), (90, 90), (120, 5), (30, 140)])
def test_angles_do_not_depend_on_where_the_camera_stands(turn_deg, hip_deg, knee_deg):
    joints = standing_joints_3d(right_hip_deg=hip_deg, right_knee_deg=knee_deg)
    seen = joints @ rotation(turn_deg, 20).T + np.array([0.3, 0.1, 4.0])

    angles = {a.name: a for a in compute_monocular_angles(seen.astype(np.float32), "mhr70")}

    assert angles["hip_flexion_R"].value_deg == pytest.approx(hip_deg, abs=0.05)
    assert angles["knee_flexion_R"].value_deg == pytest.approx(knee_deg, abs=0.05)
    assert angles["hip_flexion_L"].value_deg == pytest.approx(0, abs=0.05)
    assert {a.space for a in angles.values()} == {"monocular_estimate"}


def test_joints_on_top_of_each_other_give_no_angle():
    joints = standing_joints_3d(right_hip_deg=0, right_knee_deg=0)
    joints[MHR70.index("right_knee")] = joints[MHR70.index("right_hip")]

    angles = {a.name: a for a in compute_monocular_angles(joints, "mhr70")}

    assert angles["knee_flexion_R"].value_deg is None
    assert angles["knee_flexion_R"].reason == "degenerate:knee_flexion_R"
    assert angles["knee_flexion_L"].valid
