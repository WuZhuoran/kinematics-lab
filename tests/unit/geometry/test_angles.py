import math

import numpy as np
import pytest

from kinematics_lab.geometry.angles import ANGLE_NAMES, compute_angles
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


def angle(person: PersonPose, name: str, min_score: float = 0.3) -> float | None:
    return {a.name: a for a in compute_angles(person, min_score)}[name].value_deg


@pytest.mark.parametrize("facing", [1, -1])
@pytest.mark.parametrize("hip_deg", range(0, 181, 5))
def test_hip_flexion_matches_the_constructed_angle_within_a_hundredth_degree(
    hip_deg: int, facing: int
) -> None:
    person = side_view_person(hip_deg, 0, facing=facing)

    value = angle(person, "hip_flexion_R")

    assert value is not None
    assert abs(value - hip_deg) <= 0.01


@pytest.mark.parametrize("knee_deg", range(0, 181, 5))
def test_knee_flexion_matches_the_constructed_angle_within_a_hundredth_degree(
    knee_deg: int,
) -> None:
    person = side_view_person(30, knee_deg)

    value = angle(person, "knee_flexion_L")

    assert value is not None
    assert abs(value - knee_deg) <= 0.01


def test_thigh_behind_the_trunk_gives_negative_hip_flexion() -> None:
    person = side_view_person(-20, 0)

    value = angle(person, "hip_flexion_L")

    assert value is not None
    assert abs(value + 20) <= 0.01


def test_halpe26_keypoints_give_the_same_angles_as_coco17() -> None:
    coco = compute_angles(side_view_person(70, 40, skeleton="coco17"))
    halpe = compute_angles(side_view_person(70, 40, skeleton="halpe26"))

    assert [a.value_deg for a in halpe] == pytest.approx([a.value_deg for a in coco])


@pytest.mark.parametrize(
    ("keypoint", "score", "valid"),
    [("right_knee", 0.299, False), ("right_knee", 0.3, True), ("right_ankle", 0.0, False)],
)
def test_keypoints_below_the_confidence_threshold_invalidate_the_angle(
    keypoint: str, score: float, valid: bool
) -> None:
    person = side_view_person(60, 30)
    person.scores[COCO17.index(keypoint)] = score

    knee = {a.name: a for a in compute_angles(person)}["knee_flexion_R"]

    assert knee.valid is valid
    if not valid:
        assert knee.value_deg is None
        assert knee.reason == f"low_conf:{keypoint}"


def test_missing_keypoint_gives_null_with_reason_instead_of_nan() -> None:
    person = side_view_person(60, 30)
    person.keypoints_px[COCO17.index("left_hip")] = np.nan

    results = {a.name: a for a in compute_angles(person)}

    assert results["knee_flexion_L"].value_deg is None
    assert results["knee_flexion_L"].reason == "missing:left_hip"
    assert results["hip_flexion_R"].reason == "missing:left_hip"  # mid-hip needs both hips
    assert results["knee_flexion_R"].valid


def test_coincident_hip_and_knee_are_flagged_as_degenerate() -> None:
    person = side_view_person(60, 30)
    person.keypoints_px[COCO17.index("right_knee")] = person.keypoints_px[COCO17.index("right_hip")]

    results = {a.name: a for a in compute_angles(person)}

    assert results["knee_flexion_R"].reason == "degenerate:right_knee"
    assert results["hip_flexion_R"].reason == "degenerate:right_hip"
    assert all(a.value_deg is None or math.isfinite(a.value_deg) for a in results.values())


def test_nose_on_the_trunk_line_leaves_facing_and_hip_sign_unknown() -> None:
    person = side_view_person(60, 30)
    person.keypoints_px[COCO17.index("nose")] = (300.0, 150.0)

    results = {a.name: a for a in compute_angles(person)}

    assert results["hip_flexion_L"].reason == "facing_unknown"
    assert results["knee_flexion_L"].valid


def test_every_angle_is_labelled_image_plane_with_its_convention_version() -> None:
    results = compute_angles(side_view_person(45, 20))

    assert [a.name for a in results] == list(ANGLE_NAMES)
    assert {a.space for a in results} == {"image_plane"}
    assert {a.convention_version for a in results} == {"angles-v0.1"}
