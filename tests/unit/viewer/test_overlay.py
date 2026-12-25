import numpy as np

from kinematics_lab.pose.base import PersonPose
from kinematics_lab.viewer.overlay import draw_person


def make_person(scores: np.ndarray) -> PersonPose:
    keypoints = np.array([[20 + 4 * i, 30] for i in range(17)], dtype=np.float32)
    return PersonPose(0, (0, 0, 100, 60), keypoints, scores.astype(np.float32), "coco17")


def test_keypoints_above_the_minimum_score_are_drawn_where_the_pose_puts_them() -> None:
    image = np.zeros((60, 100, 3), dtype=np.uint8)

    draw_person(image, make_person(np.ones(17)), min_score=0.3)

    assert image[30, 20].any()
    assert not image[5, 5].any()


def test_keypoints_below_the_minimum_score_are_not_drawn() -> None:
    image = np.zeros((60, 100, 3), dtype=np.uint8)

    draw_person(image, make_person(np.full(17, 0.1)), min_score=0.3)

    assert not image.any()
