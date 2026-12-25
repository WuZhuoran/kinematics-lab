import numpy as np
import pytest

from kinematics_lab.analysis.framing import check_framing
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose, PoseFrame

SIZE = (640, 480)  # a margin of 5 % is 24 px
NAMES = SKELETONS["halpe26"].keypoints


def pose(frame_id, moved=None, unseen=(), box=(200.0, 100.0, 400.0, 400.0)):
    """A subject in the middle of the image, with some keypoints moved or not found."""
    keypoints = np.full((len(NAMES), 2), (320, 240), dtype=np.float32)
    scores = np.ones(len(NAMES), dtype=np.float32)
    for name, position in (moved or {}).items():
        keypoints[NAMES.index(name)] = position
    for name in unseen:
        scores[NAMES.index(name)] = 0.1
    person = PersonPose(0, box, keypoints, scores, "halpe26")
    frame = PoseFrame("s", "cam", frame_id, frame_id, [person], "m@cpu", 1.0)
    return {("s", "cam", frame_id): (frame, 0)}


def test_a_subject_inside_the_margin_has_no_problems():
    report = check_framing(pose(0) | pose(1), SIZE)

    assert (report.frames, report.affected_frame_ids) == (2, [])


@pytest.mark.parametrize("position", [(320, 10), (320, 470), (10, 240), (630, 240), (320, -5)])
def test_a_raised_foot_at_the_border_is_reported_with_its_frame(position):
    poses = pose(7) | pose(8, moved={"right_big_toe": position})

    report = check_framing(poses, SIZE)

    assert report.near_edge == {"right_big_toe": [8]}


def test_a_missing_foot_counts_as_cut_off_only_when_the_body_reaches_the_border():
    at_border = pose(1, unseen=["left_heel"], box=(200.0, 100.0, 400.0, 479.0))
    inside = pose(2, unseen=["left_heel"])

    report = check_framing(at_border | inside, SIZE)

    assert report.cut_off == {"left_heel": [1]}


def test_a_wider_margin_is_stricter():
    poses = pose(0, moved={"nose": (320, 40)})

    assert check_framing(poses, SIZE, margin=0.05).affected_frame_ids == []
    assert check_framing(poses, SIZE, margin=0.10).affected_frame_ids == [0]


def test_frames_without_a_subject_are_not_counted():
    empty = PoseFrame("s", "cam", 0, 0, [], "m@cpu", 1.0)

    assert check_framing({("s", "cam", 0): (empty, None)}, SIZE).frames == 0
