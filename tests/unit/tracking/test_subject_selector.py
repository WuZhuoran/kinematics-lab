import logging

import numpy as np
import pytest

from kinematics_lab.pose.base import PersonPose, PoseFrame
from kinematics_lab.tracking.subject_selector import SubjectSelector, iou


def person(person_id: int, box: tuple[float, float, float, float]) -> PersonPose:
    return PersonPose(
        person_id, box, np.zeros((17, 2), np.float32), np.ones(17, np.float32), "coco17"
    )


def frame(frame_id: int, *persons: PersonPose) -> PoseFrame:
    return PoseFrame("s", "cam", frame_id, frame_id * 1000, list(persons), "fake@cpu", 1.0)


def test_largest_central_person_is_chosen_when_there_is_no_history() -> None:
    selector = SubjectSelector((1000, 1000))
    small_corner = person(0, (0, 0, 100, 200))
    large_centre = person(1, (400, 300, 600, 800))

    subject = selector.select(frame(0, small_corner, large_centre))

    assert subject is large_centre


def test_subject_is_kept_when_a_larger_person_walks_into_view() -> None:
    selector = SubjectSelector((1000, 1000))
    selector.select(frame(0, person(0, (400, 300, 600, 800))))
    moved = person(0, (410, 300, 610, 800))
    bystander = person(1, (650, 100, 990, 990))

    subject = selector.select(frame(1, bystander, moved))

    assert subject is moved


def test_frame_without_persons_has_no_subject_and_the_next_one_is_reselected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    selector = SubjectSelector((1000, 1000))
    selector.select(frame(0, person(0, (400, 300, 600, 800))))

    with caplog.at_level(logging.INFO):
        empty = selector.select(frame(1))
        again = selector.select(frame(2, person(0, (100, 100, 200, 300))))

    assert empty is None
    assert again is not None
    assert "frame_id=1: subject lost" in caplog.text
    assert "frame_id=2: selected person 0 of 1" in caplog.text


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (5, 0, 15, 10), 1 / 3),
        ((0, 0, 1, 1), (2, 2, 3, 3), 0.0),
    ],
)
def test_iou_of_boxes(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], expected: float
) -> None:
    assert iou(a, b) == pytest.approx(expected)
