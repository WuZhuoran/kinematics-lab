import numpy as np
import pytest

from kinematics_lab.pose.base import persons_from_arrays


def test_backend_arrays_become_one_person_per_detection_in_model_order() -> None:
    boxes = np.array([[10, 20, 110, 220], [5, 5, 50, 90]], dtype=np.float32)
    keypoints = np.arange(2 * 17 * 2, dtype=np.float32).reshape(2, 17, 2)
    scores = np.full((2, 17), 0.8, dtype=np.float32)

    persons = persons_from_arrays(boxes, keypoints, scores, "coco17")

    assert [p.person_id for p in persons] == [0, 1]
    assert persons[1].bbox_xyxy == (5.0, 5.0, 50.0, 90.0)
    np.testing.assert_array_equal(persons[1].keypoints_px, keypoints[1])
    assert persons[0].keypoints_px.dtype == np.float32
    assert persons[0].skeleton == "coco17"


def test_keypoint_scores_are_clipped_to_the_unit_interval() -> None:
    scores = np.linspace(-0.5, 1.5, 17, dtype=np.float32)[None, :]

    (person,) = persons_from_arrays(np.zeros((1, 4)), np.zeros((1, 17, 2)), scores, "coco17")

    assert float(person.scores.min()) == 0.0
    assert float(person.scores.max()) == 1.0


def test_keypoint_count_that_does_not_match_the_skeleton_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"\(N, 26, 2\)"):
        persons_from_arrays(np.zeros((1, 4)), np.zeros((1, 17, 2)), np.zeros((1, 17)), "halpe26")


def test_no_detections_give_no_persons() -> None:
    assert (
        persons_from_arrays(np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17)), "coco17")
        == []
    )
