import random

import pytest

from kinematics_lab.capture.base import iter_frames
from kinematics_lab.pose.base import frame_key, index_by_frame
from tests.support.conformance import assert_pose_estimator_conforms
from tests.support.fakes import FakeCameraSource, FakePoseEstimator


@pytest.mark.parametrize("skeleton", ["coco17", "halpe26"])
def test_fake_estimator_passes_the_pose_estimator_conformance_suite(skeleton: str) -> None:
    frame = next(iter_frames(FakeCameraSource([7])))

    result = assert_pose_estimator_conforms(FakePoseEstimator(skeleton), frame)

    assert result.frame_id == 7


def test_shuffled_and_delayed_pose_results_join_to_the_frame_they_came_from() -> None:
    frames = list(iter_frames(FakeCameraSource(range(200))))
    estimator = FakePoseEstimator()
    rng = random.Random(1234)
    results = [estimator.infer(frame) for frame in frames]
    rng.shuffle(results)
    delayed = results[:150]  # the remaining 50 results have not arrived yet

    joined = index_by_frame(delayed)

    mismatches = 0
    for frame in frames:
        pose = joined.get(frame_key(frame))
        if pose is not None and pose.persons[0].keypoints_px[0, 0] != frame.frame_id % 256:
            mismatches += 1
    assert mismatches == 0
    assert len(joined) == 150


def test_two_pose_results_for_one_frame_are_rejected() -> None:
    frame = next(iter_frames(FakeCameraSource([3])))
    estimator = FakePoseEstimator()

    with pytest.raises(ValueError, match="two pose results"):
        index_by_frame([estimator.infer(frame), estimator.infer(frame)])
