import numpy as np
import pytest

from kinematics_lab.geometry.calibration import (
    MIN_VIEWS,
    BoardDetector,
    CalibrationError,
    CharucoBoard,
    calibrate,
    most_different,
    spread,
)
from tests.support.boards import CAMERA, IMAGE_SIZE, photograph_board, varied_poses

BOARD = CharucoBoard()


def views_of(poses, **lens):
    detector = BoardDetector(BOARD)
    found = [detector.detect(photograph_board(BOARD, *pose, **lens)) for pose in poses]
    return [view for view in found if view is not None]


def calibrated(seed, **lens):
    return calibrate(
        views_of(varied_poses(20, seed), **lens),
        BOARD,
        IMAGE_SIZE,
        calibration_id=f"cam_{seed}",
        camera_id="cam",
        source="synthetic",
    )


def test_a_known_camera_is_recovered_from_views_of_the_board():
    result = calibrated(seed=1)

    assert result.fx == pytest.approx(CAMERA[0, 0], rel=0.01)
    assert result.fy == pytest.approx(CAMERA[1, 1], rel=0.01)
    assert (result.cx, result.cy) == pytest.approx((CAMERA[0, 2], CAMERA[1, 2]), abs=8)
    assert result.reprojection_rms_px < 0.5


def test_the_distortion_of_a_wide_lens_is_recovered():
    result = calibrated(seed=1, distortion=(-0.25, 0.08, 0.001, -0.001))

    k1, _, p1, p2, k3 = result.distortion
    assert k1 == pytest.approx(-0.25, abs=0.03)
    assert (p1, p2) == pytest.approx((0.001, -0.001), abs=0.002)
    assert k3 == 0
    assert result.fx == pytest.approx(CAMERA[0, 0], rel=0.01)


def test_the_spread_describes_repeated_calibrations_of_one_camera():
    results = [calibrated(seed) for seed in (1, 2, 3)]

    mean, deviation = spread(results)["fx"]

    assert mean == pytest.approx(CAMERA[0, 0], rel=0.01)
    assert 0 < deviation < 10


def test_too_few_images_with_the_board_are_refused():
    views = views_of(varied_poses(1, seed=1)) * (MIN_VIEWS - 1)

    with pytest.raises(CalibrationError, match=f"in {MIN_VIEWS - 1} images"):
        calibrate(views, BOARD, IMAGE_SIZE, calibration_id="x", camera_id="cam", source="clip")


def test_a_board_that_is_mostly_hidden_gives_no_view():
    image = photograph_board(BOARD, np.zeros(3), np.array([0.0, 0.0, 500.0]))
    detector = BoardDetector(BOARD)
    complete = detector.detect(image)
    image[:, round(np.percentile(complete.corners_px[:, 0], 30)) :] = 128

    assert len(complete.ids) == 40
    assert detector.detect(image) is None


def test_repeated_images_are_dropped_before_the_different_ones():
    different = views_of(varied_poses(5, seed=4))
    same = [different[0]] * 50

    chosen = most_different([*same, *different[1:]], len(different))

    assert {id(view) for view in chosen} == {id(view) for view in different}
