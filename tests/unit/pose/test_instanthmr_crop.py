import math

import numpy as np
import pytest

from kinematics_lab.geometry.conventions import MHR70
from kinematics_lab.pose.instanthmr_backend import crop_square, cut_out


def test_the_crop_is_a_square_around_the_person_and_keeps_the_viewing_angle():
    # A person 433 px tall whose box centre lies 100 px right of the image centre.
    crop = crop_square((380.0, 23.5, 460.0, 456.5), (640, 480), focal_px=800.0, crop_scale=0.9)

    size = 433 / 0.866 * 0.9
    assert (crop.width, crop.height) == pytest.approx((size * 1.2, size * 1.2), abs=2)
    assert crop.left + crop.width / 2 == pytest.approx(420, abs=1)
    assert crop.top + crop.height / 2 == pytest.approx(240, abs=1)
    assert crop.condition == pytest.approx((math.atan(100 / 800), 0.0, size / 800))


def test_cutting_out_scales_the_crop_and_fills_the_outside_with_black():
    image = np.full((100, 100, 3), 50, dtype=np.uint8)
    image[40:60, 40:60] = 200
    # The square reaches 10 px or more over every edge of the image.
    crop = crop_square((0.0, 0.0, 100.0, 100.0), (100, 100), focal_px=100.0, crop_scale=0.866)

    cut = cut_out(image, crop, (288, 288))

    assert cut.shape == (288, 288, 3)
    assert cut[144, 144].tolist() == [200, 200, 200]
    assert cut[144, 60].tolist() == [50, 50, 50]
    assert cut[2, 2].tolist() == [0, 0, 0]
    # 20 of the crop's 120 px are bright.
    assert (cut[144, :, 0] > 125).sum() == pytest.approx(288 * 20 / crop.width, abs=1)


def test_a_mono_image_gives_the_same_crop_as_its_grey_colour_image():
    mono = np.random.default_rng(1).integers(0, 256, (100, 100), dtype=np.uint8)
    crop = crop_square((20.0, 10.0, 70.0, 90.0), (100, 100), focal_px=100.0, crop_scale=0.9)

    from_mono = cut_out(mono, crop, (288, 288))
    from_colour = cut_out(np.stack([mono] * 3, axis=-1), crop, (288, 288))

    assert np.array_equal(from_mono, from_colour)


def test_the_70_joints_are_in_the_order_of_the_model():
    assert len(MHR70.keypoints) == len(set(MHR70.keypoints)) == 70
    positions = {"left_hip": 9, "right_ankle": 14, "right_heel": 20, "right_wrist": 41}
    positions |= {"left_thumb_tip": 42, "left_wrist": 62, "neck": 69}
    assert {name: MHR70.index(name) for name in positions} == positions
