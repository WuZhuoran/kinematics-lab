import math

import pytest

from kinematics_lab.geometry.filters import fold_hip_degrees, one_euro

FRAME_NS = 33_333_333


def test_smoothing_returns_a_new_series_and_leaves_the_raw_values_unchanged() -> None:
    raw: list[float | None] = [10.0, 30.0, 12.0, 28.0, None, 15.0]
    before = list(raw)

    smoothed = one_euro([i * FRAME_NS for i in range(6)], raw)

    assert raw == before
    assert smoothed is not raw
    assert smoothed[1] != raw[1]


def test_invalid_values_stay_invalid_and_restart_the_filter() -> None:
    raw: list[float | None] = [0.0, 0.0, None, 90.0, 90.0]

    smoothed = one_euro([i * FRAME_NS for i in range(5)], raw)

    assert smoothed[2] is None
    assert smoothed[3] == 90.0  # no blending with values before the gap


def test_noise_on_a_constant_signal_is_reduced() -> None:
    raw: list[float | None] = [45.0 + (2.0 if i % 2 else -2.0) for i in range(120)]

    smoothed = one_euro([i * FRAME_NS for i in range(120)], raw)

    tail = [v for v in smoothed[60:] if v is not None]
    assert max(abs(v - 45.0) for v in tail) < 0.5


def test_a_fast_step_is_followed_within_a_few_frames() -> None:
    raw: list[float | None] = [0.0] * 30 + [90.0] * 30

    smoothed = one_euro([i * FRAME_NS for i in range(60)], raw, beta=0.05)

    assert smoothed[35] is not None
    assert math.isclose(smoothed[35], 90.0, abs_tol=5.0)


def test_non_increasing_timestamps_are_rejected() -> None:
    with pytest.raises(ValueError, match="must increase"):
        one_euro([0, 0], [1.0, 2.0])


def test_hip_flexion_stays_continuous_when_the_thigh_passes_180_degrees() -> None:
    assert fold_hip_degrees([170.0, 179.0, -179.0, -170.0]) == [170.0, 179.0, 181.0, 190.0]


def test_one_flipped_hip_value_does_not_shift_the_values_after_it() -> None:
    # The nose crossed the trunk line in the third frame, which negates the angle.
    raw = [66.0, 68.0, -92.0, 91.0, None, -20.0]

    assert fold_hip_degrees(raw) == [66.0, 68.0, 268.0, 91.0, None, -20.0]
