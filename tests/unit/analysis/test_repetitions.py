from dataclasses import replace

import numpy as np
import pytest

from kinematics_lab.analysis.repetitions import segment_front_kicks
from tests.support.kicks import KICK_TIMES, join, kick_curve, rest, samples


def test_five_noisy_kicks_are_found_within_two_frames_and_a_partial_kick_is_rejected() -> None:
    pause, partial = rest(60), kick_curve(hips=(0, 80, 40, 0), knees=(10, 110, 60, 10))
    kick = kick_curve()
    hip, knee = join(
        rest(30), kick, rest(30), kick, partial, kick, pause, kick, rest(10), kick, rest(30)
    )
    n = len(kick[0])
    offsets = [30, 60 + n, 60 + 3 * n, 120 + 4 * n, 130 + 5 * n]
    noise = np.random.default_rng(0).normal(0, 1.5, (2, len(hip)))

    reps = segment_front_kicks(samples((hip + noise[0], knee + noise[1])))

    assert [r.side for r in reps] == ["R"] * 5
    for rep, offset in zip(reps, offsets, strict=True):
        # At rest until the knee passes 45°, 4.2 frames into the kick and 5.1 before its end.
        expected = [offset + 4, offset + KICK_TIMES[1], offset + KICK_TIMES[2], offset + 40]
        found = [rep.frames.start, rep.frames.chamber, rep.frames.peak, rep.frames.end]
        assert np.abs(np.subtract(found, expected)).max() <= 2


def test_peak_angles_come_from_the_key_frames() -> None:
    (rep,) = segment_front_kicks(samples(join(rest(10), kick_curve(), rest(10)), side="L"))

    assert rep.side == "L"
    assert rep.max_hip_flexion_deg == pytest.approx(95)
    assert rep.chamber_knee_flexion_deg == pytest.approx(110)
    assert rep.peak_knee_flexion_deg == pytest.approx(5)


def test_a_kick_copied_onto_the_hidden_leg_counts_once_for_the_higher_leg() -> None:
    kick = join(rest(10), kick_curve(), rest(10))
    copy = join(rest(10), kick_curve(hips=(0, 70, 85, 0)), rest(10))

    reps = segment_front_kicks(samples(kick, side="R", other=copy))

    assert [r.side for r in reps] == ["R"]


@pytest.mark.parametrize(("missing_frames", "expected_kicks"), [(6, 1), (30, 0)])
def test_a_kick_survives_a_short_gap_but_not_a_long_one(
    missing_frames: int, expected_kicks: int
) -> None:
    kick = join(rest(10), kick_curve((0, 40, 60, 120)), rest(10))
    data = samples(kick)
    for i in range(20, 20 + missing_frames):
        data[i] = replace(data[i], angles=[])

    assert len(segment_front_kicks(data)) == expected_kicks


def test_a_kick_cut_off_by_the_end_of_the_clip_is_not_counted() -> None:
    hip, knee = join(rest(10), kick_curve())

    assert segment_front_kicks(samples((hip[:35], knee[:35]))) == []
