import itertools
from dataclasses import replace

import numpy as np
import pytest

from kinematics_lab.analysis.comparison import Track
from kinematics_lab.analysis.repetitions import KeyFrames, Repetition
from kinematics_lab.analysis.scoring import (
    FRONT_KICK_PROFILE,
    MetricRule,
    RepetitionScore,
    score_repetitions,
    session_score,
)

TIMES = (0, 24, 44, 90)
FPS = 60


def kick(
    times: tuple[int, ...] = TIMES,
    *,
    knee_error: float = 0.0,
    foot_error: float = 0.0,
    side: str = "R",
    facing: int = 1,
) -> tuple[Track, Repetition]:
    """A kick whose knee is `knee_error` degrees and foot `foot_error` leg lengths off."""
    frames = np.arange(times[3] + 1)
    hip = np.interp(frames, times, (0, 80, 95, 0))
    knee = np.interp(frames, times, (10, 110, 5, 10)) + knee_error
    forward = np.interp(frames, times, (0.0, 0.2, 0.9, 0.0)) + foot_error
    up = np.interp(frames, times, (-1.0, -0.4, 0.1, -1.0))
    leg_px = 200.0
    track = Track(
        frame_ids=frames,
        t_s=frames / FPS,
        angles={f"hip_flexion_{side}": hip, f"knee_flexion_{side}": knee},
        ankle_px={side: np.stack([forward * facing, -up], axis=1) * leg_px},
        leg_px={side: np.full(len(frames), leg_px)},
        facing=np.full(len(frames), float(facing)),
    )
    return track, Repetition(side, KeyFrames(*times), 95, 110, 5)


def score(
    attempt: tuple[Track, Repetition],
    reference: tuple[Track, Repetition] | None = None,
    *,
    mirror: bool = False,
) -> RepetitionScore:
    track, rep = attempt
    (result,) = score_repetitions(*(reference or kick()), track, [rep], mirror=mirror)
    return result


def test_an_identical_kick_scores_100_percent() -> None:
    result = score(kick())

    assert result.score == 100
    assert result.coverage == 1
    assert {m.score for m in result.metrics.values()} == {100}


def test_a_growing_error_never_raises_the_score() -> None:
    scores = [score(kick(knee_error=5.0 * i, foot_error=0.05 * i)).score or 0.0 for i in range(15)]

    assert scores[1] == 100  # within every tolerance
    assert all(later <= earlier for earlier, later in itertools.pairwise(scores))
    # The hip is right, so the knee error is halved: at 70° both angle metrics are at 0 %.
    assert scores[-1] == pytest.approx(100 * FRONT_KICK_PROFILE.rules["phase_timing"].weight)


def test_the_score_is_the_weighted_mean_of_the_metric_scores() -> None:
    result = score(kick(knee_error=35, foot_error=0.225))

    # 35° at the knee and 0° at the hip is 17.5° on average, halfway from 5° to 30°.
    assert result.metrics["joint_angle_path"].score == pytest.approx(50)
    assert result.metrics["key_positions"].score == pytest.approx(50)
    assert result.metrics["phase_timing"].score == pytest.approx(100)
    assert result.metrics["foot_path"].score == pytest.approx(50)
    assert result.score == pytest.approx(0.85 * 50 + 0.15 * 100)


def test_the_profile_weights_add_up_to_one() -> None:
    assert sum(rule.weight for rule in FRONT_KICK_PROFILE.rules.values()) == pytest.approx(1)


@pytest.mark.parametrize(
    ("difference", "expected"), [(0, 100), (5, 100), (17.5, 50), (30, 0), (90, 0)]
)
def test_a_metric_score_falls_linearly_from_the_tolerance_to_the_limit(
    difference: float, expected: float
) -> None:
    assert MetricRule(1.0, 5.0, 30.0, "deg").score(difference) == expected


def test_a_slower_extension_changes_the_timing_but_not_the_angle_path() -> None:
    slow = kick((0, 24, 64, 110))

    result = score(slow)

    shares = 100 * np.diff(TIMES) / 90, 100 * np.diff((0, 24, 64, 110)) / 110
    expected = float(np.abs(shares[1] - shares[0]).mean())
    assert result.metrics["phase_timing"].difference == pytest.approx(expected)
    assert result.metrics["joint_angle_path"].difference == pytest.approx(0, abs=0.5)
    assert result.duration_s == pytest.approx(110 / FPS)


def test_every_measurement_names_the_frames_it_comes_from() -> None:
    result = score(kick((0, 12, 22, 45), knee_error=20))

    chamber = next(
        m
        for m in result.metrics["key_positions"].measurements
        if m.name == "knee_flexion at chamber"
    )
    assert (chamber.reference, chamber.attempt) == pytest.approx((110, 130))
    assert chamber.difference == pytest.approx(20)
    assert (chamber.reference_frames, chamber.attempt_frames) == ((24,), (12,))


@pytest.mark.parametrize(
    ("attempt", "reason"),
    [(kick(side="L", facing=1), "side_mismatch"), (kick(facing=-1), "visible_side_mismatch")],
)
def test_a_kick_with_another_leg_or_seen_from_the_other_side_is_refused(
    attempt: tuple[Track, Repetition], reason: str
) -> None:
    result = score(attempt)

    assert result.score is None
    assert result.reason == reason
    assert result.metrics == {}


def test_a_mirrored_kick_is_scored_only_when_asked_for() -> None:
    left = kick(side="L", facing=-1)

    assert score(left).score is None
    assert score(left, mirror=True).score == 100


@pytest.mark.parametrize(("invalid_frames", "has_score"), [(8, True), (40, False)])
def test_too_few_valid_samples_give_no_score(invalid_frames: int, has_score: bool) -> None:
    track, rep = kick()
    gap = slice(50, 50 + invalid_frames)
    for values in (*track.angles.values(), *track.ankle_px.values()):
        values[gap] = np.nan

    result = score((track, rep))

    assert (result.score is not None) == has_score
    assert result.reason == (None if has_score else "low_coverage")
    assert (result.coverage >= FRONT_KICK_PROFILE.min_coverage) == has_score


def test_a_metric_without_valid_samples_is_left_out_of_the_mean() -> None:
    track, rep = kick(knee_error=35)
    track.angles["knee_flexion_R"][list(TIMES[1:3])] = np.nan
    track.angles["hip_flexion_R"][list(TIMES[1:3])] = np.nan

    result = score((track, rep))

    assert result.metrics["key_positions"].score is None
    path = result.metrics["joint_angle_path"].score
    assert path is not None
    assert result.score == pytest.approx((0.40 * path + 0.15 * 100 + 0.15 * 100) / 0.70)


def test_the_session_score_is_the_mean_of_the_scored_repetitions() -> None:
    good = score(kick())
    refused = score(kick(side="L"))

    assert session_score([good, replace(good, score=50.0), refused]) == 75
    assert session_score([refused]) is None
