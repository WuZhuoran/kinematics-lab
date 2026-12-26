import numpy as np
import pytest

from kinematics_lab.analysis.comparison import Track
from kinematics_lab.analysis.hints import Hint, improvement_hints
from kinematics_lab.analysis.repetitions import Repetition
from kinematics_lab.analysis.scoring import FRONT_KICK_PROFILE, score_repetitions
from tests.support.tracks import kick


def hints(attempt: tuple[Track, Repetition], *, mirror: bool = False) -> list[Hint]:
    track, rep = attempt
    (score,) = score_repetitions(*kick(), track, [rep], mirror=mirror)
    return improvement_hints(score, FRONT_KICK_PROFILE)


@pytest.mark.parametrize(
    ("attempt", "text", "frames"),
    [
        (kick(knees=(10, 90, 5, 10)), "Chamber: bend the right knee 20° more", (24,)),
        (kick(knees=(10, 110, 25, 10)), "Full kick: straighten the right knee 20° more", (44,)),
        (kick(hips=(0, 80, 75, 0)), "Full kick: lift the right thigh 20° higher", (44,)),
        (kick(hips=(0, 100, 95, 0)), "Chamber: keep the right thigh 20° lower", (24,)),
    ],
)
def test_the_first_hint_names_phase_body_part_direction_and_amount(
    attempt: tuple[Track, Repetition], text: str, frames: tuple[int, ...]
) -> None:
    first = hints(attempt)[0]

    assert first.text == text
    assert first.attempt_frames == frames
    assert first.reference_frames == frames


def test_a_kick_like_the_reference_gets_no_hint() -> None:
    assert hints(kick()) == []


def test_differences_within_the_tolerance_get_no_hint() -> None:
    assert hints(kick(knee_error=4.9)) == []
    assert hints(kick(knee_error=5.1)) != []


def test_at_most_three_hints_are_given_with_the_largest_loss_first() -> None:
    found = hints(kick(hips=(0, 72, 80, 0), knees=(10, 70, 30, 10)))

    assert [h.text for h in found] == [
        "Chamber: bend the right knee 40° more",
        "Full kick: straighten the right knee 25° more",
        "Full kick: lift the right thigh 15° higher",  # the 8° at the chamber is left out
    ]


def test_differences_beyond_the_limit_are_ordered_by_size() -> None:
    found = hints(kick(knees=(10, 75, 50, 10)))

    assert [round(h.amount) for h in found[:2]] == [45, 35]


def test_a_slow_extension_gets_one_timing_hint_with_its_frames() -> None:
    found = hints(kick((0, 24, 84, 130)))

    timing = [h for h in found if h.unit == "%"]
    assert [h.text for h in timing] == [
        "Extension: be quicker. It takes 46 % of your kick and 22 % of the reference"
    ]
    assert timing[0].attempt_frames == (24, 84)


def test_a_knee_that_stays_bent_during_the_retraction_is_mentioned() -> None:
    track, rep = kick()
    track.angles["knee_flexion_R"][50:] += 30

    (hint,) = hints((track, rep))

    assert hint.phase == "Retraction"
    assert hint.text.startswith("Retraction: straighten the right knee")
    assert hint.attempt_frames == (44, 90)


def test_an_invalid_joint_gets_no_hint() -> None:
    track, rep = kick(knees=(10, 80, 40, 10))
    track.angles["knee_flexion_R"][[24, 44]] = np.nan

    assert not [h for h in hints((track, rep)) if h.phase in ("Chamber", "Full kick")]


def test_a_mirrored_attempt_is_told_about_its_own_leg() -> None:
    left = kick(knees=(10, 90, 5, 10), side="L", facing=-1)

    assert hints(left) == []  # not comparable, so no score and no hints
    assert hints(left, mirror=True)[0].text == "Chamber: bend the left knee 20° more"
