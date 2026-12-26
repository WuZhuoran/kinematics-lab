from pathlib import Path

import cv2
import numpy as np
import pytest

from kinematics_lab.analysis.comparison import (
    Track,
    mean_and_sd,
    summarise,
    time_normalised_curves,
)
from kinematics_lab.analysis.repetitions import KeyFrames, Repetition
from kinematics_lab.cli import main
from tests.support.kick_sessions import write_session
from tests.support.kicks import join, kick_curve, rest


def kick_track(times: tuple[int, ...], fps: float) -> tuple[Track, Repetition]:
    hip, knee = kick_curve(times)
    frames = np.arange(len(hip))
    angles = {"hip_flexion_R": hip, "knee_flexion_R": knee}
    track = Track(frames, frames / fps, angles, {}, {}, np.ones(len(hip)))
    return track, Repetition("R", KeyFrames(*times), 95, 110, 5)


def test_a_kick_at_half_speed_has_the_same_curves_and_twice_the_duration() -> None:
    fast, slow = kick_track((0, 12, 22, 45), 60), kick_track((0, 24, 44, 90), 60)

    fast_curves, slow_curves = time_normalised_curves(*fast), time_normalised_curves(*slow)

    # Straight lines are resampled between frames, so corners differ by up to one frame.
    assert fast_curves["hip_flexion"] == pytest.approx(slow_curves["hip_flexion"], abs=1.5)
    assert summarise(*slow).duration_s == pytest.approx(2 * summarise(*fast).duration_s)
    assert summarise(*fast).hip_peak_deg == pytest.approx(95)
    assert summarise(*fast).knee_range_deg == pytest.approx(105)


def test_an_invalid_frame_leaves_a_gap_in_the_curve_instead_of_a_guess() -> None:
    track, rep = kick_track((0, 20, 40, 100), 60)
    track.angles["knee_flexion_R"][50] = np.nan

    curve = time_normalised_curves(track, rep)["knee_flexion"]

    assert np.flatnonzero(np.isnan(curve)).tolist() == [50]


def test_a_run_of_dropped_frames_is_not_bridged() -> None:
    track, rep = kick_track((0, 20, 40, 100), 60)
    kept = np.r_[0:50, 70:101]  # frames 50 to 69 were dropped, a third of a second
    angles = {name: values[kept] for name, values in track.angles.items()}
    dropped = Track(track.frame_ids[kept], track.t_s[kept], angles, {}, {}, np.ones(len(kept)))

    curve = time_normalised_curves(dropped, rep)["knee_flexion"]

    assert np.flatnonzero(np.isnan(curve)).tolist() == list(range(50, 70))


def test_spread_needs_two_repetitions() -> None:
    assert mean_and_sd([10.0, 14.0, np.nan]) == pytest.approx((12.0, 8**0.5))
    assert np.isnan(mean_and_sd([10.0])[1])


def test_comparing_two_sessions_reports_the_change_and_draws_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    times = (0, 24, 44, 90)
    low = kick_curve(times, hips=(0, 60, 70, 0))
    first = write_session(tmp_path / "a", join(rest(20), low, rest(20)), session_id="before")
    high = kick_curve(times, hips=(0, 80, 100, 0))
    second = write_session(tmp_path / "b", join(rest(20), high, rest(20)), session_id="after")
    capsys.readouterr()

    assert main(["compare", str(first), str(second), "--out", str(tmp_path / "curves.png")]) == 0

    rows = {line.split()[0]: line.split() for line in capsys.readouterr().out.splitlines() if line}
    assert float(rows["hip_peak_deg"][-1]) == pytest.approx(30, abs=3)
    assert float(rows["duration_s"][-1]) == pytest.approx(0, abs=0.05)
    image = cv2.imread(str(tmp_path / "curves.png"))
    for colour in ((255, 170, 60), (60, 170, 255)):
        assert (image == colour).all(axis=-1).any()
