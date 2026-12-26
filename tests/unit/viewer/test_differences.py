import json
from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.analysis.hints import improvement_hints
from kinematics_lab.capture.base import FramePacket
from kinematics_lab.cli import main
from kinematics_lab.storage.pose_store import read_pose2d
from kinematics_lab.storage.repetition_store import load_track, read_repetitions
from kinematics_lab.storage.score_store import compare_with_reference
from kinematics_lab.viewer.differences import GHOST, OUTSIDE, DifferenceView, ShownRepetition
from kinematics_lab.viewer.player import FrameMismatchError
from tests.support.kick_sessions import write_session
from tests.support.kicks import FRAME_NS, join, kick_curve, rest

SIZE = 600


class BlackFrames:
    """Black images with the identity of a synthetic session, `delay_ns` late."""

    fps = 60.0

    def __init__(self, session_id: str, delay_ns: int = 0) -> None:
        self.session_id = session_id
        self.delay_ns = delay_ns

    def __len__(self) -> int:
        return 1000

    def index_of(self, frame_id: int) -> int:
        return frame_id

    def read(self, index: int) -> FramePacket:
        return FramePacket(
            session_id=self.session_id,
            camera_id="cam",
            frame_id=index,
            timestamp_ns=index * FRAME_NS + self.delay_ns,
            timestamp_source="replay_original",
            image=np.zeros((SIZE, SIZE, 3), dtype=np.uint8),
            pixel_format="BGR8",
        )


def session(
    directory: Path, name: str, times: tuple[int, ...], peak_knee: float, facing: int = 1
) -> Path:
    curve = join(rest(20), kick_curve(times, knees=(10, 110, peak_knee, 10)), rest(20))
    return write_session(
        directory / name / "derived" / "cam", curve, session_id=name, facing=facing
    )


def make_view(
    reference: Path, attempt: Path, *, delay_ns: int = 0, mirrored: bool = False
) -> DifferenceView:
    result = compare_with_reference(reference, attempt, mirror=mirrored)
    score = result.repetitions[0]
    shown = []
    for path, frames in (
        (reference, BlackFrames("reference")),
        (attempt, BlackFrames("attempt", delay_ns)),
    ):
        data = read_repetitions(path)
        poses = read_pose2d(path.with_name(data.poses_file))
        shown.append(ShownRepetition(frames, poses, load_track(path, data), data.repetitions[0]))
    hints = improvement_hints(score, result.profile)
    return DifferenceView(*shown, score, hints, result.profile, min_score=0.3, mirrored=mirrored)


@pytest.fixture
def slow_bent_kick(tmp_path: Path) -> DifferenceView:
    """An attempt at half speed whose knee stays bent at the peak."""
    reference = session(tmp_path, "reference", (0, 24, 44, 90), 5)
    return make_view(reference, session(tmp_path, "attempt", (0, 48, 88, 180), 40))


def shows(image: np.ndarray, colour: tuple[int, int, int]) -> bool:
    return bool((np.abs(image.astype(int) - colour) < 12).all(axis=-1).any())


def attempt_panel(image: np.ndarray) -> np.ndarray:
    return image[:480, 480:960]


def test_both_sides_show_the_same_point_of_the_kick(slow_bent_kick: DifferenceView) -> None:
    reference, attempt = slow_bent_kick._shown
    peaks = [shown.repetition.key_frames.peak for shown in (reference, attempt)]

    step = slow_bent_kick.step_of(peaks[1])

    assert peaks[1] > 1.5 * peaks[0]
    assert abs(slow_bent_kick.frame_id(0, step) - peaks[0]) <= 1
    assert abs(slow_bent_kick.frame_id(1, step) - peaks[1]) <= 1


def test_the_bent_knee_is_circled_at_the_peak_but_not_at_the_start(
    slow_bent_kick: DifferenceView,
) -> None:
    peak = slow_bent_kick.step_of(slow_bent_kick._shown[1].repetition.key_frames.peak)

    assert slow_bent_kick.outside["knee_flexion"][peak]
    assert shows(attempt_panel(slow_bent_kick.render(peak)), OUTSIDE)
    assert not slow_bent_kick.outside["knee_flexion"][0]
    assert not shows(attempt_panel(slow_bent_kick.render(0)), OUTSIDE)


def test_the_reference_skeleton_is_drawn_over_the_attempt_only_on_request(
    slow_bent_kick: DifferenceView,
) -> None:
    assert not shows(attempt_panel(slow_bent_kick.render(50)), GHOST)
    assert shows(attempt_panel(slow_bent_kick.render(50, ghost=True)), GHOST)


def test_the_ghost_of_an_identical_mirrored_kick_covers_the_attempt(tmp_path: Path) -> None:
    times = (0, 24, 44, 90)
    reference = session(tmp_path, "reference", times, 5)
    attempt = session(tmp_path, "attempt", times, 5, facing=-1)
    content = json.loads(attempt.read_text(encoding="utf-8"))
    content["repetitions"][0]["side"] = "R"  # both legs move alike, so either leg can be named
    attempt.write_text(json.dumps(content), encoding="utf-8")

    view = make_view(reference, attempt, mirrored=True)
    legs = attempt_panel(view.render(50, ghost=True))[250:]  # below the hips

    # The ghost is drawn last, so nothing of the green attempt skeleton stays visible.
    assert shows(legs, GHOST)
    assert not shows(legs, (80, 220, 80))


def test_jumps_stop_at_the_frames_behind_every_hint(slow_bent_kick: DifferenceView) -> None:
    visited = [0]
    while (step := slow_bent_kick.jump_target(visited[-1], forward=True)) != visited[-1]:
        visited.append(step)

    hinted = {
        slow_bent_kick.step_of(frame)
        for hint in slow_bent_kick._hints
        for frame in hint.attempt_frames
    }
    assert hinted
    assert hinted <= set(visited)
    assert slow_bent_kick.jump_target(visited[-1], forward=False) == visited[-2]


def test_a_video_that_is_not_the_analysed_one_is_refused(tmp_path: Path) -> None:
    reference = session(tmp_path, "reference", (0, 24, 44, 90), 5)
    view = make_view(reference, reference_copy(tmp_path), delay_ns=FRAME_NS)

    with pytest.raises(FrameMismatchError, match="not the analysed frame"):
        view.render(0)


def reference_copy(tmp_path: Path) -> Path:
    return session(tmp_path, "attempt", (0, 24, 44, 90), 5)


def test_the_command_asks_for_a_video_when_nothing_was_recorded(tmp_path: Path) -> None:
    reference = session(tmp_path, "reference", (0, 24, 44, 90), 5)

    with pytest.raises(SystemExit, match="give its video file"):
        main(["differences", str(reference), str(reference), "--out", str(tmp_path / "out.mp4")])
