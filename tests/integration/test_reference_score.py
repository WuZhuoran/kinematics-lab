"""TC-I-014 without a camera: record, analyse, segment and score against a reference."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from kinematics_lab import cli
from kinematics_lab.analysis.comparison import CURVE_POINTS
from kinematics_lab.capture.base import CameraSettings, FramePacket
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.recording.manifest import Movement
from kinematics_lab.recording.session import SessionPlan, record_session
from tests.support.fakes import FakeCameraSource, FakePoseEstimator
from tests.support.kicks import FRAME_NS, join, kick_curve, rest
from tests.support.sessions import write_register
from tests.support.skeletons import side_view_person

TIMES = (0, 24, 44, 90)


class KickingEstimator(FakePoseEstimator):
    """A person seen from the side whose legs follow the given curves by frame ID."""

    def __init__(self, curve: tuple[np.ndarray, np.ndarray]) -> None:
        super().__init__()
        self.curve = curve

    def infer(self, frame: FramePacket) -> PoseFrame:
        result = super().infer(frame)
        hip, knee = self.curve
        result.persons = [side_view_person(hip[frame.frame_id], knee[frame.frame_id])]
        return result


def recorded_kick(
    root: Path, session_id: str, peak_knee: float, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Record one kick, run `kinlab analyze` and `kinlab segment`; return the repetitions file."""
    curve = join(rest(20), kick_curve(TIMES, knees=(10, 110, peak_knee, 10)), rest(20))
    write_register(root)
    ticks = iter(range(7_000_000_000, 60_000_000_000, FRAME_NS))
    source = FakeCameraSource(
        range(len(curve[0])), session_id=session_id, clock=lambda: next(ticks)
    )
    plan = SessionPlan(root, session_id, "C-0007", Movement("taekwondo", "front_kick"), 60.0)
    session = record_session(source, CameraSettings(), plan).directory
    estimator = KickingEstimator(curve)
    key = estimator.manifest.key
    monkeypatch.setattr(cli, "create_estimator", lambda *_, **__: estimator)
    monkeypatch.setattr(cli, "load_registry", lambda _: {key: estimator.manifest})
    assert cli.main(["analyze", str(session), "--model", key, "--weights-dir", "unused"]) == 0
    assert cli.main(["segment", str(session), "--view", "side"]) == 0
    [repetitions] = session.glob("derived/fake-01/repetitions__*.json")
    return repetitions


def test_a_recorded_attempt_is_scored_against_a_recorded_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = recorded_kick(tmp_path, "reference", 5, monkeypatch)
    attempt = recorded_kick(tmp_path, "attempt", 40, monkeypatch)

    assert cli.main(["score", str(reference), str(attempt)]) == 0
    assert cli.main(["score", str(reference), str(reference)]) == 0

    [stored] = (tmp_path / "sessions" / "attempt" / "derived").glob("comparison__*.json")
    [itself] = (tmp_path / "sessions" / "reference" / "derived").glob("comparison__*.json")
    result = json.loads(stored.read_text(encoding="utf-8"))
    assert json.loads(itself.read_text(encoding="utf-8"))["score"] == 100
    assert 50 < result["score"] < 100
    [repetition] = result["repetitions"]
    knee = next(
        m
        for m in repetition["metrics"]["key_positions"]["measurements"]
        if m["name"] == "knee_flexion at peak"
    )
    # Smoothing takes the sharp corner off both peaks, so the difference is a little below 35°.
    assert knee["difference"] == pytest.approx(35, abs=6)


def test_the_differences_of_two_recorded_kicks_are_rendered_as_a_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = recorded_kick(tmp_path, "reference", 5, monkeypatch)
    attempt = recorded_kick(tmp_path, "attempt", 40, monkeypatch)
    out = tmp_path / "differences.mp4"

    status = cli.main(["differences", str(reference), str(attempt), "--ghost", "--out", str(out)])

    assert status == 0
    capture = cv2.VideoCapture(str(out))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == CURVE_POINTS
    capture.release()
