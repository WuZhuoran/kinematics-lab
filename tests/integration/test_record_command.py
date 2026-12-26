"""`kinlab record` with a synthetic video, the real recorder and a fake pose model."""

import json
import logging
import sys

import cv2
import numpy as np
import pytest

from kinematics_lab import cli
from kinematics_lab.recording.manifest import SessionManifest
from kinematics_lab.recording.raw_frames import RawFrameReader
from tests.support.fakes import FakePoseEstimator
from tests.support.sessions import write_register

FRAMES = 30


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 60.0, (64, 48))
    for i in range(FRAMES):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


@pytest.fixture
def fake_model(monkeypatch):
    estimator = FakePoseEstimator()
    monkeypatch.setattr(cli, "create_estimator", lambda *_, **__: estimator)
    monkeypatch.setattr(
        cli, "load_registry", lambda _: {estimator.manifest.key: estimator.manifest}
    )
    return estimator.manifest.key


def record(root, video, *options):
    command = ["record", "--camera", "file", "--video", str(video), "--data-root", str(root)]
    return cli.main([*command, "--consent-id", "C-0007", "--label", "front_kick", *options])


def test_a_live_session_stores_all_frames_and_accounts_for_every_inference(
    tmp_path, video, fake_model
):
    write_register(tmp_path)

    status = record(
        tmp_path, video, "--model", fake_model, "--weights-dir", "x", "--slow-inference-ms", "50"
    )

    assert status == 0
    [session] = (tmp_path / "sessions").iterdir()
    assert len(RawFrameReader(session / "raw" / "file-01")) == FRAMES
    report = json.loads((session / "logs" / "performance.json").read_text())
    assert report["frames_recorded"] == FRAMES
    assert report["frames_discarded"] > 0
    assert report["frames_inferred"] + report["frames_discarded"] == FRAMES
    assert len(report["discarded_frame_ids"]) == report["frames_discarded"]
    assert report["latency_ms"] is None
    [run] = SessionManifest.load(session / "manifest.json").runs
    assert run.mode == "live"
    assert len(list(session.glob("derived/file-01/pose2d__*__live.parquet"))) == 1


def test_a_session_recorded_with_a_window_is_the_same_as_one_without(
    tmp_path, video, fake_model, monkeypatch
):
    write_register(tmp_path)
    shown = []
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "imshow", lambda _, canvas: shown.append(canvas.shape))
    monkeypatch.setattr(cv2, "waitKey", lambda _: -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    status = record(tmp_path, video, "--show", "--model", fake_model, "--weights-dir", "x")

    assert status == 0
    assert shown
    [session] = (tmp_path / "sessions").iterdir()
    assert len(RawFrameReader(session / "raw" / "file-01")) == FRAMES
    report = json.loads((session / "logs" / "performance.json").read_text())
    assert report["frames_inferred"] + report["frames_discarded"] == FRAMES


def test_a_session_keeps_json_logs_of_the_application_and_the_machine(tmp_path, video, caplog):
    caplog.set_level(logging.INFO)
    write_register(tmp_path)

    record(tmp_path, video)

    [session] = (tmp_path / "sessions").iterdir()
    messages = [json.loads(line) for line in (session / "logs/app.jsonl").read_text().splitlines()]
    health = [json.loads(line) for line in (session / "logs/health.jsonl").read_text().splitlines()]
    assert "complete after 30 frames" in messages[-1]["message"]
    assert "disk_free_gb" in health[0]


def test_live_analysis_needs_consent_for_analysis(tmp_path, video, fake_model, capsys):
    write_register(tmp_path, uses="recording")

    status = record(tmp_path, video, "--model", fake_model, "--weights-dir", "x")

    assert status == 1
    assert "does not cover analysis" in capsys.readouterr().out
    assert not (tmp_path / "sessions").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_session_files_are_closed_to_other_users(tmp_path, video):
    write_register(tmp_path)

    record(tmp_path, video)

    [session] = (tmp_path / "sessions").iterdir()
    for path in [session, *session.rglob("*")]:
        assert path.stat().st_mode & 0o007 == 0, path
