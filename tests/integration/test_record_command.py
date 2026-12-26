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
from tests.support.fake_pyspin import FakeFlir, FakePySpin, Shot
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


def test_a_session_keeps_json_logs_of_the_application_and_the_machine(tmp_path, video, caplog):
    caplog.set_level(logging.INFO)
    write_register(tmp_path)

    record(tmp_path, video)

    [session] = (tmp_path / "sessions").iterdir()
    messages = [json.loads(line) for line in (session / "logs/app.jsonl").read_text().splitlines()]
    health = [json.loads(line) for line in (session / "logs/health.jsonl").read_text().splitlines()]
    assert "complete after 30 frames" in messages[-1]["message"]
    assert "disk_free_gb" in health[0]


def test_a_flir_session_is_stored_in_its_own_format_with_the_applied_settings(
    tmp_path, monkeypatch
):
    write_register(tmp_path)
    camera = FakeFlir(script=[Shot(i * 1000 / 60) for i in range(5)])
    monkeypatch.setitem(sys.modules, "PySpin", FakePySpin(camera))
    # The fake delivers frames faster than an MP4 can play.
    monkeypatch.setattr(cli, "transcode", lambda *_: 5)

    status = cli.main(
        [
            *("record", "--camera", "flir", "--exposure-us", "2000", "--data-root", str(tmp_path)),
            *("--consent-id", "C-0007", "--label", "front_kick", "--seconds", "1"),
        ]
    )

    assert status == 0
    [session] = (tmp_path / "sessions").iterdir()
    [record_] = SessionManifest.load(session / "manifest.json").cameras
    assert (record_.camera_id, record_.pixel_format, record_.frames) == ("flir-111", "Mono8", 5)
    assert record_.applied_settings["exposure_us"] == 2000
    assert RawFrameReader(session / "raw" / "flir-111").read(4).image.shape == (1024, 1224)


def test_a_saved_flir_profile_is_applied_and_named_in_the_next_session(tmp_path, monkeypatch):
    write_register(tmp_path)
    camera = FakeFlir(script=[Shot(i * 1000 / 60) for i in range(5)])
    monkeypatch.setitem(sys.modules, "PySpin", FakePySpin(camera))
    monkeypatch.setattr(cli, "transcode", lambda *_: 5)
    profile = tmp_path / "camera-profiles" / "side_v1.yaml"

    settings = ["--exposure-us", "2000", "--fps", "50"]
    checked = cli.main(["flir", *settings, "--seconds", "0", "--save-profile", str(profile)])
    recorded = cli.main(
        [
            *("record", "--camera", "flir", "--profile", str(profile)),
            *("--data-root", str(tmp_path), "--consent-id", "C-0007"),
            *("--label", "front_kick", "--seconds", "1"),
        ]
    )

    assert (checked, recorded) == (0, 0)
    [session] = (tmp_path / "sessions").iterdir()
    [record_] = SessionManifest.load(session / "manifest.json").cameras
    assert record_.settings_profile == "side_v1"
    assert record_.frame_rate == 50
    assert record_.applied_settings["exposure_us"] == 2000
    assert record_.applied_settings["gain_auto"] == "Continuous"


def test_a_profile_excludes_single_settings(tmp_path):
    with pytest.raises(SystemExit, match="either --profile"):
        cli.main(["flir", "--profile", str(tmp_path / "side.yaml"), "--fps", "30"])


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
