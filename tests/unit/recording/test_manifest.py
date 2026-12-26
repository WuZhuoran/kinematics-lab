import json
import subprocess
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from kinematics_lab.capture.base import CameraInfo, CaptureStats, DropEvent
from kinematics_lab.recording.manifest import (
    CameraRecord,
    Consent,
    FileRecord,
    ManifestError,
    Movement,
    RunRecord,
    SessionManifest,
    SoftwareRecord,
    new_session_id,
)
from kinematics_lab.storage import session_layout

REPOSITORY = Path(__file__).parents[3]


def make_manifest() -> SessionManifest:
    info = CameraInfo("nicla-01", "Nicla", 640, 480, 18.0, "BGR8", {"jpeg_quality": 50})
    stats = CaptureStats(frames=8, dropped_frames=2, drop_events=[DropEvent("nicla-01", 3, 6)])
    return SessionManifest(
        session_id="2027-02-20T10-15-03Z_taekwondo-front_kick",
        created_utc="2027-02-20T10:15:03+00:00",
        status="complete",
        consent=Consent("C-0007", False, ("recording", "analysis")),
        retention_until=date(2028, 2, 20),
        movement=Movement("taekwondo", "front_kick", planned_reps=5),
        software=SoftwareRecord("0.0.0", "abc1234", "R39.2.2"),
        cameras=(CameraRecord.from_info(info).with_stats(stats),),
        stop_reason="duration",
        files=(FileRecord("raw/nicla-01/frames.parquet", "0" * 64),),
        runs=(RunRecord("r1", "fake-pose-0.0.1@cpu", "fake-pose-0.0.1", "offline"),),
    )


def test_manifest_survives_a_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()

    manifest.save(path)

    assert SessionManifest.load(path) == manifest
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_manifest_lists_missing_frames_and_leaves_calibration_empty(tmp_path):
    path = tmp_path / "manifest.json"

    make_manifest().save(path)

    camera = json.loads(path.read_text())["cameras"][0]
    assert camera["missing_frame_ids"] == [4, 5]
    assert camera["calibration_id"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": "9.9"},
        {"status": "finished"},
        {"retention_until": "next year"},
        {"consent": {"consent_id": "C-0007"}},
    ],
)
def test_loading_rejects_a_manifest_that_does_not_follow_the_schema(tmp_path, change):
    path = tmp_path / "manifest.json"
    make_manifest().save(path)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))

    with pytest.raises(ManifestError, match="manifest"):
        SessionManifest.load(path)


def test_session_id_uses_utc_and_the_movement():
    local = datetime(2027, 2, 20, 12, 15, 3, tzinfo=timezone(timedelta(hours=2)))

    session_id = new_session_id(Movement("taekwondo", "front_kick"), local)

    assert session_id == "2027-02-20T10-15-03Z_taekwondo-front_kick"


@pytest.mark.parametrize("label", ["../escape", "Front Kick", ""])
def test_session_id_rejects_labels_that_are_unsafe_in_a_path(label):
    with pytest.raises(ValueError, match="lower-case"):
        new_session_id(Movement("taekwondo", label), datetime.now(UTC))


def test_session_directory_is_never_reused(tmp_path):
    session = session_layout.create_session(tmp_path, "s1", "nicla-01")

    assert {p.name for p in session.iterdir()} == {"raw", "derived", "annotations", "logs"}
    with pytest.raises(FileExistsError):
        session_layout.create_session(tmp_path, "s1", "nicla-01")


@pytest.mark.parametrize(
    "path",
    [
        "sessions/s1/manifest.json",
        "recordings/sessions/s1/manifest.json",
        "elsewhere/raw/nicla-01/chunk-000000.raw",
        "elsewhere/raw/nicla-01/frames.parquet",
    ],
)
def test_git_ignores_session_files(path):
    result = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=REPOSITORY)

    assert result.returncode == 0
