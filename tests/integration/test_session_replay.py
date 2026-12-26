"""TC-U-004: a recorded session replays with its original identity."""

import json

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest

from kinematics_lab import cli
from kinematics_lab.capture.base import CameraSettings, CaptureError, iter_frames, opened
from kinematics_lab.capture.file_source import Pacer
from kinematics_lab.capture.session_source import RecordedSessionSource
from kinematics_lab.recording.manifest import Movement, SessionManifest
from kinematics_lab.recording.session import SessionPlan, record_session
from kinematics_lab.storage.pose_store import read_angles, read_pose2d
from kinematics_lab.viewer.frames import SessionFrames
from tests.support.conformance import assert_camera_source_conforms
from tests.support.fakes import FakeCameraSource, FakePoseEstimator, fake_monocular_pose
from tests.support.sessions import write_register

FRAME_IDS = [0, 1, 2, 5, 6]
STEP_NS = 40_000_000


def record_fake_session(root, uses="recording analysis"):
    """Record five frames 40 ms apart, with frames 3 and 4 missing."""
    write_register(root, uses=uses)
    ticks = iter(range(7_000_000_000, 8_000_000_000, STEP_NS))
    source = FakeCameraSource(FRAME_IDS, session_id="s1", clock=lambda: next(ticks))
    plan = SessionPlan(root, "s1", "C-0007", Movement("taekwondo", "kick"), 60.0)
    return record_session(source, CameraSettings(), plan).directory


def test_replay_returns_the_recorded_ids_timestamps_and_pixels(tmp_path):
    source = RecordedSessionSource(record_fake_session(tmp_path))

    packets = assert_camera_source_conforms(source)

    assert [p.frame_id for p in packets] == FRAME_IDS
    assert [p.timestamp_ns for p in packets] == [7_000_000_000 + i * STEP_NS for i in range(5)]
    assert {p.timestamp_source for p in packets} == {"host_monotonic"}
    assert all(np.array_equal(p.image, np.full((6, 8, 3), p.frame_id)) for p in packets)


def test_replay_reports_the_drops_of_the_recording(tmp_path):
    source = RecordedSessionSource(record_fake_session(tmp_path))

    with opened(source, CameraSettings()):
        list(iter_frames(source))

    [event] = source.stats().drop_events
    assert list(event.missing_frame_ids) == [3, 4]


def test_the_viewer_finds_a_frame_by_id_when_earlier_frames_were_dropped(tmp_path):
    frames = SessionFrames(record_fake_session(tmp_path) / "raw" / "fake-01")

    assert frames.read(frames.index_of(5)).frame_id == 5
    assert frames.read(frames.index_of(3)).frame_id == 5  # dropped: the next frame


def test_replay_can_keep_the_original_pace(tmp_path):
    waits = []
    pacer = Pacer(clock=lambda: 0, sleep=waits.append)
    source = RecordedSessionSource(record_fake_session(tmp_path), pacer=pacer)

    with opened(source, CameraSettings()):
        list(iter_frames(source))

    assert waits == pytest.approx([0.04, 0.08, 0.12, 0.16])


def test_an_unknown_camera_is_rejected_with_the_available_ones(tmp_path):
    session = record_fake_session(tmp_path)

    with pytest.raises(CaptureError, match="fake-01"):
        RecordedSessionSource(session, camera_id="flir-01")


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    estimator = FakePoseEstimator()
    monkeypatch.setattr(cli, "create_estimator", lambda *_, **__: estimator)
    monkeypatch.setattr(
        cli, "load_registry", lambda _: {estimator.manifest.key: estimator.manifest}
    )
    return estimator


def analyze(session, *options):
    key = FakePoseEstimator().manifest.key
    return cli.main(["analyze", str(session), "--model", key, "--weights-dir", "unused", *options])


def test_analysing_a_session_stores_poses_by_original_frame_id_and_the_run(tmp_path, fake_model):
    session = record_fake_session(tmp_path)

    status = analyze(session)

    assert status == 0
    [pose_file] = session.glob("derived/fake-01/pose2d__*.parquet")
    poses = read_pose2d(pose_file)
    assert {key: float(pose.persons[0].keypoints_px[0, 0]) for key, (pose, _) in poses.items()} == {
        ("s1", "fake-01", frame_id): float(frame_id) for frame_id in FRAME_IDS
    }
    [run] = SessionManifest.load(session / "manifest.json").runs
    [results] = session.glob("derived/results__*.json")
    assert json.loads(results.read_text())["run_id"] == run.run_id
    assert (run.model_id, run.mode) == (fake_model.model_id, "offline")


@pytest.fixture
def fake_model_3d(monkeypatch):
    class FakeMonocular:
        def warmup(self):
            pass

        model_id = "fake-3d-1.0@fake-cpu"
        estimate = staticmethod(fake_monocular_pose)

    monkeypatch.setattr(cli, "create_monocular_estimator", lambda *_, **__: FakeMonocular())


@pytest.mark.usefixtures("fake_model", "fake_model_3d")
def test_3d_estimates_are_stored_apart_from_the_2d_results(tmp_path):
    session = record_fake_session(tmp_path)

    status = analyze(session, "--model-3d", "fake-3d-1.0", "--focal-px", "800")

    assert status == 0
    derived = session / "derived/fake-01"
    joints = pq.read_table(derived / "monocular3d__fake-3d-1.0@fake-cpu.parquet").to_pylist()
    assert [row["frame_id"] for row in joints[::70]] == FRAME_IDS
    assert {row["space"] for row in joints} == {"monocular_estimate"}
    [angles_2d] = derived.glob("angles__*.parquet")
    [angles_3d] = derived.glob("monocular_angles__*.parquet")
    by_frame = read_angles(angles_3d, smoothed=False)
    knee = {a.name: a for a in by_frame["s1", "fake-01", 5]}["knee_flexion_R"]
    assert (knee.value_deg, knee.space) == (pytest.approx(60, abs=0.01), "monocular_estimate")
    flat = [a for frame in read_angles(angles_2d, smoothed=False).values() for a in frame]
    assert {a.space for a in flat} == {"image_plane"}
    [run] = SessionManifest.load(session / "manifest.json").runs
    assert run.monocular_model_id == "fake-3d-1.0@fake-cpu"
    [results] = session.glob("derived/results__*.json")
    assert json.loads(results.read_text())["monocular_3d"]["focal_length_assumed"] is False


@pytest.mark.usefixtures("fake_model", "fake_model_3d")
def test_the_replay_labels_the_3d_angles_of_the_latest_run_as_an_estimate(tmp_path, monkeypatch):
    drawn = []
    put_text = cv2.putText
    monkeypatch.setattr(
        cv2,
        "putText",
        lambda image, text, *rest: drawn.append(text) or put_text(image, text, *rest),
    )
    session = record_fake_session(tmp_path)

    analyze(session, "--model-3d", "fake-3d-1.0")
    cli.main(["render", str(session), "--out", str(tmp_path / "with.mp4")])
    with_estimate = [" ".join(text.split()) for text in drawn]
    drawn.clear()
    analyze(session)
    cli.main(["render", str(session), "--out", str(tmp_path / "without.mp4")])

    label = "3D estimate from one camera (deg)"
    assert with_estimate.count(label) == len(FRAME_IDS)
    assert with_estimate.count("knee_flexion_R 60.0") == len(FRAME_IDS)
    assert label not in drawn


def test_a_session_with_dropped_frames_is_rendered_from_its_latest_run(tmp_path, fake_model):
    session = record_fake_session(tmp_path)
    analyze(session)
    out = tmp_path / "review.mp4"

    # render_frame raises FrameMismatchError if a pose belongs to another frame.
    status = cli.main(["render", str(session), "--out", str(out)])

    assert status == 0
    capture = cv2.VideoCapture(str(out))
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == len(FRAME_IDS)
    capture.release()


def test_the_framing_check_names_the_frames_of_an_analysed_session(tmp_path, fake_model, capsys):
    session = record_fake_session(tmp_path)
    analyze(session)

    # In frame N of the 8 x 6 image, all keypoints sit at (N, N); the margin is 0.3 px.
    status = cli.main(["framing", str(session)])

    assert status == 1
    assert "nose near the border: 2 frames, first 0, last 6" in capsys.readouterr().out


def test_rendering_a_session_that_was_not_analysed_says_what_to_do(tmp_path):
    session = record_fake_session(tmp_path)

    with pytest.raises(SystemExit, match="run kinlab analyze first"):
        cli.main(["render", str(session), "--out", str(tmp_path / "review.mp4")])


def test_analysis_is_refused_when_consent_covers_only_recording(tmp_path, fake_model, capsys):
    session = record_fake_session(tmp_path, uses="recording")

    status = analyze(session)

    assert status == 1
    assert "consent C-0007 does not cover it" in capsys.readouterr().out
    assert not list(session.glob("derived/fake-01/*"))
