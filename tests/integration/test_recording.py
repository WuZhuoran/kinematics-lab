"""Recording through the real recorder process, with synthetic frames."""

import hashlib
import logging
import os
import shutil
import signal
import sys
import threading

import numpy as np
import pytest

from kinematics_lab.capture.base import CameraSettings, CaptureError, EndOfStream, iter_frames
from kinematics_lab.recording import session as session_module
from kinematics_lab.recording.disk_space import DiskSpaceError
from kinematics_lab.recording.live_queue import LiveQueue
from kinematics_lab.recording.manifest import Movement, SessionManifest
from kinematics_lab.recording.raw_frames import RawFrameReader, RawFramesError
from kinematics_lab.recording.recorder import Recorder, RecorderError, RecordingOverrunError
from kinematics_lab.recording.session import SessionPlan, record_session
from kinematics_lab.recording.transcode import transcode
from kinematics_lab.storage.consent import ConsentError
from tests.support.fakes import FakeCameraSource
from tests.support.sessions import write_register

FRAME_BYTES = 8 * 6 * 3


@pytest.fixture
def plan(tmp_path):
    write_register(tmp_path)
    return SessionPlan(tmp_path, "test-session", "C-0007", Movement("taekwondo", "kick"), 60.0)


def record(plan, source, **options):
    return record_session(source, CameraSettings(), plan, **options)


def raw_directory(session):
    return session.directory / "raw" / "fake-01"


def test_every_frame_is_stored_with_its_identity_and_pixels(plan):
    session = record(plan, FakeCameraSource(range(300)))

    frames = RawFrameReader(raw_directory(session))
    stored = [frames.read(i) for i in range(len(frames))]
    assert [p.frame_id for p in stored] == list(range(300))
    assert all((p.image == p.frame_id % 256).all() for p in stored)
    assert session.manifest.status == "complete"
    assert session.manifest.stop_reason == "end_of_stream"


def test_recording_keeps_every_frame_when_inference_is_slow(plan):
    live = LiveQueue(size=2)
    analysed = []
    first_frame_taken = threading.Event()
    recording_done = threading.Event()

    def slow_inference() -> None:
        while True:
            try:
                packet = live.get(timeout_s=10)
            except EndOfStream:
                return
            analysed.append(packet.frame_id)
            first_frame_taken.set()
            recording_done.wait(timeout=30)

    def hand_over(packet) -> None:
        live.put(packet)
        first_frame_taken.wait(timeout=10)

    worker = threading.Thread(target=slow_inference)
    worker.start()
    session = record(plan, FakeCameraSource(range(100)), on_frame=hand_over)
    recording_done.set()
    live.close()
    worker.join()

    assert session.recorder.frames == 100
    assert analysed == [0, 98, 99]
    assert live.discarded_frame_ids == list(range(1, 98))


def test_the_manifest_describes_drops_files_and_checksums(plan):
    session = record(plan, FakeCameraSource([0, 1, 4, 5]))

    manifest = SessionManifest.load(session.directory / "manifest.json")
    assert manifest == session.manifest
    assert manifest.cameras[0].missing_frame_ids == (2, 3)
    assert {f.path for f in manifest.files} == {
        "raw/fake-01/chunk-000000.raw",
        "raw/fake-01/frames.parquet",
    }
    for record_ in manifest.files:
        content = (session.directory / record_.path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == record_.sha256


def test_frames_continue_in_a_new_chunk_when_one_is_full(tmp_path):
    source = FakeCameraSource(range(10))
    with Recorder(tmp_path, "s", "fake-01", FRAME_BYTES, chunk_bytes=4 * FRAME_BYTES) as recorder:
        for packet in iter_frames(source):
            recorder.write(packet)

    assert sorted(p.stat().st_size for p in tmp_path.glob("*.raw")) == [
        2 * FRAME_BYTES,
        4 * FRAME_BYTES,
        4 * FRAME_BYTES,
    ]
    frames = RawFrameReader(tmp_path)
    assert [int(frames.read(i).image[0, 0, 0]) for i in range(10)] == list(range(10))


def test_recording_is_refused_before_the_camera_opens_without_consent(plan, tmp_path):
    write_register(tmp_path, uses="analysis")
    source = FakeCameraSource(range(3))

    with pytest.raises(ConsentError, match="does not cover recording"):
        record(plan, source)

    assert source.stats().frames == 0
    assert not (tmp_path / "sessions").exists()


def test_recording_is_refused_when_the_planned_duration_does_not_fit(plan, tmp_path, monkeypatch):
    usage = shutil.disk_usage(tmp_path)._replace(free=session_module.RESERVE_BYTES)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage)

    with pytest.raises(DiskSpaceError):
        record(plan, FakeCameraSource(range(3)))

    assert not (tmp_path / "sessions").exists()


def test_recording_stops_cleanly_when_asked(plan):
    stop = threading.Event()

    def stop_at_frame_9(packet) -> None:
        if packet.frame_id == 9:
            stop.set()

    session = record(plan, FakeCameraSource(range(1000)), stop=stop, on_frame=stop_at_frame_9)

    assert (session.manifest.status, session.manifest.stop_reason) == ("complete", "stopped")
    assert session.recorder.frames == 10


def test_a_camera_failure_keeps_the_frames_stored_so_far(plan):
    class FailingSource(FakeCameraSource):
        def read(self, timeout_s=1.0):
            if self.stats().frames == 5:
                raise CaptureError("cable unplugged")
            return super().read(timeout_s)

    session = record(plan, FailingSource(range(100)))

    assert session.manifest.status == "failed"
    assert session.manifest.stop_reason == "capture_error: cable unplugged"
    assert len(RawFrameReader(raw_directory(session))) == 5


@pytest.mark.skipif(sys.platform == "win32", reason="pauses the recorder with SIGSTOP")
def test_a_stalled_disk_raises_an_alarm_and_loses_no_queued_frame(tmp_path, caplog):
    source = FakeCameraSource(range(100))
    slot = FRAME_BYTES + 1024
    with Recorder(tmp_path, "s", "fake-01", FRAME_BYTES, buffer_bytes=10 * slot) as recorder:
        os.kill(recorder.pid, signal.SIGSTOP)
        with caplog.at_level(logging.WARNING):
            for _ in range(10):
                recorder.write(source.read())
        with pytest.raises(RecordingOverrunError, match="frame_id 10 can't be stored"):
            recorder.write(source.read())
        os.kill(recorder.pid, signal.SIGCONT)
        result = recorder.close()

    assert "5 of 10 buffered frames wait for the disk" in caplog.text
    assert (result.frames, result.max_depth, result.overrun_alarms) == (10, 10, 1)
    assert len(RawFrameReader(tmp_path)) == 10


@pytest.mark.skipif(sys.platform == "win32", reason="kills the recorder with SIGKILL")
def test_a_dead_recorder_process_is_reported(tmp_path):
    recorder = Recorder(tmp_path, "s", "fake-01", FRAME_BYTES)

    def write_until_it_fails() -> None:
        for packet in iter_frames(FakeCameraSource(range(100_000))):
            recorder.write(packet)

    os.kill(recorder.pid, signal.SIGKILL)

    with pytest.raises(RecorderError, match="died"):
        write_until_it_fails()


@pytest.mark.parametrize("pixel_format", ["BGR8", "Mono8"])
def test_the_mp4_has_as_many_frames_as_the_recording(plan, pixel_format):
    ticks = iter(range(0, 10**12, 33_000_000))
    source = FakeCameraSource(
        range(45), width=64, height=48, pixel_format=pixel_format, clock=lambda: next(ticks)
    )
    session = record(plan, source)
    out = session.directory / "derived" / "fake-01" / "video.mp4"

    count = transcode(raw_directory(session), out)

    assert count == 45
    assert len(RawFrameReader(raw_directory(session))) == 45


def test_a_shortened_chunk_is_reported(plan):
    session = record(plan, FakeCameraSource(range(3)))
    chunk = raw_directory(session) / "chunk-000000.raw"
    np.fromfile(chunk, np.uint8)[:-1].tofile(chunk)

    with pytest.raises(RawFramesError, match="cannot read frame 2"):
        RawFrameReader(raw_directory(session)).read(2)
