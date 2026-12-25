"""Sustained recording at the planned FLIR data rate, with synthetic frames.

Needs the Jetson's SSD but no camera. Set `KINLAB_TEST_DATA_ROOT` to a directory
on the disk under test with about 80 GB free, and `KINLAB_SOAK_SECONDS` for a
shorter run. The recording is deleted afterwards.
"""

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureStats,
    FramePacket,
    host_monotonic_ns,
)
from kinematics_lab.recording.manifest import Movement
from kinematics_lab.recording.raw_frames import RawFrameReader
from kinematics_lab.recording.session import SessionPlan, record_session
from tests.support.sessions import write_register

WIDTH, HEIGHT, FPS = 1920, 1080, 60


class PacedNoiseSource:
    """Delivers raw 8-bit noise images at a fixed rate, like a free-running camera."""

    camera_id = "synthetic-01"

    def __init__(self, session_id: str) -> None:
        random = np.random.default_rng(0)
        self._images = [random.integers(0, 256, (HEIGHT, WIDTH), dtype=np.uint8) for _ in range(8)]
        self._session_id = session_id
        self._stats = CaptureStats()
        self._start_ns = 0
        self.max_late_ms = 0.0

    def open(self, settings: CameraSettings) -> CameraInfo:
        return CameraInfo(self.camera_id, "synthetic", WIDTH, HEIGHT, float(FPS), "BayerRG8")

    def read(self, timeout_s: float = 1.0) -> FramePacket:
        frame_id = self._stats.frames
        if frame_id == 0:
            self._start_ns = host_monotonic_ns()
        due_ns = self._start_ns + frame_id * 1_000_000_000 // FPS
        wait_ns = due_ns - host_monotonic_ns()
        if wait_ns > 0:
            time.sleep(wait_ns / 1e9)
        self.max_late_ms = max(self.max_late_ms, -wait_ns / 1e6)
        self._stats.frames += 1
        return FramePacket(
            session_id=self._session_id,
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp_ns=host_monotonic_ns(),
            timestamp_source="host_monotonic",
            image=self._images[frame_id % len(self._images)],
            pixel_format="BayerRG8",
        )

    def close(self) -> None:
        pass

    def stats(self) -> CaptureStats:
        return self._stats


@pytest.mark.hardware
@pytest.mark.soak
def test_the_recorder_sustains_1080p60_raw_without_losing_a_frame():
    configured = os.environ.get("KINLAB_TEST_DATA_ROOT")
    if not configured:
        pytest.skip("KINLAB_TEST_DATA_ROOT is not set")
    seconds = float(os.environ.get("KINLAB_SOAK_SECONDS", "600"))
    root = Path(configured) / "sustained-recording-test"
    root.mkdir()
    try:
        write_register(root)
        source = PacedNoiseSource("sustained")
        plan = SessionPlan(root, "sustained", "C-0007", Movement("test", "noise"), seconds)

        session = record_session(source, CameraSettings(), plan)

        result = session.recorder
        print(
            f"\n{result.frames} frames in {seconds:.0f} s, "
            f"{result.frames * WIDTH * HEIGHT / seconds / 1e6:.0f} MB/s, buffer at most "
            f"{result.max_depth} of {result.buffer_frames} frames, "
            f"{result.overrun_alarms} alarms, capture at most {source.max_late_ms:.1f} ms late"
        )
        assert session.manifest.status == "complete"
        assert result.frames == source.stats().frames
        assert result.frames >= 0.99 * FPS * seconds
        assert len(RawFrameReader(session.directory / "raw" / source.camera_id)) == result.frames
    finally:
        shutil.rmtree(root)
