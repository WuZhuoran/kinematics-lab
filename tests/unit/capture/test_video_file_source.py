from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from kinematics_lab.capture.base import CameraSettings, CaptureError, iter_frames, opened
from kinematics_lab.capture.file_source import VideoFileSource
from tests.support.conformance import assert_camera_source_conforms

FRAME_COUNT = 10
FPS = 25.0


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """A 10-frame MJPEG clip at 25 fps whose gray level encodes the frame index."""
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (32, 24))
    for index in range(FRAME_COUNT):
        writer.write(np.full((24, 32, 3), index * 20, dtype=np.uint8))
    writer.release()
    return path


def make_source(path: Path, **pacing: Any) -> VideoFileSource:
    return VideoFileSource(path, camera_id="file-01", session_id="s-test", **pacing)


def test_video_file_source_passes_the_camera_source_conformance_suite(
    synthetic_video: Path,
) -> None:
    packets = assert_camera_source_conforms(make_source(synthetic_video))

    assert len(packets) == FRAME_COUNT


def test_plain_video_frames_take_ids_from_index_and_times_from_the_container(
    synthetic_video: Path,
) -> None:
    source = make_source(synthetic_video)

    with opened(source, CameraSettings()):
        packets = list(iter_frames(source))

    assert [p.frame_id for p in packets] == list(range(FRAME_COUNT))
    assert [p.timestamp_ns for p in packets] == [i * 40_000_000 for i in range(FRAME_COUNT)]
    assert {p.timestamp_source for p in packets} == {"replay_original"}


def test_each_image_is_delivered_with_its_own_frame_id(synthetic_video: Path) -> None:
    source = make_source(synthetic_video)

    with opened(source, CameraSettings()):
        packets = list(iter_frames(source))

    for packet in packets:
        assert abs(float(packet.image.mean()) - packet.frame_id * 20) < 4


def test_realtime_replay_waits_for_each_frame_to_be_due(synthetic_video: Path) -> None:
    sleeps: list[float] = []
    source = make_source(synthetic_video, realtime=True, clock=lambda: 0, sleep=sleeps.append)

    with opened(source, CameraSettings()):
        list(iter_frames(source))

    assert sleeps == pytest.approx([i * 0.04 for i in range(1, FRAME_COUNT)])


def test_missing_video_file_is_reported_with_its_path(tmp_path: Path) -> None:
    source = make_source(tmp_path / "missing.mp4")

    with pytest.raises(CaptureError, match=r"missing\.mp4"):
        source.open(CameraSettings())
