"""Conformance checks every `CameraSource` implementation must pass (TC-U-005)."""

import itertools
from typing import get_args

import numpy as np

from kinematics_lab.capture.base import (
    CameraSettings,
    CameraSource,
    FramePacket,
    TimestampSource,
    iter_frames,
    opened,
)
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PoseEstimator, PoseFrame


def assert_camera_source_conforms(
    source: CameraSource, settings: CameraSettings | None = None, frame_count: int | None = None
) -> list[FramePacket]:
    """Read a source, check the frame contract and return the frames.

    Reads a finite source to the end, or a live source until `frame_count` frames arrive.
    """
    with opened(source, settings or CameraSettings()) as info:
        packets = list(itertools.islice(iter_frames(source, timeout_s=0.1), frame_count))
        stats = source.stats()

    source.close()  # closing twice must be safe

    assert info.camera_id == source.camera_id
    assert packets, "source produced no frames"
    assert stats.frames == len(packets)
    frame_ids = [p.frame_id for p in packets]
    assert all(b > a for a, b in itertools.pairwise(frame_ids))
    timestamps = [p.timestamp_ns for p in packets]
    assert all(b >= a for a, b in itertools.pairwise(timestamps))
    channels = (3,) if info.pixel_format == "BGR8" else ()
    for packet in packets:
        assert packet.camera_id == source.camera_id
        assert isinstance(packet.session_id, str)
        assert isinstance(packet.frame_id, int)
        assert isinstance(packet.timestamp_ns, int)
        assert packet.timestamp_source in get_args(TimestampSource.__value__)
        assert packet.pixel_format == info.pixel_format
        assert isinstance(packet.image, np.ndarray)
        assert packet.image.dtype == np.uint8
        assert packet.image.shape == (info.height, info.width, *channels)
    return packets


def assert_pose_estimator_conforms(estimator: PoseEstimator, frame: FramePacket) -> PoseFrame:
    """Run one inference, check the pose contract and return the result."""
    estimator.warmup(1)

    result = estimator.infer(frame)

    assert (result.session_id, result.camera_id, result.frame_id) == (
        frame.session_id,
        frame.camera_id,
        frame.frame_id,
    )
    assert result.timestamp_ns == frame.timestamp_ns
    assert result.model_id == estimator.model_id
    assert result.model_id.startswith(estimator.manifest.key)
    assert result.model_id.count("@") == 1
    assert result.space == "image_plane"
    assert result.inference_ms >= 0
    height, width = frame.image.shape[:2]
    for person in result.persons:
        keypoint_count = len(SKELETONS[person.skeleton].keypoints)
        assert person.skeleton == estimator.manifest.skeleton
        assert person.keypoints_px.shape == (keypoint_count, 2)
        assert person.keypoints_px.dtype == np.float32
        assert person.scores.shape == (keypoint_count,)
        assert person.scores.dtype == np.float32
        assert float(person.scores.min()) >= 0
        assert float(person.scores.max()) <= 1
        x1, y1, x2, y2 = person.bbox_xyxy
        assert -1 <= x1 <= x2 <= width + 1
        assert -1 <= y1 <= y2 <= height + 1
    return result
