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


def assert_camera_source_conforms(
    source: CameraSource, settings: CameraSettings | None = None
) -> list[FramePacket]:
    """Read a finite source to the end, check the frame contract and return the frames."""
    with opened(source, settings or CameraSettings()) as info:
        packets = list(iter_frames(source, timeout_s=0.1))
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
