import itertools
import logging

import numpy as np
import pytest

from kinematics_lab.capture.base import (
    CaptureStats,
    FrameIdGapDetector,
    FrameOrderError,
    FramePacket,
    host_monotonic_ns,
)
from tests.support.conformance import assert_camera_source_conforms
from tests.support.fakes import FakeCameraSource


def test_fake_source_passes_the_camera_source_conformance_suite() -> None:
    source = FakeCameraSource(range(5), clock=itertools.count(1000, 33).__next__)

    packets = assert_camera_source_conforms(source)

    assert [p.frame_id for p in packets] == [0, 1, 2, 3, 4]
    assert source.closed


def test_gap_in_frame_ids_is_logged_as_a_drop_event_with_the_missing_ids(
    caplog: pytest.LogCaptureFixture,
) -> None:
    stats = CaptureStats()
    detector = FrameIdGapDetector("cam-01", stats)

    with caplog.at_level(logging.WARNING):
        events = [detector.check(frame_id) for frame_id in (9, 10, 13, 14)]

    assert events[:2] == [None, None]
    assert events[2] is not None
    assert list(events[2].missing_frame_ids) == [11, 12]
    assert events[3] is None
    assert stats.dropped_frames == 2
    assert stats.drop_events == [events[2]]
    assert "dropped 2 frames between frame_id 10 and 13" in caplog.text


def test_consecutive_frame_ids_produce_no_drop_events() -> None:
    stats = CaptureStats()
    detector = FrameIdGapDetector("cam-01", stats)

    events = [detector.check(frame_id) for frame_id in range(1000)]

    assert events == [None] * 1000
    assert stats.dropped_frames == 0


@pytest.mark.parametrize("repeated_or_earlier_id", [5, 4])
def test_frame_id_that_does_not_increase_is_rejected(repeated_or_earlier_id: int) -> None:
    detector = FrameIdGapDetector("cam-01", CaptureStats())
    detector.check(5)

    with pytest.raises(FrameOrderError, match="frame_id"):
        detector.check(repeated_or_earlier_id)


def test_host_clock_stamps_are_non_decreasing_over_ten_thousand_frames() -> None:
    source = FakeCameraSource(range(10_000), width=2, height=2, clock=host_monotonic_ns)

    packets = assert_camera_source_conforms(source)

    timestamps = [p.timestamp_ns for p in packets]
    assert timestamps == sorted(timestamps)
    assert {p.timestamp_source for p in packets} == {"host_monotonic"}


def packet_with(image: np.ndarray, pixel_format: str) -> FramePacket:
    return FramePacket("s", "cam-01", 0, 0, "host_monotonic", image, pixel_format)


def test_monochrome_frames_convert_to_three_equal_channels() -> None:
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)

    bgr = packet_with(image, "Mono8").bgr()

    assert bgr.shape == (3, 4, 3)
    assert all((bgr[..., channel] == image).all() for channel in range(3))


def test_a_frame_in_a_format_without_a_conversion_is_refused() -> None:
    packet = packet_with(np.zeros((2, 2), dtype=np.uint8), "BayerRG8")

    with pytest.raises(ValueError, match="cannot convert BayerRG8"):
        packet.bgr()
