"""Frame contract shared by every camera source.

Every source (video file, Nicla Vision, FLIR via Spinnaker) yields `FramePacket`
objects through the `CameraSource` protocol, so code downstream of capture never
depends on the camera in use (SRS-CAP-001, SRS-CAP-010). See decision 0007.
"""

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)

type TimestampSource = Literal["host_monotonic", "device", "replay_original"]
type Clock = Callable[[], int]
"""Returns nanoseconds from a monotonic clock."""


def host_monotonic_ns() -> int:
    """Read the host monotonic clock (`CLOCK_MONOTONIC` on Linux) in nanoseconds."""
    return time.monotonic_ns()


@dataclass(frozen=True)
class FramePacket:
    """One frame and the identity that every derived record joins back to.

    Attributes:
        session_id: Session the frame belongs to.
        camera_id: Stable camera name, for example `nicla-01` or `flir-21345678`.
        frame_id: Strictly increasing per camera within a session.
        timestamp_ns: Host monotonic time at frame receipt, or the original value on replay.
        timestamp_source: Which clock produced `timestamp_ns`.
        image: (H, W, 3) uint8 BGR, or (H, W) uint8 raw Bayer or mono; `pixel_format` says which.
        pixel_format: `BGR8`, `BayerRG8`, `Mono8`, ...
        device_frame_id: Frame counter reported by the device, if any.
        device_timestamp_ns: Device clock timestamp, if any.
        exposure_us: Exposure time in microseconds, if known.
        gain_db: Sensor gain in decibels, if known.
    """

    session_id: str
    camera_id: str
    frame_id: int
    timestamp_ns: int
    timestamp_source: TimestampSource
    image: np.ndarray
    pixel_format: str
    device_frame_id: int | None = None
    device_timestamp_ns: int | None = None
    exposure_us: float | None = None
    gain_db: float | None = None

    def bgr(self) -> np.ndarray:
        """Return the image as (H, W, 3) uint8 BGR, for pose models and display.

        A `BGR8` image is returned as it is, not copied. Stored frames keep their
        original format.

        Raises:
            ValueError: The pixel format can't be converted.
        """
        if self.pixel_format == "BGR8":
            return self.image
        if self.pixel_format == "Mono8":
            return cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)
        raise ValueError(f"cannot convert {self.pixel_format} frames to BGR8")


@dataclass(frozen=True)
class CameraSettings:
    """Requested capture settings. `None` keeps the device or file default."""

    width: int | None = None
    height: int | None = None
    frame_rate: float | None = None
    pixel_format: str | None = None
    exposure_us: float | None = None
    gain_db: float | None = None


@dataclass(frozen=True)
class CameraInfo:
    """Settings actually applied by the source, read back after `open()`.

    Attributes:
        camera_id: Same as the source's `camera_id`.
        model: Device model, or `video-file` for replay.
        width: Image width in pixels.
        height: Image height in pixels.
        frame_rate: Nominal frames per second.
        pixel_format: Pixel format of `FramePacket.image`.
        applied_settings: Read-back values to store in the session manifest.
    """

    camera_id: str
    model: str
    width: int
    height: int
    frame_rate: float
    pixel_format: str
    applied_settings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DropEvent:
    """Frames missing between two consecutive frames of one camera."""

    camera_id: str
    previous_frame_id: int
    next_frame_id: int

    @property
    def missing_frame_ids(self) -> range:
        """IDs that were never received."""
        return range(self.previous_frame_id + 1, self.next_frame_id)


@dataclass
class CaptureStats:
    """Counters a source reports for the session metadata."""

    frames: int = 0
    dropped_frames: int = 0
    incomplete_frames: int = 0
    reconnects: int = 0
    drop_events: list[DropEvent] = field(default_factory=list)


class CaptureError(Exception):
    """A source failed and cannot deliver more frames."""


class FrameOrderError(CaptureError):
    """A frame ID did not increase."""


class EndOfStream(Exception):
    """A finite source, such as a video file, has no more frames."""


class CameraSource(Protocol):
    """Interface implemented by every camera and replay source (architecture §5.2)."""

    camera_id: str

    def open(self, settings: CameraSettings) -> CameraInfo:
        """Start capture and return the settings that were applied."""
        ...

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        """Return the next frame, or `None` if none arrived within `timeout_s`.

        Raises:
            EndOfStream: A finite source has no more frames.
            CaptureError: The source failed.
        """
        ...

    def close(self) -> None:
        """Stop capture and release the device or file. Safe to call twice."""
        ...

    def stats(self) -> CaptureStats:
        """Return capture counters so far."""
        ...


@contextmanager
def opened(source: CameraSource, settings: CameraSettings) -> Iterator[CameraInfo]:
    """Open `source` for the duration of a `with` block and always close it."""
    info = source.open(settings)
    try:
        yield info
    finally:
        source.close()


def iter_frames(source: CameraSource, timeout_s: float = 1.0) -> Iterator[FramePacket]:
    """Yield frames from an open source until it reports `EndOfStream`.

    Timeouts are skipped, so a live source is read until the caller stops iterating.
    """
    while True:
        try:
            packet = source.read(timeout_s)
        except EndOfStream:
            return
        if packet is not None:
            yield packet


class FrameIdGapDetector:
    """Checks that frame IDs increase and records gaps as drop events (SRS-CAP-003).

    Owns the last frame ID seen for one camera. Sources call `check()` for each
    frame before emitting it.
    """

    def __init__(self, camera_id: str, stats: CaptureStats) -> None:
        self._camera_id = camera_id
        self._stats = stats
        self._last_frame_id: int | None = None

    def check(self, frame_id: int) -> DropEvent | None:
        """Record `frame_id` and return the drop event if frames were skipped.

        Raises:
            FrameOrderError: `frame_id` is not greater than the previous one.
        """
        previous = self._last_frame_id
        if previous is not None and frame_id <= previous:
            raise FrameOrderError(
                f"{self._camera_id}: frame_id {frame_id} does not follow {previous}"
            )
        self._last_frame_id = frame_id
        if previous is None or frame_id == previous + 1:
            return None
        event = DropEvent(self._camera_id, previous, frame_id)
        self._stats.dropped_frames += len(event.missing_frame_ids)
        self._stats.drop_events.append(event)
        logger.warning(
            "camera_id=%s dropped %d frames between frame_id %d and %d",
            self._camera_id,
            len(event.missing_frame_ids),
            previous,
            frame_id,
        )
        return event
