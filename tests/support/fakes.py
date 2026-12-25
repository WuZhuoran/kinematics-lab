"""Small fakes that stand in for cameras and models in tests."""

from collections.abc import Iterable

import numpy as np

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureStats,
    Clock,
    EndOfStream,
    FrameIdGapDetector,
    FramePacket,
    host_monotonic_ns,
)


class FakeCameraSource:
    """Yields synthetic BGR frames with the given IDs, stamped by `clock`.

    The pixel value of each frame encodes its frame ID modulo 256, so tests can
    check that an image travelled with its identity.
    """

    def __init__(
        self,
        frame_ids: Iterable[int],
        *,
        camera_id: str = "fake-01",
        session_id: str = "test-session",
        width: int = 8,
        height: int = 6,
        clock: Clock = host_monotonic_ns,
    ) -> None:
        self.camera_id = camera_id
        self._session_id = session_id
        self._frame_ids = list(frame_ids)
        self._width = width
        self._height = height
        self._clock = clock
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(camera_id, self._stats)
        self._next = 0
        self.closed = False

    def open(self, settings: CameraSettings) -> CameraInfo:
        return CameraInfo(self.camera_id, "fake", self._width, self._height, 30.0, "BGR8")

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        if self._next >= len(self._frame_ids):
            raise EndOfStream
        frame_id = self._frame_ids[self._next]
        self._next += 1
        self._gaps.check(frame_id)
        self._stats.frames += 1
        image = np.full((self._height, self._width, 3), frame_id % 256, dtype=np.uint8)
        return FramePacket(
            session_id=self._session_id,
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp_ns=self._clock(),
            timestamp_source="host_monotonic",
            image=image,
            pixel_format="BGR8",
        )

    def close(self) -> None:
        self.closed = True

    def stats(self) -> CaptureStats:
        return self._stats
