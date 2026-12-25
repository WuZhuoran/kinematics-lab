"""Replay of plain video files through the `CameraSource` interface (decision 0007)."""

import logging
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureError,
    CaptureStats,
    Clock,
    EndOfStream,
    FrameIdGapDetector,
    FramePacket,
    host_monotonic_ns,
)

logger = logging.getLogger(__name__)


class Pacer:
    """Delays replayed frames so they arrive at the pace of their original timestamps.

    Args:
        clock: Monotonic clock, in nanoseconds.
        sleep: Sleep function, in seconds.
    """

    def __init__(
        self, clock: Clock = host_monotonic_ns, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._origin: tuple[int, int] | None = None

    def wait_until_due(self, timestamp_ns: int) -> None:
        """Wait until as much time has passed since the first frame as when it was recorded."""
        now = self._clock()
        if self._origin is None:
            self._origin = (now, timestamp_ns)
            return
        host_origin, media_origin = self._origin
        delay_ns = (timestamp_ns - media_origin) - (now - host_origin)
        if delay_ns > 0:
            self._sleep(delay_ns / 1e9)


class VideoFileSource:
    """Reads a video file frame by frame as if it were a camera.

    Frames get the frame index as `frame_id` and the container's presentation
    time as `timestamp_ns`, with `timestamp_source = "replay_original"`.
    With `realtime=True`, `read()` waits so that frames are delivered at the
    pace of their original timestamps, as a live camera would deliver them.

    Args:
        path: Video file readable by OpenCV's FFmpeg backend.
        camera_id: Camera name to put in every packet.
        session_id: Session name to put in every packet.
        realtime: Pace frames by their original timestamps.
        clock: Monotonic clock used for pacing, in nanoseconds.
        sleep: Sleep function used for pacing, in seconds.
    """

    def __init__(
        self,
        path: Path,
        *,
        camera_id: str,
        session_id: str,
        realtime: bool = False,
        clock: Clock = host_monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.camera_id = camera_id
        self._path = path
        self._session_id = session_id
        self._realtime = realtime
        self._pacer = Pacer(clock, sleep)
        self._capture: cv2.VideoCapture | None = None
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(camera_id, self._stats)
        self._next_frame_id = 0

    def open(self, settings: CameraSettings) -> CameraInfo:
        """Open the file. Capture settings don't apply to files and are ignored."""
        if not self._path.is_file():
            raise CaptureError(f"{self.camera_id}: video file not found: {self._path}")
        capture = cv2.VideoCapture(str(self._path), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            raise CaptureError(f"{self.camera_id}: OpenCV cannot open {self._path}")
        self._capture = capture
        info = CameraInfo(
            camera_id=self.camera_id,
            model="video-file",
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_rate=float(capture.get(cv2.CAP_PROP_FPS)),
            pixel_format="BGR8",
            applied_settings={
                "path": str(self._path),
                "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                "realtime": self._realtime,
            },
        )
        logger.info(
            "camera_id=%s opened %s: %dx%d at %.3f fps, %d frames",
            self.camera_id,
            self._path.name,
            info.width,
            info.height,
            info.frame_rate,
            info.applied_settings["frame_count"],
        )
        return info

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        """Return the next frame. Raises `EndOfStream` after the last frame."""
        if self._capture is None:
            raise CaptureError(f"{self.camera_id}: read() before open()")
        ok, image = self._capture.read()
        if not ok:
            raise EndOfStream
        frame_id = self._next_frame_id
        self._next_frame_id += 1
        timestamp_ns = round(self._capture.get(cv2.CAP_PROP_POS_MSEC) * 1_000_000)
        if self._realtime:
            self._pacer.wait_until_due(timestamp_ns)
        self._gaps.check(frame_id)
        self._stats.frames += 1
        return FramePacket(
            session_id=self._session_id,
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp_ns=timestamp_ns,
            timestamp_source="replay_original",
            image=image,
            pixel_format="BGR8",
        )

    def close(self) -> None:
        """Release the file. Safe to call twice."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def stats(self) -> CaptureStats:
        """Return the number of frames read so far."""
        return self._stats
