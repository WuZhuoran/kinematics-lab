"""Replay of recorded sessions through the `CameraSource` interface (SRS-CAP-005)."""

import logging
from pathlib import Path

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureError,
    CaptureStats,
    EndOfStream,
    FrameIdGapDetector,
    FramePacket,
)
from kinematics_lab.capture.file_source import Pacer
from kinematics_lab.recording.manifest import CameraRecord, SessionManifest
from kinematics_lab.recording.raw_frames import RawFrameReader, RawFramesError
from kinematics_lab.storage import session_layout

logger = logging.getLogger(__name__)


def find_camera(manifest: SessionManifest, camera_id: str | None) -> CameraRecord:
    """Return the named camera of a session, or its only camera if `camera_id` is `None`.

    Raises:
        CaptureError: The session has no such camera, or has several and none was named.
    """
    matches = [c for c in manifest.cameras if camera_id in (None, c.camera_id)]
    if len(matches) != 1:
        available = ", ".join(c.camera_id for c in manifest.cameras)
        raise CaptureError(f"choose one camera of session {manifest.session_id}: {available}")
    return matches[0]


class RecordedSessionSource:
    """Re-emits recorded frames with their original identity, timestamps and pixels.

    `frame_id`, `timestamp_ns` and `timestamp_source` are the recorded values, and
    frames missing from the recording are reported as drops again. With a `pacer`,
    `read()` delivers frames at the pace at which they were captured.

    Args:
        directory: Session directory with `manifest.json`.
        camera_id: Which camera to replay; may be left out if there is only one.
        pacer: Delays frames to their original pace. Without it they come at once.

    Raises:
        ManifestError: The directory has no valid manifest.
        CaptureError: The camera is not in the session.
    """

    def __init__(
        self, directory: Path, *, camera_id: str | None = None, pacer: Pacer | None = None
    ) -> None:
        self._directory = directory
        self.manifest = SessionManifest.load(session_layout.manifest_path(directory))
        self._camera = find_camera(self.manifest, camera_id)
        self.camera_id = self._camera.camera_id
        self._pacer = pacer
        self._frames: RawFrameReader | None = None
        self._next = 0
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(self.camera_id, self._stats)

    def open(self, settings: CameraSettings) -> CameraInfo:
        """Load the frame index. Capture settings don't apply to recordings and are ignored."""
        raw = session_layout.raw_dir(self._directory, self.camera_id)
        try:
            self._frames = RawFrameReader(raw)
        except RawFramesError as error:
            raise CaptureError(f"{self.camera_id}: {error}") from error
        logger.info(
            "session_id=%s camera_id=%s replaying %d frames",
            self.manifest.session_id,
            self.camera_id,
            len(self._frames),
        )
        camera = self._camera
        return CameraInfo(
            camera_id=camera.camera_id,
            model=camera.model,
            width=camera.width,
            height=camera.height,
            frame_rate=camera.frame_rate,
            pixel_format=camera.pixel_format,
            applied_settings=camera.applied_settings,
        )

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        """Return the next recorded frame. Raises `EndOfStream` after the last one."""
        if self._frames is None:
            raise CaptureError(f"{self.camera_id}: read() before open()")
        if self._next == len(self._frames):
            raise EndOfStream
        try:
            packet = self._frames.read(self._next)
        except RawFramesError as error:
            raise CaptureError(f"{self.camera_id}: {error}") from error
        self._next += 1
        if self._pacer is not None:
            self._pacer.wait_until_due(packet.timestamp_ns)
        self._gaps.check(packet.frame_id)
        self._stats.frames += 1
        return packet

    def close(self) -> None:
        """Release the index. Safe to call twice."""
        self._frames = None

    def stats(self) -> CaptureStats:
        """Return the frames read so far and the drops of the original recording among them."""
        return self._stats
