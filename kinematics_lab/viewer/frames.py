"""Random access to the frames of a video or a recorded session, for the viewer."""

from bisect import bisect_left
from pathlib import Path
from typing import Protocol, Self

import cv2

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.recording.raw_frames import RawFrameReader


class Frames(Protocol):
    """Frames by position, each with the identity it was analysed under."""

    fps: float

    def __len__(self) -> int: ...

    def read(self, index: int) -> FramePacket:
        """Return the frame at position `index`."""
        ...

    def index_of(self, frame_id: int) -> int:
        """Return the position of a frame, or of the next one if it was dropped."""
        ...


class VideoFrames:
    """Frames of a video file. The position is the `frame_id`, as in `VideoFileSource`.

    Args:
        path: Video file.
        session_id: Session name the video was analysed under.
        camera_id: Camera name the video was analysed under.
    """

    def __init__(self, path: Path, session_id: str, camera_id: str) -> None:
        self._path = path
        self._session_id = session_id
        self._camera_id = camera_id
        self._capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        if not self._capture.isOpened():
            raise FileNotFoundError(f"OpenCV cannot open {path}")
        self._length = int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._next = 0
        self.fps = float(self._capture.get(cv2.CAP_PROP_FPS))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._capture.release()

    def __len__(self) -> int:
        return self._length

    def read(self, index: int) -> FramePacket:
        """Return frame `index`.

        Raises:
            EOFError: The file ends before the frame count in its header.
        """
        # Seeking re-decodes from the previous keyframe; only seek when not reading on.
        if index != self._next:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self._capture.read()
        if not ok:
            raise EOFError(f"{self._path} has no frame {index}")
        self._next = index + 1
        return FramePacket(
            session_id=self._session_id,
            camera_id=self._camera_id,
            frame_id=index,
            timestamp_ns=round(self._capture.get(cv2.CAP_PROP_POS_MSEC) * 1_000_000),
            timestamp_source="replay_original",
            image=image,
            pixel_format="BGR8",
        )

    def index_of(self, frame_id: int) -> int:
        """Return `frame_id`: a video has every frame."""
        return frame_id


class SessionFrames:
    """Recorded frames of one camera, at their mean frame rate."""

    def __init__(self, raw_directory: Path) -> None:
        self._reader = RawFrameReader(raw_directory)
        times = self._reader.timestamps_ns
        self.fps = (len(times) - 1) / ((times[-1] - times[0]) / 1e9) if len(times) > 1 else 1.0

    def __len__(self) -> int:
        return len(self._reader)

    def read(self, index: int) -> FramePacket:
        """Return the recorded frame at position `index` with its original identity."""
        return self._reader.read(index)

    def index_of(self, frame_id: int) -> int:
        """Return the position of a frame, or of the next one if it was dropped."""
        return bisect_left(self._reader.frame_ids, frame_id)
