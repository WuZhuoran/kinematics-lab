"""Make a viewable MP4 from the raw frames after a session (SRS-REC-003)."""

from pathlib import Path

import cv2

from kinematics_lab.recording.raw_frames import RawFrameReader


class TranscodeError(Exception):
    """The MP4 couldn't be written or doesn't hold every frame."""


def transcode(raw_directory: Path, out: Path) -> int:
    """Write the frames in `raw_directory` to `out` as MPEG-4 and return the frame count.

    The MP4 plays at the mean frame rate. It is for viewing only: exact timestamps
    and pixels stay in the raw frames, which are not changed.

    Raises:
        TranscodeError: The frames have an unsupported format, or some are missing from the MP4.
    """
    frames = RawFrameReader(raw_directory)
    if len(frames) < 2:
        raise TranscodeError(f"{raw_directory} has {len(frames)} frames; an MP4 needs at least 2")
    first, last = frames.read(0), frames.read(len(frames) - 1)
    if first.pixel_format not in ("BGR8", "Mono8"):
        raise TranscodeError(f"cannot transcode {first.pixel_format} frames")
    fps = (len(frames) - 1) / ((last.timestamp_ns - first.timestamp_ns) / 1e9)
    height, width = first.image.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter.fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise TranscodeError(f"OpenCV cannot write {out}")
        for index in range(len(frames)):
            writer.write(frames.read(index).bgr())
    finally:
        writer.release()
    written = _count_frames(out)
    if written != len(frames):
        raise TranscodeError(f"{out} has {written} frames, the recording has {len(frames)}")
    return written


def _count_frames(video: Path) -> int:
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    count = 0
    try:
        while capture.grab():
            count += 1
    finally:
        capture.release()
    return count
