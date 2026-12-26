"""Frame rates, latency and losses of one session (SRS-MON-002)."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np


@dataclass(frozen=True)
class Percentiles:
    """Distribution of a duration in milliseconds."""

    p50: float
    p95: float
    p99: float
    max: float

    @classmethod
    def of(cls, values_ms: Sequence[float]) -> Self | None:
        """Summarise `values_ms`, or return `None` if there are none."""
        if not values_ms:
            return None
        p50, p95, p99 = np.percentile(values_ms, [50, 95, 99])
        return cls(*(round(float(v), 2) for v in (p50, p95, p99, max(values_ms))))


def rate_fps(timestamps_ns: Sequence[int]) -> float | None:
    """Mean frames per second between the first and last timestamp."""
    if len(timestamps_ns) < 2 or timestamps_ns[-1] == timestamps_ns[0]:
        return None
    return round((len(timestamps_ns) - 1) / ((timestamps_ns[-1] - timestamps_ns[0]) / 1e9), 2)


@dataclass(frozen=True)
class PerformanceReport:
    """Performance of one session. Capture and inference are reported separately.

    Attributes:
        capture_fps: Mean rate at which frames arrived.
        frame_interval_ms: Time between consecutive frames.
        frames_recorded: Frames on disk.
        frames_dropped: Frame IDs that never arrived from the camera.
        recorder_max_depth: Most frames that waited for the disk at once.
        recorder_buffer_frames: Frames the recording buffer holds.
        recorder_overrun_alarms: Times the buffer rose above its high-water mark.
        inference_fps: Mean rate at which live inference finished frames, or `None`
            without live inference, like the fields below.
        latency_ms: From frame receipt to the finished pose and angles. `None` for a
            replayed file, whose timestamps are from another clock.
        frames_inferred: Frames that went through live inference.
        frames_discarded: Frames that live inference skipped to keep up.
        discarded_frame_ids: IDs of the skipped frames.
        pose_failed: Frames on which inference raised an error.
    """

    capture_fps: float | None
    frame_interval_ms: Percentiles | None
    frames_recorded: int
    frames_dropped: int
    recorder_max_depth: int
    recorder_buffer_frames: int
    recorder_overrun_alarms: int
    inference_fps: float | None = None
    latency_ms: Percentiles | None = None
    frames_inferred: int | None = None
    frames_discarded: int | None = None
    discarded_frame_ids: tuple[int, ...] | None = None
    pose_failed: int | None = None
