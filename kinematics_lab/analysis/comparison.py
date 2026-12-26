"""Compare repetitions on normalised time, 0 % at the start and 100 % at the end (SRS-CMP-001).

All values are smoothed image-plane angles of the kicking leg (decision 0003).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from kinematics_lab.analysis.repetitions import MAX_GAP_S, Repetition, Side

JOINTS = ("hip_flexion", "knee_flexion")
CURVE_POINTS = 101


@dataclass(frozen=True)
class Track:
    """The subject's smoothed angles over one session, one entry per analysed frame.

    Attributes:
        frame_ids: (F,) int64, increasing.
        t_s: (F,) float64, original timestamps in seconds.
        angles: (F,) float64 degrees by angle name, NaN where invalid.
        ankle_px: (F, 2) ankle minus mid-hip by side, image pixels, NaN where invalid.
        leg_px: (F,) hip-knee-ankle length by side, image pixels, NaN where invalid.
        facing: (F,) 1 facing right in the image, -1 facing left, NaN if unknown.
    """

    frame_ids: np.ndarray
    t_s: np.ndarray
    angles: dict[str, np.ndarray]
    ankle_px: dict[Side, np.ndarray]
    leg_px: dict[Side, np.ndarray]
    facing: np.ndarray

    def time_of(self, frame_id: int) -> float:
        """Original timestamp of a frame, in seconds."""
        return float(self.t_s[np.searchsorted(self.frame_ids, frame_id)])

    def at(self, values: np.ndarray, times_s: np.ndarray) -> np.ndarray:
        """Interpolate a per-frame series at the given times.

        A sample is NaN unless the frames on both sides of it are valid and at most
        `MAX_GAP_S` apart, so a run of dropped frames is never bridged.

        Args:
            values: (F,) or (F, D) series of this track.
            times_s: (N,) times within the track, in seconds.
        """
        after = np.clip(np.searchsorted(self.t_s, times_s), 1, len(self.t_s) - 1)
        before = after - 1
        share = (times_s - self.t_s[before]) / (self.t_s[after] - self.t_s[before])
        share = share.reshape(-1, *[1] * (values.ndim - 1))
        mixed = values[before] * (1 - share) + values[after] * share
        # A sample exactly on a frame doesn't need that frame's neighbour.
        result: np.ndarray = np.where(
            share == 0, values[before], np.where(share == 1, values[after], mixed)
        )
        bridged = self.t_s[after] - self.t_s[before] > MAX_GAP_S
        result[bridged & (share.reshape(len(times_s), -1)[:, 0] % 1 != 0)] = np.nan
        return result


@dataclass(frozen=True)
class RepetitionSummary:
    """Angles and duration of one repetition; NaN where no frame was valid."""

    hip_peak_deg: float
    hip_range_deg: float
    knee_peak_deg: float
    knee_range_deg: float
    duration_s: float


def time_normalised_curves(track: Track, rep: Repetition) -> dict[str, np.ndarray]:
    """Hip and knee flexion of the kicking leg at 0, 1, ... 100 % of the repetition."""
    frames = rep.key_frames
    times = np.linspace(track.time_of(frames.start), track.time_of(frames.end), CURVE_POINTS)
    return {joint: track.at(track.angles[f"{joint}_{rep.side}"], times) for joint in JOINTS}


def summarise(track: Track, rep: Repetition) -> RepetitionSummary:
    """Peak, range and duration of one repetition, from its frames rather than the curves."""
    frames = rep.key_frames
    inside = (track.frame_ids >= frames.start) & (track.frame_ids <= frames.end)
    peaks, ranges = [], []
    for joint in JOINTS:
        values = track.angles[f"{joint}_{rep.side}"][inside]
        values = values[np.isfinite(values)]
        peaks.append(float(values.max()) if values.size else np.nan)
        ranges.append(float(np.ptp(values)) if values.size else np.nan)
    duration_s = track.time_of(frames.end) - track.time_of(frames.start)
    return RepetitionSummary(peaks[0], ranges[0], peaks[1], ranges[1], duration_s)


def mean_and_sd(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation of the valid values; NaN where undefined."""
    valid = np.array([v for v in values if np.isfinite(v)])
    mean = float(valid.mean()) if valid.size else np.nan
    return mean, float(valid.std(ddof=1)) if valid.size > 1 else np.nan
