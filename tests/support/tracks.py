"""Synthetic kicks as `Track`s, for scoring and hints."""

import numpy as np

from kinematics_lab.analysis.comparison import Track
from kinematics_lab.analysis.repetitions import KeyFrames, Repetition

TIMES = (0, 24, 44, 90)
"""Frames of the start, chamber, peak and end."""

FPS = 60


def kick(
    times: tuple[int, ...] = TIMES,
    *,
    hips: tuple[float, ...] = (0, 80, 95, 0),
    knees: tuple[float, ...] = (10, 110, 5, 10),
    knee_error: float = 0.0,
    foot_error: float = 0.0,
    side: str = "R",
    facing: int = 1,
) -> tuple[Track, Repetition]:
    """A kick whose knee is `knee_error` degrees and foot `foot_error` leg lengths off.

    `hips` and `knees` are the flexion at the start, chamber, peak and end.
    """
    frames = np.arange(times[3] + 1)
    hip = np.interp(frames, times, hips)
    knee = np.interp(frames, times, knees) + knee_error
    forward = np.interp(frames, times, (0.0, 0.2, 0.9, 0.0)) + foot_error
    up = np.interp(frames, times, (-1.0, -0.4, 0.1, -1.0))
    leg_px = 200.0
    track = Track(
        frame_ids=frames,
        t_s=frames / FPS,
        angles={f"hip_flexion_{side}": hip, f"knee_flexion_{side}": knee},
        ankle_px={side: np.stack([forward * facing, -up], axis=1) * leg_px},
        leg_px={side: np.full(len(frames), leg_px)},
        facing=np.full(len(frames), float(facing)),
    )
    return track, Repetition(side, KeyFrames(*times), 95, 110, 5)
