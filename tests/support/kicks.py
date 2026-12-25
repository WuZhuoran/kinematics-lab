"""Synthetic front kicks as hip and knee flexion curves."""

import numpy as np

from kinematics_lab.analysis.repetitions import AngleSample
from kinematics_lab.geometry.angles import ANGLE_NAMES, AngleValue

FRAME_NS = 16_666_667  # 60 FPS

KICK_TIMES = (0, 12, 22, 45)
"""Frames of the start, chamber, peak and end within `kick_curve`."""


def kick_curve(
    times: tuple[int, ...] = KICK_TIMES,
    hips: tuple[float, ...] = (0, 80, 95, 0),
    knees: tuple[float, ...] = (10, 110, 5, 10),
) -> tuple[np.ndarray, np.ndarray]:
    """Hip and knee flexion of one kick, linear between its key frames.

    The knee folds again to 90° halfway through the retraction.
    """
    frames = np.arange(times[3] + 1)
    refold = (times[2] + times[3]) / 2
    return (
        np.interp(frames, times, hips),
        np.interp(frames, (*times[:3], refold, times[3]), (*knees[:3], 90, knees[3])),
    )


def rest(frames: int) -> tuple[np.ndarray, np.ndarray]:
    """A nearly straight standing leg."""
    return np.zeros(frames), np.full(frames, 10.0)


def join(*parts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate hip and knee curves."""
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def angle_values(values: dict[str, float]) -> list[AngleValue]:
    """Valid angles in the package's order; angles that aren't given are 0°."""
    return [AngleValue(n, float(values.get(n, 0.0)), True, None) for n in ANGLE_NAMES]


def samples(
    curve: tuple[np.ndarray, np.ndarray],
    side: str = "R",
    other: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[AngleSample]:
    """One sample per frame, with `curve` on one leg and `other` (or rest) on the other leg."""
    second = "L" if side == "R" else "R"
    other = other or rest(len(curve[0]))
    return [
        AngleSample(
            i,
            i * FRAME_NS,
            angle_values(
                {
                    f"hip_flexion_{side}": curve[0][i],
                    f"knee_flexion_{side}": curve[1][i],
                    f"hip_flexion_{second}": other[0][i],
                    f"knee_flexion_{second}": other[1][i],
                }
            ),
        )
        for i in range(len(curve[0]))
    ]
