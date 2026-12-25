"""Draw the time-normalised angle curves of two sessions (SRS-CMP-001)."""

from collections.abc import Sequence

import cv2
import numpy as np

from kinematics_lab.analysis.comparison import JOINTS

COLOURS = ((255, 170, 60), (60, 170, 255))
"""BGR colour of the first and second session."""

_LOW, _HIGH = -60.0, 180.0
_WIDTH, _HEIGHT = 900, 380
_LEFT, _RIGHT, _TOP, _BOTTOM = 60, 20, 50, 40


def draw_curves(
    sessions: Sequence[tuple[str, Sequence[dict[str, np.ndarray]]]],
) -> np.ndarray:
    """Return an image with one plot per joint and one thin line per repetition.

    Args:
        sessions: Label and per-repetition curves (degrees, NaN where invalid) of up to
            two sessions.
    """
    plots = []
    for joint in JOINTS:
        plot = np.full((_HEIGHT, _WIDTH, 3), 24, dtype=np.uint8)
        _text(plot, f"{joint} of the kicking leg (deg, 2D image plane)", (_LEFT, 24))
        for degrees in (0, 90, 180):
            y = round(float(_y(np.array(degrees))))
            cv2.line(plot, (_LEFT, y), (_WIDTH - _RIGHT, y), (60, 60, 60), 1)
            _text(plot, str(degrees), (14, y + 5))
        _text(plot, "0 %", (_LEFT, _HEIGHT - 12))
        _text(plot, "100 % of the repetition", (_WIDTH - 220, _HEIGHT - 12))
        for i, (label, curves) in enumerate(sessions):
            _text(plot, label[:40], (_LEFT + 10 + i * 400, 44), COLOURS[i])
            for curve in curves:
                _polyline(plot, curve[joint], COLOURS[i])
        plots.append(plot)
    return np.vstack(plots)


def _y(degrees: np.ndarray) -> np.ndarray:
    span = _HEIGHT - _TOP - _BOTTOM
    result: np.ndarray = (
        _HEIGHT - _BOTTOM - (np.clip(degrees, _LOW, _HIGH) - _LOW) / (_HIGH - _LOW) * span
    )
    return result


def _polyline(plot: np.ndarray, values: np.ndarray, colour: tuple[int, int, int]) -> None:
    xs = np.linspace(_LEFT, _WIDTH - _RIGHT, len(values))
    valid = np.isfinite(values)
    for i in np.flatnonzero(valid[:-1] & valid[1:]):
        start = (round(float(xs[i])), round(float(_y(values[i]))))
        end = (round(float(xs[i + 1])), round(float(_y(values[i + 1]))))
        cv2.line(plot, start, end, colour, 1, cv2.LINE_AA)


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    colour: tuple[int, int, int] = (230, 230, 230),
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
