"""Temporal smoothing of angle series (SRS-GEO-004).

Filters return a new series and never modify their input, so raw values are
always kept next to smoothed ones.
"""

import math
from collections.abc import Sequence


def one_euro(
    timestamps_ns: Sequence[int],
    values: Sequence[float | None],
    *,
    min_cutoff_hz: float = 1.5,
    beta: float = 0.01,
    derivative_cutoff_hz: float = 1.0,
) -> list[float | None]:
    """Smooth a series with the One-Euro filter (Casiez et al., CHI 2012).

    The filter adapts its cut-off to speed: slow movement is smoothed strongly,
    fast movement such as a kick is followed with little lag. It is causal, so
    the same filter can run live. A `None` value stays `None` and restarts the
    filter, so a gap never blends values from either side.

    Args:
        timestamps_ns: Frame times in nanoseconds, increasing.
        values: Raw values, `None` where invalid.
        min_cutoff_hz: Cut-off frequency at rest; lower is smoother.
        beta: How fast the cut-off rises with speed; higher has less lag.
        derivative_cutoff_hz: Cut-off for the speed estimate.
    """
    if len(timestamps_ns) != len(values):
        raise ValueError(f"{len(timestamps_ns)} timestamps for {len(values)} values")
    smoothed: list[float | None] = []
    previous: tuple[int, float, float] | None = None  # time, value, derivative
    for t, x in zip(timestamps_ns, values, strict=True):
        if x is None:
            smoothed.append(None)
            previous = None
            continue
        if previous is None:
            smoothed.append(x)
            previous = (t, x, 0.0)
            continue
        t0, x0, dx0 = previous
        dt = (t - t0) / 1e9
        if dt <= 0:
            raise ValueError(f"timestamps must increase, got {t0} then {t}")
        dx = dx0 + _alpha(derivative_cutoff_hz, dt) * ((x - x0) / dt - dx0)
        cutoff = min_cutoff_hz + beta * abs(dx)
        y = x0 + _alpha(cutoff, dt) * (x - x0)
        smoothed.append(y)
        previous = (t, y, dx)
    return smoothed


def _alpha(cutoff_hz: float, dt_s: float) -> float:
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


def unwrap_degrees(values: Sequence[float | None]) -> list[float | None]:
    """Remove 360° jumps between consecutive values, so a series stays continuous.

    Each step is taken as the shortest turn between neighbours. A `None` value
    stays `None` and starts a new run, so values on either side of a gap are not
    linked. Results may leave (-180°, 180°], for example 181° after 179°.

    Args:
        values: Angles in degrees, `None` where invalid.
    """
    unwrapped: list[float | None] = []
    previous: float | None = None
    for value in values:
        if value is None:
            unwrapped.append(None)
            previous = None
            continue
        if previous is not None:
            value = previous + (value - previous + 180.0) % 360.0 - 180.0
        unwrapped.append(value)
        previous = value
    return unwrapped
