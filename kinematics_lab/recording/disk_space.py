"""Refuse recordings that wouldn't fit on the disk (SRS-REC-007)."""

import math
import shutil
from pathlib import Path

MARGIN = 0.10


class DiskSpaceError(Exception):
    """There is not enough free space for the planned recording."""


def required_bytes(frame_bytes: int, frame_rate: float, duration_s: float) -> int:
    """Space for `duration_s` seconds of raw frames of `frame_bytes` bytes, plus 10 %."""
    return math.ceil(frame_bytes * frame_rate * duration_s * (1 + MARGIN))


def check_free_space(data_root: Path, required: int) -> None:
    """Check that `data_root` has `required` bytes free.

    Raises:
        DiskSpaceError: It doesn't; the message gives the required and free space.
    """
    free = shutil.disk_usage(data_root).free
    if free < required:
        raise DiskSpaceError(
            f"recording needs {required / 1e9:.2f} GB on {data_root} "
            f"including a {MARGIN:.0%} margin, but only {free / 1e9:.2f} GB is free; "
            "free some space or record for a shorter time"
        )
