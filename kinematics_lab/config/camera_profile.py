"""Named settings of FLIR cameras in YAML files (SRS-CAP-009).

A profile holds what to ask of the camera. What the camera applied goes into the
session manifest, next to the profile's name.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from kinematics_lab.capture.base import CameraInfo, CameraSettings

CAMERA = "flir"
"""The Nicla has no settings that are worth keeping."""
AUTO = "auto"
"""Written for exposure and gain that the camera controls itself."""

_REQUIRED = {"profile", "camera", "width", "height"}
_OPTIONAL = {"pixel_format", "frame_rate", "exposure_us", "gain_db"}


class ProfileError(Exception):
    """A profile file is malformed."""


@dataclass(frozen=True)
class CameraProfile:
    """Named settings of a FLIR camera.

    Attributes:
        name: Name stored in the session manifest.
        settings: Settings to request. `None` means automatic exposure or gain, and
            the camera's default for the rest.
    """

    name: str
    settings: CameraSettings


def load_profile(path: Path) -> CameraProfile:
    """Read and check a profile.

    Raises:
        ProfileError: The file can't be read, or a key is missing, unknown or has a
            wrong value.
    """
    try:
        data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ProfileError(f"{path}: cannot read the profile: {error}") from error
    if not isinstance(data, dict):
        raise ProfileError(f"{path}: expected settings such as 'width: 1224'")
    if missing := _REQUIRED - data.keys():
        raise ProfileError(f"{path}: missing {', '.join(sorted(missing))}")
    if unknown := data.keys() - _REQUIRED - _OPTIONAL:
        raise ProfileError(f"{path}: unknown setting {', '.join(sorted(map(str, unknown)))}")
    for key in ("profile", "camera", "pixel_format"):
        if key in data and not (isinstance(data[key], str) and data[key]):
            raise ProfileError(f"{path}: {key} must be text, got {data[key]!r}")
    if data["camera"] != CAMERA:
        raise ProfileError(f"{path}: camera must be {CAMERA}, got {data['camera']}")
    settings = CameraSettings(
        width=_whole_number(path, data, "width"),
        height=_whole_number(path, data, "height"),
        frame_rate=_number(path, data, "frame_rate", above_zero=True),
        pixel_format=data.get("pixel_format"),
        exposure_us=_number(path, data, "exposure_us", above_zero=True, may_be_auto=True),
        gain_db=_number(path, data, "gain_db", above_zero=False, may_be_auto=True),
    )
    return CameraProfile(data["profile"], settings)


def save_profile(path: Path, info: CameraInfo) -> None:
    """Write what an open FLIR camera applied as a profile named after the file.

    An exposure or gain that the camera controls itself is written as `auto`, because
    its current value only fits the current light.

    Raises:
        FileExistsError: The file exists. A profile is never overwritten, because
            sessions refer to it by name.
    """
    applied = info.applied_settings
    data = {
        "profile": path.stem,
        "camera": CAMERA,
        "pixel_format": info.pixel_format,
        "width": info.width,
        "height": info.height,
        "frame_rate": info.frame_rate,
        "exposure_us": applied["exposure_us"] if applied["exposure_auto"] == "Off" else AUTO,
        "gain_db": applied["gain_db"] if applied["gain_auto"] == "Off" else AUTO,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False)


def _whole_number(path: Path, data: dict[str, Any], key: str) -> int:
    value = data[key]
    if type(value) is not int or value <= 0:
        raise ProfileError(f"{path}: {key} must be a whole number above 0, got {value!r}")
    return value


def _number(
    path: Path, data: dict[str, Any], key: str, *, above_zero: bool, may_be_auto: bool = False
) -> float | None:
    value: Any = data.get(key)
    if key not in data or (may_be_auto and value == AUTO):
        return None
    if type(value) not in (int, float) or not 0 <= value < float("inf"):
        choices = "a number or auto" if may_be_auto else "a number"
        raise ProfileError(f"{path}: {key} must be {choices}, got {value!r}")
    if above_zero and value == 0:
        raise ProfileError(f"{path}: {key} must be above 0")
    return float(value)
