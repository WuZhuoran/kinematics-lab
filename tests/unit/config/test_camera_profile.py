from pathlib import Path

import pytest

from kinematics_lab.capture.base import CameraInfo, CameraSettings
from kinematics_lab.config.camera_profile import ProfileError, load_profile, save_profile

PROFILE = """\
profile: flir_side_v1
camera: flir
pixel_format: Mono8
width: 1224
height: 1024
frame_rate: 60
exposure_us: 1500
gain_db: 0
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "profile.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def camera_info(exposure_auto: str, gain_auto: str) -> CameraInfo:
    applied = {
        "exposure_auto": exposure_auto,
        "exposure_us": 1998.7654,
        "gain_auto": gain_auto,
        "gain_db": 12.0123,
    }
    return CameraInfo("flir-111", "Grasshopper3", 1224, 1024, 59.9912, "Mono8", applied)


def test_a_profile_gives_the_settings_to_request(tmp_path):
    profile = load_profile(write(tmp_path, PROFILE))

    assert profile.name == "flir_side_v1"
    assert profile.settings == CameraSettings(1224, 1024, 60.0, "Mono8", 1500.0, 0.0)


def test_exposure_and_gain_can_be_left_to_the_camera(tmp_path):
    text = PROFILE.replace("1500", "auto").replace("gain_db: 0\n", "")

    settings = load_profile(write(tmp_path, text)).settings

    assert (settings.exposure_us, settings.gain_db) == (None, None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("width: 1224", "width: 1224.5"), "width must be a whole number"),
        (("exposure_us: 1500", "exposure_us: short"), "exposure_us must be a number or auto"),
        (("exposure_us: 1500", "exposure_us: 0"), "exposure_us must be above 0"),
        (("frame_rate: 60", "frame_rate: auto"), "frame_rate must be a number"),
        (("frame_rate: 60", "framerate: 60"), "unknown setting framerate"),
        (("height: 1024\n", ""), "missing height"),
        (("camera: flir", "camera: nicla"), "camera must be flir, got nicla"),
        (("profile: flir_side_v1", "profile: [a"), "cannot read the profile"),
    ],
)
def test_a_wrong_profile_is_refused_with_the_reason(tmp_path, change, message):
    path = write(tmp_path, PROFILE.replace(*change))

    with pytest.raises(ProfileError, match=message):
        load_profile(path)


def test_a_saved_profile_asks_for_exactly_what_the_camera_applied(tmp_path):
    path = tmp_path / "profiles" / "side.yaml"

    save_profile(path, camera_info("Off", "Off"))
    profile = load_profile(path)

    assert profile.name == "side"
    assert profile.settings == CameraSettings(1224, 1024, 59.9912, "Mono8", 1998.7654, 12.0123)


def test_automatic_exposure_and_gain_stay_automatic_in_a_saved_profile(tmp_path):
    path = tmp_path / "auto.yaml"

    save_profile(path, camera_info("Continuous", "Continuous"))

    settings = load_profile(path).settings
    assert (settings.exposure_us, settings.gain_db) == (None, None)


def test_a_saved_profile_is_never_overwritten(tmp_path):
    path = write(tmp_path, PROFILE)

    with pytest.raises(FileExistsError):
        save_profile(path, camera_info("Off", "Off"))

    assert path.read_text(encoding="utf-8") == PROFILE
