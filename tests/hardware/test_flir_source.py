"""FLIR cameras stream frames that follow the frame contract and report losses.

Needs a Teledyne FLIR camera on USB 3 and the image `kinlab:jetson-flir`:

    scripts/jetson/kinlab-docker.sh flir python -m pytest -m hardware \
        tests/hardware/test_flir_source.py

The first two connected cameras are tested in turn. No image is saved.
"""

import itertools
import shutil
import time
from pathlib import Path

import pytest

from kinematics_lab.capture.base import CameraSettings, CaptureError, iter_frames, opened
from kinematics_lab.capture.spinnaker_source import SpinnakerSource, load_pyspin
from kinematics_lab.config.camera_profile import load_profile, save_profile
from kinematics_lab.recording.recorder import Recorder
from kinematics_lab.recording.transcode import transcode
from tests.support.conformance import assert_camera_source_conforms

pytestmark = pytest.mark.hardware

FRAME_RATE = 60.0


def connected_serials() -> list[str]:
    try:
        sdk = load_pyspin()
    except CaptureError as error:
        pytest.skip(str(error))
    system = sdk.System.GetInstance()
    cameras = system.GetCameras()
    serials = [
        str(cameras.GetByIndex(index).TLDevice.DeviceSerialNumber.GetValue())
        for index in range(cameras.GetSize())
    ]
    cameras.Clear()
    system.ReleaseInstance()
    return sorted(serials)


@pytest.fixture(params=[0, 1], ids=["first", "second"])
def serial(request: pytest.FixtureRequest) -> str:
    serials = connected_serials()
    if request.param >= len(serials):
        pytest.skip(f"No FLIR camera detected at position {request.param + 1}")
    return serials[request.param]


@pytest.mark.parametrize(
    ("width", "height", "frame_rate", "exposure_us", "gain_db"),
    [(1224, 1024, 60.0, 2000.0, 12.0), (2448, 2048, 30.0, 5000.0, 0.0)],
)
def test_settings_are_read_back_within_the_steps_of_the_camera(
    serial: str, width: int, height: int, frame_rate: float, exposure_us: float, gain_db: float
) -> None:
    source = SpinnakerSource(serial, session_id="hardware-test")
    settings = CameraSettings(width, height, frame_rate, "Mono8", exposure_us, gain_db)

    with opened(source, settings) as info:
        frame = next(iter_frames(source))

    assert info.frame_rate == pytest.approx(frame_rate, rel=0.005)
    assert info.applied_settings["exposure_us"] == pytest.approx(exposure_us, rel=0.01)
    assert info.applied_settings["gain_db"] == pytest.approx(gain_db, abs=0.1)
    assert frame.exposure_us == pytest.approx(exposure_us, rel=0.01)
    assert frame.image.shape == (height, width)


def test_a_saved_profile_reproduces_the_applied_settings(serial: str, tmp_path: Path) -> None:
    path = tmp_path / "profile.yaml"
    requested = CameraSettings(1224, 1024, 59.0, "Mono8", 1503.0, 7.3)
    with opened(SpinnakerSource(serial, session_id="hardware-test"), requested) as first:
        save_profile(path, first)
    with opened(SpinnakerSource(serial, session_id="hardware-test"), CameraSettings()):
        pass  # leaves other settings in the camera

    settings = load_profile(path).settings
    with opened(SpinnakerSource(serial, session_id="hardware-test"), settings) as second:
        pass

    assert second.frame_rate == pytest.approx(first.frame_rate, rel=0.001)
    for name in ("exposure_us", "gain_db"):
        applied = [info.applied_settings[name] for info in (first, second)]
        print(f"{name}: applied {applied[0]}, after reloading {applied[1]}")
        assert applied[1] == pytest.approx(applied[0], rel=0.002)
    same = ("exposure_auto", "gain_auto", "video_mode", "trigger_mode")
    assert all(first.applied_settings[n] == second.applied_settings[n] for n in same)


def test_one_minute_at_60_fps_loses_no_frame(serial: str) -> None:
    source = SpinnakerSource(serial, session_id="hardware-test")

    packets = assert_camera_source_conforms(source, frame_count=3600)

    seconds = (packets[-1].timestamp_ns - packets[0].timestamp_ns) / 1e9
    assert source.stats().dropped_frames == 0
    assert source.stats().incomplete_frames == 0
    assert (len(packets) - 1) / seconds == pytest.approx(FRAME_RATE, rel=0.01)


def test_frames_lost_while_the_reader_is_blocked_are_reported(serial: str) -> None:
    """The driver holds one second of frames; a 3 s pause overflows it."""
    source = SpinnakerSource(serial, session_id="hardware-test")

    with opened(source, CameraSettings()):
        frames = iter_frames(source)
        first = last = next(frames)
        time.sleep(3.0)
        while last.timestamp_ns - first.timestamp_ns < 4_000_000_000:
            last = next(frames)

    assert first.device_timestamp_ns is not None
    assert last.device_timestamp_ns is not None
    seconds = (last.device_timestamp_ns - first.device_timestamp_ns) / 1e9
    assert source.stats().dropped_frames > FRAME_RATE
    assert last.frame_id == pytest.approx(seconds * FRAME_RATE, abs=2)


def test_a_camera_that_restarts_is_opened_again(serial: str) -> None:
    """`DeviceReset` restarts the camera, which looks like unplugging it."""
    source = SpinnakerSource(serial, session_id="hardware-test")

    with opened(source, CameraSettings()):
        frames = iter_frames(source)
        before = next(frames)
        assert source._device is not None
        reset = source._device.nodes._map.GetNode("DeviceReset")
        load_pyspin().CCommandPtr(reset).Execute()
        del reset
        after = next(frames)
        while source.stats().reconnects == 0:
            before, after = after, next(frames)

    away_s = (after.timestamp_ns - before.timestamp_ns) / 1e9
    assert source.stats().reconnects == 1
    assert after.frame_id - before.frame_id == pytest.approx(away_s * FRAME_RATE, abs=2)


def test_ten_seconds_are_stored_and_converted_to_mp4_without_loss(
    serial: str, tmp_path: Path
) -> None:
    """Writes 750 MB to a temporary directory and deletes it."""
    source = SpinnakerSource(serial, session_id="hardware-test")
    raw = tmp_path / "raw"
    raw.mkdir()

    try:
        with opened(source, CameraSettings()) as info:
            frame_bytes = info.width * info.height
            with Recorder(raw, "hardware-test", info.camera_id, frame_bytes) as recorder:
                for packet in itertools.islice(iter_frames(source), 600):
                    recorder.write(packet)
                stored = recorder.close()
        converted = transcode(raw, tmp_path / "video.mp4")
    finally:
        shutil.rmtree(tmp_path)

    assert (stored.frames, stored.overrun_alarms, stored.error) == (600, 0, None)
    assert converted == 600
    assert source.stats().dropped_frames == 0


def test_two_cameras_stream_at_the_same_time_in_one_program() -> None:
    serials = connected_serials()
    if len(serials) < 2:
        pytest.skip("Needs two FLIR cameras")
    first, second = (SpinnakerSource(serial, session_id="hardware-test") for serial in serials[:2])

    with opened(first, CameraSettings()), opened(second, CameraSettings()):
        for _ in range(300):
            next(iter_frames(first))
            next(iter_frames(second))

    assert (first.stats().frames, second.stats().frames) == (300, 300)
    assert first.stats().dropped_frames == second.stats().dropped_frames == 0
