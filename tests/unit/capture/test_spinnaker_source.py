import itertools
import sys
from collections.abc import Iterable
from typing import Any

import pytest

from kinematics_lab.capture.base import (
    CameraSettings,
    CaptureError,
    DropEvent,
    FramePacket,
    opened,
)
from kinematics_lab.capture.spinnaker_source import SpinnakerSource, load_pyspin
from tests.support.conformance import assert_camera_source_conforms
from tests.support.fake_pyspin import SILENCE, UNPLUG, FakeFlir, FakePySpin, Shot

PERIOD_MS = 1000 / 60


def shots(periods: Iterable[int], start_ms: float = 5000.0) -> list[Shot | str]:
    """Images taken at multiples of the frame period, 60 FPS."""
    return [Shot(start_ms + period * PERIOD_MS) for period in periods]


def make_source(sdk: FakePySpin, serial: str | None = None, **options: Any) -> SpinnakerSource:
    ticks = itertools.count(step=1_000_000)
    options.setdefault("clock", lambda: next(ticks))
    return SpinnakerSource(
        serial, session_id="s-test", load_sdk=lambda: sdk, sleep=lambda _: None, **options
    )


def read_all(source: SpinnakerSource, reads: int) -> list[FramePacket]:
    packets = [source.read(timeout_s=0.01) for _ in range(reads)]
    return [packet for packet in packets if packet is not None]


def test_flir_source_passes_the_camera_source_conformance_suite() -> None:
    camera = FakeFlir(script=shots(range(5)))

    packets = assert_camera_source_conforms(make_source(FakePySpin(camera)), frame_count=5)

    assert [p.frame_id for p in packets] == [0, 1, 2, 3, 4]
    assert {p.camera_id for p in packets} == {"flir-111"}
    assert packets[0].image.shape == (1024, 1224)
    assert packets[1].device_timestamp_ns == round((5000 + PERIOD_MS) * 1e6)
    assert (packets[0].exposure_us, packets[0].gain_db) == (5001.4, 12.0)
    assert camera.released_images == 5


def test_lost_frames_are_found_from_timestamps_although_the_device_ids_have_no_gap() -> None:
    camera = FakeFlir(script=shots([0, 1, 5, 6]))
    source = make_source(FakePySpin(camera))

    with opened(source, CameraSettings()):
        packets = read_all(source, 4)

    assert [p.device_frame_id for p in packets] == [0, 1, 2, 3]
    assert [p.frame_id for p in packets] == [0, 1, 5, 6]
    assert source.stats().drop_events == [DropEvent("flir-111", 1, 5)]


def test_timing_jitter_is_not_reported_as_lost_frames() -> None:
    camera = FakeFlir(script=[Shot(0.0), Shot(1.4 * PERIOD_MS), Shot(2 * PERIOD_MS)])
    source = make_source(FakePySpin(camera))

    with opened(source, CameraSettings()):
        packets = read_all(source, 3)

    assert [p.frame_id for p in packets] == [0, 1, 2]


def test_an_incomplete_frame_is_counted_and_leaves_a_gap() -> None:
    script = [Shot(0.0), Shot(PERIOD_MS, incomplete=True), Shot(2 * PERIOD_MS)]
    camera = FakeFlir(script=script)
    source = make_source(FakePySpin(camera))

    with opened(source, CameraSettings()):
        packets = read_all(source, 2)

    assert [p.frame_id for p in packets] == [0, 2]
    assert source.stats().incomplete_frames == 1
    assert camera.released_images == 3


def test_requested_settings_replace_the_ones_the_camera_kept() -> None:
    camera = FakeFlir()
    source = make_source(FakePySpin(camera))
    settings = CameraSettings(
        width=2448, height=2048, frame_rate=75.0, exposure_us=2000.0, gain_db=6.0
    )

    with opened(source, settings) as info:
        pass

    assert (info.width, info.height, info.frame_rate) == (2448, 2048, 75.0)
    assert info.pixel_format == "Mono8"
    applied = info.applied_settings
    assert (applied["exposure_auto"], applied["exposure_us"]) == ("Off", 2000.0)
    assert (applied["gain_auto"], applied["gain_db"]) == ("Off", 6.0)
    assert applied["trigger_mode"] == "Off"
    assert applied["balance_ratio"] is None
    assert applied["driver_buffers"] == 53  # 256 MiB of 5 MB frames


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (CameraSettings(width=640, height=480), "unsupported size 640x480"),
        (CameraSettings(pixel_format="BGR8"), "delivers Mono8, not BGR8"),
        (CameraSettings(frame_rate=200.0), r"AcquisitionFrameRate must be between 1.00 and 151.61"),
        (CameraSettings(frame_rate=0.0), "AcquisitionFrameRate must be between"),
        (CameraSettings(gain_db=60.0), "Gain must be between"),
    ],
)
def test_settings_the_camera_cannot_apply_are_refused(
    settings: CameraSettings, message: str
) -> None:
    sdk = FakePySpin(FakeFlir())

    with pytest.raises(CaptureError, match=message):
        make_source(sdk).open(settings)

    assert not sdk.IsInUse()


def test_the_camera_is_chosen_by_serial_number() -> None:
    sdk = FakePySpin(FakeFlir("222"), FakeFlir("111", shots([0])))
    source = make_source(sdk, "111", camera_id="side")

    with opened(source, CameraSettings()) as info:
        [packet] = read_all(source, 1)

    assert info.applied_settings["serial"] == "111"
    assert packet.camera_id == "side"


@pytest.mark.parametrize(
    ("cameras", "serial", "message"),
    [
        ([], None, "no FLIR camera found"),
        (["222", "111"], None, "choose a serial number: 111, 222"),
        (["222"], "111", "no FLIR camera with serial number 111; found 222"),
    ],
)
def test_an_unclear_or_missing_camera_is_an_error(
    cameras: list[str], serial: str | None, message: str
) -> None:
    sdk = FakePySpin(*(FakeFlir(name) for name in cameras))

    with pytest.raises(CaptureError, match=message):
        make_source(sdk, serial).open(CameraSettings())


@pytest.mark.parametrize("failure", [[UNPLUG], [SILENCE] * 4])
def test_a_lost_camera_is_reopened_and_the_missed_frames_are_estimated(failure: list[str]) -> None:
    """The camera's clock restarts, so the gap comes from the host clock."""
    sdk = FakePySpin(FakeFlir(script=[*shots([0, 1]), *failure]))
    now = 0

    def clock() -> int:
        return now

    source = make_source(sdk, clock=clock, stall_timeout_s=0.035)
    with opened(source, CameraSettings(frame_rate=100.0)):
        packets = read_all(source, 2)
        while source.stats().reconnects == 0:
            now += 10_000_000
            sdk.plug_in(FakeFlir(script=shots([0, 1], start_ms=0.0)))
            assert source.read(timeout_s=0.01) is None
        lost_at_ns = now
        now += 100_000_000
        packets += read_all(source, 1)

    missed = round((lost_at_ns + 100_000_000) / 10_000_000)
    assert packets[-1].frame_id == packets[1].frame_id + missed
    assert source.stats().dropped_frames >= missed - 1


def test_reading_fails_when_the_camera_stays_away() -> None:
    sdk = FakePySpin(FakeFlir(script=[*shots([0]), UNPLUG]))
    source = make_source(sdk, reconnect_attempts=3)
    source.open(CameraSettings())
    source.read()

    with pytest.raises(CaptureError, match="3 reconnect attempts failed"):
        source.read()

    assert sdk.released


def test_a_camera_that_fails_to_start_leaves_the_sdk_released() -> None:
    sdk = FakePySpin(FakeFlir(fails_to_start=True))

    with pytest.raises(CaptureError, match="Could not initialise the camera"):
        make_source(sdk).open(CameraSettings())

    assert sdk.released


def test_the_sdk_is_released_only_after_the_last_source_closes() -> None:
    sdk = FakePySpin(FakeFlir("111"), FakeFlir("222"))
    first, second = make_source(sdk, "111"), make_source(sdk, "222")
    first.open(CameraSettings())
    second.open(CameraSettings())

    first.close()
    released_early = sdk.released
    second.close()

    assert not released_early
    assert sdk.released


def test_a_missing_sdk_says_which_image_to_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "PySpin", None)

    with pytest.raises(CaptureError, match=r"flir-cameras\.md"):
        load_pyspin()
