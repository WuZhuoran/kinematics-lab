import itertools
import json
import os
import struct
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from kinematics_lab.capture.base import CameraSettings, CaptureError, Clock, DropEvent, opened
from kinematics_lab.capture.nicla_source import NetworkAddress, NiclaSource, SerialPort
from tests.support.conformance import assert_camera_source_conforms

WIDTH, HEIGHT = 160, 120
SETTINGS = CameraSettings(width=WIDTH, height=HEIGHT)
TICK_MS = 50
CORRUPT = "corrupt"
UNPLUG = "unplug"
REPORT = "report"


class FakeNicla:
    """Plays the Nicla's side of the protocol for one connection.

    Each step answers one frame request: a number sends a frame of that gray
    level, `CORRUPT` sends bytes that aren't a JPEG, `REPORT` sends an error
    report and `UNPLUG` makes reading fail like a disconnected port. Requests
    after the last step get no answer.
    """

    def __init__(
        self, steps: Iterable[int | str], *, protocol: int = 1, answers_hello: bool = True
    ) -> None:
        self._steps = list(steps)
        self._protocol = protocol
        self._answers_hello = answers_hello
        self._received = bytearray()
        self._outgoing = bytearray()
        self._unplugged = False
        self._counter = 0

    def read(self, max_bytes: int, timeout_s: float) -> bytes:
        if self._unplugged and not self._outgoing:
            raise OSError(5, "Input/output error")
        data = bytes(self._outgoing[:max_bytes])
        del self._outgoing[:max_bytes]
        return data

    def write(self, data: bytes) -> None:
        self._received += data
        while True:
            if self._received.startswith(b"KLHI") and len(self._received) >= 9:
                width, height, quality = struct.unpack_from("<HHB", self._received, 4)
                del self._received[:9]
                if self._answers_hello:
                    self._send_details(width, height, quality)
            elif self._received.startswith(b"KLFR"):
                del self._received[:4]
                self._answer_frame_request()
            else:
                return

    def close(self) -> None:
        pass

    def _send_details(self, width: int, height: int, quality: int) -> None:
        details = {
            "protocol": self._protocol,
            "firmware": "4.3.3",
            "width": width,
            "height": height,
            "jpeg_quality": quality,
            "warmup_fps": 20.0,
        }
        payload = json.dumps(details).encode()
        self._outgoing += b"KLOK" + struct.pack("<I", len(payload)) + payload

    def _answer_frame_request(self) -> None:
        if not self._steps:
            return
        step = self._steps.pop(0)
        if step == UNPLUG:
            self._unplugged = True
            return
        if step == REPORT:
            message = b"RuntimeError: Frame capture has timed out"
            self._outgoing += b"KLER" + struct.pack("<I", len(message)) + message
            return
        if step == CORRUPT:
            payload = b"not a JPEG"
        else:
            image = np.full((HEIGHT, WIDTH, 3), step, dtype=np.uint8)
            payload = cv2.imencode(".jpg", image)[1].tobytes()
        header = struct.pack(
            "<4sIII", b"KLFR", self._counter, self._counter * TICK_MS, len(payload)
        )
        self._outgoing += header + payload
        self._counter += 1


class FakePort:
    """Opens the next `FakeNicla` per connection; fails like an absent device after the last."""

    def __init__(self, *connections: FakeNicla) -> None:
        self._connections = list(connections)
        self.opened = 0

    def __call__(self, path: Path) -> FakeNicla:
        if not self._connections:
            raise FileNotFoundError(2, "No such file or directory", str(path))
        self.opened += 1
        return self._connections.pop(0)


def ticking_clock() -> Clock:
    """A clock that advances 1 ms every time it is read."""
    ticks = itertools.count(step=1_000_000)
    return lambda: next(ticks)


class ManualClock:
    """A clock that only moves when the test sets `now_ns`."""

    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns


def make_source(port: FakePort, **options: Any) -> NiclaSource:
    return NiclaSource(
        Path("/dev/ttyACM0"),
        camera_id="nicla-01",
        session_id="s-test",
        open_stream=port,
        clock=options.pop("clock", None) or ticking_clock(),
        sleep=options.pop("sleep", lambda _: None),
        **options,
    )


def read_frames(source: NiclaSource, count: int, timeout_s: float = 0.01) -> list[Any]:
    """Read until `count` frames arrive, giving up after a few timeouts."""
    packets = []
    for _ in range(count + 3):
        if (packet := source.read(timeout_s)) is not None:
            packets.append(packet)
        if len(packets) == count:
            break
    return packets


def gray_levels(packets: list[Any]) -> list[int]:
    return [round(float(packet.image.mean())) for packet in packets]


def test_nicla_source_passes_the_camera_source_conformance_suite() -> None:
    source = make_source(FakePort(FakeNicla([10, 20, 30, 40, 50])))

    packets = assert_camera_source_conforms(source, SETTINGS, frame_count=5)

    assert len(packets) == 5


def test_frames_carry_host_timestamps_and_the_nicla_counter_and_clock() -> None:
    source = make_source(FakePort(FakeNicla([40, 80, 120])))

    with opened(source, SETTINGS):
        packets = read_frames(source, 3)

    assert [p.frame_id for p in packets] == [0, 1, 2]
    assert {p.timestamp_source for p in packets} == {"host_monotonic"}
    assert [p.device_frame_id for p in packets] == [0, 1, 2]
    assert [p.device_timestamp_ns for p in packets] == [0, 50_000_000, 100_000_000]
    assert gray_levels(packets) == pytest.approx([40, 80, 120], abs=2)


def test_a_frame_that_fails_to_decode_is_counted_and_recorded_as_a_drop() -> None:
    source = make_source(FakePort(FakeNicla([10, CORRUPT, 30])))

    with opened(source, SETTINGS):
        packets = read_frames(source, 2)
        stats = source.stats()

    assert [p.frame_id for p in packets] == [0, 2]
    assert stats.incomplete_frames == 1
    assert stats.drop_events == [DropEvent("nicla-01", 0, 2)]


def test_a_lost_connection_is_reopened_and_the_gap_recorded_as_a_drop() -> None:
    sleeps: list[float] = []
    port = FakePort(FakeNicla([10, 20, UNPLUG]), FakeNicla([30, 40]))
    source = make_source(port, sleep=sleeps.append)

    with opened(source, SETTINGS):
        packets = read_frames(source, 4)
        stats = source.stats()

    frame_ids = [p.frame_id for p in packets]
    assert gray_levels(packets) == pytest.approx([10, 20, 30, 40], abs=2)
    assert frame_ids[:2] == [0, 1]
    assert frame_ids[3] == frame_ids[2] + 1
    assert stats.drop_events == [DropEvent("nicla-01", 1, frame_ids[2])]
    assert stats.reconnects == 1
    assert sleeps == [0.5]


def test_a_nicla_that_stops_sending_frames_is_reconnected() -> None:
    port = FakePort(FakeNicla([10]), FakeNicla([20]))
    source = make_source(port, stall_timeout_s=0.5)

    with opened(source, SETTINGS):
        packets = read_frames(source, 2, timeout_s=1.0)
        stats = source.stats()

    assert gray_levels(packets) == pytest.approx([10, 20], abs=2)
    assert stats.reconnects == 1


def test_a_frame_that_waited_while_the_consumer_was_busy_is_delivered() -> None:
    clock = ManualClock()
    source = make_source(FakePort(FakeNicla([10, 20])), clock=clock, stall_timeout_s=3.0)

    with opened(source, SETTINGS):
        clock.now_ns += 5_000_000_000
        packet = source.read(timeout_s=0.0)
        stats = source.stats()

    assert packet is not None
    assert gray_levels([packet]) == pytest.approx([10], abs=2)
    assert stats.reconnects == 0


def test_an_error_reported_by_the_nicla_while_streaming_leads_to_a_reconnect() -> None:
    port = FakePort(FakeNicla([10, REPORT]), FakeNicla([30]))
    source = make_source(port)

    with opened(source, SETTINGS):
        packets = read_frames(source, 2)
        stats = source.stats()

    assert gray_levels(packets) == pytest.approx([10, 30], abs=2)
    assert stats.reconnects == 1


def test_reading_fails_once_every_reconnect_attempt_fails() -> None:
    sleeps: list[float] = []
    source = make_source(
        FakePort(FakeNicla([10, UNPLUG])), sleep=sleeps.append, reconnect_attempts=3
    )

    with opened(source, SETTINGS):
        read_frames(source, 1)
        with pytest.raises(CaptureError, match="3 reconnect attempts failed"):
            source.read(timeout_s=0.01)

    assert sleeps == [0.5, 1.0, 2.0]


def test_open_explains_what_to_check_when_the_nicla_does_not_answer() -> None:
    source = make_source(FakePort(FakeNicla([], answers_hello=False)), hello_timeout_s=0.1)

    with pytest.raises(CaptureError, match=r"install\.py"):
        source.open(SETTINGS)


def test_open_rejects_a_nicla_running_another_protocol_version() -> None:
    source = make_source(FakePort(FakeNicla([], protocol=2)))

    with pytest.raises(CaptureError, match="protocol 2"):
        source.open(SETTINGS)


@pytest.mark.parametrize(
    "settings",
    [
        CameraSettings(width=1280, height=720),
        CameraSettings(width=640),
        CameraSettings(frame_rate=30.0),
        CameraSettings(exposure_us=1000.0),
        CameraSettings(pixel_format="BayerRG8"),
    ],
)
def test_open_rejects_settings_the_nicla_cannot_apply(settings: CameraSettings) -> None:
    port = FakePort(FakeNicla([]))

    with pytest.raises(CaptureError):
        make_source(port).open(settings)

    assert port.opened == 0


def test_serial_port_carries_every_byte_value_unchanged_in_both_directions() -> None:
    pytest.importorskip("termios", reason="serial ports need POSIX termios")
    controller, device = os.openpty()
    port = SerialPort(Path(os.ttyname(device)))
    every_byte = bytes(range(256))

    try:
        os.write(controller, every_byte)
        received = b""
        while len(received) < len(every_byte) and (chunk := port.read(512, timeout_s=1.0)):
            received += chunk
        port.write(every_byte)
        sent = b""
        while len(sent) < len(every_byte):
            sent += os.read(controller, 512)
    finally:
        port.close()
        os.close(device)
        os.close(controller)

    assert received == every_byte
    assert sent == every_byte


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("192.168.1.50", NetworkAddress("192.168.1.50", 5600)),
        ("nicla.local:81", NetworkAddress("nicla.local", 81)),
    ],
)
def test_a_network_address_has_a_default_port(text: str, expected: NetworkAddress) -> None:
    assert NetworkAddress.parse(text) == expected


@pytest.mark.parametrize("text", ["", ":5600", "nicla:0", "nicla:usb"])
def test_a_network_address_without_a_host_or_valid_port_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match=r"HOST|invalid literal"):
        NetworkAddress.parse(text)
