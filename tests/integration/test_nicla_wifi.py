"""The board's stream script and `NiclaSource` talk to each other over TCP.

`scripts/nicla/main.py` runs unchanged in a separate process, with stand-ins for
the camera, the LEDs and the Wi-Fi radio.
"""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kinematics_lab.capture.base import CameraSettings, CaptureError, opened
from kinematics_lab.capture.nicla_source import NetworkAddress, NiclaSource
from tests.support.conformance import assert_camera_source_conforms

REPOSITORY = Path(__file__).parents[2]
SETTINGS = CameraSettings(width=160, height=120)


@pytest.fixture
def board(tmp_path):
    """Start the script with the given wifi.json; returns its address and the USB flag file."""
    processes = []
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    usb_flag = tmp_path / "usb-connected"

    def start(wifi, frame_delay_ms=1):
        (tmp_path / "wifi.json").write_text(json.dumps(wifi))
        command = [
            sys.executable,
            str(REPOSITORY / "tests/support/fake_openmv.py"),
            str(REPOSITORY / "scripts/nicla/main.py"),
            str(port),
            str(usb_flag),
            str(frame_delay_ms),
        ]
        processes.append(subprocess.Popen(command, cwd=tmp_path))
        return NetworkAddress("127.0.0.1", port), usb_flag

    yield start
    for process in processes:
        process.kill()
        process.wait()


def make_source(address, **options):
    return NiclaSource(address, camera_id="nicla-01", session_id="s", **options)


def open_when_listening(source):
    """Open the source once the script has started."""
    for _ in range(100):
        try:
            return source.open(SETTINGS)
        except CaptureError as error:
            if "refused" not in str(error) and "timed out" not in str(error):
                raise
            time.sleep(0.1)
    raise AssertionError("the script did not start listening")


def test_frames_arrive_over_wifi_in_order_with_their_own_pixels(board):
    address, _ = board({"ssid": "lab", "password": "secret"})
    probe = make_source(address)
    info = open_when_listening(probe)
    probe.close()

    packets = assert_camera_source_conforms(make_source(address), SETTINGS, frame_count=20)

    assert [p.device_frame_id for p in packets] == list(range(20))
    assert [round(p.image.mean()) for p in packets[:3]] == pytest.approx([10, 20, 30], abs=2)
    assert info.applied_settings["transport"] == "wifi-tcp"
    assert info.applied_settings["wifi"]["connected"]


def test_a_host_that_lost_its_connection_can_connect_again(board):
    address, _ = board({"ssid": "lab", "password": "secret"})
    abandoned = make_source(address)
    open_when_listening(abandoned)
    abandoned.read()

    with opened(make_source(address), SETTINGS):
        pass  # accepted although the first connection was never closed

    abandoned.close()


def test_usb_takes_over_from_a_wifi_connection(board):
    address, usb_flag = board({"ssid": "lab", "password": "secret"})
    source = make_source(address, reconnect_attempts=1, reconnect_delay_s=0.0, hello_timeout_s=1.0)
    open_when_listening(source)
    assert source.read() is not None

    usb_flag.touch()

    def read_until_it_fails():
        for _ in range(200):
            source.read(timeout_s=0.1)

    with pytest.raises(CaptureError, match="lost the Nicla"):
        read_until_it_fails()
    source.close()
