"""The Nicla Vision streams frames that follow the frame contract.

Needs an Arduino Nicla Vision running `scripts/nicla/main.py`, on USB at the
serial port in `KINLAB_NICLA_PORT` (default `/dev/ttyACM0`). In the Docker
image, `scripts/jetson/kinlab-docker.sh` passes the port through and sets the
variable. Set `KINLAB_NICLA_WIFI` to the board's address to test Wi-Fi instead.
"""

import itertools
import os
from pathlib import Path

import pytest

from kinematics_lab.capture.base import CameraSettings
from kinematics_lab.capture.nicla_source import NetworkAddress, NiclaSource
from tests.support.conformance import assert_camera_source_conforms

pytestmark = pytest.mark.hardware

FRAME_COUNT = 60


@pytest.fixture
def nicla_port() -> Path | NetworkAddress:
    if address := os.environ.get("KINLAB_NICLA_WIFI"):
        return NetworkAddress.parse(address)
    port = Path(os.environ.get("KINLAB_NICLA_PORT") or "/dev/ttyACM0")
    if not port.exists():
        pytest.skip(f"No Nicla Vision serial port at {port}")
    return port


def test_nicla_streams_vga_frames_without_gaps(nicla_port: Path | NetworkAddress) -> None:
    source = NiclaSource(nicla_port, camera_id="nicla-01", session_id="hardware-test")

    packets = assert_camera_source_conforms(
        source, CameraSettings(width=640, height=480), frame_count=FRAME_COUNT
    )

    assert [p.device_frame_id for p in packets] == list(range(FRAME_COUNT))
    assert all(b > a for a, b in itertools.pairwise(p.timestamp_ns for p in packets))
    assert source.stats().dropped_frames == 0
