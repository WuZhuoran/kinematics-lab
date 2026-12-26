"""Run `scripts/nicla/main.py` on CPython with stand-ins for the OpenMV modules.

    python fake_openmv.py <main.py> <port> <usb-flag-file> <frame-delay-ms>

The working directory plays the board's drive. The host counts as connected over
USB while the flag file exists. Sockets are real. Frames are JPEG images whose
gray level is ten times the snapshot number.
"""

import errno
import runpy
import socket as real_socket
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

script, port, usb_flag, frame_delay_ms = sys.argv[1:]


class Socket(real_socket.socket):
    """Reports timeouts with the error numbers that MicroPython uses."""

    def bind(self, address):
        super().bind(("127.0.0.1", int(port)))

    def recv(self, size):
        try:
            return super().recv(size)
        except TimeoutError:
            raise OSError(errno.ETIMEDOUT, "timeout") from None

    def accept(self):
        descriptor, address = self._accept()
        return Socket(fileno=descriptor), address


class Image:
    def __init__(self, number):
        self._gray = 10 * number % 250

    def compress(self, quality):
        self._jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), self._gray, np.uint8))[1].tobytes()

    def size(self):
        return len(self._jpeg)

    def __buffer__(self, flags):
        return memoryview(self._jpeg)


class Sensor(ModuleType):
    RGB565, QQVGA, QVGA, VGA = range(4)
    number = 0

    def snapshot(self):
        time.sleep(int(frame_delay_ms) / 1000)
        self.number += 1
        return Image(self.number)

    def reset(self):
        self.number = -10  # the script takes 10 warm-up frames

    def width(self):
        return 160

    def height(self):
        return 120

    def get_id(self):
        return 0x21

    def set_pixformat(self, _):
        pass

    set_framesize = set_pixformat

    def skip_frames(self, time):
        pass


class Usb:
    def setinterrupt(self, _):
        pass

    def isconnected(self):
        return Path(usb_flag).exists()

    def recv(self, size, timeout):
        time.sleep(timeout / 1000)
        return b""

    def send(self, data, timeout):
        return len(data)


class Wlan:
    joined = False

    def __init__(self, _):
        pass

    def deinit(self):
        pass

    def active(self, _):
        pass

    def connect(self, ssid, password):
        self.joined = (ssid, password) == ("lab", "secret")

    def isconnected(self):
        return self.joined

    def ifconfig(self):
        return ("127.0.0.1", "255.255.255.0", "127.0.0.1", "127.0.0.1")


def module(name, **members):
    sys.modules[name] = ModuleType(name)
    vars(sys.modules[name]).update(members)


sys.modules["sensor"] = Sensor("sensor")
module("omv", version_string=lambda: "4.3.3", board_type=lambda: "NICLAV", board_id=lambda: "0")
led = SimpleNamespace(on=lambda: None, off=lambda: None, toggle=lambda: None)
module("pyb", LED=lambda _: led, USB_VCP=Usb)
module("network", WLAN=Wlan, STA_IF=0)
module(
    "socket",
    socket=Socket,
    **{
        n: getattr(real_socket, n) for n in ("AF_INET", "SOCK_STREAM", "SOL_SOCKET", "SO_REUSEADDR")
    },
)
time.ticks_ms = lambda: time.monotonic_ns() // 1_000_000
time.ticks_diff = lambda a, b: a - b
time.ticks_add = lambda a, b: a + b
time.sleep_ms = lambda ms: time.sleep(ms / 1000)
runpy.run_path(script, run_name="__main__")
