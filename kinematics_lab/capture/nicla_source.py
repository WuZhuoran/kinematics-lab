"""Arduino Nicla Vision over USB serial or Wi-Fi through the `CameraSource` interface.

The Nicla runs `scripts/nicla/main.py` under OpenMV firmware and answers
requests with protocol 1, on its USB serial port or on a TCP connection. All
integers are little-endian:

    host  -> Nicla  b"KLHI" <HHB width, height, JPEG quality>  apply settings, reset counter
    Nicla -> host   b"KLOK" <I n> and n bytes of JSON           settings applied
    Nicla -> host   b"KLER" <I n> and n bytes of UTF-8          error message
    host  -> Nicla  b"KLFR"                                     request one frame
    Nicla -> host   b"KLFR" <III counter, ticks_ms, n> and n bytes of JPEG

The source keeps one request ahead, so the Nicla captures the next frame while
the host decodes the current one. Frames are stamped with the host monotonic
clock on receipt (decision 0007); the Nicla's frame counter and millisecond
tick go in `device_frame_id` and `device_timestamp_ns`.
"""

import json
import logging
import os
import select
import socket
import struct
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

import cv2
import numpy as np

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureError,
    CaptureStats,
    Clock,
    FrameIdGapDetector,
    FramePacket,
    host_monotonic_ns,
)

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
MODEL = "Arduino Nicla Vision"
SUPPORTED_SIZES = ((160, 120), (320, 240), (640, 480))
DEFAULT_SIZE = (640, 480)
WIFI_PORT = 5600

_HELLO = struct.Struct("<4sHHB")
_REPLY = struct.Struct("<4sI")
_FRAME = struct.Struct("<4sIII")
_MAX_REPLY_BYTES = 64 * 1024
_MAX_JPEG_BYTES = 1024 * 1024
_READ_CHUNK = 64 * 1024
_INSTALL_HINT = (
    "check that scripts/nicla/install.py was run, that the board was reset "
    "afterwards and that no other program is connected to it"
)


class NiclaProtocolError(CaptureError):
    """The Nicla didn't reply in time or sent bytes that don't follow the protocol."""


class NiclaReportedError(NiclaProtocolError):
    """The script on the Nicla reported an error, for example a sensor timeout."""


@dataclass(frozen=True)
class NetworkAddress:
    """Where the Nicla listens on the local network."""

    host: str
    port: int = WIFI_PORT

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read `host` or `host:port`.

        Raises:
            ValueError: The port isn't a number from 1 to 65535, or the host is missing.
        """
        host, _, port = text.partition(":")
        number = int(port) if port else WIFI_PORT
        if not host or not 1 <= number <= 65535:
            raise ValueError(f"expected HOST or HOST:PORT, got {text!r}")
        return cls(host, number)

    def __str__(self) -> str:
        return f"{self.host}:{self.port}"


class ByteStream(Protocol):
    """Byte transport to the Nicla: its USB serial port or a TCP connection."""

    def read(self, max_bytes: int, timeout_s: float) -> bytes:
        """Return 1 to `max_bytes` bytes, or `b""` if none arrived within `timeout_s`.

        Raises:
            OSError: The device disconnected.
        """
        ...

    def write(self, data: bytes) -> None:
        """Send all of `data`."""
        ...

    def close(self) -> None:
        """Release the transport."""
        ...


class SerialPort:
    """Exclusive raw access to a USB serial port such as `/dev/ttyACM0` (Linux).

    The baud rate means nothing over USB, but OpenMV firmware switches to its
    IDE debug protocol at some rates, so the port is set to 115200 explicitly.

    Raises:
        OSError: The port can't be opened, for example without permission.
    """

    _fd: int

    def __init__(self, path: Path) -> None:
        if sys.platform == "win32":
            raise OSError(f"cannot open {path}: serial ports need Linux or macOS")
        # POSIX-only modules, imported here so the package still imports on Windows.
        import fcntl
        import termios
        import tty

        self._fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self._fd, termios.TIOCEXCL)
            attributes = termios.tcgetattr(self._fd)
            tty.cfmakeraw(attributes)
            attributes[4] = attributes[5] = termios.B115200
            termios.tcsetattr(self._fd, termios.TCSANOW, attributes)
            termios.tcflush(self._fd, termios.TCIOFLUSH)
        except termios.error as error:
            os.close(self._fd)
            raise OSError(f"{path} is not a usable serial port: {error}") from error
        except OSError:
            os.close(self._fd)
            raise

    def read(self, max_bytes: int, timeout_s: float) -> bytes:
        readable, _, _ = select.select([self._fd], [], [], max(timeout_s, 0.0))
        if not readable:
            return b""
        data = os.read(self._fd, max_bytes)
        if not data:
            raise ConnectionError("the serial port was closed by the device")
        return data

    def write(self, data: bytes) -> None:
        view = memoryview(data)
        while view:
            _, writable, _ = select.select([], [self._fd], [], 1.0)
            if not writable:
                raise TimeoutError("the serial port accepted no data for 1 s")
            view = view[os.write(self._fd, view) :]

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


class TcpStream:
    """TCP connection to a Nicla on the local network.

    The connection is neither encrypted nor authenticated, so use it only on a
    network where everyone may see the video.

    Raises:
        OSError: The Nicla can't be reached within `connect_timeout_s`.
    """

    def __init__(self, address: NetworkAddress, connect_timeout_s: float = 5.0) -> None:
        self._socket = socket.create_connection((address.host, address.port), connect_timeout_s)
        # Frame requests are 4 bytes; don't hold them back to fill a packet.
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def read(self, max_bytes: int, timeout_s: float) -> bytes:
        readable, _, _ = select.select([self._socket], [], [], max(timeout_s, 0.0))
        if not readable:
            return b""
        data = self._socket.recv(max_bytes)
        if not data:
            raise ConnectionError("the Nicla closed the connection")
        return data

    def write(self, data: bytes) -> None:
        self._socket.settimeout(1.0)
        self._socket.sendall(data)

    def close(self) -> None:
        self._socket.close()


def open_stream(port: Path | NetworkAddress) -> ByteStream:
    """Open the serial port or network address `port`."""
    return TcpStream(port) if isinstance(port, NetworkAddress) else SerialPort(port)


class _Connection:
    """One open stream to the Nicla and the bytes received but not yet parsed.

    Attributes:
        last_activity_ns: When a request was last sent or bytes last arrived.
    """

    def __init__(self, stream: ByteStream, clock: Clock) -> None:
        self._stream = stream
        self._clock = clock
        self._buffer = bytearray()
        self.last_activity_ns = clock()

    def hello(self, size: tuple[int, int], quality: int, deadline_ns: int) -> dict[str, Any]:
        """Ask the Nicla to apply `size` and `quality` and return what it applied."""
        self._stream.write(_HELLO.pack(b"KLHI", *size, quality))
        buffer = self._buffer
        while (start := _find_reply(buffer)) < 0:
            # Skip bytes left over from an earlier session, keeping a possible partial magic.
            del buffer[: max(0, len(buffer) - 3)]
            if not self._fill(len(buffer) + 1, deadline_ns):
                raise NiclaProtocolError("the Nicla did not reply to the hello")
        del buffer[:start]
        return self._read_reply(deadline_ns)

    def request_frame(self) -> None:
        self._stream.write(b"KLFR")
        self.last_activity_ns = self._clock()

    def receive_frame(self, deadline_ns: int) -> tuple[int, int, bytes] | None:
        """Return `(counter, ticks_ms, jpeg)`, or `None` if the frame is not complete in time."""
        buffer = self._buffer
        if not self._fill(_FRAME.size, deadline_ns):
            return None
        if buffer.startswith(b"KLER"):
            self._read_reply(deadline_ns)
        magic, counter, ticks_ms, size = _FRAME.unpack_from(buffer)
        if magic != b"KLFR" or size > _MAX_JPEG_BYTES:
            raise NiclaProtocolError(f"expected a frame header, got {bytes(buffer[:16])!r}")
        end = _FRAME.size + size
        if not self._fill(end, deadline_ns):
            return None
        jpeg = bytes(buffer[_FRAME.size : end])
        del buffer[:end]
        return counter, ticks_ms, jpeg

    def close(self) -> None:
        self._stream.close()

    def _read_reply(self, deadline_ns: int) -> dict[str, Any]:
        buffer = self._buffer
        if not self._fill(_REPLY.size, deadline_ns):
            raise NiclaProtocolError("the Nicla's reply was cut short")
        magic, size = _REPLY.unpack_from(buffer)
        if size > _MAX_REPLY_BYTES:
            raise NiclaProtocolError(f"the Nicla announced a {size}-byte reply")
        end = _REPLY.size + size
        if not self._fill(end, deadline_ns):
            raise NiclaProtocolError("the Nicla's reply was cut short")
        payload = bytes(buffer[_REPLY.size : end])
        del buffer[:end]
        if magic == b"KLER":
            raise NiclaReportedError(f"the Nicla reported {payload.decode(errors='replace')}")
        try:
            details = json.loads(payload)
        except ValueError as error:
            raise NiclaProtocolError(f"the Nicla sent invalid JSON: {payload!r}") from error
        if not isinstance(details, dict):
            raise NiclaProtocolError(f"the Nicla sent {details!r} instead of its settings")
        return details

    def _fill(self, size: int, deadline_ns: int) -> bool:
        while len(self._buffer) < size:
            remaining_ns = deadline_ns - self._clock()
            # Poll once even when time is up: bytes that arrived while the caller
            # was busy show that the Nicla is still sending.
            data = self._stream.read(_READ_CHUNK, max(remaining_ns, 0) / 1e9)
            if data:
                self._buffer += data
                self.last_activity_ns = self._clock()
            elif remaining_ns <= 0:
                return False
        return True


def _find_reply(buffer: bytearray) -> int:
    starts = [index for index in (buffer.find(b"KLOK"), buffer.find(b"KLER")) if index >= 0]
    return min(starts, default=-1)


class NiclaSource:
    """Live frames from an Arduino Nicla Vision on USB or Wi-Fi.

    Frames are decoded to BGR8. `frame_id` advances with the Nicla's frame
    counter, so a frame that fails to decode leaves a gap that is recorded as a
    drop event and counted in `CaptureStats.incomplete_frames`. A lost
    connection is reopened with increasing delays; the frames missed meanwhile
    are estimated from the frame rate and recorded as a drop event.

    Args:
        port: Serial device of the Nicla, for example `/dev/ttyACM0`, or its network address.
        camera_id: Camera name to put in every packet.
        session_id: Session name to put in every packet.
        jpeg_quality: JPEG quality the Nicla compresses frames with, 1 to 100. Larger
            frames take longer to send and can lower the frame rate.
        open_stream: Opens the byte stream to `port`; tests pass a fake.
        clock: Monotonic clock for timestamps and timeouts, in nanoseconds.
        sleep: Sleep function used between reconnect attempts, in seconds.
        hello_timeout_s: Time the Nicla has to apply settings; it settles exposure for 1 s.
        stall_timeout_s: A requested frame that takes longer counts as a lost connection.
        reconnect_attempts: Attempts to reopen a lost connection before `read()` fails.
        reconnect_delay_s: Delay before the first attempt; it doubles after each failure.
    """

    def __init__(
        self,
        port: Path | NetworkAddress,
        *,
        camera_id: str,
        session_id: str,
        jpeg_quality: int = 50,
        open_stream: Callable[[Path | NetworkAddress], ByteStream] = open_stream,
        clock: Clock = host_monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
        hello_timeout_s: float = 10.0,
        stall_timeout_s: float = 3.0,
        reconnect_attempts: int = 5,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        if not 1 <= jpeg_quality <= 100:
            raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality}")
        self.camera_id = camera_id
        self._port = port
        self._session_id = session_id
        self._jpeg_quality = jpeg_quality
        self._open_stream = open_stream
        self._clock = clock
        self._sleep = sleep
        self._hello_timeout_ns = round(hello_timeout_s * 1e9)
        self._stall_timeout_ns = round(stall_timeout_s * 1e9)
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay_s = reconnect_delay_s
        self._size = DEFAULT_SIZE
        self._connection: _Connection | None = None
        self._details: dict[str, Any] = {}
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(camera_id, self._stats)
        self._frame_id_base = 0
        self._first_frame_ns: int | None = None
        self._last_frame: tuple[int, int] | None = None

    def open(self, settings: CameraSettings) -> CameraInfo:
        """Connect to the Nicla and apply the image size.

        Only `width` and `height` can be set, to one of `SUPPORTED_SIZES`;
        640 x 480 is the default.

        Raises:
            CaptureError: A setting is not supported or the Nicla can't be reached.
        """
        self._size = self._requested_size(settings)
        try:
            self._connection = self._connect()
        except OSError as error:
            raise CaptureError(f"{self.camera_id}: cannot open {self._port}: {error}") from error
        except NiclaReportedError as error:
            raise CaptureError(f"{self.camera_id}: on {self._port}, {error}") from error
        except NiclaProtocolError as error:
            raise CaptureError(
                f"{self.camera_id}: no answer on {self._port} ({error}); {_INSTALL_HINT}"
            ) from error
        width, height = self._size
        info = CameraInfo(
            camera_id=self.camera_id,
            model=MODEL,
            width=width,
            height=height,
            frame_rate=float(self._details["warmup_fps"]),
            pixel_format="BGR8",
            applied_settings={
                "port": str(self._port),
                "transport": "wifi-tcp" if isinstance(self._port, NetworkAddress) else "usb-serial",
                **self._details,
            },
        )
        logger.info(
            "camera_id=%s opened %s on %s: %dx%d, JPEG quality %d, OpenMV %s",
            self.camera_id,
            MODEL,
            self._port,
            width,
            height,
            self._jpeg_quality,
            self._details["firmware"],
        )
        return info

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        """Return the next frame, or `None` if none arrived within `timeout_s`.

        Reopening a lost connection can take longer than `timeout_s`. A lost
        connection, a stalled stream and an error reported by the Nicla all
        lead to a reconnect.

        Raises:
            CaptureError: The connection could not be restored, or the Nicla
                runs another protocol version.
        """
        if self._connection is None:
            raise CaptureError(f"{self.camera_id}: read() before open()")
        deadline_ns = self._clock() + round(timeout_s * 1e9)
        try:
            return self._receive(self._connection, deadline_ns)
        except (OSError, NiclaProtocolError) as error:
            self._reconnect(error)
            return None

    def close(self) -> None:
        """Close the connection. Safe to call twice."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def stats(self) -> CaptureStats:
        """Return frame, drop, undecodable-frame and reconnect counts so far."""
        return self._stats

    def _requested_size(self, settings: CameraSettings) -> tuple[int, int]:
        fixed = [
            name
            for name in ("frame_rate", "exposure_us", "gain_db")
            if getattr(settings, name) is not None
        ]
        if fixed:
            raise CaptureError(f"{self.camera_id}: the Nicla source can't set {', '.join(fixed)}")
        if settings.pixel_format not in (None, "BGR8"):
            raise CaptureError(
                f"{self.camera_id}: the Nicla source delivers BGR8, not {settings.pixel_format}"
            )
        requested = (settings.width, settings.height)
        if requested == (None, None):
            return DEFAULT_SIZE
        for size in SUPPORTED_SIZES:
            if size == requested:
                return size
        raise CaptureError(
            f"{self.camera_id}: unsupported size {settings.width}x{settings.height}; "
            f"choose one of {', '.join(f'{w}x{h}' for w, h in SUPPORTED_SIZES)}"
        )

    def _connect(self) -> _Connection:
        connection = _Connection(self._open_stream(self._port), self._clock)
        try:
            details = connection.hello(
                self._size, self._jpeg_quality, self._clock() + self._hello_timeout_ns
            )
            self._check_details(details)
            connection.request_frame()
        except BaseException:
            connection.close()
            raise
        self._details = details
        return connection

    def _check_details(self, details: dict[str, Any]) -> None:
        if details.get("protocol") != PROTOCOL_VERSION:
            raise CaptureError(
                f"{self.camera_id}: the Nicla speaks stream protocol {details.get('protocol')!r}, "
                f"not {PROTOCOL_VERSION}; run scripts/nicla/install.py again"
            )
        applied = (details.get("width"), details.get("height"))
        if applied != self._size:
            raise CaptureError(f"{self.camera_id}: asked the Nicla for {self._size}, got {applied}")
        fps = details.get("warmup_fps")
        if not isinstance(fps, int | float) or fps <= 0:
            raise NiclaProtocolError(f"the Nicla reported a warm-up rate of {fps!r} fps")

    def _receive(self, connection: _Connection, deadline_ns: int) -> FramePacket | None:
        width, height = self._size
        while True:
            received = connection.receive_frame(deadline_ns)
            now = self._clock()
            if received is None:
                if now - connection.last_activity_ns > self._stall_timeout_ns:
                    raise NiclaProtocolError(
                        f"no data for {self._stall_timeout_ns / 1e9:.1f} s while awaiting a frame"
                    )
                return None
            counter, ticks_ms, jpeg = received
            connection.request_frame()
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (height, width, 3):
                self._stats.incomplete_frames += 1
                logger.warning(
                    "camera_id=%s could not decode Nicla frame %d (%d bytes)",
                    self.camera_id,
                    counter,
                    len(jpeg),
                )
                continue
            frame_id = self._frame_id_base + counter
            self._gaps.check(frame_id)
            self._stats.frames += 1
            if self._first_frame_ns is None:
                self._first_frame_ns = now
            self._last_frame = (frame_id, now)
            return FramePacket(
                session_id=self._session_id,
                camera_id=self.camera_id,
                frame_id=frame_id,
                timestamp_ns=now,
                timestamp_source="host_monotonic",
                image=image,
                pixel_format="BGR8",
                device_frame_id=counter,
                # ticks_ms wraps after 2**30 ms (12.4 days).
                device_timestamp_ns=ticks_ms * 1_000_000,
            )

    def _reconnect(self, cause: Exception) -> None:
        self._stats.reconnects += 1
        logger.warning(
            "camera_id=%s lost the Nicla on %s (%s); reconnecting",
            self.camera_id,
            self._port,
            cause,
        )
        self.close()
        delay_s = self._reconnect_delay_s
        for attempt in range(1, self._reconnect_attempts + 1):
            self._sleep(delay_s)
            try:
                self._connection = self._connect()
            except (OSError, NiclaProtocolError) as error:
                logger.warning(
                    "camera_id=%s reconnect attempt %d/%d failed: %s",
                    self.camera_id,
                    attempt,
                    self._reconnect_attempts,
                    error,
                )
                delay_s *= 2
                continue
            self._frame_id_base = self._frame_id_after_gap()
            logger.info("camera_id=%s reconnected on attempt %d", self.camera_id, attempt)
            return
        raise CaptureError(
            f"{self.camera_id}: lost the Nicla on {self._port} and "
            f"{self._reconnect_attempts} reconnect attempts failed"
        )

    def _frame_id_after_gap(self) -> int:
        """First frame ID after a reconnect, leaving room for the frames missed meanwhile."""
        if self._last_frame is None or self._first_frame_ns is None:
            return self._frame_id_base
        last_id, last_ns = self._last_frame
        frames = self._stats.frames
        if frames >= 2:
            period_ns = (last_ns - self._first_frame_ns) / (frames - 1)
        else:
            period_ns = 1e9 / float(self._details["warmup_fps"])
        # At least the frame requested when the connection broke is lost.
        missed = max(1, round((self._clock() - last_ns) / period_ns) - 1)
        return last_id + 1 + missed
