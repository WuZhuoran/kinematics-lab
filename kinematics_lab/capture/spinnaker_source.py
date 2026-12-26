"""Teledyne FLIR cameras on USB 3 through the `CameraSource` interface.

Uses Spinnaker's Python package PySpin, which is only in the image built by
`scripts/jetson/kinlab-docker.sh build-flir` (decision 0013). It is imported when
a camera is opened, so the package works without it.

Lost frames are found from the camera's timestamps. The frame ID that Spinnaker
reports, and the camera's own frame counter, show no gap when frames are lost
(docs/specs/11-flir-camera-source.md).
"""

import importlib
import logging
import time
from collections.abc import Callable
from typing import Any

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

VIDEO_MODES = {(1224, 1024): "Mode1", (2448, 2048): "Mode0"}
"""Camera mode by image size. Both show the full field of view; `Mode1` bins 2 x 2 pixels."""
DEFAULT_SIZE = (1224, 1024)
DEFAULT_FRAME_RATE = 60.0
PIXEL_FORMAT = "Mono8"

_BUFFER_S = 1.0
_MAX_BUFFER_BYTES = 256 * 1024 * 1024
_MIN_BUFFERS = 10


def load_pyspin() -> Any:
    """Import PySpin.

    Raises:
        CaptureError: PySpin isn't installed.
    """
    try:
        return importlib.import_module("PySpin")
    except ImportError as error:
        raise CaptureError(
            f"FLIR cameras need PySpin ({error}); use the image described in "
            "docs/development/flir-cameras.md"
        ) from error


class _Nodes:
    """Reads and writes camera settings (GenICam nodes) by name."""

    def __init__(self, sdk: Any, node_map: Any) -> None:
        self._sdk = sdk
        self._map = node_map

    def has(self, name: str) -> bool:
        node = self._map.GetNode(name)
        return node is not None and bool(self._sdk.IsAvailable(node))

    def get_enum(self, name: str) -> str:
        entry = self._sdk.CEnumerationPtr(self._map.GetNode(name)).GetCurrentEntry()
        return str(entry.GetSymbolic())

    def set_enum(self, name: str, value: str) -> None:
        node = self._sdk.CEnumerationPtr(self._map.GetNode(name))
        node.SetIntValue(node.GetEntryByName(value).GetValue())

    def set_bool(self, name: str, value: bool) -> None:
        self._sdk.CBooleanPtr(self._map.GetNode(name)).SetValue(value)

    def set_int(self, name: str, value: int) -> None:
        self._sdk.CIntegerPtr(self._map.GetNode(name)).SetValue(value)

    def get_int(self, name: str) -> int:
        return int(self._sdk.CIntegerPtr(self._map.GetNode(name)).GetValue())

    def get_float(self, name: str) -> float:
        return float(self._sdk.CFloatPtr(self._map.GetNode(name)).GetValue())

    def set_float(self, name: str, value: float) -> None:
        """Write a setting.

        Raises:
            CaptureError: The camera doesn't accept `value` with its other settings.
        """
        node = self._sdk.CFloatPtr(self._map.GetNode(name))
        low, high = node.GetMin(), node.GetMax()
        if not low <= value <= high:
            raise CaptureError(f"{name} must be between {low:.2f} and {high:.2f}, not {value:g}")
        node.SetValue(value)

    def set_to_minimum(self, name: str) -> None:
        node = self._sdk.CFloatPtr(self._map.GetNode(name))
        node.SetValue(node.GetMin())


class _Device:
    """One camera, and the SDK handles that have to be released with it.

    The SDK stays loaded while anything refers to the camera, and then finds no
    camera that was plugged in later. The traceback of an SDK error is such a
    reference, so call `close()` after the `except` block, not inside it.
    """

    def __init__(self, sdk: Any) -> None:
        self._sdk = sdk
        self._system: Any = None
        self._cameras: Any = None
        self._camera: Any = None
        self._streaming = False

    def connect(self, serial: str | None) -> None:
        """Initialise the camera with this serial number, or the only one connected.

        Raises:
            CaptureError: The camera isn't connected, or several are and none was chosen.
        """
        self._system = self._sdk.System.GetInstance()
        self._cameras = self._system.GetCameras()
        self.serial = self._choose(serial)
        self._camera = self._cameras.GetBySerial(self.serial)
        self._camera.Init()
        self.nodes = _Nodes(self._sdk, self._camera.GetNodeMap())
        self.stream_nodes = _Nodes(self._sdk, self._camera.GetTLStreamNodeMap())
        self.model = str(self._camera.TLDevice.DeviceModelName.GetValue())
        self.firmware = str(self._camera.DeviceFirmwareVersion.GetValue())
        version = self._system.GetLibraryVersion()
        self.driver = f"Spinnaker {version.major}.{version.minor}.{version.type}.{version.build}"

    def start(self) -> None:
        self._camera.BeginAcquisition()
        self._streaming = True

    def next_image(self, timeout_ms: int) -> Any | None:
        """Return the next image, which the caller must release, or `None` on timeout."""
        try:
            return self._camera.GetNextImage(timeout_ms)
        except self._sdk.SpinnakerException as error:
            if error.errorcode == self._sdk.SPINNAKER_ERR_TIMEOUT:
                return None
            raise

    def close(self) -> None:
        """Release the camera, and the SDK unless another source still uses it."""
        if self._camera is not None:
            if self._streaming:
                self._try(self._camera.EndAcquisition)
            self._try(self._camera.DeInit)
            self._camera = None
        self.__dict__.pop("nodes", None)
        self.__dict__.pop("stream_nodes", None)
        if self._cameras is not None:
            self._try(self._cameras.Clear)
            self._cameras = None
        if self._system is not None:
            if not self._system.IsInUse():
                self._system.ReleaseInstance()
            self._system = None

    def _try(self, action: Callable[[], None]) -> None:
        """Run a clean-up step. A camera that was unplugged can't be stopped any more."""
        try:
            action()
        except self._sdk.SpinnakerException as error:
            logger.warning("could not release the camera cleanly: %s", error)

    def _choose(self, serial: str | None) -> str:
        connected = [
            str(self._cameras.GetByIndex(index).TLDevice.DeviceSerialNumber.GetValue())
            for index in range(self._cameras.GetSize())
        ]
        if not connected:
            raise CaptureError("no FLIR camera found; check the USB cable and permissions")
        listed = ", ".join(sorted(connected))
        if serial is None:
            if len(connected) > 1:
                raise CaptureError(f"several FLIR cameras found; choose a serial number: {listed}")
            return connected[0]
        if serial not in connected:
            raise CaptureError(f"no FLIR camera with serial number {serial}; found {listed}")
        return serial


class SpinnakerSource:
    """Live monochrome frames from one FLIR camera.

    `frame_id` advances with the camera's clock, so frames lost in the camera, on
    USB or in a full driver buffer leave a gap that is recorded as a drop event.
    Incomplete frames are not passed on; they leave a gap too and are counted in
    `CaptureStats.incomplete_frames`. A lost camera is opened again with
    increasing delays, and the frames missed meanwhile are estimated from the
    host clock.

    Args:
        serial: Serial number of the camera. May be `None` if only one is connected.
        camera_id: Camera name to put in every packet; `None` means `flir-<serial>`,
            which is known once the camera is open.
        session_id: Session name to put in every packet.
        load_sdk: Returns the PySpin module; tests pass a fake.
        clock: Monotonic clock for timestamps and timeouts, in nanoseconds.
        sleep: Sleep function used between reconnect attempts, in seconds.
        stall_timeout_s: Without any image for this long, the camera counts as lost.
        reconnect_attempts: Attempts to reopen a lost camera before `read()` fails.
        reconnect_delay_s: Delay before the first attempt; it doubles after each failure.
    """

    def __init__(
        self,
        serial: str | None = None,
        *,
        camera_id: str | None = None,
        session_id: str,
        load_sdk: Callable[[], Any] = load_pyspin,
        clock: Clock = host_monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
        stall_timeout_s: float = 3.0,
        reconnect_attempts: int = 5,
        reconnect_delay_s: float = 0.5,
    ) -> None:
        self.camera_id = camera_id or f"flir-{serial or 'unknown'}"
        self._named = camera_id is not None
        self._serial = serial
        self._session_id = session_id
        self._load_sdk = load_sdk
        self._clock = clock
        self._sleep = sleep
        self._stall_timeout_ns = round(stall_timeout_s * 1e9)
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay_s = reconnect_delay_s
        self._sdk: Any = None
        self._device: _Device | None = None
        self._settings = CameraSettings()
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(self.camera_id, self._stats)
        self._period_ns = 1e9 / DEFAULT_FRAME_RATE
        self._last_frame_id: int | None = None
        self._last_host_ns = 0
        self._last_device_ns: int | None = None
        self._last_image_ns = 0

    def open(self, settings: CameraSettings) -> CameraInfo:
        """Open the camera, apply `settings` and start streaming.

        Unset values mean 1224 x 1024 at 60 FPS with automatic exposure and gain.

        Raises:
            CaptureError: The camera or PySpin is missing, or a setting is refused.
        """
        self._check(settings)
        self._sdk = self._load_sdk()
        self._settings = settings
        self._device, info = self._connect()
        self._period_ns = 1e9 / info.frame_rate
        return info

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        """Return the next complete frame, or `None` on timeout or after a reconnect.

        Raises:
            CaptureError: The camera was lost and could not be opened again.
        """
        if self._device is None:
            raise CaptureError(f"{self.camera_id}: read() before open()")
        deadline_ns = self._clock() + round(timeout_s * 1e9)
        try:
            packet = self._receive(self._device, deadline_ns)
        except self._sdk.SpinnakerException as error:
            lost = str(error)
        else:
            stalled = self._clock() - self._last_image_ns > self._stall_timeout_ns
            if packet is not None or not stalled:
                return packet
            lost = f"no image for {self._stall_timeout_ns / 1e9:.1f} s"
        self._reconnect(lost)
        return None

    def close(self) -> None:
        """Stop streaming and release the camera. Safe to call twice."""
        if self._device is not None:
            self._device.close()
            self._device = None

    def stats(self) -> CaptureStats:
        """Return frame, drop, incomplete-frame and reconnect counts so far."""
        return self._stats

    def _check(self, settings: CameraSettings) -> None:
        if settings.pixel_format not in (None, PIXEL_FORMAT):
            raise CaptureError(
                f"{self.camera_id}: the FLIR source delivers {PIXEL_FORMAT}, "
                f"not {settings.pixel_format}"
            )
        size = (settings.width, settings.height)
        if size != (None, None) and size not in VIDEO_MODES:
            raise CaptureError(
                f"{self.camera_id}: unsupported size {settings.width}x{settings.height}; "
                f"choose one of {', '.join(f'{w}x{h}' for w, h in VIDEO_MODES)}"
            )

    def _connect(self) -> tuple[_Device, CameraInfo]:
        device = _Device(self._sdk)
        try:
            device.connect(self._serial)
            self._serial = device.serial
            if not self._named:
                self.camera_id = f"flir-{device.serial}"
                self._gaps = FrameIdGapDetector(self.camera_id, self._stats)
                self._named = True
            info = self._apply(device)
            device.start()
        except (self._sdk.SpinnakerException, CaptureError) as error:
            failure = str(error)
        else:
            self._last_image_ns = self._clock()
            return device, info
        device.close()
        raise CaptureError(failure)

    def _receive(self, device: _Device, deadline_ns: int) -> FramePacket | None:
        """Return the next complete frame, or `None` if none arrives in time."""
        while True:
            remaining_ms = max(0, deadline_ns - self._clock()) // 1_000_000
            image = device.next_image(remaining_ms)
            if image is None:
                return None
            now = self._last_image_ns = self._clock()
            try:
                if not image.IsIncomplete():
                    return self._packet(image, now)
                self._stats.incomplete_frames += 1
                logger.warning("camera_id=%s received an incomplete frame", self.camera_id)
            finally:
                image.Release()

    def _apply(self, device: _Device) -> CameraInfo:
        """Write every setting, because the camera keeps old ones, and read them back."""
        settings, nodes = self._settings, device.nodes
        width, height = DEFAULT_SIZE
        if settings.width is not None and settings.height is not None:
            width, height = settings.width, settings.height
        frame_rate = DEFAULT_FRAME_RATE if settings.frame_rate is None else settings.frame_rate
        nodes.set_enum("TriggerMode", "Off")
        nodes.set_enum("VideoMode", VIDEO_MODES[width, height])
        for name, value in (("OffsetX", 0), ("OffsetY", 0), ("Width", width), ("Height", height)):
            nodes.set_int(name, value)
        nodes.set_enum("PixelFormat", PIXEL_FORMAT)
        # A long exposure left from earlier would limit the frame rate, so shorten it first.
        nodes.set_enum("ExposureAuto", "Off")
        nodes.set_to_minimum("ExposureTime")
        nodes.set_enum("AcquisitionFrameRateAuto", "Off")
        nodes.set_bool("AcquisitionFrameRateEnabled", True)
        nodes.set_float("AcquisitionFrameRate", frame_rate)
        if settings.exposure_us is None:
            nodes.set_enum("ExposureAuto", "Continuous")
        else:
            nodes.set_float("ExposureTime", settings.exposure_us)
        if settings.gain_db is None:
            nodes.set_enum("GainAuto", "Continuous")
        else:
            nodes.set_enum("GainAuto", "Off")
            nodes.set_float("Gain", settings.gain_db)
        nodes.set_bool("ChunkModeActive", True)
        for name in ("ExposureTime", "Gain"):
            nodes.set_enum("ChunkSelector", name)
            nodes.set_bool("ChunkEnable", True)
        frame_rate = nodes.get_float("AcquisitionFrameRate")
        buffers = _buffer_count(width * height, frame_rate)
        device.stream_nodes.set_enum("StreamBufferCountMode", "Manual")
        device.stream_nodes.set_int("StreamBufferCountManual", buffers)
        device.stream_nodes.set_enum("StreamBufferHandlingMode", "OldestFirst")
        return CameraInfo(
            camera_id=self.camera_id,
            model=device.model,
            width=nodes.get_int("Width"),
            height=nodes.get_int("Height"),
            frame_rate=frame_rate,
            pixel_format=nodes.get_enum("PixelFormat"),
            applied_settings={
                "serial": device.serial,
                "firmware": device.firmware,
                "driver": device.driver,
                "video_mode": nodes.get_enum("VideoMode"),
                "exposure_auto": nodes.get_enum("ExposureAuto"),
                "exposure_us": nodes.get_float("ExposureTime"),
                "gain_auto": nodes.get_enum("GainAuto"),
                "gain_db": nodes.get_float("Gain"),
                "balance_ratio": (
                    nodes.get_float("BalanceRatio") if nodes.has("BalanceRatio") else None
                ),
                "trigger_mode": nodes.get_enum("TriggerMode"),
                "driver_buffers": buffers,
            },
        )

    def _packet(self, image: Any, now: int) -> FramePacket:
        device_ns = int(image.GetTimeStamp())
        frame_id = self._next_frame_id(device_ns, now)
        self._gaps.check(frame_id)
        self._last_frame_id = frame_id
        self._last_device_ns = device_ns
        self._last_host_ns = now
        self._stats.frames += 1
        details = image.GetChunkData()
        # GetNDArray copies the pixels, so they outlive the driver's buffer.
        pixels: np.ndarray = image.GetNDArray()
        return FramePacket(
            session_id=self._session_id,
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp_ns=now,
            timestamp_source="host_monotonic",
            image=pixels,
            pixel_format=PIXEL_FORMAT,
            device_frame_id=int(image.GetFrameID()),
            device_timestamp_ns=device_ns,
            exposure_us=float(details.GetExposureTime()),
            gain_db=float(details.GetGain()),
        )

    def _next_frame_id(self, device_ns: int, now: int) -> int:
        """Advance by the frame periods since the last frame, at least one."""
        if self._last_frame_id is None:
            return 0
        if self._last_device_ns is None:
            # After a reconnect the camera's clock may have restarted. At least the
            # frame that was due when the camera was lost is missing.
            elapsed_ns, least = now - self._last_host_ns, 2
        else:
            elapsed_ns, least = device_ns - self._last_device_ns, 1
        return self._last_frame_id + max(least, round(elapsed_ns / self._period_ns))

    def _reconnect(self, cause: str) -> None:
        self._stats.reconnects += 1
        logger.warning("camera_id=%s lost the camera (%s); reconnecting", self.camera_id, cause)
        self.close()
        self._last_device_ns = None
        delay_s = self._reconnect_delay_s
        for attempt in range(1, self._reconnect_attempts + 1):
            self._sleep(delay_s)
            try:
                self._device, _ = self._connect()
            except CaptureError as error:
                logger.warning(
                    "camera_id=%s reconnect attempt %d/%d failed: %s",
                    self.camera_id,
                    attempt,
                    self._reconnect_attempts,
                    error,
                )
                delay_s *= 2
                continue
            logger.info("camera_id=%s reconnected on attempt %d", self.camera_id, attempt)
            return
        raise CaptureError(
            f"{self.camera_id}: lost the camera and {self._reconnect_attempts} "
            "reconnect attempts failed"
        )


def _buffer_count(frame_bytes: int, frame_rate: float) -> int:
    """Driver buffers for one second of frames, within the memory limit."""
    return max(_MIN_BUFFERS, min(round(frame_rate * _BUFFER_S), _MAX_BUFFER_BYTES // frame_bytes))
