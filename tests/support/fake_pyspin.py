"""A small stand-in for PySpin with FLIR cameras that play back scripted images.

It copies the behaviour measured on two Grasshopper3 GS3-U3-51S5M cameras: the
image's frame ID never shows a gap, only its timestamp does.
"""

import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

SPINNAKER_ERR_TIMEOUT = -1011
SPINNAKER_ERR_IO = -1010
SIZES = {"Mode0": (2448, 2048), "Mode1": (1224, 1024)}
RATE_LIMITS = {"Mode0": 75.47, "Mode1": 151.61}
UNPLUG = "unplug"
SILENCE = "silence"


class SpinnakerException(Exception):
    def __init__(self, message: str, errorcode: int) -> None:
        super().__init__(f"Spinnaker: {message} [{errorcode}]")
        self.errorcode = errorcode


@dataclass
class FakeNode:
    """A camera setting. Enumerations hold the name of the current entry."""

    value: Any
    low: float = 0.0
    high: float | Callable[[], float] = float("inf")

    def GetValue(self) -> Any:
        return self.value

    def SetValue(self, value: Any) -> None:
        if not isinstance(value, bool) and not self.low <= value <= self.GetMax():
            raise SpinnakerException("OutOfRangeException", -2002)
        self.value = value

    def GetMin(self) -> float:
        return self.low

    def GetMax(self) -> float:
        return self.high() if callable(self.high) else self.high

    def GetEntryByName(self, name: str) -> Any:
        return SimpleNamespace(GetValue=lambda: name)

    def SetIntValue(self, value: str) -> None:
        self.value = value

    def GetCurrentEntry(self) -> Any:
        return SimpleNamespace(GetSymbolic=lambda: self.value)


class FakeNodeMap:
    def __init__(self, **nodes: FakeNode) -> None:
        self.nodes = nodes

    def GetNode(self, name: str) -> FakeNode | None:
        return self.nodes.get(name)


@dataclass(frozen=True)
class Shot:
    """One image, taken `at_ms` on the camera's clock."""

    at_ms: float
    incomplete: bool = False


@dataclass
class FakeFlir:
    """A camera. Each item of `script` answers one request for an image.

    `UNPLUG` disconnects the camera; `SILENCE`, like the end of the script, lets
    the request time out.
    """

    serial: str = "111"
    script: Iterable[Shot | str] = ()
    released_images: int = 0
    fails_to_start: bool = False
    nodes: dict[str, FakeNode] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._script = iter(list(self.script))
        self.connected = True
        self._delivered = 0
        long_exposure = FakeNode(50_000.0, 6.26, 32_000_000.0)
        mode = FakeNode("Mode0")

        def rate_limit() -> float:
            return min(RATE_LIMITS[mode.value], 1e6 / long_exposure.value)

        self.nodes = {
            "TriggerMode": FakeNode("On"),
            "VideoMode": mode,
            "OffsetX": FakeNode(8),
            "OffsetY": FakeNode(8),
            "Width": FakeNode(16, 16, lambda: SIZES[mode.value][0]),
            "Height": FakeNode(2, 2, lambda: SIZES[mode.value][1]),
            "PixelFormat": FakeNode("Mono16"),
            "ExposureAuto": FakeNode("Continuous"),
            "ExposureTime": long_exposure,
            "GainAuto": FakeNode("Continuous"),
            "Gain": FakeNode(0.0, 0.0, 47.99),
            "AcquisitionFrameRateAuto": FakeNode("Continuous"),
            "AcquisitionFrameRateEnabled": FakeNode(False),
            "AcquisitionFrameRate": FakeNode(10.0, 1.0, rate_limit),
            "ChunkModeActive": FakeNode(False),
            "ChunkSelector": FakeNode("CRC"),
            "ChunkEnable": FakeNode(False),
        }
        self.stream_nodes = {
            "StreamBufferCountMode": FakeNode("Auto"),
            "StreamBufferCountManual": FakeNode(10, 1, 1000),
            "StreamBufferHandlingMode": FakeNode("NewestOnly"),
        }
        self.TLDevice = SimpleNamespace(
            DeviceSerialNumber=FakeNode(self.serial),
            DeviceModelName=FakeNode("Grasshopper3 GS3-U3-51S5M"),
        )
        self.DeviceFirmwareVersion = FakeNode("2.25.3.00")

    def Init(self) -> None:
        self._fail_if_unplugged()
        if self.fails_to_start:
            raise SpinnakerException("Could not initialise the camera", SPINNAKER_ERR_IO)
        self._delivered = 0

    def DeInit(self) -> None:
        self._fail_if_unplugged()

    def GetNodeMap(self) -> FakeNodeMap:
        return FakeNodeMap(**self.nodes)

    def GetTLStreamNodeMap(self) -> FakeNodeMap:
        return FakeNodeMap(**self.stream_nodes)

    def BeginAcquisition(self) -> None:
        pass

    def EndAcquisition(self) -> None:
        self._fail_if_unplugged()

    def GetNextImage(self, timeout_ms: int) -> "FakeImage":
        step = next(self._script, SILENCE)
        if step == UNPLUG:
            self.connected = False
        self._fail_if_unplugged()
        if not isinstance(step, Shot):
            raise SpinnakerException("Failed waiting for EventData", SPINNAKER_ERR_TIMEOUT)
        self._delivered += 1
        return FakeImage(self, step, self._delivered - 1)

    def _fail_if_unplugged(self) -> None:
        if not self.connected:
            raise SpinnakerException("Camera is not connected", SPINNAKER_ERR_IO)


class FakeImage:
    def __init__(self, camera: FakeFlir, shot: Shot, frame_id: int) -> None:
        self._camera = camera
        self._shot = shot
        self._frame_id = frame_id

    def IsIncomplete(self) -> bool:
        return self._shot.incomplete

    def GetFrameID(self) -> int:
        return self._frame_id

    def GetTimeStamp(self) -> int:
        return round(self._shot.at_ms * 1e6)

    def GetNDArray(self) -> np.ndarray:
        nodes = self._camera.nodes
        shape = (nodes["Height"].value, nodes["Width"].value)
        return np.full(shape, self._frame_id % 256, dtype=np.uint8)

    def GetChunkData(self) -> Any:
        return SimpleNamespace(GetExposureTime=lambda: 5001.4, GetGain=lambda: 12.0)

    def Release(self) -> None:
        self._camera.released_images += 1


class CameraHandle:
    """What `GetBySerial` returns. The SDK stays in use while Python refers to one."""

    def __init__(self, camera: FakeFlir) -> None:
        self._camera = camera

    def __getattr__(self, name: str) -> Any:
        return getattr(self._camera, name)

    # Real methods, so that the traceback of an error refers to the handle as with PySpin.
    def Init(self) -> None:
        self._camera.Init()

    def GetNextImage(self, timeout_ms: int) -> "FakeImage":
        return self._camera.GetNextImage(timeout_ms)


class FakePySpin:
    """The module. `plug_in()` replaces the connected cameras.

    As with the real SDK in a container, a camera that was plugged in is found only
    after the SDK was released completely.
    """

    SpinnakerException = SpinnakerException
    SPINNAKER_ERR_TIMEOUT = SPINNAKER_ERR_TIMEOUT

    def __init__(self, *cameras: FakeFlir) -> None:
        self.cameras = list(cameras)
        self.handles: weakref.WeakSet[CameraHandle] = weakref.WeakSet()
        self.open_lists = 0
        self._found: list[FakeFlir] | None = None
        self.System = SimpleNamespace(GetInstance=lambda: self)

    @property
    def released(self) -> bool:
        return self._found is None

    def plug_in(self, *cameras: FakeFlir) -> None:
        self.cameras = list(cameras)

    def GetCameras(self) -> "FakeCameraList":
        if self._found is None:
            self._found = list(self.cameras)
        self.open_lists += 1
        return FakeCameraList(self, [c for c in self._found if c.connected])

    def GetLibraryVersion(self) -> Any:
        return SimpleNamespace(major=4, minor=4, type=0, build=246)

    def IsInUse(self) -> bool:
        return self.open_lists > 0 or len(self.handles) > 0

    def ReleaseInstance(self) -> None:
        assert not self.IsInUse()
        self._found = None

    @staticmethod
    def IsAvailable(node: FakeNode) -> bool:
        return True

    @staticmethod
    def _same(node: FakeNode) -> FakeNode:
        return node

    CEnumerationPtr = CBooleanPtr = CIntegerPtr = CFloatPtr = _same


class FakeCameraList:
    def __init__(self, sdk: FakePySpin, cameras: list[FakeFlir]) -> None:
        self._sdk = sdk
        self._cameras = cameras

    def GetSize(self) -> int:
        return len(self._cameras)

    def GetByIndex(self, index: int) -> FakeFlir:
        return self._cameras[index]

    def GetBySerial(self, serial: str) -> CameraHandle:
        handle = CameraHandle(next(c for c in self._cameras if c.serial == serial))
        self._sdk.handles.add(handle)
        return handle

    def Clear(self) -> None:
        self._sdk.open_lists -= 1
