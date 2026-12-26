"""Small fakes that stand in for cameras and models in tests."""

from collections.abc import Iterable

import numpy as np

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureStats,
    Clock,
    EndOfStream,
    FrameIdGapDetector,
    FramePacket,
    host_monotonic_ns,
)
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose, PoseFrame
from kinematics_lab.pose.instanthmr_backend import MonocularPose
from kinematics_lab.pose.registry import ModelManifest
from tests.support.skeletons import standing_joints_3d


class FakeCameraSource:
    """Yields synthetic BGR frames with the given IDs, stamped by `clock`.

    The pixel value of each frame encodes its frame ID modulo 256, so tests can
    check that an image travelled with its identity.
    """

    def __init__(
        self,
        frame_ids: Iterable[int],
        *,
        camera_id: str = "fake-01",
        session_id: str = "test-session",
        width: int = 8,
        height: int = 6,
        clock: Clock = host_monotonic_ns,
    ) -> None:
        self.camera_id = camera_id
        self._session_id = session_id
        self._frame_ids = list(frame_ids)
        self._width = width
        self._height = height
        self._clock = clock
        self._stats = CaptureStats()
        self._gaps = FrameIdGapDetector(camera_id, self._stats)
        self._next = 0
        self.closed = False

    def open(self, settings: CameraSettings) -> CameraInfo:
        return CameraInfo(self.camera_id, "fake", self._width, self._height, 30.0, "BGR8")

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        if self._next >= len(self._frame_ids):
            raise EndOfStream
        frame_id = self._frame_ids[self._next]
        self._next += 1
        self._gaps.check(frame_id)
        self._stats.frames += 1
        image = np.full((self._height, self._width, 3), frame_id % 256, dtype=np.uint8)
        return FramePacket(
            session_id=self._session_id,
            camera_id=self.camera_id,
            frame_id=frame_id,
            timestamp_ns=self._clock(),
            timestamp_source="host_monotonic",
            image=image,
            pixel_format="BGR8",
        )

    def close(self) -> None:
        self.closed = True

    def stats(self) -> CaptureStats:
        return self._stats


def make_manifest(skeleton: str = "coco17") -> ModelManifest:
    """A manifest for a model that does not exist, for tests."""
    return ModelManifest(
        name="fake-pose",
        version="0.0.1",
        task="2d-pose",
        source_url="https://example.invalid/fake-pose.pt",
        license="MIT",
        license_url="https://example.invalid/LICENSE",
        sha256="0" * 64,
        file_name="fake-pose.pt",
        skeleton=skeleton,
        input_size=(64, 64),
        notes="Synthetic test model.",
    )


class FakePoseEstimator:
    """Returns one person whose keypoints all sit at (frame pixel value, frame pixel value).

    Because `FakeCameraSource` encodes the frame ID in the pixel value, a test
    can tell which frame a pose was computed from.
    """

    def __init__(self, skeleton: str = "coco17") -> None:
        self.manifest = make_manifest(skeleton)
        self.warmed_up = 0

    @property
    def model_id(self) -> str:
        return self.manifest.model_id("fake-cpu")

    def warmup(self, n: int = 20) -> None:
        self.warmed_up += n

    def infer(self, frame: FramePacket) -> PoseFrame:
        count = len(SKELETONS[self.manifest.skeleton].keypoints)
        value = float(frame.image[0, 0, 0])
        person = PersonPose(
            person_id=0,
            bbox_xyxy=(0.0, 0.0, float(frame.image.shape[1]), float(frame.image.shape[0])),
            keypoints_px=np.full((count, 2), value, dtype=np.float32),
            scores=np.ones(count, dtype=np.float32),
            skeleton=self.manifest.skeleton,
        )
        return PoseFrame(
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
            timestamp_ns=frame.timestamp_ns,
            persons=[person],
            model_id=self.model_id,
            inference_ms=0.0,
        )


def fake_monocular_pose(frame: FramePacket, person: PersonPose) -> MonocularPose:
    """3D joints with a right knee flexed by 60 degrees and the pixel value in the first one."""
    joints = standing_joints_3d(right_hip_deg=80, right_knee_deg=60).astype(np.float32)
    joints[0, 0] = frame.image[0, 0, 0]
    return MonocularPose(joints, "mhr70", 800.0, "fake-3d-1.0@fake-cpu", 1.0)
