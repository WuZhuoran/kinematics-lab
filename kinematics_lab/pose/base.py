"""Pose estimation contract shared by every backend (architecture §5.4)."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.conventions import SKELETONS, SkeletonName
from kinematics_lab.pose.registry import ModelManifest

type FrameKey = tuple[str, str, int]
"""(session_id, camera_id, frame_id): the identity every derived record joins on."""


@dataclass
class PersonPose:
    """One detected person in one frame.

    Attributes:
        person_id: Index of the detection within the frame; not stable across frames.
        bbox_xyxy: Bounding box (x1, y1, x2, y2) in image pixels.
        keypoints_px: (K, 2) float32, image pixels, in the order of `skeleton`.
        scores: (K,) float32 confidence in [0, 1].
        skeleton: Name of the skeleton in `geometry.conventions`.
    """

    person_id: int
    bbox_xyxy: tuple[float, float, float, float]
    keypoints_px: np.ndarray
    scores: np.ndarray
    skeleton: SkeletonName


@dataclass
class PoseFrame:
    """All persons detected in one frame, tagged with the frame's identity.

    Attributes:
        session_id: Copied from the `FramePacket`.
        camera_id: Copied from the `FramePacket`.
        frame_id: Copied from the `FramePacket`.
        timestamp_ns: Copied from the `FramePacket`.
        persons: Detections, possibly empty.
        model_id: Registry key of the model that produced the poses.
        inference_ms: Time the backend worked on this frame, without waiting for its turn.
        space: Always `image_plane` in Phases 1 and 2 (decision 0003).
    """

    session_id: str
    camera_id: str
    frame_id: int
    timestamp_ns: int
    persons: list[PersonPose]
    model_id: str
    inference_ms: float
    space: Literal["image_plane"] = "image_plane"

    @property
    def key(self) -> FrameKey:
        """Identity used to join this result to its frame."""
        return (self.session_id, self.camera_id, self.frame_id)


class PoseEstimator(Protocol):
    """Interface implemented by every pose backend."""

    manifest: ModelManifest

    @property
    def model_id(self) -> str:
        """Registry key, including the runtime, stored with every result."""
        ...

    def warmup(self, n: int = 20) -> None:
        """Run `n` inferences on a blank image so later timings are steady."""
        ...

    def infer(self, frame: FramePacket) -> PoseFrame:
        """Estimate poses in one frame and copy the frame's identity to the result.

        Must be safe to call from several threads. The result must not depend on
        the order of the frames.
        """
        ...


def frame_key(frame: FramePacket) -> FrameKey:
    """Return the identity of a frame."""
    return (frame.session_id, frame.camera_id, frame.frame_id)


def index_by_frame(poses: Iterable[PoseFrame]) -> dict[FrameKey, PoseFrame]:
    """Index pose results by frame identity, whatever order they arrived in (SRS-POSE-004).

    Raises:
        ValueError: Two results claim the same frame.
    """
    index: dict[FrameKey, PoseFrame] = {}
    for pose in poses:
        if pose.key in index:
            raise ValueError(f"two pose results for frame {pose.key}")
        index[pose.key] = pose
    return index


def persons_from_arrays(
    boxes_xyxy: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    skeleton: SkeletonName,
) -> list[PersonPose]:
    """Convert one frame of backend output arrays to `PersonPose` records.

    Scores are clipped to [0, 1]; some backends report values slightly outside it.

    Args:
        boxes_xyxy: (N, 4) boxes in image pixels.
        keypoints_xy: (N, K, 2) keypoints in image pixels, in model order.
        keypoint_scores: (N, K) keypoint confidence in [0, 1].
        skeleton: Skeleton the model's keypoint order follows.
    """
    expected = len(SKELETONS[skeleton].keypoints)
    if keypoints_xy.shape[1:] != (expected, 2):
        raise ValueError(f"expected (N, {expected}, 2) keypoints, got {keypoints_xy.shape}")
    return [
        PersonPose(
            person_id=i,
            bbox_xyxy=(
                float(boxes_xyxy[i, 0]),
                float(boxes_xyxy[i, 1]),
                float(boxes_xyxy[i, 2]),
                float(boxes_xyxy[i, 3]),
            ),
            keypoints_px=keypoints_xy[i].astype(np.float32),
            scores=np.clip(keypoint_scores[i], 0.0, 1.0).astype(np.float32),
            skeleton=skeleton,
        )
        for i in range(len(boxes_xyxy))
    ]
