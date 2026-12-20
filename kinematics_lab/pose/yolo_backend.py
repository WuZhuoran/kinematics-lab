"""Ultralytics YOLO-pose backend (decision 0004).

Needs the optional `yolo` extra: `uv sync --extra yolo`. Ultralytics is imported
only when a backend is created, so the rest of the package works without it.
The pretrained models emit `coco17` keypoints, which have no feet.
"""

import logging
import time
from pathlib import Path

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.conventions import SKELETONS, SkeletonName
from kinematics_lab.pose.base import PersonPose, PoseFrame
from kinematics_lab.pose.registry import ModelManifest, verify_weights

logger = logging.getLogger(__name__)


def to_persons(
    boxes_xyxy: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoint_scores: np.ndarray,
    skeleton: SkeletonName,
) -> list[PersonPose]:
    """Convert one frame of YOLO output arrays to `PersonPose` records.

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


class YoloPoseBackend:
    """Runs an Ultralytics YOLO-pose model on BGR frames.

    Args:
        manifest: Registry entry of the model; its weights are checked by SHA-256.
        weights_dir: Directory holding the weights file named in the manifest.
        device: Torch device, for example `cpu` or `cuda:0`.
        min_person_score: Detections below this box confidence are discarded.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        weights_dir: Path,
        *,
        device: str = "cpu",
        min_person_score: float = 0.25,
    ) -> None:
        from ultralytics import YOLO

        self.manifest = manifest
        self._device = device
        self._min_person_score = min_person_score
        path = verify_weights(manifest, weights_dir)
        runtime = "tensorrt" if path.suffix == ".engine" else "torch"
        self._runtime = f"{runtime}-{device.split(':')[0]}"
        self._model = YOLO(str(path), task="pose")
        if not SKELETONS[manifest.skeleton].has("left_big_toe"):
            logger.warning(
                "model %s has no foot keypoints; foot metrics will be unavailable", manifest.key
            )

    @property
    def model_id(self) -> str:
        """Registry key and runtime, for example `yolo11n-pose-8.4.0@torch-cpu`."""
        return self.manifest.model_id(self._runtime)

    def warmup(self, n: int = 20) -> None:
        """Run `n` inferences on a blank image of the model's input size."""
        width, height = self.manifest.input_size
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(n):
            self._predict(blank)

    def infer(self, frame: FramePacket) -> PoseFrame:
        """Estimate poses in one BGR frame."""
        if frame.pixel_format != "BGR8":
            raise ValueError(f"YOLO-pose needs BGR8 frames, got {frame.pixel_format}")
        start = time.perf_counter()
        persons = self._predict(frame.image)
        inference_ms = (time.perf_counter() - start) * 1000
        return PoseFrame(
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
            timestamp_ns=frame.timestamp_ns,
            persons=persons,
            model_id=self.model_id,
            inference_ms=inference_ms,
        )

    def _predict(self, image: np.ndarray) -> list[PersonPose]:
        width, _ = self.manifest.input_size
        result = self._model.predict(
            image,
            imgsz=width,
            conf=self._min_person_score,
            device=self._device,
            verbose=False,
        )[0]
        if result.keypoints is None or len(result.boxes) == 0:
            return []
        return to_persons(
            result.boxes.xyxy.cpu().numpy(),
            result.keypoints.xy.cpu().numpy(),
            result.keypoints.conf.cpu().numpy(),
            self.manifest.skeleton,
        )
