"""Ultralytics YOLO-pose backend (decision 0004).

Needs the optional `yolo` extra: `uv sync --extra yolo`. Ultralytics is imported
only when a backend is created, so the rest of the package works without it.
The pretrained models emit `coco17` keypoints, which have no feet.
"""

import logging
import shutil
import time
from pathlib import Path
from threading import Lock

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose, PoseFrame, persons_from_arrays
from kinematics_lab.pose.registry import ModelManifest, verify_weights
from kinematics_lab.pose.tensorrt import ensure_engine

logger = logging.getLogger(__name__)


class YoloPoseBackend:
    """Runs an Ultralytics YOLO-pose model on BGR frames.

    Args:
        manifest: Registry entry of the model; its weights are checked by SHA-256.
        weights_dir: Directory holding the weights file named in the manifest.
        device: Torch device, for example `cpu` or `cuda:0`.
        min_person_score: Detections below this box confidence are discarded.
        tensorrt: Run a TensorRT engine built from the weights on this device,
            exported once and cached under `weights_dir/engines`. Needs a CUDA device.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        weights_dir: Path,
        *,
        device: str = "cpu",
        min_person_score: float = 0.25,
        tensorrt: bool = False,
    ) -> None:
        from ultralytics import YOLO

        self.manifest = manifest
        self._device = device
        self._min_person_score = min_person_score
        self._lock = Lock()
        path = verify_weights(manifest, weights_dir)
        if tensorrt:
            if not device.startswith("cuda"):
                raise ValueError(f"TensorRT needs a CUDA device, got {device!r}")
            weights = path
            path = ensure_engine(
                manifest, weights_dir, lambda out: _export_engine(weights, out, manifest, device)
            )
        self._runtime = f"{'tensorrt' if tensorrt else 'torch'}-{device.split(':')[0]}"
        self._model = YOLO(str(path), task="pose")
        if not SKELETONS[manifest.pose_skeleton].has("left_big_toe"):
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
        with self._lock:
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
        return persons_from_arrays(
            result.boxes.xyxy.cpu().numpy(),
            result.keypoints.xy.cpu().numpy(),
            result.keypoints.conf.cpu().numpy(),
            self.manifest.pose_skeleton,
        )


def _export_engine(weights: Path, engine: Path, manifest: ModelManifest, device: str) -> None:
    """Export `weights` to a TensorRT engine at `engine` with Ultralytics."""
    from ultralytics import YOLO

    # Ultralytics writes the engine next to the weights, so export from a copy.
    work = engine.with_suffix(".pt")
    shutil.copyfile(weights, work)
    try:
        exported = YOLO(str(work), task="pose").export(
            format="engine",
            imgsz=manifest.input_size[0],
            half=False,
            device=device.split(":")[-1] if ":" in device else 0,
            verbose=False,
        )
    finally:
        work.unlink()
        work.with_suffix(".onnx").unlink(missing_ok=True)
    if Path(exported) != engine:
        Path(exported).replace(engine)
