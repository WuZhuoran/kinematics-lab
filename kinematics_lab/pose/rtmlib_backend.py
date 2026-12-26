"""RTMPose backend via `rtmlib`: YOLOX person detector, then RTMPose Halpe-26 keypoints.

Needs the optional `rtmpose` extra: `uv sync --extra rtmpose`. `rtmlib` is
imported only when a backend is created. Both models are ONNX files checked
against their manifests; nothing is downloaded at run time.
"""

import contextlib
import io
import logging
import time
from functools import partial
from pathlib import Path
from threading import Lock

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.pose.base import PersonPose, PoseFrame, persons_from_arrays
from kinematics_lab.pose.registry import ModelManifest, ModelManifestError, verify_weights
from kinematics_lab.pose.tensorrt import (
    TensorRtEngine,
    build_onnx_engine,
    ensure_engine,
    rtmlib_inference,
)

logger = logging.getLogger(__name__)


class RtmPoseBackend:
    """Top-down pose estimation: detect people, then estimate keypoints in each box.

    `infer` may run in two threads at once: one frame is then in the detector while
    the frame before it is in the pose model.

    Args:
        manifest: Registry entry of the RTMPose model.
        detector: Registry entry of the YOLOX person detector.
        weights_dir: Directory holding both ONNX files.
        device: ONNX Runtime device, `cpu` or `cuda`.
        tensorrt: Run both models as TensorRT engines built on this device and
            cached under `weights_dir/engines`; rtmlib keeps the pre- and
            post-processing. Needs a CUDA GPU.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        detector: ModelManifest,
        weights_dir: Path,
        *,
        device: str = "cpu",
        tensorrt: bool = False,
    ) -> None:
        if detector.task != "person-detection":
            raise ModelManifestError(f"{detector.key} is not a person detector")
        from rtmlib import YOLOX, RTMPose

        self.manifest = manifest
        self.detector = detector
        self._skeleton = manifest.pose_skeleton
        self._detector_lock = Lock()
        self._pose_lock = Lock()
        self._runtime = "tensorrt-cuda" if tensorrt else f"onnx-{device}"
        if tensorrt:
            device = "cpu"  # rtmlib's ONNX Runtime sessions are replaced below
        pose_path = verify_weights(manifest, weights_dir)
        detector_path = verify_weights(detector, weights_dir)
        width, height = detector.input_size
        loaded = io.StringIO()
        with contextlib.redirect_stdout(loaded):  # rtmlib prints each model it loads
            self._detect = YOLOX(
                str(detector_path),
                model_input_size=(height, width),
                backend="onnxruntime",
                device=device,
            )
            self._estimate = RTMPose(
                str(pose_path),
                model_input_size=manifest.input_size,
                backend="onnxruntime",
                device=device,
            )
        logger.debug("rtmlib: %s", loaded.getvalue().strip())
        # rtmlib normalizes in float64 by default; the models take float32.
        self._estimate.mean = np.asarray(self._estimate.mean, dtype=np.float32)
        self._estimate.std = np.asarray(self._estimate.std, dtype=np.float32)
        if tensorrt:
            for model, path, tool in (
                (detector, detector_path, self._detect),
                (manifest, pose_path, self._estimate),
            ):
                engine = ensure_engine(model, weights_dir, partial(build_onnx_engine, path))
                # rtmlib tools call self.inference(img) between their pre- and post-processing.
                tool.inference = rtmlib_inference(TensorRtEngine(engine))

    @property
    def model_id(self) -> str:
        """Pose model, detector and runtime, joined as `<pose>+<detector>@onnx-cpu`."""
        return f"{self.manifest.key}+{self.detector.key}@{self._runtime}"

    def warmup(self, n: int = 20) -> None:
        """Run the detector `n` times and the pose model on one full-image box each time."""
        width, height = self.detector.input_size
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        for _ in range(n):
            self._detect(blank)
            self._estimate(blank, bboxes=[[0, 0, width, height]])

    def infer(self, frame: FramePacket) -> PoseFrame:
        """Estimate poses in one BGR frame."""
        if frame.pixel_format != "BGR8":
            raise ValueError(f"RTMPose needs BGR8 frames, got {frame.pixel_format}")
        # Time each model without the wait for another thread to finish with it.
        with self._detector_lock:
            start = time.perf_counter()
            boxes = np.asarray(self._detect(frame.image), dtype=np.float32).reshape(-1, 4)
            busy_s = time.perf_counter() - start
        persons: list[PersonPose] = []
        # rtmlib falls back to the whole image when given no boxes; no person means no pose.
        if len(boxes) > 0:
            with self._pose_lock:
                start = time.perf_counter()
                keypoints, scores = self._estimate(frame.image, bboxes=boxes.tolist())
                persons = persons_from_arrays(boxes, keypoints, scores, self._skeleton)
                busy_s += time.perf_counter() - start
        return PoseFrame(
            session_id=frame.session_id,
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
            timestamp_ns=frame.timestamp_ns,
            persons=persons,
            model_id=self.model_id,
            inference_ms=busy_s * 1000,
        )
