"""InstantHMR backend: 3D joints of one person from one camera (decision 0012).

The network estimates the pose and shape parameters of Meta's MHR body model from a
square crop around the person, and the body model turns them into 70 joints. The crop
and the camera conditions follow InstantHMR's own `inference.py` (Apache-2.0), because
the network was trained with them.

Needs ONNX Runtime from the optional `rtmpose` extra, imported when a backend is created.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.conventions import SkeletonName
from kinematics_lab.pose.base import PersonPose
from kinematics_lab.pose.registry import ModelManifest, ModelManifestError, verify_weights
from kinematics_lab.pose.tensorrt import (
    TensorRtEngine,
    build_onnx_engine,
    ensure_engine,
    named_inference,
)

DEFAULT_FOCAL_DIAGONALS = 1.05
"""Assumed focal length of an uncalibrated camera, in image diagonals (upstream default)."""
_DETECTOR_BOX_SHARE = 0.866
"""A detector's box is this much tighter than the boxes the crop scale was chosen on."""
_CROP_MARGIN = 1.2

type _Network = Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]]


@dataclass(frozen=True)
class MonocularPose:
    """Estimated 3D joints of one person in one frame. Not a measurement (decision 0003).

    Attributes:
        joints_m: (K, 3) float32, metres, in the order of `skeleton`. Camera axes:
            x right, y down, z forward.
        skeleton: Name of the skeleton in `geometry.conventions`.
        focal_px: Focal length the estimate assumes, in pixels.
        model_id: Registry key and runtime of the model.
        inference_ms: Time spent on this person.
        space: Always `monocular_estimate`.
    """

    joints_m: np.ndarray
    skeleton: SkeletonName
    focal_px: float
    model_id: str
    inference_ms: float
    space: Literal["monocular_estimate"] = "monocular_estimate"


@dataclass(frozen=True)
class CropSquare:
    """Part of the image that the network sees, and where it lies in the camera's view.

    Attributes:
        left: Left edge in image pixels; it may lie outside the image.
        top: Top edge in image pixels.
        width: Width in whole pixels.
        height: Height in whole pixels.
        condition: Horizontal and vertical angle of the centre from the optical axis in
            radians, and the person's size divided by the focal length.
    """

    left: int
    top: int
    width: int
    height: int
    condition: tuple[float, float, float]


def crop_square(
    bbox_xyxy: tuple[float, float, float, float],
    image_size: tuple[int, int],
    focal_px: float,
    crop_scale: float,
) -> CropSquare:
    """Place the network's crop around a detector's person box.

    Args:
        bbox_xyxy: Box (x1, y1, x2, y2) in image pixels.
        image_size: Image (width, height) in pixels.
        focal_px: Focal length in pixels.
        crop_scale: Crop scale stored in the network file.
    """
    x1, y1, x2, y2 = bbox_xyxy
    x, y = (x1 + x2) / 2, (y1 + y2) / 2
    size = max(x2 - x1, y2 - y1) / _DETECTOR_BOX_SHARE * crop_scale
    half = size * _CROP_MARGIN / 2
    left, top = math.floor(x - half), math.floor(y - half)
    return CropSquare(
        left=left,
        top=top,
        width=math.ceil(x + half) - left,
        height=math.ceil(y + half) - top,
        condition=(
            math.atan((x - image_size[0] / 2) / focal_px),
            math.atan((y - image_size[1] / 2) / focal_px),
            size / focal_px,
        ),
    )


class InstantHmrBackend:
    """Estimates 3D joints for one person box at a time.

    Args:
        manifest: Registry entry of the InstantHMR network with one fitted crop.
        body: Registry entry of the MHR body model.
        weights_dir: Directory holding both ONNX files.
        focal_px: The camera's focal length in pixels, or `None` to assume
            `DEFAULT_FOCAL_DIAGONALS`.
        tensorrt: Run the network as a TensorRT engine; the body model stays on the CPU.
    """

    def __init__(
        self,
        manifest: ModelManifest,
        body: ModelManifest,
        weights_dir: Path,
        *,
        focal_px: float | None = None,
        tensorrt: bool = False,
    ) -> None:
        if manifest.task != "monocular-3d-pose":
            raise ModelManifestError(f"{manifest.key} is not a monocular 3D pose model")
        if body.task != "body-model":
            raise ModelManifestError(f"{body.key} is not a body model")
        import onnxruntime as ort

        options = ort.SessionOptions()
        # Its threads would otherwise keep all CPU cores busy between two calls and slow
        # down the 2D models, which run at the same time.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        self.manifest = manifest
        self.focal_px = focal_px
        self._runtime = "tensorrt-cuda" if tensorrt else "onnx-cpu"
        network_path = verify_weights(manifest, weights_dir)
        session = ort.InferenceSession(
            str(network_path), options, providers=["CPUExecutionProvider"]
        )
        metadata = session.get_modelmeta().custom_metadata_map
        if metadata.get("crops") != "1" or metadata.get("cliff_focal") != "true":
            raise ModelManifestError(f"{manifest.key}: only graphs with one fitted crop work here")
        self._crop_scale = float(metadata["crop_scales"])
        self._network: _Network = partial(_run_session, session)
        if tensorrt:
            engine = ensure_engine(
                manifest, weights_dir, lambda out: build_onnx_engine(network_path, out)
            )
            self._network = named_inference(TensorRtEngine(engine))
        self._body = ort.InferenceSession(
            str(verify_weights(body, weights_dir)), options, providers=["CPUExecutionProvider"]
        )

    @property
    def model_id(self) -> str:
        """Registry key and runtime, for example `<name>-<version>@tensorrt-cuda`."""
        return self.manifest.model_id(self._runtime)

    def warmup(self, n: int = 5) -> None:
        """Run `n` estimates on a blank image."""
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(n):
            self._joints(blank, (200.0, 100.0, 400.0, 450.0), 800.0)

    def estimate(self, frame: FramePacket, person: PersonPose) -> MonocularPose:
        """Estimate the 3D joints of `person`, who was detected in this BGR or mono frame."""
        if frame.pixel_format not in ("BGR8", "Mono8"):
            raise ValueError(f"InstantHMR needs BGR8 or Mono8 frames, got {frame.pixel_format}")
        start = time.perf_counter()
        height, width = frame.image.shape[:2]
        focal_px = self.focal_px or DEFAULT_FOCAL_DIAGONALS * math.hypot(width, height)
        joints_m = self._joints(frame.image, person.bbox_xyxy, focal_px)
        return MonocularPose(
            joints_m=joints_m,
            skeleton=self.manifest.pose_skeleton,
            focal_px=focal_px,
            model_id=self.model_id,
            inference_ms=(time.perf_counter() - start) * 1000,
        )

    def _joints(
        self, image: np.ndarray, bbox: tuple[float, float, float, float], focal_px: float
    ) -> np.ndarray:
        height, width = image.shape[:2]
        crop = crop_square(bbox, (width, height), focal_px, self._crop_scale)
        outputs = self._network(
            {
                "image": cut_out(image, crop, self.manifest.input_size)[None, :, :, ::-1],
                "cliff_cond": np.array([crop.condition], dtype=np.float32),
                "crop_box": np.array(
                    [[crop.left, crop.top, crop.width, crop.height]], dtype=np.float32
                ),
                "cam": np.array([[focal_px, width / 2, height / 2]], dtype=np.float32),
            }
        )
        [joints] = self._body.run(
            ["joints_3d"],
            {name: outputs[name] for name in ("mhr_params", "shape_params")},
        )
        placed: np.ndarray = (joints[0] + outputs["cam_trans"][0]).astype(np.float32)
        return placed


def cut_out(image: np.ndarray, crop: CropSquare, size: tuple[int, int]) -> np.ndarray:
    """Return the crop with three channels, resized to `size` (width, height).

    Outside the image it is black. A (H, W) mono image gets three equal channels.
    """
    scale_x, scale_y = crop.width / size[0], crop.height / size[1]
    # Maps pixel centres of the crop to pixel centres of the image.
    to_image = np.array(
        [
            [scale_x, 0.0, crop.left + 0.5 * scale_x - 0.5],
            [0.0, scale_y, crop.top + 0.5 * scale_y - 0.5],
        ]
    )
    crop_image = cv2.warpAffine(
        image, to_image, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    return cv2.cvtColor(crop_image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else crop_image


def _run_session(session: Any, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(names, inputs), strict=True))
