"""Create a pose estimator from manifests in the model registry."""

from pathlib import Path

from kinematics_lab.pose.base import PoseEstimator
from kinematics_lab.pose.registry import ModelManifestError, load_registry


def create_estimator(
    model_key: str,
    *,
    manifests_dir: Path,
    weights_dir: Path,
    detector_key: str | None = None,
    device: str = "cpu",
    tensorrt: bool = False,
) -> PoseEstimator:
    """Create the backend for a registered pose model.

    PyTorch weights (`.pt`) run on the Ultralytics YOLO-pose backend. ONNX
    weights run on the RTMPose backend and need a person detector. With
    `tensorrt`, either backend builds and runs TensorRT engines on the GPU.

    Raises:
        ModelManifestError: A key is not registered, or the model has no backend.
    """
    registry = load_registry(manifests_dir)
    if model_key not in registry:
        raise ModelManifestError(f"{model_key} not in {manifests_dir}; have {sorted(registry)}")
    manifest = registry[model_key]
    suffix = Path(manifest.file_name).suffix
    if suffix == ".pt":
        from kinematics_lab.pose.yolo_backend import YoloPoseBackend

        return YoloPoseBackend(manifest, weights_dir, device=device, tensorrt=tensorrt)
    if suffix == ".onnx":
        if detector_key is None or detector_key not in registry:
            raise ModelManifestError(f"{model_key} needs a registered person detector")
        from kinematics_lab.pose.rtmlib_backend import RtmPoseBackend

        return RtmPoseBackend(
            manifest, registry[detector_key], weights_dir, device=device, tensorrt=tensorrt
        )
    raise ModelManifestError(f"{model_key}: no backend for {suffix} weights")
