"""Create pose estimators from manifests in the model registry."""

from pathlib import Path

from kinematics_lab.pose.base import PoseEstimator
from kinematics_lab.pose.instanthmr_backend import InstantHmrBackend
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


def create_monocular_estimator(
    model_key: str,
    body_key: str,
    *,
    manifests_dir: Path,
    weights_dir: Path,
    focal_px: float | None = None,
    tensorrt: bool = False,
) -> InstantHmrBackend:
    """Create the backend that estimates 3D joints from one camera.

    Raises:
        ModelManifestError: A key is not registered or names another kind of model.
    """
    registry = load_registry(manifests_dir)
    for key in (model_key, body_key):
        if key not in registry:
            raise ModelManifestError(f"{key} not in {manifests_dir}; have {sorted(registry)}")
    return InstantHmrBackend(
        registry[model_key], registry[body_key], weights_dir, focal_px=focal_px, tensorrt=tensorrt
    )
