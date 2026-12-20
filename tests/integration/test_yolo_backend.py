from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.pose.registry import load_registry
from tests.support.conformance import assert_pose_estimator_conforms

yolo_backend = pytest.importorskip(
    "kinematics_lab.pose.yolo_backend", reason="needs the yolo extra"
)
pytest.importorskip("ultralytics", reason="needs the yolo extra: uv sync --extra yolo")


@pytest.mark.parametrize("model_key", ["yolo11n-pose-8.4.0", "yolo26n-pose-8.4.0"])
def test_pretrained_yolo_pose_runs_on_cpu_through_the_common_interface(
    model_key: str, models_dir: Path, manifests_dir: Path
) -> None:
    manifest = load_registry(manifests_dir)[model_key]
    if not (models_dir / manifest.file_name).is_file():
        pytest.skip(f"{manifest.file_name} is not in KINLAB_MODELS_DIR")
    backend = yolo_backend.YoloPoseBackend(manifest, models_dir, device="cpu")
    frame = FramePacket(
        session_id="s",
        camera_id="cam",
        frame_id=42,
        timestamp_ns=123,
        timestamp_source="replay_original",
        image=np.zeros((480, 640, 3), dtype=np.uint8),
        pixel_format="BGR8",
    )

    result = assert_pose_estimator_conforms(backend, frame)

    assert result.model_id == f"{model_key}@torch-cpu"
    assert result.persons == []
