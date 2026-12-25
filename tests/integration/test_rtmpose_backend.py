from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.pose.registry import load_registry
from tests.support.conformance import assert_pose_estimator_conforms

pytest.importorskip("rtmlib", reason="needs the rtmpose extra: uv sync --extra rtmpose")
from kinematics_lab.pose.rtmlib_backend import RtmPoseBackend


@pytest.mark.parametrize(
    ("pose_key", "detector_key"),
    [
        ("rtmpose-m-halpe26-4d3e73dd", "yolox-m-humanart-c2c7a14a"),
        ("rtmpose-s-halpe26-7f134165", "yolox-tiny-humanart-6f3252f9"),
    ],
)
def test_pretrained_rtmpose_runs_on_cpu_through_the_common_interface(
    pose_key: str, detector_key: str, models_dir: Path, manifests_dir: Path
) -> None:
    registry = load_registry(manifests_dir)
    pose, detector = registry[pose_key], registry[detector_key]
    for manifest in (pose, detector):
        if not (models_dir / manifest.file_name).is_file():
            pytest.skip(f"{manifest.file_name} is not in KINLAB_MODELS_DIR")
    backend = RtmPoseBackend(pose, detector, models_dir, device="cpu")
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

    assert result.model_id == f"{pose_key}+{detector_key}@onnx-cpu"
    assert result.persons == []
