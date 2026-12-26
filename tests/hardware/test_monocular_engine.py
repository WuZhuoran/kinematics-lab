"""The InstantHMR TensorRT engine agrees with the CPU on real frames.

Needs the Jetson GPU with JetPack's TensorRT (run through
`scripts/jetson/kinlab-docker.sh`), model weights in `KINLAB_MODELS_DIR` and a
clip with one person in `KINLAB_TEST_CLIP`.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.capture.base import CameraSettings, iter_frames, opened
from kinematics_lab.capture.file_source import VideoFileSource
from kinematics_lab.geometry.angles_3d import compute_monocular_angles
from kinematics_lab.geometry.conventions import MHR70
from kinematics_lab.pose.loader import create_estimator, create_monocular_estimator

# The network runs in FP16, so every engine build differs a little from the CPU. The limits
# are far below the model's own error of about 7 degrees (docs/specs/10).
MAX_MEDIAN_JOINT_SHIFT_M = 0.01
MAX_ANGLE_SHIFT_DEG = 3.0
LEFT_HIP = MHR70.index("left_hip")


@pytest.mark.hardware
def test_the_engine_estimates_the_same_body_pose_as_the_cpu(
    models_dir: Path, manifests_dir: Path, test_clip: Path
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU")
    detector = create_estimator(
        "rtmpose-s-halpe26-7f134165",
        manifests_dir=manifests_dir,
        weights_dir=models_dir,
        detector_key="yolox-tiny-humanart-6f3252f9",
        device="cuda:0",
        tensorrt=True,
    )
    on_cpu, on_gpu = (
        create_monocular_estimator(
            "instanthmr-medium-commercial-fit1-1.1",
            "mhr-body-1.1",
            manifests_dir=manifests_dir,
            weights_dir=models_dir,
            tensorrt=tensorrt,
        )
        for tensorrt in (False, True)
    )
    source = VideoFileSource(test_clip, camera_id="clip", session_id="hardware-test")
    with opened(source, CameraSettings()):
        frames = list(itertools.islice(iter_frames(source), 0, 300, 30))

    shifts_m, shifts_deg = [], []
    for frame in frames:
        for person in detector.infer(frame).persons:
            expected, actual = (b.estimate(frame, person) for b in (on_cpu, on_gpu))
            around_hip = [p.joints_m - p.joints_m[LEFT_HIP] for p in (expected, actual)]
            shifts_m.append(np.linalg.norm(around_hip[0] - around_hip[1], axis=1).max())
            for a, b in zip(
                compute_monocular_angles(expected.joints_m, expected.skeleton),
                compute_monocular_angles(actual.joints_m, actual.skeleton),
                strict=True,
            ):
                assert a.value_deg is not None
                assert b.value_deg is not None
                shifts_deg.append(abs(a.value_deg - b.value_deg))

    print(
        f"\n{len(shifts_m)} people: joints at most {max(shifts_m) * 1000:.1f} mm apart, "
        f"median {np.median(shifts_m) * 1000:.1f} mm, angles {max(shifts_deg):.2f} deg"
    )
    assert len(shifts_m) >= 5
    assert np.median(shifts_m) <= MAX_MEDIAN_JOINT_SHIFT_M
    assert max(shifts_deg) <= MAX_ANGLE_SHIFT_DEG
