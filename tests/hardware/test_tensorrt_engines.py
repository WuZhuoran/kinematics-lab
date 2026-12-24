"""TensorRT engines agree with the reference runtime on real frames.

Needs the Jetson GPU with JetPack's TensorRT (run through
`scripts/jetson/kinlab-docker.sh`), model weights in `KINLAB_MODELS_DIR` and a
clip with one person in `KINLAB_TEST_CLIP`.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest

from kinematics_lab.capture.base import CameraSettings, FramePacket, iter_frames, opened
from kinematics_lab.capture.file_source import VideoFileSource
from kinematics_lab.pose.base import PoseEstimator
from kinematics_lab.pose.loader import create_estimator

pytestmark = pytest.mark.hardware

MIN_SCORE = 0.5
MAX_MEDIAN_ERROR_PX = 3.0


@pytest.fixture(autouse=True)
def _needs_cuda_and_tensorrt() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU")


def frames(clip: Path, count: int) -> list[FramePacket]:
    source = VideoFileSource(clip, camera_id="clip", session_id="hardware-test")
    with opened(source, CameraSettings()):
        return list(itertools.islice(iter_frames(source), 0, count * 30, 30))


def median_keypoint_error(
    reference: PoseEstimator, engine: PoseEstimator, clip_frames: list[FramePacket]
) -> float:
    errors = []
    for frame in clip_frames:
        expected, actual = reference.infer(frame), engine.infer(frame)
        assert len(actual.persons) == len(expected.persons), frame.frame_id
        for want, got in zip(expected.persons, actual.persons, strict=True):
            confident = (want.scores >= MIN_SCORE) & (got.scores >= MIN_SCORE)
            distance = np.linalg.norm(want.keypoints_px - got.keypoints_px, axis=1)
            errors.extend(distance[confident].tolist())
    assert errors, "no confident keypoints to compare"
    return float(np.median(errors))


@pytest.mark.parametrize(
    ("model", "detector", "reference_device"),
    [
        ("yolo11n-pose-8.4.0", None, "cuda:0"),
        ("rtmpose-s-halpe26-7f134165", "yolox-tiny-humanart-6f3252f9", "cpu"),
    ],
)
def test_tensorrt_engine_matches_the_reference_runtime_on_clip_frames(
    model: str,
    detector: str | None,
    reference_device: str,
    models_dir: Path,
    manifests_dir: Path,
    test_clip: Path,
) -> None:
    def make(device: str, tensorrt: bool) -> PoseEstimator:
        return create_estimator(
            model,
            manifests_dir=manifests_dir,
            weights_dir=models_dir,
            detector_key=detector,
            device=device,
            tensorrt=tensorrt,
        )

    engine = make("cuda:0", tensorrt=True)
    reference = make(reference_device, tensorrt=False)

    error = median_keypoint_error(reference, engine, frames(test_clip, 5))

    assert engine.model_id.endswith("@tensorrt-cuda")
    assert error <= MAX_MEDIAN_ERROR_PX
