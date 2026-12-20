from kinematics_lab.analysis.offline import OfflineRunStats, analyze_offline
from kinematics_lab.capture.base import CameraSettings, FramePacket, opened
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.tracking.subject_selector import SubjectSelector
from tests.support.fakes import FakeCameraSource, FakePoseEstimator


class FailingPoseEstimator(FakePoseEstimator):
    """Raises on the given frame IDs, like a backend hitting a bad frame."""

    def __init__(self, failing_frame_ids: set[int]) -> None:
        super().__init__()
        self._failing = failing_frame_ids

    def infer(self, frame: FramePacket) -> PoseFrame:
        if frame.frame_id in self._failing:
            raise RuntimeError("backend error")
        return super().infer(frame)


def run(source: FakeCameraSource, estimator: FakePoseEstimator) -> tuple[list, OfflineRunStats]:
    stats = OfflineRunStats()
    with opened(source, CameraSettings()):
        frames = list(analyze_offline(source, estimator, SubjectSelector((8, 6)), stats))
    return frames, stats


def test_offline_analysis_processes_every_frame_and_keeps_its_identity() -> None:
    frame_ids = list(range(100))

    frames, stats = run(FakeCameraSource(frame_ids), FakePoseEstimator())

    assert [f.frame_id for f in frames] == frame_ids
    assert stats.frames == 100
    for analyzed in frames:
        assert analyzed.subject is not None
        assert analyzed.subject.keypoints_px[0, 0] == analyzed.frame_id % 256
        assert len(analyzed.angles) == 4


def test_inference_error_marks_the_frame_pose_failed_and_the_run_continues() -> None:
    frames, stats = run(FakeCameraSource(range(10)), FailingPoseEstimator({3, 7}))

    assert [f.frame_id for f in frames if f.pose_failed] == [3, 7]
    assert len(frames) == 10
    assert stats.pose_failed == 2
    assert frames[3].angles == []
