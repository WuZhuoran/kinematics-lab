import threading

from kinematics_lab.analysis.offline import MAX_FRAMES_AHEAD, OfflineRunStats, analyze_offline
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


def test_two_frames_are_in_inference_at_once_and_results_stay_in_frame_order() -> None:
    second_frame_started = threading.Event()

    class FirstFrameFinishesLast(FakePoseEstimator):
        def infer(self, frame: FramePacket) -> PoseFrame:
            if frame.frame_id == 0:
                assert second_frame_started.wait(timeout=10)
            second_frame_started.set()
            return super().infer(frame)

    frames, stats = run(FakeCameraSource(range(12)), FirstFrameFinishesLast())

    assert stats.pose_failed == 0
    assert [f.frame_id for f in frames] == list(range(12))
    assert [f.subject.keypoints_px[0, 0] for f in frames] == list(range(12))


def test_only_a_few_frames_are_read_ahead_of_the_results() -> None:
    source = FakeCameraSource(range(100))
    with opened(source, CameraSettings()):
        results = analyze_offline(
            source, FakePoseEstimator(), SubjectSelector((8, 6)), OfflineRunStats()
        )
        next(results)

        read_so_far = source.stats().frames
        results.close()

    assert read_so_far == MAX_FRAMES_AHEAD
