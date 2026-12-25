import threading

import pytest

from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.capture.base import CameraSettings, iter_frames, opened
from tests.support.fakes import FakeCameraSource, FakePoseEstimator


def make_packets(count: int, clock=lambda: 0):
    source = FakeCameraSource(range(count), clock=clock)
    with opened(source, CameraSettings()):
        return list(iter_frames(source))


def test_analysed_and_skipped_frames_add_up_to_all_frames_when_inference_is_slow():
    first_frame_waiting = threading.Event()
    all_frames_submitted = threading.Event()

    def hold(_seconds: float) -> None:
        first_frame_waiting.set()
        all_frames_submitted.wait(timeout=10)

    packets = make_packets(50)
    with LiveAnalysis(FakePoseEstimator(), extra_delay_s=lambda _: 1.0, sleep=hold) as live:
        live.submit(packets[0])
        assert first_frame_waiting.wait(timeout=10)
        for packet in packets[1:]:
            live.submit(packet)
        all_frames_submitted.set()

    analysed = [frame.frame_id for frame in live.frames]
    assert analysed == [0, 48, 49]
    assert sorted(analysed + live.discarded_frame_ids) == list(range(50))


def test_live_results_belong_to_the_frame_they_were_computed_from():
    with LiveAnalysis(FakePoseEstimator(), queue_size=20) as live:
        for packet in make_packets(20):
            live.submit(packet)

    for frame in live.frames:
        assert frame.subject.keypoints_px[0, 0] == frame.frame_id


def test_latency_runs_from_frame_receipt_to_the_finished_result():
    with LiveAnalysis(FakePoseEstimator(), clock=lambda: 45_000_000) as live:
        live.submit(make_packets(1, clock=lambda: 5_000_000)[0])

    assert live.latencies_ms == [40.0]


def test_a_failed_inference_is_counted_and_analysis_goes_on():
    class FailsOnce(FakePoseEstimator):
        def infer(self, frame):
            if frame.frame_id == 0:
                raise RuntimeError("out of memory")
            return super().infer(frame)

    with LiveAnalysis(FailsOnce(), queue_size=2) as live:
        for packet in make_packets(2):
            live.submit(packet)

    assert [frame.pose_failed for frame in live.frames] == [True, False]
    assert live.stats.pose_failed == 1


def test_an_unexpected_error_in_the_worker_is_raised_when_the_session_ends():
    def broken(_elapsed: float) -> float:
        raise ZeroDivisionError

    live = LiveAnalysis(FakePoseEstimator(), extra_delay_s=broken)
    live.__enter__()
    live.submit(make_packets(1)[0])

    with pytest.raises(ZeroDivisionError):
        live.__exit__(None, None, None)
