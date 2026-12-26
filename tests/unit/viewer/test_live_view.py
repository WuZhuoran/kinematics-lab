import threading
from dataclasses import replace

import cv2
import numpy as np
import pytest

from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.capture.base import CameraSettings, CaptureStats, iter_frames, opened
from kinematics_lab.viewer import live_view
from kinematics_lab.viewer.live_view import DisplayError, LiveView, run_with_window
from tests.support.fakes import FakeCameraSource, FakePoseEstimator

SECOND_NS = 1_000_000_000


class ManualClock:
    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns


def make_packets(count, clock=lambda: 0):
    source = FakeCameraSource(range(count), clock=clock, width=64, height=48)
    with opened(source, CameraSettings()):
        return list(iter_frames(source))


def shown_frame_id(canvas: np.ndarray) -> int:
    """`FakeCameraSource` fills each image with its frame ID; read it away from the drawings."""
    scale = canvas.shape[0] / 48
    return int(canvas[round(44 * scale), round(55 * scale), 0])


def test_the_window_shows_the_analysed_frame_and_not_a_newer_one_without_a_result():
    analysing_the_second = threading.Event()
    release = threading.Event()

    class StopsAtTheSecond(FakePoseEstimator):
        def infer(self, frame):
            if frame.frame_id == 1:
                analysing_the_second.set()
                assert release.wait(timeout=10)
            return super().infer(frame)

    with LiveAnalysis(StopsAtTheSecond(), queue_size=5) as live:
        view = LiveView(CaptureStats, live, min_score=0.3)
        for packet in make_packets(5):
            view.submit(packet)
        assert analysing_the_second.wait(timeout=10)

        while_waiting = shown_frame_id(view.render())
        release.set()
    after_all = shown_frame_id(view.render())

    assert while_waiting == 0
    assert after_all == 4


def test_without_live_analysis_the_newest_frame_is_shown():
    view = LiveView(CaptureStats, None, min_score=0.3)
    before_the_first_frame = view.render()

    for packet in make_packets(3):
        view.submit(packet)

    assert before_the_first_frame is None
    assert shown_frame_id(view.render()) == 2


def test_frames_of_a_monochrome_camera_are_shown():
    view = LiveView(CaptureStats, None, min_score=0.3)
    [packet] = make_packets(1)
    grey = np.full((48, 64), 90, dtype=np.uint8)

    view.submit(replace(packet, image=grey, pixel_format="Mono8"))

    canvas = view.render()
    assert canvas.shape[2] == 3
    assert shown_frame_id(canvas) == 90  # the grey level


def test_frame_rates_and_latency_describe_the_last_two_seconds():
    clock = ManualClock()
    with LiveAnalysis(FakePoseEstimator(), queue_size=100, clock=clock) as live:
        view = LiveView(lambda: CaptureStats(dropped_frames=7), live, min_score=0.3, clock=clock)
        for packet in make_packets(41, clock=clock):
            clock.now_ns = packet.frame_id * SECOND_NS // 20
            view.submit(packet)
    # Inference results are set by hand: 10 per second, first slow and then fast.
    live.finished_ns[:] = [i * SECOND_NS // 10 for i in range(1, 41)]
    live.latencies_ms[:] = [500.0] * 20 + [40.0] * 20
    live.discarded_frame_ids.extend([3, 4])

    clock.now_ns = 2 * SECOND_NS
    running = dict(view.performance())
    clock.now_ns = 4 * SECOND_NS + 1
    camera_stalled = dict(view.performance())

    assert running["capture"] == "20.0 fps"
    assert running["camera drops"] == "7"
    assert camera_stalled["capture"] == "- fps"
    assert camera_stalled["inference"] == "10.0 fps"
    assert camera_stalled["skipped"] == "2"
    assert camera_stalled["latency p95"] == "40.0 ms"


@pytest.fixture
def window(monkeypatch):
    """Replaces OpenCV's window functions; the test sets the key and the visibility."""
    state = {"key": -1, "visible": 1.0}
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setattr(cv2, "namedWindow", lambda *_: None)
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: state["key"])
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: state["visible"])
    return state


def view_of_one_frame() -> LiveView:
    view = LiveView(CaptureStats, None, min_score=0.3)
    view.submit(make_packets(1)[0])
    return view


def test_q_stops_the_recording(window):
    window["key"] = ord("q")
    stop = threading.Event()

    result = run_with_window(view_of_one_frame(), lambda: stop.wait(timeout=10), stop)

    assert result is True


def test_the_recording_goes_on_when_the_window_is_closed_or_breaks(window, monkeypatch):
    window["visible"] = 0.0
    window_gone = threading.Event()
    monkeypatch.setattr(cv2, "destroyAllWindows", window_gone.set)
    stop = threading.Event()

    closed = run_with_window(view_of_one_frame(), lambda: window_gone.wait(timeout=10), stop)
    window_gone.clear()

    def broken(*_):
        raise cv2.error("lost connection to the display")

    monkeypatch.setattr(cv2, "imshow", broken)
    broke = run_with_window(view_of_one_frame(), lambda: window_gone.wait(timeout=10), stop)

    assert closed is True
    assert broke is True
    assert not stop.is_set()


def test_nothing_is_recorded_when_no_window_can_be_opened(window, monkeypatch):
    monkeypatch.delenv("DISPLAY")
    monkeypatch.setattr(live_view.sys, "platform", "linux")
    recorded = []

    with pytest.raises(DisplayError, match="DISPLAY"):
        run_with_window(view_of_one_frame(), lambda: recorded.append(1), threading.Event())

    assert recorded == []
