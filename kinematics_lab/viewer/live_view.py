"""Show the camera, skeleton and frame rates while a session is recorded (SRS-VIEW-004).

The window shows the newest *analysed* frame, so the skeleton always belongs to the
image under it. It never holds up recording: capture only stores a reference to each
frame, and drawing happens in the program's main thread.
"""

import logging
import os
import sys
import threading
from bisect import bisect_left
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.analysis.offline import AnalyzedFrame
from kinematics_lab.capture.base import CaptureStats, Clock, FramePacket, host_monotonic_ns
from kinematics_lab.monitoring.performance import Percentiles, rate_fps
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.viewer.overlay import draw_pose_frame
from kinematics_lab.viewer.player import PANEL_WIDTH, draw_angles, draw_text

logger = logging.getLogger(__name__)

WINDOW = "kinlab record"
WINDOW_NS = 2_000_000_000
"""Frame rates and latency cover the last two seconds, so a stall shows at once."""
MAX_HEIGHT = 720
MIN_HEIGHT = 360
_REFRESH_MS = 33


class DisplayError(Exception):
    """There is no screen to open a window on."""


class LiveView:
    """Keeps the newest frame and draws it with the current performance.

    Pass `submit` to `record_session`. `render` may run in another thread.

    Args:
        capture_stats: Returns the camera's counters, for example `source.stats`.
        live: Live analysis that `submit` feeds, or `None` to show the camera only.
        min_score: Minimum keypoint confidence to draw.
        clock: Monotonic clock in nanoseconds, the same as the one of `live`.
    """

    def __init__(
        self,
        capture_stats: Callable[[], CaptureStats],
        live: LiveAnalysis | None,
        *,
        min_score: float,
        clock: Clock = host_monotonic_ns,
    ) -> None:
        self._capture_stats = capture_stats
        self._live = live
        self._min_score = min_score
        self._clock = clock
        self._newest: FramePacket | None = None
        self._received_ns: list[int] = []

    def submit(self, packet: FramePacket) -> None:
        """Take a captured frame and pass it on to live analysis. Never waits."""
        self._received_ns.append(self._clock())
        self._newest = packet
        if self._live is not None:
            self._live.submit(packet)

    def performance(self) -> list[tuple[str, str]]:
        """Name and value of each measure of capture and inference."""
        now_ns = self._clock()
        capture = rate_fps(_recent(self._received_ns, now_ns))
        lines = [
            ("capture", f"{_number(capture)} fps"),
            ("camera drops", str(self._capture_stats().dropped_frames)),
        ]
        if self._live is None:
            return lines
        finished = _recent(self._live.finished_ns, now_ns)
        recent = self._live.latencies_ms[-len(finished) :] if finished else []
        latency = Percentiles.of(recent)
        lines += [
            ("inference", f"{_number(rate_fps(finished))} fps"),
            ("skipped", str(len(self._live.discarded_frame_ids))),
            ("pose failed", str(self._live.stats.pose_failed)),
            ("latency p50", f"{_number(latency.p50 if latency else None)} ms"),
            ("latency p95", f"{_number(latency.p95 if latency else None)} ms"),
        ]
        return lines

    def render(self) -> np.ndarray | None:
        """Draw the newest analysed frame and the performance, or `None` before the first frame."""
        shown = self._shown()
        if shown is None:
            return None
        packet, analyzed = shown
        pose = analyzed.pose if analyzed is not None else None
        subject = analyzed.subject if analyzed is not None else None
        if pose is None:
            pose = PoseFrame(
                packet.session_id,
                packet.camera_id,
                packet.frame_id,
                packet.timestamp_ns,
                [],
                "none",
                0.0,
            )
        image = packet.image
        if image.ndim == 2:  # monochrome cameras
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        canvas = draw_pose_frame(
            image, pose, self._min_score, selected=subject.person_id if subject else None
        )
        height = min(max(canvas.shape[0], MIN_HEIGHT), MAX_HEIGHT)
        width = round(canvas.shape[1] * height / canvas.shape[0])
        canvas = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
        panel = np.full((height, PANEL_WIDTH, 3), 24, dtype=np.uint8)
        if self._live is None:
            draw_text(panel, "Recording without live analysis", (12, 28), 0.55)
        else:
            draw_angles(panel, analyzed.angles if analyzed is not None else [])
        for row, (name, value) in enumerate(self.performance()):
            draw_text(panel, name, (12, 180 + row * 24), 0.5)
            draw_text(panel, value, (140, 180 + row * 24), 0.5)
        return np.hstack([canvas, panel])

    def _shown(self) -> tuple[FramePacket, AnalyzedFrame | None] | None:
        if self._live is not None and self._live.latest is not None:
            return self._live.latest
        return None if self._newest is None else (self._newest, None)


def run_with_window[T](view: LiveView, record: Callable[[], T], stop: threading.Event) -> T:
    """Run `record` in a thread and show `view` until it returns.

    `q` sets `stop`. Closing the window, or an error while drawing, leaves the
    recording running.

    Raises:
        DisplayError: No window can be opened. `record` was not called.
    """
    if sys.platform == "linux" and not os.environ.get("DISPLAY"):
        # Qt ends the whole program when it finds no display, so check first.
        raise DisplayError("DISPLAY is not set; run this on the Jetson's own desktop")
    try:
        # Any problem with the screen has to show before the recording starts.
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error as error:
        raise DisplayError(f"OpenCV cannot open a window: {error}") from error
    with ThreadPoolExecutor(1, "kinlab-record") as executor:
        recording = executor.submit(record)
        try:
            _show(view, recording.done, stop)
        except cv2.error:
            logger.exception("the window failed; recording goes on without it")
        finally:
            cv2.destroyAllWindows()
        return recording.result()


def _show(view: LiveView, finished: Callable[[], bool], stop: threading.Event) -> None:
    while not finished():
        canvas = view.render()
        if canvas is not None:
            cv2.imshow(WINDOW, canvas)
        if cv2.waitKey(_REFRESH_MS) & 0xFF == ord("q"):
            stop.set()
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            logger.info("window closed; recording goes on")
            return


def _recent(times_ns: Sequence[int], now_ns: int) -> Sequence[int]:
    return times_ns[bisect_left(times_ns, now_ns - WINDOW_NS) :]


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"
