"""Live analysis: pose and angles on the newest frames while a session is recorded.

Live analysis may skip frames to stay current. Every skipped frame ID is kept, so
analysed and discarded frames add up to all captured frames (SRS-POSE-005).
"""

import logging
import time
from collections.abc import Callable
from threading import Thread
from types import TracebackType
from typing import Self

from kinematics_lab.analysis.offline import AnalyzedFrame, OfflineRunStats, analyze_frame
from kinematics_lab.capture.base import Clock, EndOfStream, FramePacket, host_monotonic_ns
from kinematics_lab.geometry.angles import DEFAULT_MIN_SCORE
from kinematics_lab.pose.base import PoseEstimator
from kinematics_lab.recording.live_queue import LiveQueue
from kinematics_lab.tracking.subject_selector import SubjectSelector

logger = logging.getLogger(__name__)


class LiveAnalysis:
    """Runs a pose estimator in its own thread, fed by a queue of the newest frames.

    Use it as a context manager and pass `submit` to `record_session`. The results
    are complete once the `with` block ends.

    Args:
        estimator: Warmed-up pose backend.
        min_score: Keypoint confidence threshold for angles.
        queue_size: Newest frames to keep while inference is busy.
        extra_delay_s: Returns seconds to wait before each frame, to imitate slow
            inference in tests; it gets the seconds since the first frame.
        clock: Monotonic clock for latency, in nanoseconds.
        sleep: Sleep function for `extra_delay_s`, in seconds.

    Attributes:
        frames: Results in frame order.
        stats: Counters over `frames`.
        latencies_ms: Receipt to result, for frames stamped by the host clock.
        finished_ns: When each result was ready.
        latest: The newest result with the frame it belongs to, for a live display.
    """

    def __init__(
        self,
        estimator: PoseEstimator,
        *,
        min_score: float = DEFAULT_MIN_SCORE,
        queue_size: int = 2,
        extra_delay_s: Callable[[float], float] | None = None,
        clock: Clock = host_monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._estimator = estimator
        self._min_score = min_score
        self._queue = LiveQueue(queue_size)
        self._extra_delay_s = extra_delay_s
        self._clock = clock
        self._sleep = sleep
        self._error: BaseException | None = None
        self._thread = Thread(target=self._run, name="kinlab-live-analysis")
        self.frames: list[AnalyzedFrame] = []
        self.stats = OfflineRunStats()
        self.latencies_ms: list[float] = []
        self.finished_ns: list[int] = []
        self.latest: tuple[FramePacket, AnalyzedFrame] | None = None

    @property
    def discarded_frame_ids(self) -> list[int]:
        """IDs of the frames that were skipped."""
        return self._queue.discarded_frame_ids

    def submit(self, packet: FramePacket) -> None:
        """Offer a frame for analysis. Never waits."""
        self._queue.put(packet)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._queue.close()
        self._thread.join()
        if self._error is not None and exc is None:
            raise self._error

    def _run(self) -> None:
        try:
            self._analyse_until_closed()
        except Exception as error:
            # Recording goes on without live results; the error is raised at the end.
            logger.exception("live analysis stopped")
            self._error = error

    def _analyse_until_closed(self) -> None:
        selector = None
        started_ns = self._clock()
        while True:
            try:
                packet = self._queue.get(timeout_s=1.0)
            except EndOfStream:
                return
            if packet is None:
                continue
            if selector is None:
                height, width = packet.image.shape[:2]
                selector = SubjectSelector((width, height))
                started_ns = self._clock()
            if self._extra_delay_s is not None:
                self._sleep(self._extra_delay_s((self._clock() - started_ns) / 1e9))
            analyzed = analyze_frame(packet, self._estimator, selector, self.stats, self._min_score)
            self.frames.append(analyzed)
            self.latest = (packet, analyzed)
            finished_ns = self._clock()
            self.finished_ns.append(finished_ns)
            self.stats.wall_s = (finished_ns - started_ns) / 1e9
            if packet.timestamp_source == "host_monotonic":
                self.latencies_ms.append((finished_ns - packet.timestamp_ns) / 1e6)
