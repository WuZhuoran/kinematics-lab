"""Bounded queue between capture and live inference (SRS-POSE-005)."""

import threading
from collections import deque

from kinematics_lab.capture.base import EndOfStream, FramePacket


class LiveQueue:
    """Keeps only the newest frames, and remembers which ones it discarded.

    `put()` never waits: when the queue is full it discards the oldest frame, so
    slow inference sees recent frames and capture is not held up.
    """

    def __init__(self, size: int = 2) -> None:
        if size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        self._size = size
        self._frames: deque[FramePacket] = deque()
        self._changed = threading.Condition()
        self._closed = False
        self.discarded_frame_ids: list[int] = []

    def put(self, packet: FramePacket) -> None:
        """Add a frame, discarding the oldest one if the queue is full."""
        with self._changed:
            if len(self._frames) == self._size:
                self.discarded_frame_ids.append(self._frames.popleft().frame_id)
            self._frames.append(packet)
            self._changed.notify()

    def get(self, timeout_s: float) -> FramePacket | None:
        """Return the oldest queued frame, or `None` if none arrives in time.

        Raises:
            EndOfStream: The queue was closed and is empty.
        """
        with self._changed:
            self._changed.wait_for(lambda: self._frames or self._closed, timeout_s)
            if self._frames:
                return self._frames.popleft()
            if self._closed:
                raise EndOfStream
            return None

    def close(self) -> None:
        """Announce that no more frames follow."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
