"""Write frames from a separate process, without ever dropping one silently.

`Recorder.write()` copies a frame into a ring of shared-memory slots and returns;
the recorder process writes the slots to disk in order (SRS-REC-001). A slow disk
fills the ring: from the high-water mark an alarm is logged, and a full ring
raises `RecordingOverrunError` instead of discarding a frame (SRS-REC-002).
"""

import ctypes
import logging
import multiprocessing
import pickle
import signal
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Self

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.recording.raw_frames import CHUNK_BYTES, FrameMeta, RawFrameWriter

logger = logging.getLogger(__name__)

BUFFER_BYTES = 256 * 1024 * 1024
HIGH_WATER = 0.5
_META_BYTES = 1024
_POLL_S = 0.2


class RecorderError(Exception):
    """The recorder process failed, so later frames can't be stored."""


class RecordingOverrunError(RecorderError):
    """The disk fell so far behind that the buffer is full."""


@dataclass(frozen=True)
class RecorderResult:
    """What the recorder wrote.

    Attributes:
        frames: Number of frames on disk.
        checksums: SHA-256 of every file by name, including the index.
        buffer_frames: Number of frames the buffer holds.
        max_depth: Most frames that waited in the buffer at once.
        overrun_alarms: Times the buffer rose above the high-water mark.
        error: Why the recorder stopped early, or `None`.
    """

    frames: int
    checksums: dict[str, str]
    buffer_frames: int
    max_depth: int
    overrun_alarms: int
    error: str | None = None


class Recorder:
    """Owns the recorder process and its buffer. Use it as a context manager.

    Args:
        directory: Existing, empty directory for the frames.
        session_id: Session name for the index.
        camera_id: Camera name for the index.
        frame_bytes: Size of one image in bytes; all frames must fit in it.
        buffer_bytes: Memory for frames waiting for the disk.
        chunk_bytes: Size of one raw file.
    """

    def __init__(
        self,
        directory: Path,
        session_id: str,
        camera_id: str,
        frame_bytes: int,
        *,
        buffer_bytes: int = BUFFER_BYTES,
        chunk_bytes: int = CHUNK_BYTES,
    ) -> None:
        self._camera_id = camera_id
        self._slot_bytes = _META_BYTES + frame_bytes
        self._slots = max(2, buffer_bytes // self._slot_bytes)
        self._high_water = max(1, round(self._slots * HIGH_WATER))
        # CUDA doesn't survive a fork, so always start a fresh interpreter.
        context = multiprocessing.get_context("spawn")
        ring = context.RawArray(ctypes.c_uint8, self._slots * self._slot_bytes)
        self._ring = np.frombuffer(ring, np.uint8)
        self._filled = context.Semaphore(0)
        self._stop = context.Event()
        ready = context.Event()
        self._written = context.Value(ctypes.c_uint64, 0)
        self._result, child_result = context.Pipe(duplex=False)
        self._submitted = 0
        self._max_depth = 0
        self._alarms = 0
        self._alarmed = False
        self._final: RecorderResult | None = None
        self._process = context.Process(
            target=_recorder_main,
            name=f"kinlab-recorder-{camera_id}",
            args=(
                (directory, session_id, camera_id, chunk_bytes),
                (ring, self._slots, self._slot_bytes),
                self._filled,
                self._stop,
                self._written,
                child_result,
                ready,
            ),
        )
        self._process.start()
        # Only the child may hold the sending end, so that its death shows as end of file.
        child_result.close()
        # Starting takes a second or so; a fast camera could fill the buffer meanwhile.
        while not ready.wait(_POLL_S):
            if not self._process.is_alive():
                raise RecorderError(f"{camera_id}: the recorder process could not start")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def pid(self) -> int | None:
        """Process ID of the recorder process."""
        return self._process.pid

    @property
    def depth(self) -> int:
        """Frames waiting to be written."""
        return self._submitted - int(self._written.value)

    def write(self, packet: FramePacket) -> None:
        """Queue a frame for the disk. Never waits.

        Raises:
            RecordingOverrunError: The buffer is full. The frame is not stored.
            RecorderError: The recorder process stopped.
        """
        if self._result.poll():
            result = self.close()
            raise RecorderError(result.error or "the recorder process stopped early")
        depth = self.depth
        if depth >= self._slots:
            raise RecordingOverrunError(
                f"{self._camera_id}: the disk is {depth} frames behind and the buffer is full; "
                f"frame_id {packet.frame_id} can't be stored"
            )
        slot = (self._submitted % self._slots) * self._slot_bytes
        meta = pickle.dumps(FrameMeta.of(packet))
        pixels = slot + _META_BYTES
        self._ring[slot : slot + len(meta)] = np.frombuffer(meta, np.uint8)
        self._ring[pixels : pixels + packet.image.size] = packet.image.ravel()
        self._submitted += 1
        self._filled.release()
        self._watch_depth(depth + 1)

    def close(self) -> RecorderResult:
        """Wait until every queued frame is on disk and return what was written.

        Safe to call twice. A process that died is reported in `RecorderResult.error`.
        """
        if self._final is not None:
            return self._final
        self._stop.set()
        frames, checksums, error = 0, {}, None
        try:
            frames, checksums, error = self._result.recv()
        except EOFError:
            error = "the recorder process died without finishing its files"
        self._process.join()
        self._result.close()
        if error is not None:
            logger.error("camera_id=%s recorder failed: %s", self._camera_id, error)
        self._final = RecorderResult(
            frames, checksums, self._slots, self._max_depth, self._alarms, error
        )
        return self._final

    def _watch_depth(self, depth: int) -> None:
        self._max_depth = max(self._max_depth, depth)
        if depth >= self._high_water and not self._alarmed:
            self._alarmed = True
            self._alarms += 1
            logger.warning(
                "camera_id=%s recording overrun: %d of %d buffered frames wait for the disk",
                self._camera_id,
                depth,
                self._slots,
            )
        elif depth < self._high_water // 2:
            self._alarmed = False


def _recorder_main(
    target: tuple[Path, str, str, int],
    buffer: tuple[Any, int, int],
    filled: Any,
    stop: Any,
    written: Any,
    result: Connection,
    ready: Any,
) -> None:
    """Write frames until told to stop, or until the main process is gone."""
    # Ctrl+C reaches the whole process group; the main process decides when to stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = multiprocessing.parent_process()
    assert parent is not None
    writer = RawFrameWriter(*target)
    ring, slots, slot_bytes = buffer
    view = memoryview(ring).cast("B")
    error = None
    ready.set()
    try:
        while True:
            if not filled.acquire(timeout=_POLL_S):
                if not stop.is_set() and parent.is_alive():
                    continue
                # Frames queued just before the stop are still waiting.
                if not filled.acquire(block=False):
                    break
            slot = (written.value % slots) * slot_bytes
            meta: FrameMeta = pickle.loads(view[slot : slot + _META_BYTES])
            pixels = slot + _META_BYTES
            writer.write(meta, view[pixels : pixels + int(np.prod(meta.shape))])
            written.value += 1
    except OSError as failure:
        error = f"cannot write frames: {failure}"
    checksums = writer.close()
    if parent.is_alive():
        result.send((writer.frames, checksums, error))
