import threading

import pytest

from kinematics_lab.capture.base import CameraSettings, EndOfStream, iter_frames, opened
from kinematics_lab.recording.live_queue import LiveQueue
from tests.support.fakes import FakeCameraSource


def make_packets(count: int):
    source = FakeCameraSource(range(count))
    with opened(source, CameraSettings()):
        return list(iter_frames(source))


def test_a_full_queue_discards_the_oldest_frames_and_records_their_ids():
    queue = LiveQueue(size=2)

    for packet in make_packets(5):
        queue.put(packet)

    assert queue.discarded_frame_ids == [0, 1, 2]
    assert [queue.get(0).frame_id, queue.get(0).frame_id] == [3, 4]


def test_an_empty_queue_times_out_and_a_closed_one_ends_after_its_last_frame():
    queue = LiveQueue()
    assert queue.get(0) is None

    queue.put(make_packets(1)[0])
    queue.close()

    assert queue.get(0).frame_id == 0
    with pytest.raises(EndOfStream):
        queue.get(0)


def test_closing_wakes_a_waiting_reader():
    queue = LiveQueue()
    ended = threading.Event()

    def read() -> None:
        with pytest.raises(EndOfStream):
            queue.get(timeout_s=30)
        ended.set()

    thread = threading.Thread(target=read)
    thread.start()
    queue.close()

    assert ended.wait(timeout=5)
    thread.join()
