"""Record a Nicla Vision with live inference that falls behind halfway (TC-H-002, TC-H-003).

Needs the Jetson GPU, model weights in `/data/models`, a Nicla Vision on USB and a
local clip in `KINLAB_TEST_CLIP`. The camera delivers the timing and the frame
identities, but every image is replaced by a clip frame before it is stored, so
the test never records the people in the room. The session is deleted afterwards.

`KINLAB_SOAK_SECONDS` sets the duration (default 600).
"""

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CaptureStats,
    FramePacket,
    iter_frames,
    opened,
)
from kinematics_lab.capture.nicla_source import NiclaSource
from kinematics_lab.capture.session_source import RecordedSessionSource
from kinematics_lab.cli import default_nicla_port
from kinematics_lab.pose.loader import create_estimator
from kinematics_lab.recording.manifest import Movement
from kinematics_lab.recording.report import measure_performance
from kinematics_lab.recording.session import SessionPlan, record_session
from tests.support.sessions import write_register

DATA = Path("/data")
SLOW_INFERENCE_S = 0.2
WARM_UP_S = 60.0


class ClipImages:
    """A camera whose images are replaced by the frames of a clip, in a loop."""

    def __init__(self, camera: NiclaSource, clip: Path) -> None:
        self._camera = camera
        self._clip = clip
        self._images: list[np.ndarray] = []
        self.camera_id = camera.camera_id

    def open(self, settings: CameraSettings) -> CameraInfo:
        info = self._camera.open(settings)
        capture = cv2.VideoCapture(str(self._clip), cv2.CAP_FFMPEG)
        while len(self._images) < 300:
            ok, image = capture.read()
            assert ok, "the clip needs at least 300 frames"
            self._images.append(cv2.resize(image, (info.width, info.height)))
        capture.release()
        return info

    def read(self, timeout_s: float = 1.0) -> FramePacket | None:
        packet = self._camera.read(timeout_s)
        if packet is None:
            return None
        return replace(packet, image=self._images[packet.frame_id % len(self._images)])

    def close(self) -> None:
        self._camera.close()

    def stats(self) -> CaptureStats:
        return self._camera.stats()


@pytest.fixture
def root():
    path = DATA / "tmp-soak" / "live-session-test"
    path.mkdir(parents=True)
    yield path
    shutil.rmtree(path)


@pytest.mark.hardware
@pytest.mark.soak
def test_a_nicla_session_records_every_frame_while_inference_falls_behind(root):
    clip = os.environ.get("KINLAB_TEST_CLIP")
    port = default_nicla_port()
    if not clip or not port.exists():
        pytest.skip("needs KINLAB_TEST_CLIP and a Nicla Vision on USB")
    seconds = float(os.environ.get("KINLAB_SOAK_SECONDS", "600"))
    estimator = create_estimator(
        "rtmpose-m-halpe26-4d3e73dd",
        manifests_dir=Path("models"),
        weights_dir=DATA / "models",
        detector_key="yolox-tiny-humanart-6f3252f9",
        device="cuda:0",
        tensorrt=True,
    )
    estimator.warmup()
    write_register(root)
    source = ClipImages(NiclaSource(port, camera_id="nicla-01", session_id="soak"), Path(clip))
    plan = SessionPlan(root, "soak", "C-0007", Movement("test", "soak"), seconds)

    def delay_s(elapsed_s: float) -> float:
        return SLOW_INFERENCE_S if elapsed_s > seconds / 2 else 0.0

    with LiveAnalysis(estimator, extra_delay_s=delay_s) as live:
        session = record_session(source, CameraSettings(), plan, on_frame=live.submit)

    report = measure_performance(session, live)
    half_ns = live.frames[0].timestamp_ns + round(seconds / 2 * 1e9)
    normal = [
        ms for ms, f in zip(live.latencies_ms, live.frames, strict=True) if f.timestamp_ns < half_ns
    ]
    normal_fps = (len(normal) - 1) / (seconds / 2)
    p50, p95 = np.percentile(normal, [50, 95])
    health = [json.loads(line) for line in (session.directory / "logs/health.jsonl").open()]
    start_ns = health[0]["timestamp_ns"]
    settled = [
        h for h in health if h["timestamp_ns"] - start_ns > min(WARM_UP_S, seconds / 4) * 1e9
    ]
    first_mb, last_mb = (
        np.mean([h["process_rss_mb"] for h in part]) for part in (settled[:10], settled[-10:])
    )
    growth = 100 * (last_mb - first_mb) / first_mb
    print(f"\n{replace(report, discarded_frame_ids=None)}")
    print(f"first half: {normal_fps:.1f} fps, latency p50 {p50:.1f} ms, p95 {p95:.1f} ms")
    print(f"process memory {first_mb:.0f} -> {last_mb:.0f} MB ({growth:+.1f} %)")
    print(
        f"peak tj {max(h['temperatures_c']['tj'] for h in health)} C, throttled "
        f"{sum(bool(h['throttled']) for h in health)} of {len(health)} samples, "
        f"mean GPU {np.mean([h['gpu_percent'] for h in health]):.0f} %, "
        f"power mode {health[0]['power_mode']}"
    )

    assert session.manifest.status == "complete"
    assert report.frames_recorded == source.stats().frames
    analysed = [frame.frame_id for frame in live.frames]
    replay = RecordedSessionSource(session.directory)
    by_id = {frame.frame_id: frame for frame in live.frames[:: max(1, len(live.frames) // 200)]}
    recorded_ids = []
    worst_px = 0.0
    with opened(replay, CameraSettings()):
        for packet in iter_frames(replay):
            recorded_ids.append(packet.frame_id)
            if (expected := by_id.get(packet.frame_id)) is None or expected.subject is None:
                continue
            assert packet.timestamp_ns == expected.timestamp_ns
            again = estimator.infer(packet).persons[expected.subject.person_id]
            shift = np.abs(again.keypoints_px - expected.subject.keypoints_px).max()
            worst_px = max(worst_px, float(shift))
    print(f"{len(by_id)} live poses recomputed from the recording: largest shift {worst_px} px")
    assert sorted(analysed + live.discarded_frame_ids) == recorded_ids
    assert live.discarded_frame_ids, "inference never fell behind"
    assert worst_px <= 0.1
