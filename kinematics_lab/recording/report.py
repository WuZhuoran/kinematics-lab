"""Performance report of a recorded session (SRS-MON-002)."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.monitoring.performance import Percentiles, PerformanceReport, rate_fps
from kinematics_lab.recording.raw_frames import RawFrameReader
from kinematics_lab.recording.session import RecordedSession
from kinematics_lab.storage import session_layout


def measure_performance(session: RecordedSession, live: LiveAnalysis | None) -> PerformanceReport:
    """Summarise the capture, recording and live analysis of a finished session."""
    camera = session.manifest.cameras[0]
    raw = session_layout.raw_dir(session.directory, camera.camera_id)
    timestamps = RawFrameReader(raw).timestamps_ns if session.recorder.frames else []
    capture = PerformanceReport(
        capture_fps=rate_fps(timestamps),
        frame_interval_ms=Percentiles.of((np.diff(timestamps) / 1e6).tolist()),
        frames_recorded=session.recorder.frames,
        frames_dropped=camera.dropped_frames,
        recorder_max_depth=session.recorder.max_depth,
        recorder_buffer_frames=session.recorder.buffer_frames,
        recorder_overrun_alarms=session.recorder.overrun_alarms,
    )
    if live is None:
        return capture
    return replace(
        capture,
        inference_fps=rate_fps(live.finished_ns),
        latency_ms=Percentiles.of(live.latencies_ms),
        frames_inferred=live.stats.frames,
        frames_discarded=len(live.discarded_frame_ids),
        discarded_frame_ids=tuple(live.discarded_frame_ids),
        pose_failed=live.stats.pose_failed,
    )


def save_performance(report: PerformanceReport, path: Path) -> None:
    """Write the report as JSON."""
    path.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
