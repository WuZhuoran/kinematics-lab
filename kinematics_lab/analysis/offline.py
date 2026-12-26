"""Offline analysis: every frame of a source through pose, subject selection and angles.

Offline mode never discards frames (SRS-POSE-006). An inference error marks the
frame `pose_failed`, is logged and counted, and the run continues.
"""

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass

from kinematics_lab.capture.base import CameraSource, FramePacket, iter_frames
from kinematics_lab.geometry.angles import DEFAULT_MIN_SCORE, AngleValue, compute_angles
from kinematics_lab.pose.base import PersonPose, PoseEstimator, PoseFrame
from kinematics_lab.tracking.subject_selector import SubjectSelector

logger = logging.getLogger(__name__)


@dataclass
class AnalyzedFrame:
    """Results for one frame, joined by the frame's identity.

    Attributes:
        session_id: From the frame.
        camera_id: From the frame.
        frame_id: From the frame.
        timestamp_ns: From the frame.
        pose: All detections, or `None` if inference failed.
        subject: The main subject, or `None` if nobody was detected.
        angles: The subject's angles; empty without a subject.
    """

    session_id: str
    camera_id: str
    frame_id: int
    timestamp_ns: int
    pose: PoseFrame | None
    subject: PersonPose | None
    angles: list[AngleValue]

    @property
    def pose_failed(self) -> bool:
        """Whether inference raised an error on this frame."""
        return self.pose is None


@dataclass
class OfflineRunStats:
    """Counters for one analysis run (SRS-NFR-003)."""

    frames: int = 0
    pose_failed: int = 0
    no_subject: int = 0
    inference_ms_total: float = 0.0
    wall_s: float = 0.0

    @property
    def throughput_fps(self) -> float:
        """Frames processed per second of wall time."""
        return self.frames / self.wall_s if self.wall_s > 0 else 0.0


def analyze_frame(
    frame: FramePacket,
    estimator: PoseEstimator,
    selector: SubjectSelector,
    stats: OfflineRunStats,
    min_score: float,
) -> AnalyzedFrame:
    """Run one frame through pose, subject selection and angles, and count it in `stats`."""
    stats.frames += 1
    try:
        pose: PoseFrame | None = estimator.infer(frame)
    except Exception:
        logger.exception("camera_id=%s frame_id=%d: pose_failed", frame.camera_id, frame.frame_id)
        stats.pose_failed += 1
        pose = None
    subject = None
    angles: list[AngleValue] = []
    if pose is not None:
        stats.inference_ms_total += pose.inference_ms
        subject = selector.select(pose)
        if subject is None:
            stats.no_subject += 1
        else:
            angles = compute_angles(subject, min_score)
    return AnalyzedFrame(
        session_id=frame.session_id,
        camera_id=frame.camera_id,
        frame_id=frame.frame_id,
        timestamp_ns=frame.timestamp_ns,
        pose=pose,
        subject=subject,
        angles=angles,
    )


def analyze_offline(
    source: CameraSource,
    estimator: PoseEstimator,
    selector: SubjectSelector,
    stats: OfflineRunStats,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
) -> Iterator[AnalyzedFrame]:
    """Yield one `AnalyzedFrame` per frame of an open source, in frame order.

    Args:
        source: An open, finite source such as `VideoFileSource`.
        estimator: Pose backend.
        selector: Chooses the main subject; owns tracking state for this run.
        stats: Updated as frames are processed.
        min_score: Keypoint confidence threshold for angles.
    """
    start = time.perf_counter()
    for frame in iter_frames(source):
        analyzed = analyze_frame(frame, estimator, selector, stats, min_score)
        stats.wall_s = time.perf_counter() - start
        yield analyzed
