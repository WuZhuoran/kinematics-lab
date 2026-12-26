"""Offline analysis: every frame of a source through pose, subject selection and angles.

Offline mode never discards frames (SRS-POSE-006). An inference error marks the
frame `pose_failed`, is logged and counted, and the run continues.
"""

import logging
import time
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from kinematics_lab.capture.base import CameraSource, FramePacket, iter_frames
from kinematics_lab.geometry.angles import DEFAULT_MIN_SCORE, AngleValue, compute_angles
from kinematics_lab.geometry.angles_3d import compute_monocular_angles
from kinematics_lab.pose.base import PersonPose, PoseEstimator, PoseFrame
from kinematics_lab.pose.instanthmr_backend import MonocularPose
from kinematics_lab.tracking.subject_selector import SubjectSelector

logger = logging.getLogger(__name__)

INFERENCE_THREADS = 2
"""One for the person detector and one for the pose model of a top-down backend."""
MAX_FRAMES_AHEAD = 4
"""Decoded frames in memory: two in inference and two so that no thread waits."""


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
        angles: The subject's image-plane angles; empty without a subject.
        monocular: The subject's estimated 3D joints, if they were asked for.
        monocular_angles: Angles between the estimated 3D joints; empty without them.
    """

    session_id: str
    camera_id: str
    frame_id: int
    timestamp_ns: int
    pose: PoseFrame | None
    subject: PersonPose | None
    angles: list[AngleValue]
    monocular: MonocularPose | None = None
    monocular_angles: list[AngleValue] = field(default_factory=list)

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
    monocular_failed: int = 0
    monocular_ms_total: float = 0.0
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
    return _analyze(frame, lambda: estimator.infer(frame), selector, stats, min_score)


def _analyze(
    frame: FramePacket,
    pose_result: Callable[[], PoseFrame],
    selector: SubjectSelector,
    stats: OfflineRunStats,
    min_score: float,
) -> AnalyzedFrame:
    stats.frames += 1
    try:
        pose: PoseFrame | None = pose_result()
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
    estimate_3d: Callable[[FramePacket, PersonPose], MonocularPose] | None = None,
) -> Iterator[AnalyzedFrame]:
    """Yield one `AnalyzedFrame` per frame of an open source, in frame order.

    Decoding, person detection and pose estimation overlap, so they run on different
    frames at the same time. Subject selection and angles follow in frame order.

    Args:
        source: An open, finite source such as `VideoFileSource`.
        estimator: Pose backend.
        selector: Chooses the main subject; owns tracking state for this run.
        stats: Updated as frames are processed.
        min_score: Keypoint confidence threshold for angles.
        estimate_3d: Estimates the main subject's 3D joints, for example
            `InstantHmrBackend.estimate`. An error in it leaves the 2D results intact.
    """
    start = time.perf_counter()
    ahead: deque[tuple[FramePacket, Future[PoseFrame]]] = deque()

    def finish_oldest() -> AnalyzedFrame:
        frame, pose = ahead.popleft()
        analyzed = _analyze(frame, pose.result, selector, stats, min_score)
        if estimate_3d is not None and analyzed.subject is not None:
            _add_monocular(analyzed, frame, analyzed.subject, estimate_3d, stats)
        stats.wall_s = time.perf_counter() - start
        return analyzed

    with ThreadPoolExecutor(INFERENCE_THREADS, "kinlab-inference") as executor:
        for frame in iter_frames(source):
            ahead.append((frame, executor.submit(estimator.infer, frame)))
            if len(ahead) == MAX_FRAMES_AHEAD:
                yield finish_oldest()
        while ahead:
            yield finish_oldest()


def _add_monocular(
    analyzed: AnalyzedFrame,
    frame: FramePacket,
    subject: PersonPose,
    estimate_3d: Callable[[FramePacket, PersonPose], MonocularPose],
    stats: OfflineRunStats,
) -> None:
    try:
        monocular = estimate_3d(frame, subject)
    except Exception:
        logger.exception(
            "camera_id=%s frame_id=%d: 3D estimate failed", frame.camera_id, frame.frame_id
        )
        stats.monocular_failed += 1
        return
    stats.monocular_ms_total += monocular.inference_ms
    analyzed.monocular = monocular
    analyzed.monocular_angles = compute_monocular_angles(monocular.joints_m, monocular.skeleton)
