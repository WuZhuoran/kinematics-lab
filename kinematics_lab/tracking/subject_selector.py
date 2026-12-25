"""Choose the main subject when a frame shows more than one person (SRS-POSE-009)."""

import logging

from kinematics_lab.pose.base import PersonPose, PoseFrame

logger = logging.getLogger(__name__)

type Box = tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SubjectSelector:
    """Follows one person through a session.

    The subject is the person whose box overlaps the previous subject's box the
    most, if that overlap reaches `min_iou`. Otherwise it is the person with the
    largest box, weighted towards the image centre. Every change of subject is
    logged with the frame ID.

    Args:
        image_size: (width, height) of the frames in pixels.
        min_iou: Overlap needed to treat a box as the same person as before.
    """

    def __init__(self, image_size: tuple[int, int], min_iou: float = 0.3) -> None:
        self._width, self._height = image_size
        self._min_iou = min_iou
        self._previous: Box | None = None

    def select(self, pose: PoseFrame) -> PersonPose | None:
        """Return the main subject in `pose`, or `None` if nobody was detected."""
        if not pose.persons:
            if self._previous is not None:
                logger.info("camera_id=%s frame_id=%d: subject lost", pose.camera_id, pose.frame_id)
            self._previous = None
            return None
        if self._previous is not None:
            previous = self._previous
            overlap, tracked = max(
                ((iou(previous, p.bbox_xyxy), p) for p in pose.persons), key=lambda t: t[0]
            )
            if overlap >= self._min_iou:
                self._previous = tracked.bbox_xyxy
                return tracked
        subject = max(pose.persons, key=self._prominence)
        logger.info(
            "camera_id=%s frame_id=%d: selected person %d of %d by size and centrality",
            pose.camera_id,
            pose.frame_id,
            subject.person_id,
            len(pose.persons),
        )
        self._previous = subject.bbox_xyxy
        return subject

    def _prominence(self, person: PersonPose) -> float:
        x1, y1, x2, y2 = person.bbox_xyxy
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        dx = ((x1 + x2) / 2 - self._width / 2) / self._width
        dy = ((y1 + y2) / 2 - self._height / 2) / self._height
        return area * (1.0 - min(1.0, (dx * dx + dy * dy) ** 0.5))
