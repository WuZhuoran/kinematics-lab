"""Check that the whole body, including a raised foot, stays in the picture (SRS-CAP-011)."""

from collections.abc import Mapping
from dataclasses import dataclass

from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import FrameKey, PersonPose, PoseFrame

DEFAULT_MARGIN = 0.05


@dataclass(frozen=True)
class FramingReport:
    """Where the subject came too close to the image border.

    Attributes:
        frames: Frames with a subject.
        near_edge: Frame IDs by keypoint, where a keypoint lies within the margin or outside.
        cut_off: Frame IDs by keypoint, where the subject's box reaches the margin and the
            keypoint was not found, so it may be outside the picture.
    """

    frames: int
    near_edge: dict[str, list[int]]
    cut_off: dict[str, list[int]]

    @property
    def affected_frame_ids(self) -> list[int]:
        """Frames with any framing problem, in order."""
        groups = (*self.near_edge.values(), *self.cut_off.values())
        return sorted({frame_id for ids in groups for frame_id in ids})


def check_framing(
    poses: Mapping[FrameKey, tuple[PoseFrame, int | None]],
    image_size: tuple[int, int],
    *,
    margin: float = DEFAULT_MARGIN,
    min_score: float = 0.3,
) -> FramingReport:
    """Find frames in which the subject touches the border region of the image.

    Args:
        poses: Stored poses with the subject's `person_id`, as from `read_pose2d`.
        image_size: (width, height) in pixels.
        margin: Width of the border region as a share of the shorter image side.
        min_score: Keypoints below this confidence count as not found.
    """
    width, height = image_size
    border = margin * min(width, height)
    frames = 0
    near_edge: dict[str, list[int]] = {}
    cut_off: dict[str, list[int]] = {}
    for key, (pose, subject_id) in sorted(poses.items(), key=lambda item: item[0][2]):
        subject = next((p for p in pose.persons if p.person_id == subject_id), None)
        if subject is None:
            continue
        frames += 1
        box_at_edge = _box_reaches_border(subject, width, height, border)
        names = SKELETONS[subject.skeleton].keypoints
        for name, (x, y), score in zip(names, subject.keypoints_px, subject.scores, strict=True):
            if score < min_score:
                if box_at_edge:
                    cut_off.setdefault(name, []).append(key[2])
            elif not (border <= x <= width - border and border <= y <= height - border):
                near_edge.setdefault(name, []).append(key[2])
    return FramingReport(frames, near_edge, cut_off)


def _box_reaches_border(person: PersonPose, width: int, height: int, border: float) -> bool:
    x1, y1, x2, y2 = person.bbox_xyxy
    return x1 < border or y1 < border or x2 > width - border or y2 > height - border
