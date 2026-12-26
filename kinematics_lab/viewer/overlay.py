"""Draw skeletons and frame identity on images."""

import cv2
import numpy as np

from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose, PoseFrame

_CONFIDENT = (80, 220, 80)
_UNSURE = (60, 60, 230)
_BOX = (200, 200, 200)
_TEXT = (255, 255, 255)


def draw_person(
    image: np.ndarray,
    person: PersonPose,
    min_score: float,
    colour: tuple[int, int, int] | None = None,
) -> None:
    """Draw one person's bones and keypoints in place.

    Keypoints below `min_score` are not drawn, and neither are bones that touch them.

    Args:
        image: (H, W, 3) uint8 BGR image, modified in place.
        person: Pose to draw, in the image's pixel coordinates.
        min_score: Minimum keypoint confidence to draw.
        colour: BGR colour of the whole skeleton; by default it shows the confidence.
    """
    skeleton = SKELETONS[person.skeleton]
    points = np.round(person.keypoints_px).astype(np.int32)
    visible = person.scores >= min_score
    for a, b in skeleton.bone_indices():
        if visible[a] and visible[b]:
            cv2.line(
                image, tuple(points[a]), tuple(points[b]), colour or _CONFIDENT, 2, cv2.LINE_AA
            )
    for i in np.flatnonzero(visible):
        point_colour = colour or (_CONFIDENT if person.scores[i] >= 0.5 else _UNSURE)
        cv2.circle(image, tuple(points[i]), 3, point_colour, -1, cv2.LINE_AA)


def draw_pose_frame(
    image: np.ndarray, pose: PoseFrame, min_score: float, selected: int | None = None
) -> np.ndarray:
    """Return a copy of `image` with every person and the frame's identity drawn on it.

    Args:
        image: (H, W, 3) uint8 BGR image of the frame `pose` was computed from.
        pose: Pose result for this frame.
        min_score: Minimum keypoint confidence to draw.
        selected: `person_id` of the main subject, drawn with a box; others without.
    """
    canvas = image.copy()
    for person in pose.persons:
        draw_person(canvas, person, min_score)
        if person.person_id == selected:
            x1, y1, x2, y2 = (round(v) for v in person.bbox_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), _BOX, 1)
    label = f"frame {pose.frame_id}  t={pose.timestamp_ns / 1e9:.3f}s  2D image plane"
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _TEXT, 1, cv2.LINE_AA)
    return canvas
