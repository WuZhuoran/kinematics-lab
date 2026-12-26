"""Named skeletons: keypoint order and the bones drawn between keypoints.

Backends emit keypoints in their model's order. Each order is published here as
a named skeleton, so downstream code looks keypoints up by name and never by a
model-specific index.
"""

from dataclasses import dataclass
from functools import cached_property

type SkeletonName = str


@dataclass(frozen=True)
class Skeleton:
    """Keypoint order and bones of one named skeleton.

    Attributes:
        name: Registry name, for example `coco17` or `halpe26`.
        keypoints: Keypoint names in model output order.
        bones: Pairs of keypoint names to connect when drawing.
    """

    name: SkeletonName
    keypoints: tuple[str, ...]
    bones: tuple[tuple[str, str], ...]

    @cached_property
    def _index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.keypoints)}

    def index(self, keypoint: str) -> int:
        """Return the position of `keypoint` in model output order.

        Raises:
            KeyError: The skeleton has no such keypoint.
        """
        return self._index[keypoint]

    def has(self, keypoint: str) -> bool:
        """Whether the skeleton includes `keypoint`."""
        return keypoint in self._index

    def bone_indices(self) -> list[tuple[int, int]]:
        """Return the bones as pairs of keypoint indices."""
        return [(self.index(a), self.index(b)) for a, b in self.bones]


_COCO17_KEYPOINTS = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

_BODY_BONES = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
)

COCO17 = Skeleton("coco17", _COCO17_KEYPOINTS, _BODY_BONES)
"""COCO 17 body keypoints, without feet (Ultralytics YOLO-pose order)."""

HALPE26 = Skeleton(
    "halpe26",
    (
        *_COCO17_KEYPOINTS,
        "head",
        "neck",
        "hip",
        "left_big_toe",
        "right_big_toe",
        "left_small_toe",
        "right_small_toe",
        "left_heel",
        "right_heel",
    ),
    (
        *_BODY_BONES,
        ("left_ankle", "left_big_toe"),
        ("left_ankle", "left_small_toe"),
        ("left_ankle", "left_heel"),
        ("right_ankle", "right_big_toe"),
        ("right_ankle", "right_small_toe"),
        ("right_ankle", "right_heel"),
    ),
)
"""Halpe 26 keypoints: COCO 17 plus head, neck, pelvis and three points per foot."""


def _hand(side: str) -> tuple[str, ...]:
    return tuple(
        f"{side}_{finger}_{part}"
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for part in ("tip", "first_joint", "second_joint", "third_joint")
    )


MHR70 = Skeleton(
    "mhr70",
    (
        *(name for name in _COCO17_KEYPOINTS if "wrist" not in name),
        "left_big_toe",
        "left_small_toe",
        "left_heel",
        "right_big_toe",
        "right_small_toe",
        "right_heel",
        *_hand("right"),
        "right_wrist",
        *_hand("left"),
        "left_wrist",
        "left_olecranon",
        "right_olecranon",
        "left_cubital_fossa",
        "right_cubital_fossa",
        "left_acromion",
        "right_acromion",
        "neck",
    ),
    HALPE26.bones,
)
"""70 keypoints of Meta's MHR body model, as InstantHMR returns them in 3D."""

SKELETONS: dict[SkeletonName, Skeleton] = {s.name: s for s in (COCO17, HALPE26, MHR70)}
