"""Show an attempt next to its reference at the same point of the kick (SRS-VIEW-005, 006).

Every frame and skeleton is looked up by `frame_id`. Joints outside the tolerance of the
scoring profile are circled, and a timeline shows where in the kick that happens.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from kinematics_lab.analysis.comparison import CURVE_POINTS, JOINTS, Track
from kinematics_lab.analysis.hints import Hint
from kinematics_lab.analysis.repetitions import Repetition
from kinematics_lab.analysis.scoring import AlignedRepetitions, RepetitionScore, ScoringProfile
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import FrameKey, PersonPose, PoseFrame
from kinematics_lab.viewer.frames import Frames
from kinematics_lab.viewer.overlay import draw_person
from kinematics_lab.viewer.player import FrameMismatchError

PLAYBACK_FPS = 25.0
"""One kick is always 101 steps, so a 1-second kick plays in about 4 seconds."""

GHOST = (255, 80, 220)
OUTSIDE = (60, 60, 230)
_WITHIN = (80, 160, 80)
_INVALID = (90, 90, 90)
_TEXT = (230, 230, 230)
_IMAGE_HEIGHT = 480
_MIN_WIDTH = 900
_LABEL_WIDTH = 60
_ROW_HEIGHT = 18


@dataclass(frozen=True)
class ShownRepetition:
    """One repetition with everything needed to draw it.

    Attributes:
        frames: Images of the session.
        poses: Poses and the subject's `person_id`, by frame identity.
        track: Angles and leg lengths of the session.
        repetition: The repetition to show.
    """

    frames: Frames
    poses: dict[FrameKey, tuple[PoseFrame, int | None]]
    track: Track
    repetition: Repetition

    def leg_px(self) -> float:
        """Median leg length during the repetition, in image pixels."""
        key = self.repetition.key_frames
        inside = (self.track.frame_ids >= key.start) & (self.track.frame_ids <= key.end)
        return float(np.nanmedian(self.track.leg_px[self.repetition.side][inside]))


class DifferenceView:
    """Draws both repetitions at any of the `CURVE_POINTS` aligned steps.

    Args:
        reference: The right movement.
        attempt: The kick to improve.
        score: Its score; it must not have a `reason`.
        hints: Hints to list below the images.
        profile: Profile whose joint-angle tolerance decides what is highlighted.
        min_score: Minimum keypoint confidence to draw.
        mirrored: Whether left and right were swapped, so the ghost is flipped too.
    """

    def __init__(
        self,
        reference: ShownRepetition,
        attempt: ShownRepetition,
        score: RepetitionScore,
        hints: Sequence[Hint],
        profile: ScoringProfile,
        *,
        min_score: float,
        mirrored: bool = False,
    ) -> None:
        self._shown = (reference, attempt)
        self._score = score
        self._hints = hints
        self._min_score = min_score
        self._mirrored = mirrored
        self._ghost_scale = attempt.leg_px() / reference.leg_px()
        self._aligned = AlignedRepetitions(
            reference.track, reference.repetition, attempt.track, attempt.repetition
        )
        tolerance = profile.rules["joint_angle_path"].tolerance
        self.outside: dict[str, np.ndarray] = {}
        self._invalid: dict[str, np.ndarray] = {}
        for joint in JOINTS:
            expected, seen = self._aligned.joint_angles(joint)
            self._invalid[joint] = ~np.isfinite(seen - expected)
            self.outside[joint] = ~self._invalid[joint] & (np.abs(seen - expected) > tolerance)
        self._images: list[tuple[int, np.ndarray] | None] = [None, None]
        self._subjects = [
            {
                key[2]: person
                for key, (pose, subject) in shown.poses.items()
                for person in pose.persons
                if person.person_id == subject
            }
            for shown in self._shown
        ]

    def frame_id(self, session: int, step: int) -> int:
        """Frame shown at a step for the reference (0) or the attempt (1)."""
        track = self._shown[session].track
        nearest = np.argmin(np.abs(track.t_s - self._aligned.times[session][step]))
        return int(track.frame_ids[nearest])

    def step_of(self, attempt_frame: int) -> int:
        """Step that is closest to a frame of the attempt."""
        time_s = self._shown[1].track.time_of(attempt_frame)
        return int(np.argmin(np.abs(self._aligned.times[1] - time_s)))

    def jump_target(self, step: int, *, forward: bool) -> int:
        """The next or previous step where a hint points or a joint leaves the tolerance."""
        targets = {self.step_of(frame) for hint in self._hints for frame in hint.attempt_frames}
        for outside in self.outside.values():
            started = outside & ~np.concatenate([[False], outside[:-1]])
            targets |= set(np.flatnonzero(started).tolist())
        if forward:
            return min((t for t in targets if t > step), default=step)
        return max((t for t in targets if t < step), default=step)

    def render(self, step: int, *, ghost: bool = False) -> np.ndarray:
        """Return the picture for one step.

        Args:
            step: From 0 (start) to `CURVE_POINTS - 1` (end).
            ghost: Also draw the reference skeleton over the attempt.
        """
        subjects = [self._subjects[session].get(self.frame_id(session, step)) for session in (0, 1)]
        panels = []
        for session, title in ((0, "reference"), (1, "your kick")):
            image, subject = self._image(session, step).copy(), subjects[session]
            if subject is not None:
                draw_person(image, subject, self._min_score)
            if session == 1 and subject is not None:
                if ghost and subjects[0] is not None:
                    self._draw_ghost(image, subjects[0], subject)
                self._mark_joints(image, subject, step)
            scale = _IMAGE_HEIGHT / image.shape[0]
            size = (round(image.shape[1] * scale), _IMAGE_HEIGHT)
            panel = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            panel[:30] = panel[:30] // 3  # keeps the title readable on bright images
            _text(panel, f"{title}, frame {self.frame_id(session, step)}", (8, 22))
            panels.append(panel)
        images = np.hstack(panels)
        width = max(images.shape[1], _MIN_WIDTH)
        padding = np.zeros((_IMAGE_HEIGHT, width - images.shape[1], 3), dtype=np.uint8)
        return np.vstack([np.hstack([images, padding]), self._footer(step, width)])

    def _image(self, session: int, step: int) -> np.ndarray:
        frame_id = self.frame_id(session, step)
        cached = self._images[session]
        if cached is None or cached[0] != frame_id:
            shown = self._shown[session]
            packet = shown.frames.read(shown.frames.index_of(frame_id))
            stored = shown.poses.get((packet.session_id, packet.camera_id, frame_id))
            if (
                packet.frame_id != frame_id
                or stored is None
                or stored[0].timestamp_ns != packet.timestamp_ns
            ):
                raise FrameMismatchError(
                    f"{packet.session_id}: the frame read for {frame_id} is {packet.frame_id} at "
                    f"{packet.timestamp_ns} ns, which is not the analysed frame"
                )
            cached = (frame_id, packet.bgr())
            self._images[session] = cached
        return cached[1]

    def _draw_ghost(self, image: np.ndarray, reference: PersonPose, attempt: PersonPose) -> None:
        centres = [_mid_hip(person, self._min_score) for person in (reference, attempt)]
        if centres[0] is None or centres[1] is None:
            return
        scale = np.array([-1.0 if self._mirrored else 1.0, 1.0]) * self._ghost_scale
        points = (reference.keypoints_px - centres[0]) * scale + centres[1]
        ghost = replace(reference, keypoints_px=points.astype(np.float32))
        draw_person(image, ghost, self._min_score, GHOST)

    def _mark_joints(self, image: np.ndarray, attempt: PersonPose, step: int) -> None:
        shown = self._shown[1]
        side = "left" if shown.repetition.side == "L" else "right"
        radius = max(6, round(shown.leg_px() * 0.12))
        for joint, outside in self.outside.items():
            index = SKELETONS[attempt.skeleton].index(f"{side}_{joint.split('_')[0]}")
            if outside[step] and attempt.scores[index] >= self._min_score:
                x, y = (round(float(v)) for v in attempt.keypoints_px[index])
                cv2.circle(image, (x, y), radius, OUTSIDE, 3, cv2.LINE_AA)

    def _footer(self, step: int, width: int) -> np.ndarray:
        hints_top = 2 * _ROW_HEIGHT + 34
        footer = np.full((hints_top + 24 * (len(self._hints) + 2), width, 3), 24, dtype=np.uint8)
        edges = np.linspace(_LABEL_WIDTH, width - 10, CURVE_POINTS + 1).round().astype(int)
        for row, joint in enumerate(JOINTS):
            top = 8 + row * _ROW_HEIGHT
            _text(footer, joint.split("_")[0], (8, top + 13))
            for i in range(CURVE_POINTS):
                colour = _WITHIN
                if self._invalid[joint][i]:
                    colour = _INVALID
                elif self.outside[joint][i]:
                    colour = OUTSIDE
                cv2.rectangle(
                    footer, (edges[i], top), (edges[i + 1], top + _ROW_HEIGHT - 4), colour, -1
                )
        key = self._shown[1].repetition.key_frames
        for name, frame in (("chamber", key.chamber), ("peak", key.peak)):
            _text(footer, name, (edges[self.step_of(frame)], 2 * _ROW_HEIGHT + 22))
        cv2.line(footer, (edges[step], 4), (edges[step], 2 * _ROW_HEIGHT + 8), _TEXT, 2)
        score = f"no score ({self._score.reason})"
        if self._score.score is not None:
            score = f"score {self._score.score:.0f} %"
        lines = [f"kick {self._score.repetition}: {score}. Experimental, 2D image plane"]
        lines += [
            f"{number}. {hint.text} (frame {'-'.join(map(str, hint.attempt_frames))})"
            for number, hint in enumerate(self._hints, start=1)
        ]
        if self._score.score is not None and not self._hints:
            lines.append("no hint: the key positions and the timing are within the tolerance")
        for i, line in enumerate(lines):
            _text(footer, line, (8, hints_top + 16 + 24 * i))
        return footer


def render_differences(view: DifferenceView, out: Path, *, ghost: bool) -> None:
    """Write every step of the comparison to `out` as MP4."""
    out.parent.mkdir(parents=True, exist_ok=True)
    first = view.render(0, ghost=ghost)
    writer = cv2.VideoWriter(
        str(out),
        cv2.VideoWriter.fourcc(*"mp4v"),
        PLAYBACK_FPS,
        (first.shape[1], first.shape[0]),
    )
    try:
        for step in range(CURVE_POINTS):
            writer.write(view.render(step, ghost=ghost))
    finally:
        writer.release()


def play_differences(view: DifferenceView, *, ghost: bool) -> None:
    """Open a window: space plays or pauses, `a`/`d` step, `g` toggles the ghost, `q` quits.

    `p` and `n` jump to the previous and next difference or hint.
    """
    delay_ms = round(1000 / PLAYBACK_FPS)
    step, playing = 0, False
    try:
        while True:
            cv2.imshow("kinlab differences", view.render(step, ghost=ghost))
            pressed = cv2.waitKey(delay_ms if playing else 0) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord(" "):
                playing = not playing
            elif pressed == ord("g"):
                ghost = not ghost
            elif pressed == ord("a"):
                step, playing = max(0, step - 1), False
            elif pressed in (ord("p"), ord("n")):
                step, playing = view.jump_target(step, forward=pressed == ord("n")), False
            elif pressed == ord("d") or playing:
                step = min(CURVE_POINTS - 1, step + 1)
    finally:
        cv2.destroyAllWindows()


def _mid_hip(person: PersonPose, min_score: float) -> np.ndarray | None:
    skeleton = SKELETONS[person.skeleton]
    hips = [skeleton.index("left_hip"), skeleton.index("right_hip")]
    if (person.scores[hips] < min_score).any():
        return None
    centre: np.ndarray = person.keypoints_px[hips].mean(axis=0)
    return centre


def _text(image: np.ndarray, text: str, origin: tuple[int, int]) -> None:
    # OpenCV's fonts have no degree sign.
    text = text.replace("°", " deg")
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, _TEXT, 1, cv2.LINE_AA)
