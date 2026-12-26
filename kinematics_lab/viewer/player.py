"""Replay a video or session with its stored results, frame by frame (SRS-VIEW-001..003).

Poses and angles are looked up by the displayed frame's identity, never by
position, and the stored timestamp must match the decoded frame's timestamp.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from kinematics_lab.analysis.repetitions import KEY_FRAME_NAMES, Repetition
from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.angles import ANGLE_NAMES, AngleValue
from kinematics_lab.pose.base import FrameKey, PoseFrame
from kinematics_lab.storage.pose_store import read_angles, read_pose2d
from kinematics_lab.viewer.frames import Frames
from kinematics_lab.viewer.overlay import draw_pose_frame

logger = logging.getLogger(__name__)

PANEL_WIDTH = 420
WINDOW_S = 4.0
_COLOURS = {
    "hip_flexion_L": (255, 170, 60),
    "hip_flexion_R": (60, 170, 255),
    "knee_flexion_L": (230, 90, 200),
    "knee_flexion_R": (90, 220, 120),
}


class FrameMismatchError(Exception):
    """A stored record's timestamp does not match the frame it is keyed to."""


@dataclass
class SessionData:
    """Stored results of one camera of one session, keyed by frame identity."""

    poses: dict[FrameKey, tuple[PoseFrame, int | None]]
    angles: dict[FrameKey, list[AngleValue]]
    smoothed: dict[FrameKey, list[AngleValue]]
    series_t_s: np.ndarray
    series: dict[str, np.ndarray]
    repetitions: Sequence[Repetition] = field(default_factory=tuple)
    monocular_angles: dict[FrameKey, list[AngleValue]] = field(default_factory=dict)

    @classmethod
    def load(cls, poses_path: Path, angles_path: Path) -> Self:
        """Read a pose2d and an angles Parquet file written by `kinlab analyze`."""
        poses = read_pose2d(poses_path)
        angles = read_angles(angles_path, smoothed=False)
        smoothed = read_angles(angles_path, smoothed=True)
        return cls.from_records(poses, angles, smoothed)

    @classmethod
    def from_records(
        cls,
        poses: dict[FrameKey, tuple[PoseFrame, int | None]],
        angles: dict[FrameKey, list[AngleValue]],
        smoothed: dict[FrameKey, list[AngleValue]],
    ) -> Self:
        """Build the view from records, and the smoothed angle curves for plotting.

        A frame ID missing from the angles (no subject or `pose_failed`) breaks the
        curves with a NaN point, so the plot never bridges a gap.
        """
        keys = sorted((k for k in smoothed if k in poses), key=lambda k: k[2])
        times: list[float] = []
        series_values: dict[str, list[float]] = {name: [] for name in ANGLE_NAMES}
        previous_id: int | None = None
        for key in keys:
            t = poses[key][0].timestamp_ns / 1e9
            if previous_id is not None and key[2] != previous_id + 1:
                times.append(t)
                for values in series_values.values():
                    values.append(np.nan)
            by_name = {a.name: a.value_deg for a in smoothed[key]}
            times.append(t)
            for name, values in series_values.items():
                value = by_name.get(name)
                values.append(np.nan if value is None else value)
            previous_id = key[2]
        series = {name: np.array(v, dtype=np.float64) for name, v in series_values.items()}
        return cls(poses, angles, smoothed, np.array(times, dtype=np.float64), series)


def identity(data: SessionData) -> tuple[str, str]:
    """Session and camera that the stored results belong to."""
    identities = {(k[0], k[1]) for k in data.poses}
    if len(identities) != 1:
        raise ValueError(f"expected one session and camera in the data, got {sorted(identities)}")
    return identities.pop()


def render_frame(
    image: np.ndarray, key: FrameKey, timestamp_ns: int, data: SessionData, min_score: float
) -> np.ndarray:
    """Return the frame with its skeleton, and an angle panel to its right.

    Raises:
        FrameMismatchError: The pose stored for `key` has a different timestamp.
    """
    stored = data.poses.get(key)
    if stored is not None and stored[0].timestamp_ns != timestamp_ns:
        raise FrameMismatchError(
            f"frame {key}: stored timestamp {stored[0].timestamp_ns} ns, "
            f"decoded frame has {timestamp_ns} ns"
        )
    if stored is None:
        empty = PoseFrame(key[0], key[1], key[2], timestamp_ns, [], "none", 0.0)
        canvas = draw_pose_frame(image, empty, min_score)
    else:
        canvas = draw_pose_frame(image, stored[0], min_score, selected=stored[1])
    panel = _angle_panel(image.shape[0], data, key, timestamp_ns / 1e9)
    return np.hstack([canvas, panel])


def render_video(frames: Frames, data: SessionData, out: Path, min_score: float) -> int:
    """Write the annotated replay of `frames` to `out` as MP4; return the frame count."""
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
    try:
        for index in range(len(frames)):
            try:
                packet = frames.read(index)
            except EOFError:
                break  # some video headers announce more frames than the file has
            canvas = render_packet(packet, data, min_score)
            if writer is None:
                size = (canvas.shape[1], canvas.shape[0])
                writer = cv2.VideoWriter(
                    str(out), cv2.VideoWriter.fourcc(*"mp4v"), frames.fps, size
                )
            writer.write(canvas)
            count += 1
    finally:
        if writer is not None:
            writer.release()
    return count


def play(frames: Frames, data: SessionData, min_score: float) -> None:
    """Open a window: space plays or pauses, `a`/`d` step one frame, `q` quits.

    `p` and `n` jump to the previous and next start, chamber, peak or end of a repetition.
    """
    delay_ms = max(1, round(1000 / frames.fps))
    index, playing = 0, False
    try:
        while True:
            try:
                packet = frames.read(index)
            except EOFError:
                break
            cv2.imshow("kinlab view", render_packet(packet, data, min_score))
            pressed = cv2.waitKey(delay_ms if playing else 0) & 0xFF
            if pressed == ord("q"):
                break
            if pressed == ord(" "):
                playing = not playing
            elif pressed == ord("a"):
                index, playing = max(0, index - 1), False
            elif pressed in (ord("p"), ord("n")):
                forward = pressed == ord("n")
                target = jump_target(data.repetitions, packet.frame_id, forward=forward)
                index, playing = frames.index_of(target), False
            elif pressed == ord("d") or playing:
                index = min(len(frames) - 1, index + 1)
    finally:
        cv2.destroyAllWindows()


def render_packet(packet: FramePacket, data: SessionData, min_score: float) -> np.ndarray:
    """Return `render_frame` for a frame, looked up by the identity it carries."""
    key = (packet.session_id, packet.camera_id, packet.frame_id)
    return render_frame(packet.image, key, packet.timestamp_ns, data, min_score)


def jump_target(repetitions: Sequence[Repetition], frame_id: int, *, forward: bool) -> int:
    """The nearest key frame after or before `frame_id`, or `frame_id` if there is none."""
    key_frames = {getattr(r.key_frames, name) for r in repetitions for name in KEY_FRAME_NAMES}
    if forward:
        return min((f for f in key_frames if f > frame_id), default=frame_id)
    return max((f for f in key_frames if f < frame_id), default=frame_id)


def repetition_label(repetitions: Sequence[Repetition], frame_id: int) -> str:
    """Describe where `frame_id` lies, for example `rep 2/5 R peak`; empty between them."""
    for number, rep in enumerate(repetitions, start=1):
        frames = rep.key_frames
        if frames.start <= frame_id <= frames.end:
            names = [name for name in KEY_FRAME_NAMES if getattr(frames, name) == frame_id]
            return " ".join([f"rep {number}/{len(repetitions)} {rep.side}", *names])
    return ""


def _angle_panel(height: int, data: SessionData, key: FrameKey, now_s: float) -> np.ndarray:
    panel = np.full((height, PANEL_WIDTH, 3), 24, dtype=np.uint8)
    _text(panel, "Angles (2D image plane, deg)", (12, 28), 0.55)
    raw = {a.name: a for a in data.angles.get(key, [])}
    for row, name in enumerate(ANGLE_NAMES):
        y = 60 + row * 26
        angle = raw.get(name)
        if angle is None:
            label = f"{name:<15} no subject"
        elif angle.value_deg is None:
            label = f"{name:<15} invalid ({angle.reason})"
        else:
            label = f"{name:<15} {angle.value_deg:6.1f}"
        _text(panel, label, (12, y), 0.5, _COLOURS[name])
    _text(panel, repetition_label(data.repetitions, key[2]), (270, 28), 0.5)
    top = 60 + 4 * 26 + 10
    if data.monocular_angles:
        _monocular_rows(panel, data.monocular_angles.get(key, []), top)
        top += 5 * 24 + 10
    _plot(panel, data, now_s, top)
    return panel


def _monocular_rows(panel: np.ndarray, angles: Sequence[AngleValue], top: int) -> None:
    # The label keeps an estimate from being read as a measurement (decision 0003).
    _text(panel, "3D estimate from one camera (deg)", (12, top + 14), 0.55)
    by_name = {angle.name: angle for angle in angles}
    for row, name in enumerate(ANGLE_NAMES, start=1):
        angle = by_name.get(name)
        if angle is None:
            value = "no estimate"
        elif angle.value_deg is None:
            value = f"invalid ({angle.reason})"
        else:
            value = f"{angle.value_deg:6.1f}"
        _text(panel, f"{name:<15} {value}", (12, top + 14 + row * 24), 0.5, _COLOURS[name])


def _plot(panel: np.ndarray, data: SessionData, now_s: float, top: int) -> None:
    left, right, bottom = 40, PANEL_WIDTH - 12, panel.shape[0] - 30
    low, high = -60.0, 180.0
    cv2.rectangle(panel, (left, top), (right, bottom), (70, 70, 70), 1)
    for degrees in (0, 90, 180):
        y = round(bottom - (degrees - low) / (high - low) * (bottom - top))
        cv2.line(panel, (left, y), (right, y), (50, 50, 50), 1)
        _text(panel, str(degrees), (4, y + 4), 0.4)
    centre = (left + right) // 2
    cv2.line(panel, (centre, top), (centre, bottom), (200, 200, 200), 1)
    _text(panel, f"-{WINDOW_S / 2:.0f} s", (left, bottom + 18), 0.4)
    _text(panel, f"+{WINDOW_S / 2:.0f} s", (right - 36, bottom + 18), 0.4)
    if data.series_t_s.size == 0:
        return
    in_window = np.abs(data.series_t_s - now_s) <= WINDOW_S / 2
    xs = left + (data.series_t_s[in_window] - now_s + WINDOW_S / 2) / WINDOW_S * (right - left)
    for name in ANGLE_NAMES:
        # Unwrapped hip flexion can exceed 180°; pin out-of-range values to the plot edge.
        values = np.clip(data.series[name][in_window], low, high)
        ys = bottom - (values - low) / (high - low) * (bottom - top)
        finite = np.isfinite(ys)
        # Draw each run of valid values separately so gaps stay visible.
        for run in np.split(np.arange(len(ys)), np.flatnonzero(~finite)):
            run = run[finite[run]]
            if len(run) > 1:
                points = np.stack([xs[run], ys[run]], axis=1).round().astype(np.int32)
                cv2.polylines(panel, [points], False, _COLOURS[name], 1, cv2.LINE_AA)


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    colour: tuple[int, int, int] = (230, 230, 230),
) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
