from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from kinematics_lab.analysis.repetitions import KeyFrames, Repetition
from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.angles import compute_angles
from kinematics_lab.pose.base import FrameKey, PersonPose, PoseFrame
from kinematics_lab.viewer.frames import VideoFrames
from kinematics_lab.viewer.player import (
    PANEL_WIDTH,
    FrameMismatchError,
    SessionData,
    jump_target,
    render_frame,
    render_video,
    repetition_label,
)
from tests.support.skeletons import side_view_person

FPS = 25.0
FRAME_NS = 40_000_000


def shifted(person: PersonPose, dx: float) -> PersonPose:
    keypoints = person.keypoints_px + np.array([dx, 0], dtype=np.float32)
    return PersonPose(0, person.bbox_xyxy, keypoints, person.scores, person.skeleton)


def session(frame_count: int) -> SessionData:
    """Frame N shows the same side-view person moved N * 100 px to the right."""
    poses: dict[FrameKey, tuple[PoseFrame, int | None]] = {}
    angles = {}
    for frame_id in range(frame_count):
        key = ("s", "cam", frame_id)
        person = shifted(side_view_person(40, 20), frame_id * 100 - 200)
        poses[key] = (
            PoseFrame("s", "cam", frame_id, frame_id * FRAME_NS, [person], "m@cpu", 1.0),
            0,
        )
        angles[key] = compute_angles(person)
    return SessionData.from_records(poses, angles, angles)


def test_angle_curves_beyond_the_plot_range_stay_inside_the_plot() -> None:
    full = session(5)
    smoothed = {
        key: [replace(a, value_deg=190.0) if a.name == "hip_flexion_R" else a for a in angles]
        for key, angles in full.smoothed.items()
    }
    data = SessionData.from_records(full.poses, full.angles, smoothed)
    black = np.zeros((600, 600, 3), dtype=np.uint8)

    rendered = render_frame(black, ("s", "cam", 2), 2 * FRAME_NS, data, min_score=0.3)

    panel = rendered[:, 600:]
    # Unclipped, 190° would be drawn about 17 px above the plot (rows ~157); the band
    # between the angle labels and the "180" axis label is pure panel background.
    assert (panel[145:166] == 24).all()


def test_overlay_is_drawn_from_the_pose_with_the_displayed_frame_id() -> None:
    data = session(3)
    black = np.zeros((600, 600, 3), dtype=np.uint8)

    rendered = render_frame(black, ("s", "cam", 2), 2 * FRAME_NS, data, min_score=0.3)

    hip_frame_2 = (300, 300)  # side_view_person puts the hip at (300, 300); frame 2 shifts 0 px
    hip_frame_0 = (100, 300)  # frame 0 shifts -200 px
    assert rendered[hip_frame_2[1], hip_frame_2[0]].any()
    assert not rendered[hip_frame_0[1], hip_frame_0[0]].any()
    assert rendered.shape == (600, 600 + PANEL_WIDTH, 3)


def test_angle_curves_break_where_a_frame_has_no_angles() -> None:
    full = session(4)
    del full.angles[("s", "cam", 2)]
    smoothed = {k: v for k, v in full.smoothed.items() if k[2] != 2}

    data = SessionData.from_records(full.poses, full.angles, smoothed)

    knee = data.series["knee_flexion_L"]
    assert len(knee) == len(data.series_t_s) == 4  # frames 0, 1, a break, 3
    assert np.isnan(knee[2])
    assert np.isfinite(knee[[0, 1, 3]]).all()


def test_pose_with_a_different_timestamp_than_the_frame_is_rejected() -> None:
    data = session(2)
    black = np.zeros((600, 600, 3), dtype=np.uint8)

    with pytest.raises(FrameMismatchError, match="stored timestamp"):
        render_frame(black, ("s", "cam", 1), 0, data, min_score=0.3)


def test_rendering_ends_with_the_last_frame_when_the_header_announces_more(tmp_path: Path) -> None:
    class ShortFrames:
        fps = FPS

        def __len__(self) -> int:
            return 5

        def read(self, index: int) -> FramePacket:
            if index == 2:
                raise EOFError
            image = np.zeros((600, 600, 3), dtype=np.uint8)
            return FramePacket(
                "s", "cam", index, index * FRAME_NS, "replay_original", image, "BGR8"
            )

    assert render_video(ShortFrames(), session(5), tmp_path / "out.mp4", min_score=0.3) == 2


def test_rendered_video_has_one_output_frame_per_input_frame(tmp_path: Path) -> None:
    video = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), FPS, (600, 600))
    for _ in range(3):
        writer.write(np.zeros((600, 600, 3), dtype=np.uint8))
    writer.release()

    with VideoFrames(video, "s", "cam") as frames:
        count = render_video(frames, session(3), tmp_path / "out.mp4", min_score=0.3)

    assert count == 3
    capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 600 + PANEL_WIDTH
    capture.release()


def test_jumps_visit_every_key_frame_and_prefer_corrected_ones() -> None:
    reps = [
        Repetition("R", KeyFrames(10, 20, 30, 40), 95, 110, 5),
        Repetition("L", KeyFrames(50, 60, 70, 80), 95, 110, 5, corrected=KeyFrames(52, 60, 70, 80)),
    ]

    visited = [0]
    while (target := jump_target(reps, visited[-1], forward=True)) != visited[-1]:
        visited.append(target)

    assert visited == [0, 10, 20, 30, 40, 52, 60, 70, 80]
    assert jump_target(reps, 52, forward=False) == 40
    assert jump_target(reps, 5, forward=False) == 5
    assert repetition_label(reps, 70) == "rep 2/2 L peak"
    assert repetition_label(reps, 45) == ""
