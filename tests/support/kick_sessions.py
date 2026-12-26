"""Synthetic sessions stored the way `kinlab analyze` and `kinlab segment` store them."""

from pathlib import Path

import numpy as np

from kinematics_lab.analysis.offline import AnalyzedFrame
from kinematics_lab.cli import main
from kinematics_lab.geometry.angles import compute_angles
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.storage.pose_store import write_angles, write_pose2d
from tests.support.kicks import FRAME_NS
from tests.support.skeletons import side_view_person


def segment_command(directory: Path, view: str = "side") -> list[str]:
    """The `kinlab segment` command for a stored session."""
    poses, angles = directory / "pose2d.parquet", directory / "angles.parquet"
    return ["segment", "--poses", str(poses), "--angles", str(angles), "--view", view]


def write_session(
    directory: Path,
    curve: tuple[np.ndarray, np.ndarray],
    *,
    session_id: str = "s",
    facing: int = 1,
) -> Path:
    """Store a person whose legs both follow `curve`; return the repetitions file."""
    frames = []
    for i, (hip, knee) in enumerate(zip(*curve, strict=True)):
        person = side_view_person(hip, knee, facing=facing)
        pose = PoseFrame(session_id, "cam", i, i * FRAME_NS, [person], "m@cpu", 1.0)
        frames.append(
            AnalyzedFrame(session_id, "cam", i, i * FRAME_NS, pose, person, compute_angles(person))
        )
    directory.mkdir(parents=True, exist_ok=True)
    write_pose2d(directory / "pose2d.parquet", frames)
    write_angles(directory / "angles.parquet", frames)
    assert main(segment_command(directory)) == 0
    return directory / "repetitions__m@cpu.json"
