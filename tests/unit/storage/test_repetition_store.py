from pathlib import Path

import pytest

from kinematics_lab.analysis.offline import AnalyzedFrame
from kinematics_lab.cli import main
from kinematics_lab.geometry.angles import compute_angles
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.storage.pose_store import write_angles, write_pose2d
from kinematics_lab.storage.repetition_store import (
    RepetitionFileError,
    correct_repetition,
    read_repetitions,
)
from tests.support.kicks import FRAME_NS, join, kick_curve, rest
from tests.support.skeletons import side_view_person


@pytest.fixture
def repetitions_file(tmp_path: Path) -> Path:
    """Two kicks taken through storage and `kinlab segment`."""
    kick = kick_curve((0, 24, 44, 90))
    curve = join(rest(20), kick, rest(20), kick, rest(20))
    frames = []
    for i, (hip, knee) in enumerate(zip(*curve, strict=True)):
        person = side_view_person(hip, knee)
        pose = PoseFrame("s", "cam", i, i * FRAME_NS, [person], "m@cpu", 1.0)
        frames.append(
            AnalyzedFrame("s", "cam", i, i * FRAME_NS, pose, person, compute_angles(person))
        )
    write_pose2d(tmp_path / "pose2d.parquet", frames)
    write_angles(tmp_path / "angles.parquet", frames)
    assert main(segment_command(tmp_path)) == 0
    return tmp_path / "repetitions__m@cpu.json"


def segment_command(directory: Path) -> list[str]:
    poses, angles = directory / "pose2d.parquet", directory / "angles.parquet"
    return ["segment", "--poses", str(poses), "--angles", str(angles), "--view", "side"]


def test_segmented_kicks_name_their_session_model_and_files(repetitions_file: Path) -> None:
    data = read_repetitions(repetitions_file)

    assert len(data.repetitions) == 2
    assert (data.session_id, data.camera_id, data.model_id) == ("s", "cam", "m@cpu")
    assert (data.movement, data.view, data.convention_version) == (
        "front_kick",
        "side",
        "angles-v0.1",
    )
    assert (data.poses_file, data.angles_file) == ("pose2d.parquet", "angles.parquet")


def test_a_correction_is_stored_next_to_the_automatic_key_frames(repetitions_file: Path) -> None:
    before = read_repetitions(repetitions_file).repetitions

    assert main(["correct", str(repetitions_file), "--rep", "2", "--start", "120"]) == 0

    first, second = read_repetitions(repetitions_file).repetitions
    assert first == before[0]
    assert second.frames == before[1].frames
    assert second.key_frames.start == 120
    assert second.key_frames.peak == before[1].frames.peak


def test_segmenting_again_never_overwrites_a_correction(repetitions_file: Path) -> None:
    correct_repetition(repetitions_file, 1, {"start": 15})

    with pytest.raises(RepetitionFileError, match="manual corrections"):
        main(segment_command(repetitions_file.parent))

    assert read_repetitions(repetitions_file).repetitions[0].key_frames.start == 15


@pytest.mark.parametrize(("number", "changes"), [(3, {"start": 1}), (1, {"start": 5000})])
def test_an_impossible_correction_is_refused(
    repetitions_file: Path, number: int, changes: dict[str, int]
) -> None:
    with pytest.raises(RepetitionFileError):
        correct_repetition(repetitions_file, number, changes)
