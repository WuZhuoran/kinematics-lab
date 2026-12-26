"""Store the repetitions of one camera of one session as JSON (SRS-SEG-002, SRS-SEG-003)."""

import json
from dataclasses import asdict, astuple, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from kinematics_lab.analysis.comparison import Track
from kinematics_lab.analysis.repetitions import (
    SEGMENTATION_VERSION,
    SIDE_NAMES,
    AngleSample,
    KeyFrames,
    Repetition,
    Side,
    segment_front_kicks,
)
from kinematics_lab.geometry.angles import ANGLE_NAMES, facing_direction, leg_geometry
from kinematics_lab.storage.pose_store import read_angles, read_pose2d

SCHEMA_VERSION = "0.1"
VIEWS = ("side", "front", "oblique")


class RepetitionFileError(Exception):
    """A repetitions file is invalid, or writing it would lose manual corrections."""


@dataclass(frozen=True)
class RepetitionSet:
    """Repetitions of one camera of one session, and the files they were found in.

    Attributes:
        session_id: Session the frames belong to.
        camera_id: Camera the frames belong to.
        model_id: Pose model that produced the angles.
        convention_version: Angle convention, for example `angles-v0.1`.
        movement: What was segmented; only `front_kick` for now.
        view: Camera view stated by the operator, one of `VIEWS`.
        segmentation_version: Version of the state machine and its thresholds.
        poses_file: Name of the pose2d file, in the same directory.
        angles_file: Name of the angles file, in the same directory.
        repetitions: In start order.
    """

    session_id: str
    camera_id: str
    model_id: str
    convention_version: str
    movement: str
    view: str
    segmentation_version: str
    poses_file: str
    angles_file: str
    repetitions: tuple[Repetition, ...]


def segment_files(poses_path: Path, angles_path: Path, view: str) -> RepetitionSet:
    """Find the front kicks in the poses and smoothed angles written by `kinlab analyze`.

    Raises:
        RepetitionFileError: The angles don't belong to the poses.
    """
    poses = read_pose2d(poses_path)
    angles = read_angles(angles_path, smoothed=True)
    if not angles or not angles.keys() <= poses.keys():
        raise RepetitionFileError(f"{angles_path} has no angles for the frames in {poses_path}")
    key, values = next(iter(angles.items()))
    samples = [
        AngleSample(frame[2], pose.timestamp_ns, angles.get(frame, []))
        for frame, (pose, _) in sorted(poses.items(), key=lambda item: item[0][2])
    ]
    return RepetitionSet(
        session_id=key[0],
        camera_id=key[1],
        model_id=poses[key][0].model_id,
        convention_version=values[0].convention_version,
        movement="front_kick",
        view=view,
        segmentation_version=SEGMENTATION_VERSION,
        poses_file=poses_path.name,
        angles_file=angles_path.name,
        repetitions=tuple(segment_front_kicks(samples)),
    )


def write_repetitions(path: Path, data: RepetitionSet) -> None:
    """Write a new repetitions file.

    Raises:
        RepetitionFileError: The file exists and has manual corrections.
    """
    if path.exists() and any(r.corrected for r in read_repetitions(path).repetitions):
        raise RepetitionFileError(
            f"{path} has manual corrections; move it away to segment the session again"
        )
    _write(path, data)


def correct_repetition(path: Path, number: int, changes: dict[str, int]) -> Repetition:
    """Set corrected key frames for one repetition and keep the automatic ones.

    Args:
        path: Repetitions file to update.
        number: Repetition to correct, counted from 1.
        changes: New frame IDs by key frame name; the others keep their current value.

    Raises:
        RepetitionFileError: There is no such repetition, or the frames are out of order.
    """
    data = read_repetitions(path)
    if not 1 <= number <= len(data.repetitions):
        raise RepetitionFileError(
            f"{path} has repetitions 1 to {len(data.repetitions)}, not {number}"
        )
    rep = data.repetitions[number - 1]
    try:
        corrected = replace(rep, corrected=replace(rep.key_frames, **changes))
    except ValueError as error:
        raise RepetitionFileError(f"repetition {number}: {error}") from error
    reps = (*data.repetitions[: number - 1], corrected, *data.repetitions[number:])
    _write(path, replace(data, repetitions=reps))
    return corrected


def read_repetitions(path: Path) -> RepetitionSet:
    """Read a repetitions file.

    Raises:
        RepetitionFileError: The content does not match the schema.
    """
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.pop("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"expected schema_version {SCHEMA_VERSION}")
        reps = tuple(_repetition(row) for row in content.pop("repetitions"))
        return RepetitionSet(**content, repetitions=reps)
    except (KeyError, TypeError, ValueError) as error:
        raise RepetitionFileError(f"{path}: not a valid repetitions file: {error}") from error


def load_track(path: Path, data: RepetitionSet) -> Track:
    """Read the smoothed angles and leg positions that a repetitions file was made from.

    Args:
        path: The repetitions file; its angles and poses are in the same directory.
        data: Content of `path`.

    Raises:
        RepetitionFileError: A key frame has no poses, for example after a wrong correction.
    """
    poses = read_pose2d(path.with_name(data.poses_file))
    angles = read_angles(path.with_name(data.angles_file), smoothed=True)
    keys = sorted(poses, key=lambda key: key[2])
    values = {name: np.full(len(keys), np.nan) for name in ANGLE_NAMES}
    for i, key in enumerate(keys):
        for angle in angles.get(key, []):
            if angle.value_deg is not None:
                values[angle.name][i] = angle.value_deg
    ankle_px: dict[Side, np.ndarray] = {s: np.full((len(keys), 2), np.nan) for s in SIDE_NAMES}
    leg_px: dict[Side, np.ndarray] = {s: np.full(len(keys), np.nan) for s in SIDE_NAMES}
    facing = np.full(len(keys), np.nan)
    for i, key in enumerate(keys):
        pose, subject = poses[key]
        if subject is None:
            continue
        person = next(p for p in pose.persons if p.person_id == subject)
        direction = facing_direction(person)
        facing[i] = np.nan if direction is None else direction
        for side in SIDE_NAMES:
            leg = leg_geometry(person, side)
            if leg is not None:
                ankle_px[side][i], leg_px[side][i] = leg
    frame_ids = np.array([key[2] for key in keys], dtype=np.int64)
    key_frames = {f for rep in data.repetitions for f in astuple(rep.key_frames)}
    if missing := key_frames - set(frame_ids.tolist()):
        raise RepetitionFileError(f"{path}: no poses for key frames {sorted(missing)}")
    return Track(
        frame_ids=frame_ids,
        t_s=np.array([poses[key][0].timestamp_ns / 1e9 for key in keys], dtype=np.float64),
        angles=values,
        ankle_px=ankle_px,
        leg_px=leg_px,
        facing=facing,
    )


def _repetition(row: dict[str, Any]) -> Repetition:
    corrected = row["corrected"]
    return Repetition(
        **{
            **row,
            "frames": KeyFrames(**row["frames"]),
            "corrected": KeyFrames(**corrected) if corrected else None,
        }
    )


def _write(path: Path, data: RepetitionSet) -> None:
    content = {"schema_version": SCHEMA_VERSION, **asdict(data)}
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
