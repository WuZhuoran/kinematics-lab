"""Write and read derived poses and angles as Parquet, and export them as CSV.

Rows are keyed by (`session_id`, `camera_id`, `frame_id`) and joined back by
those keys only (SRS-POSE-004, SRS-DATA-002, SRS-DATA-008).
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from kinematics_lab.analysis.offline import AnalyzedFrame
from kinematics_lab.geometry.angles import ANGLE_NAMES, WRAPPING_ANGLES, AngleValue
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.geometry.filters import fold_hip_degrees, one_euro
from kinematics_lab.pose.base import FrameKey, PersonPose, PoseFrame
from kinematics_lab.storage import schemas


def write_pose2d(path: Path, frames: Sequence[AnalyzedFrame]) -> int:
    """Write every detected person's keypoints; return the number of rows."""
    columns: dict[str, list[Any]] = {name: [] for name in schemas.POSE2D.names}
    for frame in frames:
        if frame.pose is None:
            continue
        subject_id = frame.subject.person_id if frame.subject is not None else None
        for person in frame.pose.persons:
            names = SKELETONS[person.skeleton].keypoints
            track_id = schemas.SUBJECT_TRACK_ID if person.person_id == subject_id else None
            x1, y1, x2, y2 = person.bbox_xyxy
            for k, keypoint in enumerate(names):
                row = {
                    "session_id": frame.session_id,
                    "camera_id": frame.camera_id,
                    "frame_id": frame.frame_id,
                    "person_id": person.person_id,
                    "track_id": track_id,
                    "keypoint": keypoint,
                    "x_px": float(person.keypoints_px[k, 0]),
                    "y_px": float(person.keypoints_px[k, 1]),
                    "score": float(person.scores[k]),
                    "bbox_x1_px": x1,
                    "bbox_y1_px": y1,
                    "bbox_x2_px": x2,
                    "bbox_y2_px": y2,
                    "skeleton": person.skeleton,
                    "timestamp_ns": frame.timestamp_ns,
                    "model_id": frame.pose.model_id,
                    "inference_ms": frame.pose.inference_ms,
                    "discarded_live": False,
                }
                for name, value in row.items():
                    columns[name].append(value)
    return _write(path, columns, schemas.POSE2D)


def write_monocular(path: Path, frames: Sequence[AnalyzedFrame]) -> int:
    """Write the subject's estimated 3D joints; return the number of rows."""
    columns: dict[str, list[Any]] = {name: [] for name in schemas.MONOCULAR3D.names}
    for frame in frames:
        estimate = frame.monocular
        if estimate is None:
            continue
        for joint, (x, y, z) in zip(
            SKELETONS[estimate.skeleton].keypoints, estimate.joints_m.tolist(), strict=True
        ):
            row = {
                "session_id": frame.session_id,
                "camera_id": frame.camera_id,
                "frame_id": frame.frame_id,
                "track_id": schemas.SUBJECT_TRACK_ID,
                "joint": joint,
                "timestamp_ns": frame.timestamp_ns,
                "x_m": x,
                "y_m": y,
                "z_m": z,
                "space": estimate.space,
                "skeleton": estimate.skeleton,
                "focal_px": estimate.focal_px,
                "model_id": estimate.model_id,
                "inference_ms": estimate.inference_ms,
            }
            for name, value in row.items():
                columns[name].append(value)
    return _write(path, columns, schemas.MONOCULAR3D)


def write_angles(path: Path, frames: Sequence[AnalyzedFrame], *, monocular: bool = False) -> int:
    """Write the subject's raw angles and a One-Euro smoothed copy; return the row count.

    With `monocular`, these are the angles between the estimated 3D joints instead of the
    image-plane angles. The two never share a file.

    `frames` must be every analysed frame in frame order. Frames without angles
    (no subject or `pose_failed`) get no rows, but they restart the filter, so
    smoothing never blends values across a gap. Hip flexion is folded into
    [-90°, 270°) before smoothing, so the smoothed copy stays continuous when the
    thigh passes 180°; raw values stay in (-180°, 180°].
    """
    columns: dict[str, list[Any]] = {name: [] for name in schemas.ANGLES.names}
    timestamps = [f.timestamp_ns for f in frames]
    by_name = [{a.name: a for a in (f.monocular_angles if monocular else f.angles)} for f in frames]
    smoothed = {}
    for name in ANGLE_NAMES:
        series = [angles[name].value_deg if angles else None for angles in by_name]
        if name in WRAPPING_ANGLES:
            series = fold_hip_degrees(series)
        smoothed[name] = one_euro(timestamps, series)
    for i, frame in enumerate(frames):
        if not by_name[i]:
            continue
        for name in ANGLE_NAMES:
            raw = by_name[i][name]
            for is_smoothed, value in ((False, raw.value_deg), (True, smoothed[name][i])):
                row = {
                    "session_id": frame.session_id,
                    "camera_id": frame.camera_id,
                    "frame_id": frame.frame_id,
                    "track_id": schemas.SUBJECT_TRACK_ID,
                    "angle": name,
                    "timestamp_ns": frame.timestamp_ns,
                    "value_deg": value,
                    "valid": raw.valid,
                    "reason": raw.reason,
                    "space": raw.space,
                    "convention_version": raw.convention_version,
                    "smoothed": is_smoothed,
                }
                for column, cell in row.items():
                    columns[column].append(cell)
    return _write(path, columns, schemas.ANGLES)


def read_pose2d(path: Path) -> dict[FrameKey, tuple[PoseFrame, int | None]]:
    """Read poses back, keyed by frame identity, with the subject's `person_id` if any."""
    table = pq.read_table(path, schema=schemas.POSE2D).to_pydict()
    rows: dict[FrameKey, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in range(len(table["frame_id"])):
        key = (table["session_id"][i], table["camera_id"][i], table["frame_id"][i])
        rows[key][table["person_id"][i]].append(i)
    result: dict[FrameKey, tuple[PoseFrame, int | None]] = {}
    for key, persons in rows.items():
        subject: int | None = None
        poses = []
        for person_id, indices in sorted(persons.items()):
            first = indices[0]
            if table["track_id"][first] == schemas.SUBJECT_TRACK_ID:
                subject = person_id
            poses.append(
                PersonPose(
                    person_id=person_id,
                    bbox_xyxy=(
                        table["bbox_x1_px"][first],
                        table["bbox_y1_px"][first],
                        table["bbox_x2_px"][first],
                        table["bbox_y2_px"][first],
                    ),
                    keypoints_px=np.array(
                        [(table["x_px"][i], table["y_px"][i]) for i in indices], dtype=np.float32
                    ),
                    scores=np.array([table["score"][i] for i in indices], dtype=np.float32),
                    skeleton=table["skeleton"][first],
                )
            )
        first = next(iter(persons.values()))[0]
        pose = PoseFrame(
            session_id=key[0],
            camera_id=key[1],
            frame_id=key[2],
            timestamp_ns=table["timestamp_ns"][first],
            persons=poses,
            model_id=table["model_id"][first],
            inference_ms=table["inference_ms"][first],
        )
        result[key] = (pose, subject)
    return result


def read_angles(path: Path, *, smoothed: bool) -> dict[FrameKey, list[AngleValue]]:
    """Read the subject's raw or smoothed angles, keyed by frame identity."""
    table = pq.read_table(path, schema=schemas.ANGLES).to_pydict()
    result: dict[FrameKey, list[AngleValue]] = defaultdict(list)
    for i in range(len(table["frame_id"])):
        if table["smoothed"][i] != smoothed:
            continue
        key = (table["session_id"][i], table["camera_id"][i], table["frame_id"][i])
        result[key].append(
            AngleValue(
                name=table["angle"][i],
                value_deg=table["value_deg"][i],
                valid=table["valid"][i],
                reason=table["reason"][i],
                space=table["space"][i],
                convention_version=table["convention_version"][i],
            )
        )
    return dict(result)


def export_csv(parquet_path: Path, csv_path: Path) -> None:
    """Write a Parquet table as CSV with the same column names as the header."""
    pa_csv.write_csv(pq.read_table(parquet_path), csv_path)


def _write(path: Path, columns: dict[str, list[Any]], schema: pa.Schema) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pydict(columns, schema=schema)
    pq.write_table(table, path)
    rows: int = table.num_rows
    return rows
