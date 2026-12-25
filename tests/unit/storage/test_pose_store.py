import itertools
from pathlib import Path

import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import pytest

from kinematics_lab.analysis.offline import AnalyzedFrame, OfflineRunStats, analyze_offline
from kinematics_lab.capture.base import CameraSettings, FramePacket, opened
from kinematics_lab.geometry.angles import compute_angles
from kinematics_lab.pose.base import PoseFrame
from kinematics_lab.storage import schemas
from kinematics_lab.storage.pose_store import (
    export_csv,
    read_angles,
    read_pose2d,
    write_angles,
    write_pose2d,
)
from kinematics_lab.tracking.subject_selector import SubjectSelector
from tests.support.fakes import FakeCameraSource, FakePoseEstimator
from tests.support.skeletons import side_view_person


class KickingEstimator(FakePoseEstimator):
    """One side-view person whose knee flexion equals the frame ID, failing on frame 5."""

    def infer(self, frame: FramePacket) -> PoseFrame:
        if frame.frame_id == 5:
            raise RuntimeError("backend error")
        result = super().infer(frame)
        result.persons = [side_view_person(30, frame.frame_id)]
        return result


@pytest.fixture
def analyzed() -> list[AnalyzedFrame]:
    source = FakeCameraSource(range(20))
    with opened(source, CameraSettings()):
        return list(
            analyze_offline(
                source, KickingEstimator(), SubjectSelector((600, 600)), OfflineRunStats()
            )
        )


def test_poses_read_back_from_parquet_join_to_the_same_frames(
    analyzed: list[AnalyzedFrame], tmp_path: Path
) -> None:
    path = tmp_path / "pose2d.parquet"

    rows = write_pose2d(path, analyzed)
    restored = read_pose2d(path)

    assert rows == 19 * 17
    assert ("test-session", "fake-01", 5) not in restored  # pose_failed: no rows
    for frame in analyzed:
        if frame.pose is None:
            continue
        pose, subject_id = restored[("test-session", "fake-01", frame.frame_id)]
        assert subject_id == 0
        assert pose.timestamp_ns == frame.timestamp_ns
        assert pose.persons[0].keypoints_px.tolist() == frame.pose.persons[0].keypoints_px.tolist()


def test_raw_angles_are_stored_unchanged_next_to_a_flagged_smoothed_copy(
    analyzed: list[AnalyzedFrame], tmp_path: Path
) -> None:
    path = tmp_path / "angles.parquet"

    rows = write_angles(path, analyzed)
    raw = read_angles(path, smoothed=False)
    smoothed = read_angles(path, smoothed=True)

    assert rows == 2 * 19 * 4
    for frame in analyzed:
        key = (frame.session_id, frame.camera_id, frame.frame_id)
        if frame.pose is None:
            assert key not in raw
            continue
        assert raw[key] == frame.angles
        assert [a.name for a in smoothed[key]] == [a.name for a in frame.angles]


def test_smoothing_restarts_after_a_frame_without_angles(
    analyzed: list[AnalyzedFrame], tmp_path: Path
) -> None:
    path = tmp_path / "angles.parquet"
    write_angles(path, analyzed)

    raw = read_angles(path, smoothed=False)[("test-session", "fake-01", 6)]
    smoothed = read_angles(path, smoothed=True)[("test-session", "fake-01", 6)]

    # Frame 5 failed, so frame 6 starts a new series instead of blending with frame 4.
    assert [a.value_deg for a in smoothed] == [a.value_deg for a in raw]


def test_tables_carry_a_schema_version_and_only_image_plane_angles(
    analyzed: list[AnalyzedFrame], tmp_path: Path
) -> None:
    write_angles(tmp_path / "angles.parquet", analyzed)

    table = pq.read_table(tmp_path / "angles.parquet")

    assert table.schema.metadata[b"schema_version"] == schemas.SCHEMA_VERSION.encode()
    assert set(table.column("space").to_pylist()) == {"image_plane"}
    assert {"x_m", "reference_frame", "calibration_id"} <= set(schemas.JOINTS3D.names)


def test_csv_export_has_the_parquet_columns_and_values(
    analyzed: list[AnalyzedFrame], tmp_path: Path
) -> None:
    parquet = tmp_path / "angles.parquet"
    write_angles(parquet, analyzed)

    export_csv(parquet, tmp_path / "angles.csv")

    expected = pq.read_table(parquet)
    exported = pa_csv.read_csv(tmp_path / "angles.csv")
    assert exported.column_names == expected.column_names
    for name in ("frame_id", "angle", "valid", "smoothed"):
        assert exported.column(name).to_pylist() == expected.column(name).to_pylist()
    assert exported.column("value_deg").to_pylist() == pytest.approx(
        expected.column("value_deg").to_pylist()
    )


def test_smoothed_hip_flexion_stays_continuous_when_the_thigh_passes_vertical(
    tmp_path: Path,
) -> None:
    hip_degrees = range(150, 211, 3)  # past 180°, where raw values wrap to -180°
    frames = [
        AnalyzedFrame(
            "s", "cam", i, i * 33_333_333, None, None, compute_angles(side_view_person(h, 0))
        )
        for i, h in enumerate(hip_degrees)
    ]
    path = tmp_path / "angles.parquet"
    write_angles(path, frames)

    raw = read_angles(path, smoothed=False)
    smoothed = read_angles(path, smoothed=True)

    def hip(table: dict, i: int) -> float:
        return next(a.value_deg for a in table[("s", "cam", i)] if a.name == "hip_flexion_R")

    raw_values = [hip(raw, i) for i in range(len(frames))]
    smooth_values = [hip(smoothed, i) for i in range(len(frames))]
    assert all(-180 < v <= 180 for v in raw_values)
    assert min(raw_values) < -150  # the raw series does wrap
    assert max(abs(b - a) for a, b in itertools.pairwise(smooth_values)) < 10
    assert smooth_values[-1] > 180
