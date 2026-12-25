"""Where session files live under the data root (architecture §6, SRS-DATA-001)."""

from pathlib import Path


def derived_dir(data_root: Path, session_id: str, camera_id: str) -> Path:
    """Directory for data derived from one camera of one session."""
    return data_root / "sessions" / session_id / "derived" / camera_id


def pose2d_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of 2D poses produced by `model_id`."""
    return derived_dir(data_root, session_id, camera_id) / f"pose2d__{model_id}.parquet"


def angles_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of angles computed from `model_id` poses."""
    return derived_dir(data_root, session_id, camera_id) / f"angles__{model_id}.parquet"


def results_path(data_root: Path, session_id: str, run_id: str) -> Path:
    """JSON summary of one analysis run."""
    return data_root / "sessions" / session_id / "derived" / f"results__{run_id}.json"
