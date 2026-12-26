"""Where session files live under the data root (architecture §6, SRS-DATA-001)."""

from pathlib import Path


def session_dir(data_root: Path, session_id: str) -> Path:
    """Directory that holds everything recorded for and derived from one session."""
    return data_root / "sessions" / session_id


def manifest_path(session: Path) -> Path:
    """Manifest of the session in directory `session`."""
    return session / "manifest.json"


def raw_dir(session: Path, camera_id: str) -> Path:
    """Directory for the original frames of one camera; never changed after recording."""
    return session / "raw" / camera_id


def frames_path(session: Path, camera_id: str) -> Path:
    """Parquet file that maps each recorded frame's identity to its image."""
    return raw_dir(session, camera_id) / "frames.parquet"


def logs_dir(session: Path) -> Path:
    """Directory for the session's application and health logs."""
    return session / "logs"


def create_session(data_root: Path, session_id: str, camera_id: str) -> Path:
    """Create the directories of a new session and return the session directory.

    Raises:
        FileExistsError: The session already exists; a session is never overwritten.
    """
    session = session_dir(data_root, session_id)
    session.mkdir(parents=True)
    raw_dir(session, camera_id).mkdir(parents=True)
    derived_dir(data_root, session_id, camera_id).mkdir(parents=True)
    (session / "annotations").mkdir()
    logs_dir(session).mkdir()
    return session


def derived_dir(data_root: Path, session_id: str, camera_id: str) -> Path:
    """Directory for data derived from one camera of one session."""
    return session_dir(data_root, session_id) / "derived" / camera_id


def video_path(data_root: Path, session_id: str, camera_id: str) -> Path:
    """MP4 copy of one camera's frames, for viewing."""
    return derived_dir(data_root, session_id, camera_id) / "video.mp4"


def pose2d_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of 2D poses produced by `model_id`."""
    return derived_dir(data_root, session_id, camera_id) / f"pose2d__{model_id}.parquet"


def angles_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of angles computed from `model_id` poses."""
    return derived_dir(data_root, session_id, camera_id) / f"angles__{model_id}.parquet"


def monocular_joints_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of 3D joints that `model_id` estimated from one camera."""
    return derived_dir(data_root, session_id, camera_id) / f"monocular3d__{model_id}.parquet"


def monocular_angles_path(data_root: Path, session_id: str, camera_id: str, model_id: str) -> Path:
    """Parquet file of angles between the 3D joints that `model_id` estimated."""
    return derived_dir(data_root, session_id, camera_id) / f"monocular_angles__{model_id}.parquet"


def results_path(data_root: Path, session_id: str, run_id: str) -> Path:
    """JSON summary of one analysis run."""
    return session_dir(data_root, session_id) / "derived" / f"results__{run_id}.json"
