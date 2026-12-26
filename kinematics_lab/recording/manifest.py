"""The session manifest: one JSON file that describes a recorded session (architecture §6.1).

The manifest is written when recording starts, with `status = "recording"`, and
replaced when it ends. A manifest that still says `recording` belongs to a
session that was cut short.
"""

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, Self, get_args

from kinematics_lab import __version__
from kinematics_lab.capture.base import CameraInfo, CaptureStats

SCHEMA_VERSION = "0.1"

type SessionStatus = Literal["recording", "complete", "failed"]

_LABEL = re.compile(r"[a-z0-9][a-z0-9_-]*")
_L4T_RELEASE = Path("/etc/nv_tegra_release")


class ManifestError(Exception):
    """A manifest is missing, unreadable or doesn't follow the schema."""


@dataclass(frozen=True)
class Consent:
    """What the recorded person agreed to. It holds IDs, never names.

    Attributes:
        consent_id: Row in the consent register, for example `C-0007`.
        subject_is_minor: Whether guardian and school consent are needed too.
        uses: Agreed uses, from `recording`, `analysis`, `training` and `sharing`.
        guardian_consent_id: Parent or guardian consent, for minors.
        school_consent_id: School consent, for minors.
    """

    consent_id: str
    subject_is_minor: bool
    uses: tuple[str, ...]
    guardian_consent_id: str | None = None
    school_consent_id: str | None = None


@dataclass(frozen=True)
class Movement:
    """What was performed, as entered by the operator."""

    discipline: str
    label: str
    planned_reps: int | None = None


@dataclass(frozen=True)
class CameraRecord:
    """One camera of the session and what it delivered.

    `distance_m` (camera to subject) and `height_m` (lens above the floor) are measured
    and entered by the operator. `calibration_id` stays null until Phase 3.
    `missing_frame_ids` lists every frame ID that was never received, so no drop goes
    unnoticed.
    """

    camera_id: str
    model: str
    width: int
    height: int
    frame_rate: float
    pixel_format: str
    applied_settings: dict[str, Any]
    settings_profile: str | None = None
    calibration_id: str | None = None
    distance_m: float | None = None
    height_m: float | None = None
    frames: int = 0
    dropped_frames: int = 0
    incomplete_frames: int = 0
    reconnects: int = 0
    missing_frame_ids: tuple[int, ...] = ()

    @classmethod
    def from_info(cls, info: CameraInfo) -> Self:
        """Describe an opened camera."""
        return cls(
            camera_id=info.camera_id,
            model=info.model,
            width=info.width,
            height=info.height,
            frame_rate=info.frame_rate,
            pixel_format=info.pixel_format,
            applied_settings=info.applied_settings,
        )

    def with_stats(self, stats: CaptureStats) -> Self:
        """Add the capture counters at the end of the session."""
        return replace(
            self,
            frames=stats.frames,
            dropped_frames=stats.dropped_frames,
            incomplete_frames=stats.incomplete_frames,
            reconnects=stats.reconnects,
            missing_frame_ids=tuple(
                frame_id for event in stats.drop_events for frame_id in event.missing_frame_ids
            ),
        )


@dataclass(frozen=True)
class FileRecord:
    """A file of the session: POSIX path relative to the session directory, and its SHA-256."""

    path: str
    sha256: str


@dataclass(frozen=True)
class RunRecord:
    """An analysis run on the session and the model registry entry it used.

    `monocular_model_id` names the model of the run's 3D estimates, if it made any.
    """

    run_id: str
    model_id: str
    manifest: str
    mode: Literal["offline", "live"]
    monocular_model_id: str | None = None


@dataclass(frozen=True)
class SoftwareRecord:
    """Software that wrote the session. Unknown values are null."""

    kinematics_lab: str
    git_commit: str | None
    l4t: str | None

    @classmethod
    def current(cls) -> Self:
        """Describe the running software."""
        return cls(__version__, _git_commit(), _l4t_release())


@dataclass(frozen=True)
class SessionManifest:
    """Everything needed to interpret a session without the program that wrote it."""

    session_id: str
    created_utc: str
    status: SessionStatus
    consent: Consent
    retention_until: date
    movement: Movement
    software: SoftwareRecord
    cameras: tuple[CameraRecord, ...]
    stop_reason: str | None = None
    files: tuple[FileRecord, ...] = ()
    runs: tuple[RunRecord, ...] = ()
    schema_version: str = field(default=SCHEMA_VERSION)

    def save(self, path: Path) -> None:
        """Write the manifest, replacing an earlier version in one step."""
        data = asdict(self)
        data["retention_until"] = self.retention_until.isoformat()
        partial = path.with_suffix(".json.partial")
        partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(partial, path)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read and check a manifest.

        Raises:
            ManifestError: The file is missing or doesn't follow schema version 0.1.
        """
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ManifestError(f"cannot read the session manifest {path}: {error}") from error
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            raise ManifestError(f"{path}: expected a manifest with schema_version {SCHEMA_VERSION}")
        try:
            if data["status"] not in get_args(SessionStatus.__value__):
                raise ValueError(f"unknown status {data['status']!r}")
            consent = data["consent"]
            return cls(
                session_id=data["session_id"],
                created_utc=data["created_utc"],
                status=data["status"],
                consent=Consent(**{**consent, "uses": tuple(consent["uses"])}),
                retention_until=date.fromisoformat(data["retention_until"]),
                movement=Movement(**data["movement"]),
                software=SoftwareRecord(**data["software"]),
                cameras=tuple(
                    CameraRecord(**{**c, "missing_frame_ids": tuple(c["missing_frame_ids"])})
                    for c in data["cameras"]
                ),
                stop_reason=data["stop_reason"],
                files=tuple(FileRecord(**f) for f in data["files"]),
                runs=tuple(RunRecord(**r) for r in data["runs"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ManifestError(f"{path}: invalid session manifest: {error!r}") from error


def add_run(path: Path, run: RunRecord) -> None:
    """Add an analysis run to the manifest at `path`."""
    manifest = SessionManifest.load(path)
    replace(manifest, runs=(*manifest.runs, run)).save(path)


def new_session_id(movement: Movement, created: datetime) -> str:
    """Name a session after its UTC start time and movement, without personal details.

    Raises:
        ValueError: The discipline or label can't be used in a directory name.
    """
    for value in (movement.discipline, movement.label):
        if not _LABEL.fullmatch(value):
            raise ValueError(
                f"{value!r} must use lower-case letters, digits, '-' and '_' only, "
                "for example front_kick"
            )
    return f"{created.astimezone(UTC):%Y-%m-%dT%H-%M-%SZ}_{movement.discipline}-{movement.label}"


def _git_commit() -> str | None:
    """Commit of the checkout the package runs from, or `None` for an installed package."""
    repository = Path(__file__).resolve().parents[2]
    if not (repository / ".git").exists():
        return None
    try:
        result = subprocess.run(
            # The Docker image runs as another user than the owner of the mounted checkout.
            ["git", "-c", f"safe.directory={repository}", "rev-parse", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _l4t_release() -> str | None:
    """Jetson Linux release such as `R39.2.2`, or `None` when not on a Jetson."""
    if not _L4T_RELEASE.is_file():
        return None
    match = re.search(r"# R(\d+) \(release\), REVISION: ([\d.]+)", _L4T_RELEASE.read_text())
    return f"R{match[1]}.{match[2]}" if match else None
