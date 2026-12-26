"""List and delete sessions whose retention date has passed (SRS-DATA-005)."""

import json
import logging
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from kinematics_lab.recording.manifest import ManifestError, SessionManifest
from kinematics_lab.storage import session_layout

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetentionReport:
    """Sessions under a data root, by what retention says about them.

    Attributes:
        expired: Directory and manifest of each session past its retention date.
        without_date: Directories without a valid manifest, such as the output of
            `kinlab analyze` on a plain video. They are never deleted automatically.
    """

    expired: list[tuple[Path, SessionManifest]]
    without_date: list[Path]


def check_retention(data_root: Path, today: date) -> RetentionReport:
    """Find sessions whose `retention_until` is before `today`."""
    report = RetentionReport([], [])
    sessions = data_root / "sessions"
    for directory in sorted(p for p in sessions.glob("*") if p.is_dir()):
        try:
            manifest = SessionManifest.load(session_layout.manifest_path(directory))
        except ManifestError as error:
            logger.debug("%s", error)
            report.without_date.append(directory)
            continue
        if manifest.retention_until < today:
            report.expired.append((directory, manifest))
    return report


def audit_log_path(data_root: Path) -> Path:
    """JSON-lines file with one entry per deleted session."""
    return data_root / "consent" / "deletions.jsonl"


def delete_session(
    data_root: Path, directory: Path, manifest: SessionManifest, now: datetime
) -> None:
    """Delete a session's raw and derived data and add an entry to the audit log.

    The manifest goes last, so an interrupted deletion is found and finished by the next run.
    """
    files = [p for p in directory.rglob("*") if p.is_file()]
    entry = {
        "deleted_utc": now.isoformat(timespec="seconds"),
        "session_id": directory.name,
        "consent_id": manifest.consent.consent_id,
        "retention_until": manifest.retention_until.isoformat(),
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
    }
    manifest_file = session_layout.manifest_path(directory)
    for child in directory.iterdir():
        if child == manifest_file:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    log = audit_log_path(data_root)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")
    shutil.rmtree(directory)
