"""Synthetic session manifests and consent registers for tests."""

from datetime import date
from pathlib import Path

from kinematics_lab.recording.manifest import (
    Consent,
    Movement,
    SessionManifest,
    SoftwareRecord,
)
from kinematics_lab.storage.consent import COLUMNS, register_path


def make_manifest(session_id: str = "s1", retention_until: date = date(2028, 2, 20)):
    """A complete manifest of a session without cameras."""
    return SessionManifest(
        session_id=session_id,
        created_utc="2027-02-20T10:15:03+00:00",
        status="complete",
        consent=Consent("C-0007", False, ("analysis", "recording")),
        retention_until=retention_until,
        movement=Movement("taekwondo", "front_kick"),
        software=SoftwareRecord("0.0.0", None, None),
        cameras=(),
    )


def write_register(data_root: Path, **changes: str) -> None:
    """Write a register whose only row, `C-0007`, is an adult's consent with `changes`."""
    row = dict.fromkeys(COLUMNS, "") | {
        "consent_id": "C-0007",
        "subject_is_minor": "no",
        "uses": "recording analysis",
        "retention_until": "2099-12-31",
    }
    row |= changes
    path = register_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(COLUMNS) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8")
