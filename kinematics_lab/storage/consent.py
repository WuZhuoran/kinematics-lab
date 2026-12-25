"""Look up consent before a person is recorded (SRS-DATA-004).

The consent register is a CSV file kept by the data steward under the data
root, never in Git. It holds IDs and agreed uses but no names; the signed forms
that link an ID to a person are kept elsewhere.
"""

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from kinematics_lab.recording.manifest import Consent

USES = frozenset({"recording", "analysis", "training", "sharing"})
COLUMNS = (
    "consent_id",
    "subject_is_minor",
    "uses",
    "retention_until",
    "guardian_consent_id",
    "school_consent_id",
    "withdrawn_on",
)


class ConsentError(Exception):
    """Consent is missing, incomplete, expired or withdrawn, so nothing may be recorded."""


@dataclass(frozen=True)
class RegisteredConsent:
    """A register row that currently allows recording."""

    consent: Consent
    retention_until: date


def register_path(data_root: Path) -> Path:
    """Where the data steward keeps the consent register."""
    return data_root / "consent" / "consent_register.csv"


def require_consent(
    data_root: Path, consent_id: str, uses: frozenset[str], today: date
) -> RegisteredConsent:
    """Return the consent registered as `consent_id` if it allows all `uses` today.

    Raises:
        ConsentError: The register or the ID is missing, the row is invalid, or the
            consent doesn't cover `uses`, has ended, was withdrawn, or is for a minor
            without guardian and school consent.
    """
    path = register_path(data_root)
    row = _find_row(path, consent_id)
    where = f"{consent_id} in {path}"
    if row["withdrawn_on"]:
        raise ConsentError(f"consent {where} was withdrawn on {row['withdrawn_on']}")
    if row["subject_is_minor"] not in ("yes", "no"):
        raise ConsentError(
            f"consent {where}: subject_is_minor must be yes or no, got {row['subject_is_minor']!r}"
        )
    agreed = frozenset(row["uses"].split())
    if unknown := agreed - USES:
        raise ConsentError(f"consent {where}: unknown uses {sorted(unknown)}")
    if missing := uses - agreed:
        raise ConsentError(f"consent {where} does not cover {', '.join(sorted(missing))}")
    try:
        retention_until = date.fromisoformat(row["retention_until"])
    except ValueError as error:
        raise ConsentError(f"consent {where}: retention_until: {error}") from error
    if retention_until < today:
        raise ConsentError(f"consent {where}: the retention date {retention_until} has passed")
    minor = row["subject_is_minor"] == "yes"
    if minor and not (row["guardian_consent_id"] and row["school_consent_id"]):
        raise ConsentError(
            f"consent {where} is for a minor and needs guardian_consent_id and school_consent_id"
        )
    return RegisteredConsent(
        Consent(
            consent_id=consent_id,
            subject_is_minor=minor,
            uses=tuple(sorted(agreed)),
            guardian_consent_id=row["guardian_consent_id"] or None,
            school_consent_id=row["school_consent_id"] or None,
        ),
        retention_until,
    )


def _find_row(path: Path, consent_id: str) -> dict[str, str]:
    try:
        # A spreadsheet may add a byte order mark.
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, restval="")
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ConsentError(f"{path}: the header must be {','.join(COLUMNS)}")
            rows = [
                {name: row[name].strip() for name in COLUMNS}
                for row in reader
                if row["consent_id"].strip() == consent_id
            ]
    except OSError as error:
        raise ConsentError(f"cannot read the consent register: {error}") from error
    if len(rows) != 1:
        raise ConsentError(f"found {len(rows)} rows for consent {consent_id!r} in {path}, need 1")
    return rows[0]
