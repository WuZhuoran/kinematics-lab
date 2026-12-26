"""Compare a stored attempt with a stored reference and write the result as JSON.

Implements the session checks of SRS-CMP-003 and SRS-CMP-004; architecture §5.7 describes
the file.
"""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from kinematics_lab.analysis.hints import improvement_hints
from kinematics_lab.analysis.scoring import (
    FRONT_KICK_PROFILE,
    RepetitionScore,
    ScoringProfile,
    score_repetitions,
    session_score,
)
from kinematics_lab.storage.repetition_store import (
    RepetitionFileError,
    RepetitionSet,
    load_track,
    read_repetitions,
)

SCHEMA_VERSION = "0.1"


@dataclass(frozen=True)
class SessionComparison:
    """Scores of one attempt session against one reference repetition.

    Attributes:
        reference: Reference session.
        reference_rep: Number of the reference repetition, from 1.
        attempt: Attempt session.
        mirrored: Whether left and right were swapped for the comparison.
        profile: Scoring rules.
        score: Mean of the scored repetitions in percent, or `None`.
        reason: Why the sessions can't be compared, or `None`.
        repetitions: One result per attempt repetition; empty if `reason` is set.
    """

    reference: RepetitionSet
    reference_rep: int
    attempt: RepetitionSet
    mirrored: bool
    profile: ScoringProfile
    score: float | None
    reason: str | None
    repetitions: tuple[RepetitionScore, ...]


def compare_with_reference(
    reference_path: Path, attempt_path: Path, *, reference_rep: int = 1, mirror: bool = False
) -> SessionComparison:
    """Score the attempt's repetitions, or give the reason why the sessions can't be compared.

    Args:
        reference_path: Repetitions file of the reference video.
        attempt_path: Repetitions file of the attempt.
        reference_rep: Reference repetition that shows the right movement, from 1.
        mirror: Compare a left kick with a right one, or the other way round.

    Raises:
        RepetitionFileError: A file is invalid or the reference repetition doesn't exist.
    """
    reference, attempt = read_repetitions(reference_path), read_repetitions(attempt_path)
    if not 1 <= reference_rep <= len(reference.repetitions):
        raise RepetitionFileError(
            f"{reference_path} has {len(reference.repetitions)} repetitions, "
            f"so there is no reference repetition {reference_rep}"
        )
    profile = FRONT_KICK_PROFILE
    reason = _mismatch(reference, attempt, profile)
    scores: tuple[RepetitionScore, ...] = ()
    if reason is None:
        scores = tuple(
            score_repetitions(
                load_track(reference_path, reference),
                reference.repetitions[reference_rep - 1],
                load_track(attempt_path, attempt),
                attempt.repetitions,
                profile,
                mirror=mirror,
            )
        )
    return SessionComparison(
        reference, reference_rep, attempt, mirror, profile, session_score(scores), reason, scores
    )


def write_comparison(attempt_path: Path, result: SessionComparison, created: datetime) -> Path:
    """Write the result into the attempt's `derived` directory and return its path."""
    run_id = f"{created:%Y%m%dT%H%M%SZ}"
    content = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "created_utc": created.isoformat(timespec="seconds"),
        "space": "image_plane",
        "experimental": True,
        "score": result.score,
        "reason": result.reason,
        "mirrored": result.mirrored,
        "reference": {
            **_describe(result.reference),
            "repetition": result.reference_rep,
            "key_frames": asdict(result.reference.repetitions[result.reference_rep - 1].key_frames),
        },
        "attempt": _describe(result.attempt),
        "profile": asdict(result.profile),
        "repetitions": [
            {
                **asdict(score),
                "hints": [asdict(hint) for hint in improvement_hints(score, result.profile)],
            }
            for score in result.repetitions
        ],
    }
    path = attempt_path.parent.parent / f"comparison__{run_id}.json"
    text = json.dumps(content, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def _mismatch(
    reference: RepetitionSet, attempt: RepetitionSet, profile: ScoringProfile
) -> str | None:
    if not reference.movement == attempt.movement == profile.movement:
        return "movement_mismatch"
    if reference.view != attempt.view:
        return "view_mismatch"
    if reference.view != "side":
        return "view_not_side"
    # The same model on another runtime gives the same skeleton and nearly the same poses.
    if reference.model_id.split("@")[0] != attempt.model_id.split("@")[0]:
        return "model_mismatch"
    if reference.convention_version != attempt.convention_version:
        return "convention_mismatch"
    return None


def _describe(data: RepetitionSet) -> dict[str, str]:
    return {
        "session_id": data.session_id,
        "camera_id": data.camera_id,
        "model_id": data.model_id,
        "convention_version": data.convention_version,
        "movement": data.movement,
        "view": data.view,
        "segmentation_version": data.segmentation_version,
    }
