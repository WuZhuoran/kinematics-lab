import json
from pathlib import Path

import pytest

from kinematics_lab.cli import main
from kinematics_lab.storage.repetition_store import (
    RepetitionFileError,
    correct_repetition,
    read_repetitions,
)
from kinematics_lab.storage.score_store import compare_with_reference
from tests.support.kick_sessions import write_session
from tests.support.kicks import join, kick_curve, rest

TIMES = (0, 24, 44, 90)


def session(directory: Path, name: str, peak_knee: float = 5.0) -> Path:
    """Two kicks stored as `<name>/derived/file-01`, like `kinlab analyze` does."""
    kick = kick_curve(TIMES, knees=(10, 110, peak_knee, 10))
    curve = join(rest(20), kick, rest(20), kick, rest(20))
    return write_session(directory / name / "derived" / "file-01", curve, session_id=name)


def test_a_reference_compared_with_itself_scores_100_percent(tmp_path: Path) -> None:
    reference = session(tmp_path, "reference")

    result = compare_with_reference(reference, reference)

    assert result.reason is None
    assert result.repetitions[0].score == 100
    assert result.score == pytest.approx(100, abs=0.5)  # the second kick is the same movement


def test_the_score_command_stores_the_metrics_with_their_context(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = session(tmp_path, "reference")
    attempt = session(tmp_path, "attempt", peak_knee=40)

    assert main(["score", str(reference), str(attempt), "--reference-rep", "2"]) == 0

    (stored,) = (tmp_path / "attempt" / "derived").glob("comparison__*.json")
    content = json.loads(stored.read_text(encoding="utf-8"))
    assert content["experimental"] is True
    assert content["space"] == "image_plane"
    assert content["profile"]["version"] == "front_kick-v1"
    assert content["reference"]["session_id"] == "reference"
    assert content["reference"]["repetition"] == 2
    assert 50 < content["score"] < 100
    assert len(content["repetitions"]) == 2
    assert set(content["repetitions"][0]["metrics"]) == set(content["profile"]["rules"])
    assert f"movement accuracy score: {content['score']:.1f}%" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("movement", "side_kick", "movement_mismatch"),
        ("view", "oblique", "view_mismatch"),
        ("model_id", "other@cpu", "model_mismatch"),
        ("convention_version", "angles-v9", "convention_mismatch"),
    ],
)
def test_sessions_that_do_not_match_get_a_reason_instead_of_a_score(
    tmp_path: Path, field: str, value: str, reason: str
) -> None:
    reference, attempt = session(tmp_path, "reference"), session(tmp_path, "attempt")
    content = json.loads(attempt.read_text(encoding="utf-8"))
    attempt.write_text(json.dumps({**content, field: value}), encoding="utf-8")

    result = compare_with_reference(reference, attempt)

    assert (result.score, result.reason, result.repetitions) == (None, reason, ())


def test_a_missing_reference_repetition_is_refused(tmp_path: Path) -> None:
    reference = session(tmp_path, "reference")

    with pytest.raises(RepetitionFileError, match="no reference repetition 3"):
        compare_with_reference(reference, reference, reference_rep=3)


def test_a_key_frame_outside_the_clip_is_refused(tmp_path: Path) -> None:
    reference = session(tmp_path, "reference")
    last = len(read_repetitions(reference).repetitions)
    correct_repetition(reference, last, {"end": 9000})

    with pytest.raises(RepetitionFileError, match="9000"):
        compare_with_reference(reference, reference)
