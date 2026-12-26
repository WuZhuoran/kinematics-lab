import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from kinematics_lab.cli import main
from kinematics_lab.storage.retention import audit_log_path
from tests.support.sessions import make_manifest

TODAY = datetime.now(UTC).date()


def add_session(root: Path, session_id: str, retention_until: date) -> Path:
    directory = root / "sessions" / session_id
    (directory / "raw" / "cam").mkdir(parents=True)
    (directory / "raw" / "cam" / "chunk-000000.raw").write_bytes(b"12345")
    make_manifest(session_id, retention_until).save(directory / "manifest.json")
    return directory


def test_listing_expired_sessions_deletes_nothing(tmp_path, capsys):
    expired = add_session(tmp_path, "old", TODAY - timedelta(days=1))

    main(["retention", "--data-root", str(tmp_path)])

    assert "expired old" in capsys.readouterr().out
    assert expired.is_dir()
    assert not audit_log_path(tmp_path).exists()


def test_delete_removes_only_expired_sessions_and_logs_them(tmp_path):
    expired = add_session(tmp_path, "old", TODAY - timedelta(days=1))
    last_day = add_session(tmp_path, "last-day", TODAY)
    unmanaged = tmp_path / "sessions" / "plain-clip"
    unmanaged.mkdir()

    main(["retention", "--data-root", str(tmp_path), "--delete"])

    assert not expired.exists()
    assert last_day.is_dir()
    assert unmanaged.is_dir()
    [entry] = [json.loads(line) for line in audit_log_path(tmp_path).read_text().splitlines()]
    assert (entry["session_id"], entry["consent_id"], entry["files"]) == ("old", "C-0007", 2)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_files_the_command_writes_are_closed_to_other_users(tmp_path):
    add_session(tmp_path, "old", TODAY - timedelta(days=1))

    main(["retention", "--data-root", str(tmp_path), "--delete"])

    log = audit_log_path(tmp_path)
    assert log.stat().st_mode & 0o777 == 0o640
    assert log.parent.stat().st_mode & 0o777 == 0o750
