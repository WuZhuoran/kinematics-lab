import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[2]
_SIMULATION = _ROOT / "tests" / "integration" / "restack_sim.sh"
_SCRIPT = _ROOT / "scripts" / "restack.sh"


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("bash") is None,
    reason="needs bash and GNU tools on Linux",
)
def test_restack_moves_whole_stacks_and_reports_failures_without_pushing() -> None:
    result = subprocess.run(
        ["bash", str(_SIMULATION), str(_SCRIPT)],
        capture_output=True,
        encoding="utf-8",
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
