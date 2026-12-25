import shutil

import pytest

from kinematics_lab.recording.disk_space import DiskSpaceError, check_free_space, required_bytes


def test_required_space_covers_the_duration_plus_ten_percent():
    assert required_bytes(frame_bytes=1000, frame_rate=30.0, duration_s=10) == 330_000


def test_recording_is_refused_with_required_and_free_space_when_the_disk_is_too_full(tmp_path):
    free = shutil.disk_usage(tmp_path).free

    with pytest.raises(DiskSpaceError, match=r"needs .* GB .* only .* GB is free"):
        check_free_space(tmp_path, free * 2)


def test_recording_is_allowed_when_it_fits(tmp_path):
    check_free_space(tmp_path, 1)
