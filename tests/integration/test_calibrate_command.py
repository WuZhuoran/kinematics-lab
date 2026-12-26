"""`kinlab board` and `kinlab calibrate` on synthetic videos of a board."""

import json

import cv2
import pytest

from kinematics_lab import cli
from kinematics_lab.geometry.calibration import CharucoBoard
from tests.support.boards import CAMERA, IMAGE_SIZE, photograph_board, varied_poses


def film_board(path, seed, frames=16):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, IMAGE_SIZE)
    for pose in varied_poses(frames, seed):
        writer.write(photograph_board(CharucoBoard(), *pose))
    writer.release()
    return path


def test_repeated_recordings_are_calibrated_and_their_spread_is_printed(tmp_path, capsys):
    clips = [film_board(tmp_path / f"board-{seed}.avi", seed) for seed in (1, 2, 3)]

    options = ["--camera-id", "cam-01", "--every", "1", "--data-root", str(tmp_path)]
    status = cli.main(["calibrate", *map(str, clips), *options])

    assert status == 0
    files = sorted((tmp_path / "calibrations").glob("cam-01_*.json"))
    stored = [json.loads(file.read_text()) for file in files]
    assert [s["source"] for s in stored] == ["board-1.avi", "board-2.avi", "board-3.avi"]
    assert all(s["fx"] == pytest.approx(CAMERA[0, 0], rel=0.02) for s in stored)
    assert stored[0]["board"] == {"columns": 9, "rows": 6, "square_mm": 30.0, "marker_mm": 22.0}
    printed = capsys.readouterr().out
    assert "spread over 3 calibrations" in printed
    assert "fit only, not accuracy" in printed


def test_a_recording_with_too_few_board_images_is_not_calibrated(tmp_path, capsys):
    clip = film_board(tmp_path / "short.avi", seed=1, frames=3)

    status = cli.main(
        ["calibrate", str(clip), "--camera-id", "cam-01", "--data-root", str(tmp_path)]
    )

    assert status == 1
    assert "not calibrated: short.avi: the board was found in" in capsys.readouterr().out
    assert not (tmp_path / "calibrations").exists()


def test_the_board_is_drawn_at_its_printed_size(tmp_path, capsys):
    out = tmp_path / "board.png"

    status = cli.main(["board", "--square-mm", "25.4", "--dpi", "100", "--out", str(out)])

    assert status == 0
    assert cv2.imread(str(out)).shape == (600, 900, 3)
    assert "228.6 x 152.4 mm" in capsys.readouterr().out
