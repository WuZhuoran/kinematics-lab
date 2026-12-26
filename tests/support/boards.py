"""Synthetic photographs of a ChArUco board through a known camera."""

import cv2
import numpy as np

from kinematics_lab.geometry.calibration import CharucoBoard

IMAGE_SIZE = (640, 480)
CAMERA = np.array([[800.0, 0.0, 330.0], [0.0, 805.0, 235.0], [0.0, 0.0, 1.0]])
_PIXELS_PER_MM = 4.0


def varied_poses(count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rotation vectors and positions of the board centre in mm, within the picture."""
    rng = np.random.default_rng(seed)
    return [
        (
            rng.uniform([-0.6, -0.6, -0.4], [0.6, 0.6, 0.4]),
            rng.uniform([-60, -40, 480], [60, 40, 650]),
        )
        for _ in range(count)
    ]


def photograph_board(
    board: CharucoBoard,
    rotation: np.ndarray,
    centre_mm: np.ndarray,
    distortion: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> np.ndarray:
    """Return a (480, 640, 3) image of the board on a grey background.

    `distortion` holds the lens's k1, k2, p1 and p2.
    """
    flat = board.image(_PIXELS_PER_MM)
    margin = round(board.square_mm * _PIXELS_PER_MM / 2)
    flat = cv2.copyMakeBorder(flat, *[margin] * 4, cv2.BORDER_CONSTANT, value=255)
    height, width = flat.shape
    turn, _ = cv2.Rodrigues(rotation)
    # Maps pixels of the flat drawing to millimetres on the board, then into the image.
    to_mm = np.array(
        [
            [1 / _PIXELS_PER_MM, 0, -width / 2 / _PIXELS_PER_MM],
            [0, 1 / _PIXELS_PER_MM, -height / 2 / _PIXELS_PER_MM],
            [0, 0, 1],
        ]
    )
    homography = CAMERA @ np.column_stack([turn[:, 0], turn[:, 1], centre_mm]) @ to_mm
    # For every pixel of the photograph, find where an ideal lens would have put it, and
    # from there the place on the flat drawing.
    columns, rows = np.meshgrid(*(np.arange(size, dtype=np.float64) for size in IMAGE_SIZE))
    pixels = np.stack([columns, rows], axis=-1).reshape(-1, 1, 2)
    ideal = cv2.undistortPoints(pixels, CAMERA, np.array(distortion), P=CAMERA)
    on_flat = cv2.perspectiveTransform(ideal, np.linalg.inv(homography))
    x, y = np.moveaxis(on_flat.reshape(*columns.shape, 2).astype(np.float32), -1, 0)
    smooth = cv2.GaussianBlur(flat, (5, 5), 0)  # the drawing is finer than the photograph
    seen = cv2.remap(smooth, x, y, cv2.INTER_LINEAR, borderValue=128)
    return cv2.cvtColor(seen, cv2.COLOR_GRAY2BGR)
