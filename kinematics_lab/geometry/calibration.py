"""Intrinsic calibration of one camera with a ChArUco board.

The result describes the lens and sensor only. The reprojection error says how well the
model fits the detected corners. It is not the accuracy of any measurement made later.
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

SCHEMA_VERSION = "0.1"
MIN_VIEWS = 10
MAX_VIEWS = 40
"""More views than this cost time and add little."""


class CalibrationError(Exception):
    """The images don't show the board well enough to calibrate."""


@dataclass(frozen=True)
class CharucoBoard:
    """A printed chessboard with a 5 x 5 bit marker in every white square.

    Attributes:
        columns: Squares per row.
        rows: Squares per column.
        square_mm: Side of a square, measured on the print.
        marker_mm: Side of a marker, measured on the print.
    """

    columns: int = 9
    rows: int = 6
    square_mm: float = 30.0
    marker_mm: float = 22.0

    def __post_init__(self) -> None:
        if min(self.columns, self.rows) < 4:
            raise ValueError(f"the board needs at least 4 x 4 squares, got {self}")
        if not 0 < self.marker_mm < self.square_mm:
            raise ValueError(f"markers must be smaller than squares, got {self}")

    def to_opencv(self) -> cv2.aruco.CharucoBoard:
        """The same board for OpenCV, in metres."""
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        size = (self.columns, self.rows)
        return cv2.aruco.CharucoBoard(
            size, self.square_mm / 1000, self.marker_mm / 1000, dictionary
        )

    def image(self, pixels_per_mm: float) -> np.ndarray:
        """Draw the board without a margin as a (H, W) uint8 image."""
        width, height = (
            round(squares * self.square_mm * pixels_per_mm) for squares in (self.columns, self.rows)
        )
        drawn: np.ndarray = self.to_opencv().generateImage((width, height))
        return drawn


@dataclass(frozen=True)
class BoardView:
    """Board corners found in one image.

    Attributes:
        corners_px: (N, 2) float32, image pixels.
        ids: (N,) int32, corner numbers on the board.
    """

    corners_px: np.ndarray
    ids: np.ndarray


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole model of one camera at one image size, focus and aperture.

    Attributes:
        calibration_id: Name of this calibration.
        camera_id: Camera it belongs to.
        width: Image width in pixels.
        height: Image height in pixels.
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Horizontal position of the optical axis in pixels.
        cy: Vertical position of the optical axis in pixels.
        distortion: OpenCV coefficients k1, k2, p1, p2, k3. k3 is fixed to 0.
        reprojection_rms_px: Fit error in pixels. A diagnostic, not an accuracy.
        views: Images used.
        board: Board as printed and measured.
        source: Recording or video the images came from.
        schema_version: Version of this file format.
    """

    calibration_id: str
    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...]
    reprojection_rms_px: float
    views: int
    board: CharucoBoard
    source: str
    schema_version: str = SCHEMA_VERSION

    def save(self, path: Path) -> None:
        """Write the calibration as JSON. An existing file is never overwritten."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(asdict(self), indent=2) + "\n")


class BoardDetector:
    """Finds the corners of one board in images."""

    def __init__(self, board: CharucoBoard) -> None:
        self._detector = cv2.aruco.CharucoDetector(board.to_opencv())
        # Half of the inner corners pin down the board's position in the image.
        self._min_corners = (board.columns - 1) * (board.rows - 1) // 2

    def detect(self, image: np.ndarray) -> BoardView | None:
        """Return the corners in a (H, W) or (H, W, 3) image, or `None` if too few are visible."""
        grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _, _ = self._detector.detectBoard(grey)
        if ids is None or len(ids) < self._min_corners:
            return None
        # OpenCV 4 and 5 return different shapes.
        return BoardView(np.reshape(corners, (-1, 2)), np.reshape(ids, -1))


def calibrate(
    views: Sequence[BoardView],
    board: CharucoBoard,
    image_size: tuple[int, int],
    *,
    calibration_id: str,
    camera_id: str,
    source: str,
) -> Intrinsics:
    """Fit a camera model to the most different of the views.

    Raises:
        CalibrationError: There are fewer than `MIN_VIEWS` views.
    """
    if len(views) < MIN_VIEWS:
        raise CalibrationError(
            f"{source}: the board was found in {len(views)} images, but {MIN_VIEWS} are needed"
        )
    chosen = most_different(views, MAX_VIEWS)
    corners_m = np.asarray(board.to_opencv().getChessboardCorners(), dtype=np.float32)
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        [corners_m[view.ids] for view in chosen],
        [view.corners_px for view in chosen],
        image_size,
        None,
        None,
        # k3 is not determined well by a board of this size and makes the result unstable.
        flags=cv2.CALIB_FIX_K3,
    )
    return Intrinsics(
        calibration_id=calibration_id,
        camera_id=camera_id,
        width=image_size[0],
        height=image_size[1],
        fx=float(matrix[0, 0]),
        fy=float(matrix[1, 1]),
        cx=float(matrix[0, 2]),
        cy=float(matrix[1, 2]),
        distortion=tuple(float(value) for value in distortion.ravel()[:5]),
        reprojection_rms_px=float(rms),
        views=len(chosen),
        board=board,
        source=source,
    )


def most_different(views: Sequence[BoardView], count: int) -> list[BoardView]:
    """Pick up to `count` views whose board positions, sizes and tilts differ most.

    A video holds many nearly equal images, which would outweigh the rare tilted ones.
    """
    if len(views) <= count:
        return list(views)
    # Position (mean), and size and tilt (covariance) of the corners in the image.
    features = np.array(
        [
            [*points.mean(axis=0), *np.linalg.cholesky(np.cov(points.T))[np.tril_indices(2)]]
            for points in (view.corners_px for view in views)
        ]
    )
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)
    chosen = [int(np.argmax(np.linalg.norm(features, axis=1)))]
    distance = np.linalg.norm(features - features[chosen[0]], axis=1)
    while len(chosen) < count:
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(features - features[chosen[-1]], axis=1))
    return [views[i] for i in sorted(chosen)]


def spread(results: Sequence[Intrinsics]) -> dict[str, tuple[float, float]]:
    """Mean and sample standard deviation of each parameter over repeated calibrations."""
    values = {name: [getattr(r, name) for r in results] for name in ("fx", "fy", "cx", "cy")}
    for i, name in enumerate(("k1", "k2", "p1", "p2")):
        values[name] = [r.distortion[i] for r in results]
    return {name: (float(np.mean(v)), float(np.std(v, ddof=1))) for name, v in values.items()}
