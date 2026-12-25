"""Shared helpers for the public-dataset benchmarks (#90).

The benchmarks run in the `kinlab:jetson` container, where `~/kinlab` is
mounted at `/data` (see docs/specs/09-public-dataset-benchmarks.md). Results are
written as JSON under `/data/bench/public-datasets/` and never enter Git.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.geometry.angles import compute_angles
from kinematics_lab.geometry.conventions import SKELETONS
from kinematics_lab.pose.base import PersonPose, PoseEstimator
from kinematics_lab.pose.loader import create_estimator

DATASETS = Path(os.environ.get("KINLAB_DATASETS", "/data/datasets"))
RESULTS = Path(os.environ.get("KINLAB_BENCH_RESULTS", "/data/bench/public-datasets"))
WEIGHTS = Path(os.environ.get("KINLAB_WEIGHTS", "/data/models"))
REPO = Path(__file__).resolve().parents[2]

DETECTOR = "yolox-tiny-humanart-6f3252f9"
MODELS = (
    "rtmpose-s-halpe26-7f134165",
    "rtmpose-m-halpe26-4d3e73dd",
    "yolo11n-pose-8.4.0",
    "yolo11s-pose-8.4.0",
    "yolo26n-pose-8.4.0",
    "yolo26s-pose-8.4.0",
)
COCO_BODY = SKELETONS["coco17"].keypoints


def load_estimator(model: str, tensorrt: bool = True) -> PoseEstimator:
    """Create a registered pose model; RTMPose models get the YOLOX-tiny detector."""
    estimator = create_estimator(
        model,
        manifests_dir=REPO / "models",
        weights_dir=WEIGHTS,
        detector_key=DETECTOR if model.startswith("rtmpose") else None,
        device="cuda:0" if tensorrt else "cpu",
        tensorrt=tensorrt,
    )
    estimator.warmup(5)
    return estimator


def infer_image(estimator: PoseEstimator, image: np.ndarray, frame_id: int) -> list[PersonPose]:
    """Estimate poses on one BGR image."""
    packet = FramePacket(
        session_id="bench",
        camera_id="bench",
        frame_id=frame_id,
        timestamp_ns=frame_id,
        timestamp_source="replay_original",
        image=image,
        pixel_format="BGR8",
    )
    return estimator.infer(packet).persons


def keypoints(person: PersonPose, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return (N, 2) pixels and (N,) scores for named keypoints; NaN and 0 where missing."""
    skeleton = SKELETONS[person.skeleton]
    xy = np.full((len(names), 2), np.nan)
    score = np.zeros(len(names))
    for i, name in enumerate(names):
        if skeleton.has(name):
            j = skeleton.index(name)
            xy[i] = person.keypoints_px[j]
            score[i] = person.scores[j]
    return xy, score


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at `b` between `a - b` and `c - b`, in degrees; works in 2D or 3D, (..., D)."""
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def knee_flexion(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> np.ndarray:
    """Knee flexion in degrees, 0 for a straight leg, as in `geometry.angles` (angles-v0.1)."""
    return 180.0 - angle_at(hip, knee, ankle)


def hip_flexion_3d(
    shoulders: np.ndarray, hips: np.ndarray, hip: np.ndarray, knee: np.ndarray
) -> np.ndarray:
    """Unsigned 3D angle between the trunk line and the thigh, in degrees.

    The 2D convention (angles-v0.1) measures the thigh against the line from
    mid-shoulder to mid-hip; this is the same angle without the projection.

    Args:
        shoulders: (..., 2, 3) left and right shoulder.
        hips: (..., 2, 3) left and right hip.
        hip: (..., 3) hip of the measured side.
        knee: (..., 3) knee of the measured side.
    """
    trunk = hips.mean(-2) - shoulders.mean(-2)
    return angle_at(trunk, np.zeros_like(trunk), knee - hip)


def image_plane_angles(points: dict[str, np.ndarray]) -> dict[str, float | None]:
    """Run the package's `compute_angles` on COCO-17 points given in pixels, y down."""
    xy = np.full((len(COCO_BODY), 2), np.nan, dtype=np.float32)
    for i, name in enumerate(COCO_BODY):
        if name in points:
            xy[i] = points[name]
    person = PersonPose(
        person_id=0,
        bbox_xyxy=(0.0, 0.0, 1.0, 1.0),
        keypoints_px=xy,
        scores=np.where(np.isnan(xy[:, 0]), 0.0, 1.0).astype(np.float32),
        skeleton="coco17",
    )
    return {a.name: a.value_deg for a in compute_angles(person)}


@dataclass(frozen=True)
class Camera:
    """Pinhole camera: `P = K [R | t]` maps world points to pixels, y down."""

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    @property
    def P(self) -> np.ndarray:
        """The 3x4 projection matrix."""
        return self.K @ np.hstack([self.R, self.t[:, None]])


def look_at(
    eye: np.ndarray, target: np.ndarray, focal_px: float, size: tuple[int, int] = (1920, 1080)
) -> Camera:
    """Camera at `eye` looking at `target` in a z-up world, without roll."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    K = np.array([[focal_px, 0, size[0] / 2], [0, focal_px, size[1] / 2], [0, 0, 1.0]])
    return Camera(K, R, -R @ eye)


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Project (..., 3) world points with a 3x4 matrix to (..., 2) pixels."""
    h = X @ P[:, :3].T + P[:, 3]
    return h[..., :2] / h[..., 2:3]


def triangulate(P: np.ndarray, xy: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Weighted linear (DLT) triangulation.

    Args:
        P: (V, 3, 4) projection matrices.
        xy: (V, J, 2) pixels; NaN marks a missing view.
        weight: (V, J) confidence; 0 drops a view.

    Returns:
        (J, 3) points; NaN where fewer than two views remain.
    """
    views, joints = xy.shape[:2]
    w = np.ones((views, joints)) if weight is None else weight.astype(float)
    w = np.where(np.isnan(xy).any(-1), 0.0, w)
    out = np.full((joints, 3), np.nan)
    for j in range(joints):
        rows = []
        for v in np.flatnonzero(w[:, j] > 0):
            x, y = xy[v, j]
            rows.append(w[v, j] * (x * P[v, 2] - P[v, 0]))
            rows.append(w[v, j] * (y * P[v, 2] - P[v, 1]))
        if len(rows) < 4:
            continue
        _, _, vt = np.linalg.svd(np.asarray(rows))
        out[j] = vt[-1, :3] / vt[-1, 3]
    return out


def procrustes(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Align (J, 3) `pred` to `gt` by scale, rotation and translation (for PA-MPJPE)."""
    mu_p, mu_g = pred.mean(0), gt.mean(0)
    p, g = pred - mu_p, gt - mu_g
    u, s, vt = np.linalg.svd(p.T @ g)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
        s[-1] *= -1
    return (s.sum() / (p**2).sum()) * p @ (u @ vt) + mu_g


def read_bvh(path: Path) -> tuple[list[str], np.ndarray, float]:
    """Read a BVH file.

    Returns:
        Joint names, (T, J, 3) global joint positions in the file's units
        (end sites dropped), and the frame time in seconds.
    """
    tokens = path.read_text().split()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    pending_end = False
    i = 0
    while tokens[i] != "MOTION":
        token = tokens[i]
        if token in ("ROOT", "JOINT"):
            names.append(tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            i += 2
        elif token == "End":
            pending_end = True
            i += 2
        elif token == "{":
            stack.append(-2 if pending_end else len(names) - 1)
            pending_end = False
            i += 1
        elif token == "}":
            stack.pop()
            i += 1
        elif token == "OFFSET":
            if stack[-1] != -2:
                offsets.append(np.array([float(t) for t in tokens[i + 1 : i + 4]]))
            i += 4
        elif token == "CHANNELS":
            count = int(tokens[i + 1])
            channels.append(tokens[i + 2 : i + 2 + count])
            i += 2 + count
        else:
            i += 1
    n_frames = int(tokens[i + 2])
    frame_time = float(tokens[i + 5])
    values = np.array(tokens[i + 6 :], dtype=float).reshape(n_frames, -1)
    positions = np.zeros((n_frames, len(names), 3))
    rotations = np.zeros((n_frames, len(names), 3, 3))
    column = 0
    for j in range(len(names)):
        local = np.broadcast_to(np.eye(3), (n_frames, 3, 3)).copy()
        translation = np.broadcast_to(offsets[j], (n_frames, 3)).copy()
        for channel in channels[j]:
            value = values[:, column]
            column += 1
            if channel.endswith("position"):
                translation[:, "XYZ".index(channel[0])] += value
            else:
                local = local @ _axis_rotation(channel[0], np.radians(value))
        if parents[j] < 0:
            positions[:, j] = translation
            rotations[:, j] = local
        else:
            p = parents[j]
            positions[:, j] = positions[:, p] + np.einsum(
                "tij,tj->ti", rotations[:, p], translation
            )
            rotations[:, j] = rotations[:, p] @ local
    return names, positions, frame_time


def _axis_rotation(axis: str, angle: np.ndarray) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    one, zero = np.ones_like(angle), np.zeros_like(angle)
    rows = {
        "X": [[one, zero, zero], [zero, c, -s], [zero, s, c]],
        "Y": [[c, zero, s], [zero, one, zero], [-s, zero, c]],
        "Z": [[c, -s, zero], [s, c, zero], [zero, zero, one]],
    }[axis]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def summarize(values: Any) -> dict[str, float]:
    """Count, median, mean, 90th percentile and maximum of the finite values."""
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "median": round(float(np.median(v)), 2),
        "mean": round(float(v.mean()), 2),
        "p90": round(float(np.percentile(v, 90)), 2),
        "max": round(float(v.max()), 2),
    }


def write_result(name: str, result: dict[str, Any]) -> Path:
    """Write a benchmark result as JSON and print it."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    payload = {"benchmark": name, "created_unix": int(time.time()), **result}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {path}")
    return path
