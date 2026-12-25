"""Two-camera triangulation versus camera spacing, with real detections from AIST++ dance.

AIST++ provides 2D COCO-17 detections from nine calibrated 1080p cameras and a 3D
reference that was triangulated and optimised from all nine. For a sample of
sequences, this script triangulates every camera pair's detections and compares them
with the reference, grouped by the angle between the two cameras as seen from the
dancer. It also reports each single view's image-plane knee flexion against the 3D
reference.

The reference comes from the same detections, so the numbers measure how much worse
two views are than nine, not absolute accuracy.

    python scripts/benchmarks/aist_views.py [--every 10] [--frame-step 10]
"""

import argparse
import itertools
import json
import pickle
from collections import defaultdict

import cv2
import numpy as np
from common import DATASETS, knee_flexion, summarize, triangulate, write_result

ROOT = DATASETS / "aistplusplus" / "annotations"
LIMBS = list(range(5, 17))  # shoulders to ankles
KNEES = ((11, 13, 15), (12, 14, 16))  # hip, knee, ankle, left then right
SEPARATION_BINS = ((0, 30), (30, 60), (60, 90), (90, 120), (120, 181))
MIN_SCORE = 0.3


def load_cameras(setting: str) -> list[dict[str, np.ndarray]]:
    """Cameras of one AIST++ setting, in centimetres."""
    cameras = []
    for c in json.loads((ROOT / "cameras" / f"{setting}.json").read_text()):
        K = np.array(c["matrix"], dtype=float)
        R, _ = cv2.Rodrigues(np.array(c["rotation"], dtype=float))
        t = np.array(c["translation"], dtype=float)
        cameras.append(
            {
                "K": K,
                "dist": np.array(c["distortions"], dtype=float),
                "P": K @ np.hstack([R, t[:, None]]),
                "center": -R.T @ t,
            }
        )
    return cameras


def undistort(camera: dict[str, np.ndarray], xy: np.ndarray) -> np.ndarray:
    """Undistort (..., 2) pixels."""
    pts = cv2.undistortPoints(xy.reshape(-1, 1, 2), camera["K"], camera["dist"], P=camera["K"])
    return pts.reshape(xy.shape)


def main() -> int:
    """Run the benchmark and write `aist_views.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--every", type=int, default=10, help="use every n-th sequence")
    parser.add_argument("--frame-step", type=int, default=10, help="use every n-th 60 FPS frame")
    args = parser.parse_args()
    mapping = dict(
        line.split() for line in (ROOT / "cameras" / "mapping.txt").read_text().splitlines()
    )
    names = sorted(p.stem for p in (ROOT / "keypoints3d").glob("*.pkl"))[:: args.every]
    stats: dict[str, list[float]] = defaultdict(list)
    frames_used = 0
    for name in names:
        with (ROOT / "keypoints3d" / f"{name}.pkl").open("rb") as f:
            reference = np.asarray(pickle.load(f)["keypoints3d_optim"], dtype=float) * 10  # mm
        path2d = ROOT / "keypoints2d" / f"{name}.pkl"
        if not path2d.exists() or name not in mapping:
            continue
        with path2d.open("rb") as f:
            detections = np.asarray(pickle.load(f)["keypoints2d"], dtype=float)  # (9, T, 17, 3)
        cameras = load_cameras(mapping[name])
        P = np.stack([c["P"] for c in cameras])
        centre = np.nanmean(reference[:, 11:13].mean(1), 0) / 10  # cm, like the cameras
        rays = [(c["center"] - centre) / np.linalg.norm(c["center"] - centre) for c in cameras]
        for t in range(0, min(len(reference), detections.shape[1]), args.frame_step):
            ref = reference[t]
            if np.isnan(ref).any():
                continue
            frames_used += 1
            xy = np.stack([undistort(c, detections[v, t, :, :2]) for v, c in enumerate(cameras)])
            w = np.where(detections[:, t, :, 2] >= MIN_SCORE, detections[:, t, :, 2], 0.0)
            knee_ref = np.array([knee_flexion(*ref[list(j)]) for j in KNEES])
            all_views = triangulate(P, xy, w) * 10
            stats["nine_views_mpjpe_mm"].append(
                np.nanmean(np.linalg.norm(all_views - ref, axis=-1)[LIMBS])
            )
            for v in range(len(cameras)):
                ok = (w[v, [11, 13, 15]] > 0).all(), (w[v, [12, 14, 16]] > 0).all()
                for (hip, knee, ankle), good, truth in zip(KNEES, ok, knee_ref, strict=True):
                    if good:
                        flex = knee_flexion(xy[v, hip], xy[v, knee], xy[v, ankle])
                        stats["single_view_image_plane_knee_deg"].append(abs(flex - truth))
            for a, b in itertools.combinations(range(len(cameras)), 2):
                angle = float(np.degrees(np.arccos(np.clip(np.dot(rays[a], rays[b]), -1, 1))))
                low, high = next(b for b in SEPARATION_BINS if angle < b[1])
                key = f"{low}-{high}deg"
                tri = triangulate(P[[a, b]], xy[[a, b]], w[[a, b]]) * 10
                stats[f"pair_mpjpe_mm_{key}"].append(
                    np.nanmean(np.linalg.norm(tri - ref, axis=-1)[LIMBS])
                )
                for (hip, knee, ankle), truth in zip(KNEES, knee_ref, strict=True):
                    stats[f"pair_knee_deg_{key}"].append(
                        abs(knee_flexion(tri[hip], tri[knee], tri[ankle]) - truth)
                    )
    write_result(
        "aist_views",
        {
            "dataset": "AIST++ (9 cameras, 1920 x 1080, 60 FPS), 2D detections and 3D reference",
            "sequences": len(names),
            "frames": frames_used,
            "min_score": MIN_SCORE,
            "results": {key: summarize(values) for key, values in sorted(stats.items())},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
