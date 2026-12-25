"""2D accuracy and triangulation on MADS (martial arts, dance and sports), three calibrated views.

MADS has three synchronized, calibrated 512 x 384 cameras at 15 FPS and 3D joints from
motion capture (15 joints, millimetres). For each model and sequence it measures:

- 2D: pixel error and PCK@0.2 of torso length against the ground truth projected into
  each view (lens distortion included), for the 12 limb joints;
- 3D: our 2D keypoints undistorted and triangulated from all three views and from each
  camera pair; MPJPE in mm and the 3D knee-flexion error, both raw and after removing
  each joint's mean offset over the category (mocap joint centres and image keypoints
  mark different points, as MADS's JointReplace.m allows for);
- single view, for contrast: the image-plane knee flexion against the 3D ground truth,
  from our keypoints and from the ground truth projected into the view (geometry only).

The subject is the detection whose box best overlaps the projected ground truth.

    python scripts/benchmarks/mads.py [--models M ...] [--step 3] [--quick]
"""

import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import scipy.io
from common import (
    DATASETS,
    MODELS,
    infer_image,
    keypoints,
    knee_flexion,
    load_estimator,
    summarize,
    triangulate,
    write_result,
)

ROOT = DATASETS / "mads" / "multiview" / "MADS" / "multi_view_data"
CATEGORIES = ("Kata", "Taichi", "HipHop", "Jazz", "Sports")
# MADS ground-truth rows (bodypose2pose.m) for each COCO keypoint we compare.
JOINTS = {
    "left_hip": 2,
    "left_knee": 3,
    "left_ankle": 4,
    "right_hip": 5,
    "right_knee": 6,
    "right_ankle": 7,
    "left_shoulder": 8,
    "left_elbow": 9,
    "left_wrist": 10,
    "right_shoulder": 11,
    "right_elbow": 12,
    "right_wrist": 13,
}
NAMES = tuple(JOINTS)
NECK, PELVIS = 0, 1
MIN_SCORE = 0.3


def load_camera(path: Path) -> dict[str, np.ndarray]:
    """Read a Bouguet calibration: intrinsics, distortion and world-to-camera pose (mm)."""
    m = scipy.io.loadmat(path)
    rvec = m["om_ext"].astype(float).ravel()
    tvec = m["T_ext"].astype(float).ravel()
    K = m["KK"].astype(float)
    R, _ = cv2.Rodrigues(rvec)
    return {
        "K": K,
        "dist": m["kc"].astype(float).ravel(),
        "rvec": rvec,
        "tvec": tvec,
        "P": K @ np.hstack([R, tvec[:, None]]),
        "center": -R.T @ tvec,
    }


def load_ground_truth(path: Path) -> np.ndarray:
    """(T, 15, 3) joints in mm; frames with NaN are invalid.

    Kata and Taichi store 15 joints. The other categories store the 19 joints of the
    MADS README, which add a foot and a hand per side; those four are dropped.
    """
    cells = scipy.io.loadmat(path)["GTpose2"].ravel()
    out = np.full((len(cells), 15, 3), np.nan)
    for i, cell in enumerate(cells):
        cell = np.asarray(cell, dtype=float)
        if cell.shape == (19, 3):
            cell = cell[[0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18]]
        if cell.shape == (15, 3):
            out[i] = cell
    return out


def sequences() -> list[tuple[str, str]]:
    """(category, sequence) pairs, from the ground-truth file names."""
    found = []
    for category in CATEGORIES:
        for gt in sorted((ROOT / category).glob(f"{category}_*_GT.mat")):
            found.append((category, gt.name[len(category) + 1 : -len("_GT.mat")]))
    return found


def project(camera: dict[str, np.ndarray], points: np.ndarray) -> np.ndarray:
    """Project (J, 3) mm world points to distorted pixels."""
    xy, _ = cv2.projectPoints(points, camera["rvec"], camera["tvec"], camera["K"], camera["dist"])
    return xy.reshape(-1, 2)


def undistort(camera: dict[str, np.ndarray], xy: np.ndarray) -> np.ndarray:
    """Remove lens distortion from (J, 2) pixels, keeping NaN."""
    out = np.full_like(xy, np.nan)
    ok = ~np.isnan(xy).any(-1)
    if ok.any():
        pts = cv2.undistortPoints(
            xy[ok].reshape(-1, 1, 2), camera["K"], camera["dist"], P=camera["K"]
        )
        out[ok] = pts.reshape(-1, 2)
    return out


def pick_subject(persons: list, gt_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Keypoints of the person whose box overlaps the projected ground truth most."""
    lo, hi = np.nanmin(gt_xy, 0), np.nanmax(gt_xy, 0)
    best, best_iou = None, 0.0
    for person in persons:
        x1, y1, x2, y2 = person.bbox_xyxy
        ix = max(0.0, min(x2, hi[0]) - max(x1, lo[0]))
        iy = max(0.0, min(y2, hi[1]) - max(y1, lo[1]))
        inter = ix * iy
        union = (x2 - x1) * (y2 - y1) + (hi - lo).prod() - inter
        if union > 0 and inter / union > best_iou:
            best, best_iou = person, inter / union
    return None if best is None else keypoints(best, NAMES)


def run_model(model: str, step: int, quick: bool) -> dict:
    """Estimate 2D poses on every `step`-th frame of every view, then score 2D and 3D."""
    estimator = load_estimator(model)
    per_category: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    chosen = sequences()
    if quick:
        chosen = [next(s for s in chosen if s[0] == c) for c in CATEGORIES]
    for category, seq in chosen:
        cameras = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
        gt = load_ground_truth(ROOT / category / f"{category}_{seq}_GT.mat")
        captures = [
            cv2.VideoCapture(str(ROOT / category / f"{category}_{seq}_C{v}.avi")) for v in range(3)
        ]
        stats = per_category[category]
        for t in range(len(gt)):
            images = [capture.read()[1] for capture in captures]
            if t % step or np.isnan(gt[t]).any() or any(im is None for im in images):
                continue
            joints_gt = gt[t][list(JOINTS.values())]
            knee_gt = knee_flexion(gt[t][[2, 5]], gt[t][[3, 6]], gt[t][[4, 7]])  # left, right
            stats["gt"].append(joints_gt)
            views_xy, views_w = [], []
            for v, (camera, image) in enumerate(zip(cameras, images, strict=True)):
                gt_xy = project(camera, joints_gt)
                knee_projected = knee_flexion(gt_xy[[0, 3]], gt_xy[[1, 4]], gt_xy[[2, 5]])
                stats[f"projection_only_knee_view{v}_deg"].extend(np.abs(knee_projected - knee_gt))
                torso = np.linalg.norm(np.diff(project(camera, gt[t][[NECK, PELVIS]]), axis=0))
                picked = pick_subject(infer_image(estimator, image, t * 3 + v), gt_xy)
                if picked is None:
                    stats["missed"].append(1)
                    views_xy.append(np.full((len(NAMES), 2), np.nan))
                    views_w.append(np.zeros(len(NAMES)))
                    continue
                xy, score = picked
                error = np.linalg.norm(xy - gt_xy, axis=-1)
                stats["px_error"].extend(error[score >= MIN_SCORE])
                stats["pck"].extend((error < 0.2 * torso)[score >= MIN_SCORE])
                stats["detected"].append(float((score >= MIN_SCORE).mean()))
                for name, e, s in zip(NAMES, error, score, strict=True):
                    if s >= MIN_SCORE:
                        stats[f"px_{name}"].append(e)
                knee2d = knee_flexion(xy[[0, 3]], xy[[1, 4]], xy[[2, 5]])
                ok = (score[[1, 4]] >= MIN_SCORE) & (score[[0, 3]] >= MIN_SCORE)
                stats[f"image_plane_knee_view{v}_deg"].extend(np.abs(knee2d - knee_gt)[ok])
                views_xy.append(undistort(camera, xy))
                views_w.append(np.where(score >= MIN_SCORE, score, 0.0))
            P = np.stack([c["P"] for c in cameras])
            xy, w = np.stack(views_xy), np.stack(views_w)
            for label, use in [
                ("3views", (0, 1, 2)),
                *((f"views{a}{b}", (a, b)) for a, b in itertools.combinations(range(3), 2)),
            ]:
                use = list(use)
                stats[f"tri_{label}"].append(triangulate(P[use], xy[use], w[use]))
        for capture in captures:
            capture.release()
    return {
        "model_id": estimator.model_id,
        "categories": {c: _summarize(s) for c, s in per_category.items()},
    }


def _knees(joints: np.ndarray) -> np.ndarray:
    """(F, 2) left and right knee flexion of (F, J, 3) joints in NAMES order."""
    return knee_flexion(joints[:, [0, 3]], joints[:, [1, 4]], joints[:, [2, 5]])


def _summarize(stats: dict[str, list]) -> dict[str, object]:
    gt = np.stack(stats["gt"])
    out: dict[str, object] = {
        "frames": len(gt),
        "views_without_subject": len(stats.get("missed", [])),
        "keypoints_above_min_score": round(float(np.mean(stats["detected"])), 3),
        "pck_0.2_torso": round(float(np.mean(stats["pck"])), 3),
        "px_error": summarize(stats["px_error"]),
        "px_error_by_joint": {n: summarize(stats[f"px_{n}"]).get("median") for n in NAMES},
    }
    for key in sorted(k for k in stats if "_knee_view" in k):
        out[key] = summarize(stats[key])
    for key in sorted(k for k in stats if k.startswith("tri_")):
        tri = np.stack(stats[key])  # (F, J, 3)
        # Mocap joint centres and image keypoints mark different points; remove the mean
        # offset of each joint over the category, as MADS's JointReplace.m does.
        corrected = tri - np.nanmean(tri - gt, axis=0)
        name = key[len("tri_") :]
        out[f"{name}_mpjpe_mm"] = summarize(np.nanmean(np.linalg.norm(tri - gt, axis=-1), 1))
        out[f"{name}_mpjpe_offset_removed_mm"] = summarize(
            np.nanmean(np.linalg.norm(corrected - gt, axis=-1), 1)
        )
        out[f"{name}_knee_deg"] = summarize(np.abs(_knees(tri) - _knees(gt)))
        out[f"{name}_knee_offset_removed_deg"] = summarize(np.abs(_knees(corrected) - _knees(gt)))
    return out


def camera_separation() -> dict[str, dict[str, float]]:
    """Angle between each pair of camera viewing rays to the scene centre, per category."""
    out = {}
    for category in CATEGORIES:
        cams = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
        gt = load_ground_truth(next((ROOT / category).glob("*_GT.mat")))
        centre = np.nanmean(gt[:, PELVIS], axis=0)
        rays = [(c["center"] - centre) / np.linalg.norm(c["center"] - centre) for c in cams]
        out[category] = {
            f"views{a}{b}": round(float(np.degrees(np.arccos(np.dot(rays[a], rays[b])))), 1)
            for a, b in itertools.combinations(range(3), 2)
        }
    return out


def main() -> int:
    """Run the benchmark and write `mads.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--step", type=int, default=3, help="use every n-th frame (15 FPS video)")
    parser.add_argument("--quick", action="store_true", help="first sequence of each category only")
    args = parser.parse_args()
    write_result(
        "mads",
        {
            "dataset": "MADS multi-view, 3 calibrated 512 x 384 views at 15 FPS",
            "frame_step": args.step,
            "min_score": MIN_SCORE,
            "camera_separation_deg": camera_separation(),
            "models": [run_model(m, args.step, args.quick) for m in args.models],
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
