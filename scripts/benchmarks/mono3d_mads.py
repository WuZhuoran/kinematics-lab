"""Monocular 3D against image-plane angles and triangulation on MADS (#99).

Every method is scored on the same frames (every ``--step``-th frame with valid motion
capture) against MADS motion capture (mm), for the 12 limb joints of mads.py:

- image plane: the package's ``compute_angles`` on RTMPose-m keypoints, per view;
- monocular 3D, per view: FMPose3D and MotionAGFormer-XS lifting the same RTMPose-m
  keypoints (undistorted), InstantHMR and RTMW3D-x on the RTMPose detector's box;
- triangulation of the same keypoints from all three views and from each pair.

Knee and hip flexion errors are given raw and with each joint's mean offset over the
category removed (motion-capture joint centres and image keypoints mark different
points; see spec 09); PA-MPJPE in mm. The subject is the detection whose box best
overlaps the projected motion capture. Intermediate results are cached under
``$KINLAB_BENCH_RESULTS/cache/mono3d_mads`` so an interrupted run resumes.

    python scripts/benchmarks/mono3d_mads.py [--step 5] [--quick] [--methods ...]
"""

import argparse
import gc
import itertools
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from common import (
    COCO_BODY,
    RESULTS,
    infer_image,
    keypoints,
    load_estimator,
    summarize,
    triangulate,
    write_result,
)
from mads import (
    CATEGORIES,
    JOINTS,
    ROOT,
    load_camera,
    load_ground_truth,
    project,
    sequences,
    undistort,
)
from mono3d import (
    COCO_IDX,
    RTMW3D,
    FMPose3D,
    InstantHMR,
    MotionAGFormer,
    hips,
    image_plane_flexion,
    knees,
    score,
)

MODEL = "rtmpose-m-halpe26-4d3e73dd"
CACHE = RESULTS / "cache" / "mono3d_mads"
GT_ROWS = list(JOINTS.values())
MIN_SCORE = 0.3
LIFTERS = {"fmpose3d": FMPose3D, "motionagformer-xs": MotionAGFormer}
IMAGE_MODELS = {
    "instanthmr-medium-commercial-fit1": lambda: InstantHMR("medium-commercial"),
    "instanthmr-medium-fit1": lambda: InstantHMR("medium"),
    "rtmw3d-x": RTMW3D,
}


def _videos(category: str, seq: str) -> list[cv2.VideoCapture]:
    return [cv2.VideoCapture(str(ROOT / category / f"{category}_{seq}_C{v}.avi")) for v in range(3)]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def collect_2d(category: str, seq: str, estimator) -> Path:
    """RTMPose-m COCO-17 keypoints, scores and box of the subject in every frame of 3 views."""
    path = CACHE / f"{category}_{seq}_2d.npz"
    if path.exists():
        return path
    cameras = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
    gt = load_ground_truth(ROOT / category / f"{category}_{seq}_GT.mat")
    T = len(gt)
    xy = np.full((3, T, 17, 2), np.nan, np.float32)
    sc = np.zeros((3, T, 17), np.float32)
    box = np.full((3, T, 4), np.nan, np.float32)
    for v, capture in enumerate(_videos(category, seq)):
        previous = None
        for t in range(T):
            ok, image = capture.read()
            if not ok:
                break
            persons = infer_image(estimator, image, t * 3 + v)
            if not np.isnan(gt[t]).any():  # match the projected motion capture
                g = project(cameras[v], gt[t][GT_ROWS])
                target = np.r_[g.min(0), g.max(0)]
            elif previous is not None:  # otherwise follow the last chosen box
                target = previous
            else:
                continue
            best = max(persons, key=lambda p: _iou(np.asarray(p.bbox_xyxy), target), default=None)
            if best is None or _iou(np.asarray(best.bbox_xyxy), target) <= 0.1:
                continue
            xy[v, t], sc[v, t] = keypoints(best, COCO_BODY)
            box[v, t] = previous = np.asarray(best.bbox_xyxy, np.float32)
        capture.release()
    np.savez(path, xy=xy, score=sc, box=box)
    return path


def _filled(xy: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill frames without a subject from the nearest earlier (else later) frame."""
    xy, sc = xy.copy(), sc.copy()
    valid = ~np.isnan(xy).any((-1, -2))
    if not valid.any():
        return np.zeros_like(xy), sc
    idx = np.where(valid, np.arange(len(xy)), -1)
    idx = np.maximum.accumulate(idx)
    idx[idx < 0] = np.flatnonzero(valid)[0]
    return xy[idx], np.where(valid[:, None], sc, 0.0)


def run_lifters(items: list[tuple[str, str]], methods: list[str], step: int) -> None:
    """Lift every view's whole 2D sequence; keep the output on the scored frames only."""
    for name in [m for m in LIFTERS if m in methods]:
        model = None
        for category, seq in items:
            path = CACHE / f"{category}_{seq}_{name}.npz"
            if path.exists():
                continue
            model = model or LIFTERS[name]()
            d = np.load(CACHE / f"{category}_{seq}_2d.npz")
            gt = load_ground_truth(ROOT / category / f"{category}_{seq}_GT.mat")
            only = np.array([t for t in range(0, len(gt), step) if not np.isnan(gt[t]).any()])
            cameras = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
            out = np.full((3, len(gt), 12, 3), np.nan, np.float32)
            for v in range(3):
                xy, sc = _filled(d["xy"][v], d["score"][v])
                flat = undistort(cameras[v], xy.reshape(-1, 2)).reshape(xy.shape)
                out[v, only] = model.lift(np.nan_to_num(flat), sc, (512, 384), only=only)
            np.savez(path, joints=out)
        del model
        gc.collect()


def run_image_models(items: list[tuple[str, str]], methods: list[str], step: int) -> None:
    for name in [m for m in IMAGE_MODELS if m in methods]:
        model = None
        for category, seq in items:
            path = CACHE / f"{category}_{seq}_{name}.npz"
            if path.exists():
                continue
            model = model or IMAGE_MODELS[name]()
            d = np.load(CACHE / f"{category}_{seq}_2d.npz")
            gt = load_ground_truth(ROOT / category / f"{category}_{seq}_GT.mat")
            cameras = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
            out = np.full((3, len(gt), 12, 3), np.nan, np.float32)
            for v, capture in enumerate(_videos(category, seq)):
                for t in range(len(gt)):
                    ok, image = capture.read()
                    if not ok:
                        break
                    if t % step or np.isnan(gt[t]).any() or np.isnan(d["box"][v, t]).any():
                        continue
                    box = d["box"][v, t]
                    K = cameras[v]["K"]
                    if name.startswith("instanthmr"):
                        out[v, t] = model.predict(image, box, focal=float(K[0, 0]))
                    else:
                        out[v, t] = model.predict(image, box, K)
                capture.release()
            np.savez(path, joints=out)
        del model
        gc.collect()


def evaluate(items: list[tuple[str, str]], methods: list[str], step: int) -> dict:
    """Score every method on the same frames, per category and over all categories.

    Joint offsets are removed per category, over all its sequences and views, as in
    mads.py; "all" pools the per-category errors.
    """
    pairs: dict[str, dict[str, dict[str, list]]] = defaultdict(
        lambda: defaultdict(lambda: {"pred": [], "gt": []})
    )
    plane: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for category, seq in items:
        gt_all = load_ground_truth(ROOT / category / f"{category}_{seq}_GT.mat")
        cameras = [load_camera(ROOT / category / f"Calib_Cam{v}.mat") for v in range(3)]
        d = np.load(CACHE / f"{category}_{seq}_2d.npz")
        frames = [t for t in range(0, len(gt_all), step) if not np.isnan(gt_all[t]).any()]
        gt = gt_all[frames][:, GT_ROWS]  # (F, 12, 3) mm
        knee_gt, hip_gt = knees(gt), hips(gt)
        has2d = ~np.isnan(d["xy"][:, frames]).any((-1, -2))  # (3, F)
        for name in [m for m in [*LIFTERS, *IMAGE_MODELS] if m in methods]:
            p = np.load(CACHE / f"{category}_{seq}_{name}.npz")["joints"][:, frames]
            for v in range(3):
                pairs[category][name]["pred"].append(
                    np.where(has2d[v][:, None, None], p[v], np.nan)
                )
                pairs[category][name]["gt"].append(gt)
        for v in range(3):  # the package's image-plane angles on raw (distorted) pixels
            for i, t in enumerate(frames):
                if not has2d[v, i]:
                    continue
                points = {
                    n: d["xy"][v, t, j]
                    for j, n in enumerate(COCO_BODY)
                    if d["score"][v, t, j] >= MIN_SCORE
                }
                ip = image_plane_flexion(points)
                plane[category]["knee_deg"].extend(np.abs(ip[0] - knee_gt[i]))
                plane[category]["hip_deg"].extend(np.abs(ip[1] - hip_gt[i]))
        xy = d["xy"][:, frames][:, :, COCO_IDX]  # (3, F, 12, 2)
        sc = d["score"][:, frames][:, :, COCO_IDX]
        w = np.where(sc >= MIN_SCORE, sc, 0.0)
        undist = np.stack(
            [undistort(cameras[v], xy[v].reshape(-1, 2)).reshape(xy[v].shape) for v in range(3)]
        )
        P = np.stack([c["P"] for c in cameras])
        view_sets = {"triangulated-3views": [0, 1, 2]}
        for a, b in itertools.combinations(range(3), 2):
            view_sets[f"triangulated-views{a}{b}"] = [a, b]
        for label, use in view_sets.items():
            tri = np.stack(
                [triangulate(P[use], undist[use][:, i], w[use][:, i]) for i in range(len(frames))]
            )
            pairs[category][label]["pred"].append(tri)
            pairs[category][label]["gt"].append(gt)
        print(f"collected {category} {seq}: {len(frames)} frames", flush=True)
    out: dict[str, dict] = {}
    pooled: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for category in pairs:
        out[category] = {"image-plane": {k: summarize(v) for k, v in plane[category].items()}}
        for k, v in plane[category].items():
            pooled["image-plane"][k].extend(v)
        for name, pg in pairs[category].items():
            pred, gt = np.concatenate(pg["pred"]), np.concatenate(pg["gt"])
            s = score(pred, gt, align=not name.startswith("triangulated"))
            out[category][name] = {k: summarize(v) for k, v in s.items()}
            out[category][name]["frames_scored"] = int((~np.isnan(pred).any((-1, -2))).sum())
            for k, v in s.items():
                pooled[name][k].extend(v)
    out["all"] = {name: {k: summarize(v) for k, v in s.items()} for name, s in pooled.items()}
    return out


def main() -> int:
    """Run the benchmark and write `mono3d_mads.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=5, help="score every n-th frame (15 FPS video)")
    parser.add_argument("--quick", action="store_true", help="first sequence of each category only")
    parser.add_argument("--methods", nargs="+", default=[*LIFTERS, *IMAGE_MODELS])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    items = sequences()
    if args.quick:
        items = [next(s for s in items if s[0] == c) for c in CATEGORIES]
    estimator = None
    for category, seq in items:
        if not (CACHE / f"{category}_{seq}_2d.npz").exists():
            estimator = estimator or load_estimator(MODEL)
            collect_2d(category, seq, estimator)
            print(f"2D {category} {seq}", flush=True)
    del estimator
    gc.collect()
    run_lifters(items, args.methods, args.step)
    run_image_models(items, args.methods, args.step)
    write_result(
        "mono3d_mads" + ("_quick" if args.quick else ""),
        {
            "dataset": "MADS multi-view: 3 calibrated 512 x 384 views at 15 FPS, motion capture",
            "keypoints_2d": MODEL,
            "frame_step": args.step,
            "min_score": MIN_SCORE,
            "sequences": len(items),
            "groups": evaluate(items, args.methods, args.step),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
