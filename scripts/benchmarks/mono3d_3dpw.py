"""Monocular 3D against image-plane angles in everyday scenes (3DPW test split, #99).

3DPW films people outdoors with a moving phone camera and gives SMPL joints fitted
with body-worn IMUs. For every person on every ``--frame-step``-th frame with a valid
camera pose it scores, against the SMPL joints in the camera frame:

- image plane: the package's ``compute_angles`` on RTMPose-m keypoints;
- monocular 3D: FMPose3D and MotionAGFormer-XS lifting the same keypoints (run on
  every frame, so MotionAGFormer has its 27-frame window), and InstantHMR and
  RTMW3D-x on the RTMPose detector's box.

Each person is the detection whose box best overlaps their projected SMPL joints.
SMPL joints are not image keypoints, so expect an offset, largest at the hips; the
``offset removed`` values take it out (see mono3d.score). Intermediate results are
cached under ``$KINLAB_BENCH_RESULTS/cache/mono3d_3dpw``.

    python scripts/benchmarks/mono3d_3dpw.py [--frame-step 10] [--max-sequences N]
"""

import argparse
import gc
import pickle
from collections import defaultdict

import cv2
import numpy as np
from common import (
    COCO_BODY,
    DATASETS,
    RESULTS,
    infer_image,
    keypoints,
    load_estimator,
    summarize,
    write_result,
)
from mono3d import (
    RTMW3D,
    FMPose3D,
    InstantHMR,
    MotionAGFormer,
    hips,
    image_plane_flexion,
    knees,
    score,
)

ROOT = DATASETS / "3dpw"
CACHE = RESULTS / "cache" / "mono3d_3dpw"
MODEL = "rtmpose-m-halpe26-4d3e73dd"
SMPL_IDX = [1, 4, 7, 2, 5, 8, 16, 18, 20, 17, 19, 21]  # mono3d.NAMES order
MIN_SCORE = 0.3
LIFTERS = {"fmpose3d": FMPose3D, "motionagformer-xs": MotionAGFormer}
IMAGE_MODELS = {
    "instanthmr-medium-commercial-fit1": lambda: InstantHMR("medium-commercial"),
    "instanthmr-medium-fit1": lambda: InstantHMR("medium"),
    "rtmw3d-x": RTMW3D,
}


def load(path) -> dict:
    with path.open("rb") as f:
        seq = pickle.load(f, encoding="latin1")
    K = np.asarray(seq["cam_intrinsics"], dtype=float)
    poses = np.asarray(seq["cam_poses"], dtype=float)
    actors = []
    for a, joints in enumerate(seq["jointPositions"]):
        joints = np.asarray(joints, dtype=float).reshape(len(joints), 24, 3)
        cam = np.einsum("tij,tkj->tki", poses[:, :3, :3], joints) + poses[:, None, :3, 3]
        valid = np.asarray(seq["campose_valid"][a], dtype=bool)
        actors.append({"cam": cam * 1000.0, "valid": valid})  # millimetres, camera frame
    return {"name": seq["sequence"], "K": K, "actors": actors, "frames": len(poses)}


def _box(K: np.ndarray, cam: np.ndarray) -> np.ndarray:
    uv = cam @ K.T
    uv = uv[:, :2] / uv[:, 2:3]
    return np.r_[uv.min(0), uv.max(0)]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def collect_2d(seq: dict, estimator) -> None:
    path = CACHE / f"{seq['name']}_2d.npz"
    if path.exists():
        return
    n, T = len(seq["actors"]), seq["frames"]
    xy = np.full((n, T, 17, 2), np.nan, np.float32)
    sc = np.zeros((n, T, 17), np.float32)
    box = np.full((n, T, 4), np.nan, np.float32)
    size = None
    for t in range(T):
        image = cv2.imread(str(ROOT / "imageFiles" / seq["name"] / f"image_{t:05d}.jpg"))
        if image is None:
            continue
        size = (image.shape[1], image.shape[0])
        persons = infer_image(estimator, image, t)
        for a, actor in enumerate(seq["actors"]):
            if not actor["valid"][t] or not persons:
                continue
            target = _box(seq["K"], actor["cam"][t] / 1000.0)
            best = max(persons, key=lambda p: _iou(np.asarray(p.bbox_xyxy), target))
            if _iou(np.asarray(best.bbox_xyxy), target) > 0.1:
                xy[a, t], sc[a, t] = keypoints(best, COCO_BODY)
                box[a, t] = best.bbox_xyxy
    np.savez(path, xy=xy, score=sc, box=box, size=np.array(size))


def _filled(xy: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(xy).any((-1, -2))
    if not valid.any():
        return np.zeros_like(xy), sc
    idx = np.maximum.accumulate(np.where(valid, np.arange(len(xy)), -1))
    idx[idx < 0] = np.flatnonzero(valid)[0]
    return xy[idx], np.where(valid[:, None], sc, 0.0)


def main() -> int:
    """Run the benchmark and write `mono3d_3dpw.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-step", type=int, default=10)
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--methods", nargs="+", default=[*LIFTERS, *IMAGE_MODELS])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "sequenceFiles" / "test").glob("*.pkl"))[: args.max_sequences]
    seqs = [load(p) for p in paths]

    estimator = None
    for seq in seqs:
        if not (CACHE / f"{seq['name']}_2d.npz").exists():
            estimator = estimator or load_estimator(MODEL)
            collect_2d(seq, estimator)
            print(f"2D {seq['name']}", flush=True)
    del estimator
    gc.collect()

    for name in [m for m in LIFTERS if m in args.methods]:
        model = None
        for seq in seqs:
            path = CACHE / f"{seq['name']}_{name}.npz"
            if path.exists():
                continue
            model = model or LIFTERS[name]()
            d = np.load(CACHE / f"{seq['name']}_2d.npz")
            out = np.full((len(seq["actors"]), seq["frames"], 12, 3), np.nan, np.float32)
            for a, actor in enumerate(seq["actors"]):
                only = np.array(
                    [t for t in range(0, seq["frames"], args.frame_step) if actor["valid"][t]]
                )
                if len(only):
                    xy, sc = _filled(d["xy"][a], d["score"][a])
                    out[a, only] = model.lift(xy, sc, tuple(d["size"]), only=only)
            np.savez(path, joints=out)
        del model
        gc.collect()

    for name in [m for m in IMAGE_MODELS if m in args.methods]:
        model = None
        for seq in seqs:
            path = CACHE / f"{seq['name']}_{name}.npz"
            if path.exists():
                continue
            model = model or IMAGE_MODELS[name]()
            d = np.load(CACHE / f"{seq['name']}_2d.npz")
            out = np.full((len(seq["actors"]), seq["frames"], 12, 3), np.nan, np.float32)
            for t in range(0, seq["frames"], args.frame_step):
                if np.isnan(d["box"][:, t]).all():
                    continue
                image = cv2.imread(str(ROOT / "imageFiles" / seq["name"] / f"image_{t:05d}.jpg"))
                for a in range(len(seq["actors"])):
                    box = d["box"][a, t]
                    if np.isnan(box).any():
                        continue
                    if name.startswith("instanthmr"):
                        out[a, t] = model.predict(image, box, focal=float(seq["K"][0, 0]))
                    else:
                        out[a, t] = model.predict(image, box, seq["K"])
            np.savez(path, joints=out)
        del model
        gc.collect()

    stats: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    gt_all, preds_all, ip_all = [], defaultdict(list), []
    for seq in seqs:
        d = np.load(CACHE / f"{seq['name']}_2d.npz")
        preds = {
            m: np.load(CACHE / f"{seq['name']}_{m}.npz")["joints"]
            for m in [*LIFTERS, *IMAGE_MODELS]
            if m in args.methods
        }
        for a, actor in enumerate(seq["actors"]):
            for t in range(0, seq["frames"], args.frame_step):
                if not actor["valid"][t] or np.isnan(d["xy"][a, t]).any():
                    continue
                gt = actor["cam"][t][SMPL_IDX]
                gt_all.append(gt)
                for m, p in preds.items():
                    preds_all[m].append(p[a, t])
                points = {
                    k: d["xy"][a, t, i]
                    for i, k in enumerate(COCO_BODY)
                    if d["score"][a, t, i] >= MIN_SCORE
                }
                ip_all.append(image_plane_flexion(points))
    gt = np.stack(gt_all)
    ip = np.array(ip_all)
    stats["image-plane"]["knee_deg"] = np.abs(ip[:, 0] - knees(gt)).ravel()
    stats["image-plane"]["hip_deg"] = np.abs(ip[:, 1] - hips(gt)).ravel()
    for m, p in preds_all.items():
        stats[m].update(score(np.stack(p), gt, align=True))
    write_result(
        "mono3d_3dpw",
        {
            "dataset": "3DPW test split (moving phone camera, SMPL joints from IMUs), mm",
            "keypoints_2d": MODEL,
            "sequences": len(seqs),
            "frame_step": args.frame_step,
            "person_frames_scored": len(gt),
            "methods": {m: {k: summarize(v) for k, v in s.items()} for m, s in stats.items()},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
