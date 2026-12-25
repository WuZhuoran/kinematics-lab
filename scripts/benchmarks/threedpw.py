"""Image-plane versus 3D knee angles in everyday scenes (3DPW test split).

3DPW films people outdoors with a moving phone camera and gives each person's SMPL
joints in 3D, with the camera pose for every frame. On the test split it reports:

- geometry only: the knee flexion of the ground-truth joints projected into the image,
  against the 3D knee flexion, for every valid frame;
- model and geometry: the knee flexion of one model's 2D keypoints on every n-th frame
  against the 3D knee flexion, and the model's pixel error against the projected joints
  for knees, ankles, elbows and wrists. SMPL joints are not image keypoints, so hips and
  shoulders are left out and the pixel errors include a definition offset.

    python scripts/benchmarks/threedpw.py [--model M] [--frame-step 10]
"""

import argparse
import pickle
from collections import defaultdict

import cv2
import numpy as np
from common import (
    DATASETS,
    infer_image,
    keypoints,
    knee_flexion,
    load_estimator,
    summarize,
    write_result,
)

ROOT = DATASETS / "3dpw"
LEG_NAMES = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
COMPARED = {
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
}
LEGS = ((1, 4, 7), (2, 5, 8))  # SMPL hip, knee, ankle; left then right
MIN_SCORE = 0.3


def project(K: np.ndarray, pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project (J, 3) world points with a 4x4 world-to-camera pose."""
    cam = points @ pose[:3, :3].T + pose[:3, 3]
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:3]


def main() -> int:
    """Run the benchmark and write `threedpw.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="rtmpose-m-halpe26-4d3e73dd")
    parser.add_argument("--frame-step", type=int, default=10)
    args = parser.parse_args()
    estimator = load_estimator(args.model)
    stats: dict[str, list[float]] = defaultdict(list)
    sequences = sorted((ROOT / "sequenceFiles" / "test").glob("*.pkl"))
    for path in sequences:
        with path.open("rb") as f:
            seq = pickle.load(f, encoding="latin1")
        K = np.asarray(seq["cam_intrinsics"], dtype=float)
        poses = np.asarray(seq["cam_poses"], dtype=float)
        for actor, joints in enumerate(seq["jointPositions"]):
            joints = np.asarray(joints, dtype=float).reshape(len(joints), 24, 3)
            valid = np.asarray(seq["campose_valid"][actor], dtype=bool)
            for t in np.flatnonzero(valid):
                xy = project(K, poses[t], joints[t])
                knee3d = np.array([knee_flexion(*joints[t][list(leg)]) for leg in LEGS])
                knee2d = np.array([knee_flexion(*xy[list(leg)]) for leg in LEGS])
                stats["geometry_knee_deg"].extend(np.abs(knee2d - knee3d))
                if t % args.frame_step:
                    continue
                image_path = ROOT / "imageFiles" / seq["sequence"] / f"image_{t:05d}.jpg"
                image = cv2.imread(str(image_path))
                if image is None:
                    continue
                persons = infer_image(estimator, image, t)
                lo, hi = xy.min(0), xy.max(0)
                best, best_iou = None, 0.1
                for person in persons:
                    x1, y1, x2, y2 = person.bbox_xyxy
                    inter = max(0, min(x2, hi[0]) - max(x1, lo[0])) * max(
                        0, min(y2, hi[1]) - max(y1, lo[1])
                    )
                    union = (x2 - x1) * (y2 - y1) + (hi - lo).prod() - inter
                    if inter / union > best_iou:
                        best, best_iou = person, inter / union
                if best is None:
                    stats["missed"].append(1)
                    continue
                stats["matched"].append(1)
                names = tuple(COMPARED)
                ours, score = keypoints(best, names)
                for name, (o, s) in zip(names, zip(ours, score, strict=True), strict=True):
                    if s >= MIN_SCORE:
                        stats[f"px_{name}"].append(float(np.linalg.norm(o - xy[COMPARED[name]])))
                legs, legs_score = keypoints(best, LEG_NAMES)
                for side, (h, k, a) in enumerate(((0, 2, 4), (1, 3, 5))):
                    if (legs_score[[h, k, a]] >= MIN_SCORE).all():
                        model_knee = knee_flexion(legs[h], legs[k], legs[a])
                        stats["model_knee_deg"].append(abs(model_knee - knee3d[side]))
                        stats["geometry_knee_same_frames_deg"].append(
                            abs(knee2d[side] - knee3d[side])
                        )
    write_result(
        "threedpw",
        {
            "dataset": "3DPW test split (moving phone camera, SMPL joints)",
            "model_id": estimator.model_id,
            "sequences": len(sequences),
            "frame_step": args.frame_step,
            "people_matched": len(stats.pop("matched", [])),
            "people_missed": len(stats.pop("missed", [])),
            "results": {key: summarize(values) for key, values in sorted(stats.items())},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
