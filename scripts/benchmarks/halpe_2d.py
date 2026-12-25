"""2D keypoint accuracy on Halpe-FullBody val (COCO val2017 images) with TensorRT.

For every registered model it reports COCO keypoint AP on the 17 body keypoints
(pycocotools, standard COCO sigmas) and the mean time per image. For Halpe-26
models it also reports foot keypoint accuracy (big toe, small toe, heel) as PCK:
the share of annotated foot keypoints within 0.05 and 0.1 of sqrt(person area),
on people matched to a prediction by body OKS >= 0.5.

    python scripts/benchmarks/halpe_2d.py [--models M ...] [--max-images N]
"""

import argparse
import contextlib
import io
import json
import time

import cv2
import numpy as np
from common import COCO_BODY, DATASETS, MODELS, infer_image, keypoints, load_estimator, write_result
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = DATASETS / "halpe-fullbody"
FEET = (
    "left_big_toe",
    "right_big_toe",
    "left_small_toe",
    "right_small_toe",
    "left_heel",
    "right_heel",
)
FOOT_INDEX = slice(20, 26)  # Halpe order: keypoints 20-25 are the feet
# pycocotools' sigmas for the 17 COCO keypoints.
COCO_SIGMAS = (
    np.array(
        (
            0.26,
            0.25,
            0.25,
            0.35,
            0.35,
            0.79,
            0.79,
            0.72,
            0.72,
            0.62,
            0.62,
            1.07,
            1.07,
            0.87,
            0.87,
            0.89,
            0.89,
        )
    )
    / 10.0
)
AP_NAMES = ("AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75")


def body_ground_truth(halpe: dict) -> COCO:
    """COCO object with only the first 17 (COCO body) keypoints of each annotation."""
    annotations = []
    for a in halpe["annotations"]:
        kp = np.array(a["keypoints"], dtype=float).reshape(-1, 3)[:17]
        annotations.append(
            {**a, "keypoints": kp.ravel().tolist(), "num_keypoints": int((kp[:, 2] > 0).sum())}
        )
    gt = COCO()
    gt.dataset = {
        "images": halpe["images"],
        "annotations": annotations,
        "categories": [{"id": 1, "name": "person", "keypoints": list(COCO_BODY)}],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def oks(pred: np.ndarray, gt: np.ndarray, visible: np.ndarray, area: float) -> float:
    """Object keypoint similarity of (17, 2) predictions against (17, 2) ground truth."""
    if not visible.any():
        return 0.0
    d2 = ((pred - gt) ** 2).sum(-1)
    e = d2 / (2 * (2 * COCO_SIGMAS) ** 2 * (area + np.spacing(1)))
    return float(np.exp(-e)[visible].mean())


def run_model(model: str, halpe: dict, gt_body: COCO, max_images: int | None) -> dict:
    """Run one model over the images and score it."""
    estimator = load_estimator(model)
    images = halpe["images"][:max_images]
    by_image: dict[int, list[dict]] = {}
    for a in halpe["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    detections = []
    foot_errors: list[float] = []
    foot_scale: list[float] = []
    times = []
    for i, image_info in enumerate(images):
        image = cv2.imread(str(ROOT / "images" / "val2017" / image_info["file_name"]))
        start = time.perf_counter()
        persons = infer_image(estimator, image, i)
        times.append(time.perf_counter() - start)
        predictions = []
        for person in persons:
            xy, score = keypoints(person, COCO_BODY)
            flat = np.concatenate([np.nan_to_num(xy), score[:, None]], 1)
            detections.append(
                {
                    "image_id": image_info["id"],
                    "category_id": 1,
                    "keypoints": flat.ravel().round(2).tolist(),
                    "score": float(score.mean()),
                }
            )
            predictions.append((person, xy))
        if person_has_feet(persons):
            for a in by_image.get(image_info["id"], []):
                kp = np.array(a["keypoints"], dtype=float).reshape(-1, 3)
                feet = kp[FOOT_INDEX]
                if a.get("iscrowd") or not (feet[:, 2] > 0).any() or not predictions:
                    continue
                body_visible = kp[:17, 2] > 0
                scores = [oks(xy, kp[:17, :2], body_visible, a["area"]) for _, xy in predictions]
                best = int(np.argmax(scores))
                if scores[best] < 0.5:
                    continue
                pred_feet, _ = keypoints(predictions[best][0], FEET)
                visible = feet[:, 2] > 0
                error = np.linalg.norm(pred_feet[visible] - feet[visible, :2], axis=-1)
                foot_errors.extend(error.tolist())
                foot_scale.extend([np.sqrt(a["area"])] * int(visible.sum()))
    gt = gt_body
    if max_images is not None:
        ids = {im["id"] for im in images}
        gt = body_ground_truth(
            {
                **halpe,
                "images": images,
                "annotations": [a for a in halpe["annotations"] if a["image_id"] in ids],
            }
        )
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(detections) if detections else COCO()
        evaluation = COCOeval(gt, dt, "keypoints")
        evaluation.params.imgIds = [im["id"] for im in images]
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    result = {
        "model_id": estimator.model_id,
        "images": len(images),
        "people_predicted": len(detections),
        "body17": {
            name: round(float(v), 3)
            for name, v in zip(AP_NAMES, evaluation.stats[[0, 1, 2, 3, 4, 5, 6, 7]], strict=True)
        },
        "ms_per_image": {
            "mean": round(1000 * float(np.mean(times)), 1),
            "p90": round(1000 * float(np.percentile(times, 90)), 1),
        },
    }
    if foot_errors:
        relative = np.array(foot_errors) / np.array(foot_scale)
        result["feet"] = {
            "keypoints": len(foot_errors),
            "pck_0.05": round(float((relative < 0.05).mean()), 3),
            "pck_0.1": round(float((relative < 0.1).mean()), 3),
            "median_error_px": round(float(np.median(foot_errors)), 1),
        }
    return result


def person_has_feet(persons: list) -> bool:
    """Whether the model outputs foot keypoints."""
    return bool(persons) and persons[0].skeleton == "halpe26"


def main() -> int:
    """Run the benchmark and write `halpe_2d.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--max-images", type=int, help="limit the images, for a quick run")
    args = parser.parse_args()
    halpe = json.loads((ROOT / "annotations" / "halpe_val_v1.json").read_text())
    gt_body = body_ground_truth(halpe)
    results = [run_model(model, halpe, gt_body, args.max_images) for model in args.models]
    write_result(
        "halpe_2d",
        {
            "dataset": "Halpe-FullBody val (COCO val2017 images)",
            "runtime": "TensorRT engines from FP32 graphs (TF32 allowed), batch 1",
            "models": results,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
