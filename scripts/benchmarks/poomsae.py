"""Offline pipeline on the Mendeley Taekwondo poomsae videos (Taegeuk 1-8, front and side).

Runs the same path as `kinlab analyze` (VideoFileSource, pose model, SubjectSelector,
compute_angles) on all 16 1080p videos and reports, per model and view:

- throughput in frames per second, from decoding to angles;
- the share of frames with a valid hip and knee angle;
- agreement with the dataset's MediaPipe keypoints (12 joints): the median distance,
  and the share within 0.1 of torso length. MediaPipe is another model, not ground
  truth, so this is agreement, not accuracy;
- the difference between the knee flexion seen from the front and from the side at the
  same moment, for forms whose two videos have the same length.

    python scripts/benchmarks/poomsae.py [--models M ...]
"""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from common import DATASETS, MODELS, keypoints, load_estimator, summarize, write_result

from kinematics_lab.analysis.offline import OfflineRunStats, analyze_offline
from kinematics_lab.capture.base import CameraSettings, opened
from kinematics_lab.capture.file_source import VideoFileSource
from kinematics_lab.pose.base import PoseEstimator
from kinematics_lab.tracking.subject_selector import SubjectSelector

ROOT = DATASETS / "tkd-poomsae-mendeley" / "Data"
FORMS = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th")
MEDIAPIPE = {
    "L_shoulder": "left_shoulder",
    "R_shoulder": "right_shoulder",
    "L_elbow": "left_elbow",
    "R_elbow": "right_elbow",
    "L_wrist": "left_wrist",
    "R_wrist": "right_wrist",
    "L_hip": "left_hip",
    "R_hip": "right_hip",
    "L_knee": "left_knee",
    "R_knee": "right_knee",
    "L_ankle": "left_ankle",
    "R_ankle": "right_ankle",
}
NAMES = tuple(MEDIAPIPE.values())
MIN_SCORE = 0.3
MEDIAPIPE_MIN_SCORE = 0.5


def analyse_video(estimator: PoseEstimator, form: str, view: str) -> dict[str, object]:
    """Run one video and compare it with the dataset's MediaPipe keypoints."""
    video = ROOT / "video" / f"Taegeuk_{form}" / view / f"{form}_{view}.mp4"
    table = pd.read_csv(ROOT / "annotations" / f"Taegeuk_{form}" / view / f"{form}_{view}.csv")
    source = VideoFileSource(video, camera_id=view.lower(), session_id=f"taegeuk-{form}")
    stats = OfflineRunStats()
    knees: dict[int, float] = {}
    distances, within, valid = [], [], defaultdict(int)
    with opened(source, CameraSettings()) as info:
        selector = SubjectSelector((info.width, info.height))
        width, height = info.width, info.height
        rows = table.set_index("frame_index")
        for frame in analyze_offline(source, estimator, selector, stats, min_score=MIN_SCORE):
            for angle in frame.angles:
                valid[angle.name] += angle.valid
            if frame.subject is None or frame.frame_id not in rows.index:
                continue
            knee = next(a for a in frame.angles if a.name == "knee_flexion_R")
            if knee.valid:
                knees[frame.frame_id] = knee.value_deg
            row = rows.loc[frame.frame_id]
            mp = np.array([[row[f"{k}_x"] * width, row[f"{k}_y"] * height] for k in MEDIAPIPE])
            mp_score = np.array([row[f"{k}_score"] for k in MEDIAPIPE])
            ours, score = keypoints(frame.subject, NAMES)
            torso = np.linalg.norm(mp[[0, 1]].mean(0) - mp[[6, 7]].mean(0))
            both = (score >= MIN_SCORE) & (mp_score >= MEDIAPIPE_MIN_SCORE) & np.isfinite(mp).all(1)
            d = np.linalg.norm(ours - mp, axis=-1)[both]
            distances.extend(d)
            if np.isfinite(torso) and torso > 0:
                within.extend(d < 0.1 * torso)
    return {
        "frames": stats.frames,
        "throughput_fps": stats.throughput_fps,
        "no_subject": stats.no_subject,
        "valid": {name: count / max(stats.frames, 1) for name, count in valid.items()},
        "distances": distances,
        "within": within,
        "knees": knees,
    }


def main() -> int:
    """Run the benchmark and write `poomsae.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--forms", nargs="+", default=list(FORMS), choices=FORMS)
    args = parser.parse_args()
    results = []
    for model in args.models:
        estimator = load_estimator(model)
        runs = {
            (form, view): analyse_video(estimator, form, view)
            for form in args.forms
            for view in ("Frontal", "Lateral")
        }
        by_view = {}
        for view in ("Frontal", "Lateral"):
            mine = [r for (_, v), r in runs.items() if v == view]
            frames = sum(r["frames"] for r in mine)
            by_view[view] = {
                "frames": frames,
                "throughput_fps": summarize([r["throughput_fps"] for r in mine]),
                "no_subject_share": round(sum(r["no_subject"] for r in mine) / frames, 4),
                "valid_share": {
                    name: round(float(np.mean([r["valid"].get(name, 0.0) for r in mine])), 3)
                    for name in (
                        "hip_flexion_L",
                        "hip_flexion_R",
                        "knee_flexion_L",
                        "knee_flexion_R",
                    )
                },
                "mediapipe_distance_px": summarize(np.concatenate([r["distances"] for r in mine])),
                "mediapipe_within_0.1_torso": round(
                    float(np.mean(np.concatenate([r["within"] for r in mine]))), 3
                ),
            }
        front_vs_side = []
        for form in args.forms:
            front, side = runs[(form, "Frontal")], runs[(form, "Lateral")]
            if abs(front["frames"] - side["frames"]) > 2:
                continue  # the two videos are not aligned frame by frame
            shared = front["knees"].keys() & side["knees"].keys()
            front_vs_side.extend(abs(front["knees"][f] - side["knees"][f]) for f in shared)
        results.append(
            {
                "model_id": estimator.model_id,
                "views": by_view,
                "right_knee_front_vs_side_deg": summarize(front_vs_side),
            }
        )
    write_result(
        "poomsae",
        {
            "dataset": "Taekwondo Poomsae (8 forms), Mendeley bjy7vr4xkt v1, 1080p, 30 FPS",
            "min_score": MIN_SCORE,
            "mediapipe_min_score": MEDIAPIPE_MIN_SCORE,
            "models": results,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
