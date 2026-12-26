"""Front-kick segmentation and movement accuracy scores on optical motion capture.

Projects the Kyokushin front kicks (mae-geri) into a virtual side camera, adds keypoint
noise, and runs the package's angles, smoothing, segmentation and scoring on the result.
The reference start, peak and end come from the ankle height in 3D
(`mocap_kicks.find_kicks`).

The scores compare kicks in the air with the clean side-on projection: the same kick under
each condition, the same athlete's later kicks, and other athletes' kicks. They show how the
score behaves, not whether it agrees with an instructor (BM-06).

Run in the container (`c3d` is installed per run, see docs/specs/09-public-dataset-benchmarks.md):

    scripts/benchmarks/run-on-jetson.sh front_kicks python front_kicks.py [--max-files N]
"""

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import COCO_BODY, project, summarize, write_result
from mocap_kicks import Trial, find_kicks, kyokushin_paths, load_kyokushin, side_cameras

from kinematics_lab.analysis.comparison import Track
from kinematics_lab.analysis.repetitions import (
    SEGMENTATION_VERSION,
    SIDE_NAMES,
    AngleSample,
    Repetition,
    segment_front_kicks,
)
from kinematics_lab.analysis.scoring import (
    FRONT_KICK_PROFILE,
    RepetitionScore,
    score_repetitions,
)
from kinematics_lab.geometry.angles import (
    ANGLE_NAMES,
    WRAPPING_ANGLES,
    AngleValue,
    compute_angles,
    facing_direction,
    leg_geometry,
)
from kinematics_lab.geometry.filters import fold_hip_degrees, one_euro
from kinematics_lab.pose.base import PersonPose

CONDITIONS = (  # frame rate, keypoint noise (px), camera yaw away from side-on (degrees)
    (60, 0, 0),
    (60, 3, 0),
    (60, 8, 0),
    (30, 3, 0),
    (60, 3, 15),
    (60, 3, 30),
    (60, 3, 45),
)
SAME_KICK_S = 0.15
"""Peaks this close in time are the same kick seen under two conditions."""


@dataclass(frozen=True)
class Recording:
    """One recording segmented under every condition."""

    athlete: str
    in_air: bool
    kicks: int
    found: list[list[tuple[int, int, int]]]  # condition -> offsets of start, peak, end (frames)
    tracks: list[tuple[Track, list[Repetition]]]  # by condition


def to_persons(
    trial: Trial, frames: np.ndarray, camera: np.ndarray, noise_px: float, seed: int
) -> list[PersonPose]:
    """Project the chosen motion-capture frames to noisy COCO-17 keypoints."""
    rng = np.random.default_rng(seed)
    keypoints = np.full((len(frames), len(COCO_BODY), 2), np.nan, dtype=np.float32)
    for k, name in enumerate(COCO_BODY):
        if name in trial.joints:
            uv = project(camera, trial.joints[name][frames])
            keypoints[:, k] = uv + rng.normal(0, noise_px, uv.shape)
    return [
        PersonPose(0, (0, 0, 1, 1), xy, np.isfinite(xy[:, 0]).astype(np.float32), "coco17")
        for xy in keypoints
    ]


def to_track(persons: list[PersonPose], fps: int) -> tuple[Track, list[Repetition]]:
    """Angles, smoothing and segmentation as `kinlab analyze` and `kinlab segment` do them."""
    times = [round(i * 1e9 / fps) for i in range(len(persons))]
    raw = [{a.name: a.value_deg for a in compute_angles(p)} for p in persons]
    smoothed = {}
    for name in ANGLE_NAMES:
        series = [angles[name] for angles in raw]
        smoothed[name] = one_euro(
            times, fold_hip_degrees(series) if name in WRAPPING_ANGLES else series
        )
    samples = [
        AngleSample(
            i, t, [AngleValue(n, v[i], v[i] is not None, None) for n, v in smoothed.items()]
        )
        for i, t in enumerate(times)
    ]
    legs = {side: [leg_geometry(p, side) for p in persons] for side in SIDE_NAMES}
    track = Track(
        frame_ids=np.arange(len(persons)),
        t_s=np.array(times) / 1e9,
        angles={name: np.array(v, dtype=float) for name, v in smoothed.items()},
        ankle_px={s: np.array([g[0] if g else (np.nan,) * 2 for g in v]) for s, v in legs.items()},
        leg_px={s: np.array([g[1] if g else np.nan for g in v]) for s, v in legs.items()},
        facing=np.array([facing_direction(p) for p in persons], dtype=float),
    )
    return track, segment_front_kicks(samples)


def measure(item: tuple[Path, int]) -> Recording | None:
    """Segment one recording under every condition; `None` without usable kicks."""
    path, seed = item
    trial = load_kyokushin(path)
    kicks = sorted(find_kicks(trial), key=lambda k: k[1]) if trial is not None else []
    if trial is None or not kicks:
        return None
    side, _, first_peak, _ = kicks[0]
    yaws = tuple(sorted({yaw for _, _, yaw in CONDITIONS}))
    cameras = dict(zip(yaws, side_cameras(trial, side, first_peak, yaws), strict=True))
    length = len(trial.joints["nose"])
    found, tracks = [], []
    for fps, noise, yaw in CONDITIONS:
        frames = np.round(np.arange(0, length - 1, trial.rate_hz / fps)).astype(int)
        track, reps = to_track(to_persons(trial, frames, cameras[yaw], noise, seed), fps)
        tracks.append((track, reps))
        offsets = []
        for kick_side, *key_frames in kicks:
            start, peak, end = (round(f * fps / trial.rate_hz) for f in key_frames)
            matches = [
                r.frames
                for r in reps
                if r.side == kick_side[0].upper() and r.frames.start < peak <= r.frames.end + 2
            ]
            if len(matches) == 1:
                key = matches[0]
                offsets.append((key.start - start, key.peak - peak, key.end - end))
        found.append(offsets)
    return Recording(path.name.split("-")[3], "-E01-" in path.name, len(kicks), found, tracks)


def summarize_segmentation(recordings: Sequence[Recording], c: int) -> dict[str, object]:
    """Detection counts and absolute boundary offsets for one condition."""
    fps, noise, yaw = CONDITIONS[c]
    offsets_ms = 1000 / fps * np.array([o for r in recordings for o in r.found[c]])
    exact = [len(r.found[c]) == r.kicks == len(r.tracks[c][1]) for r in recordings]
    return {
        "fps": fps,
        "noise_px": noise,
        "yaw_deg": yaw,
        "kicks": sum(r.kicks for r in recordings),
        "found": sum(len(r.found[c]) for r in recordings),
        "extra": sum(len(r.tracks[c][1]) - len(r.found[c]) for r in recordings),
        "recordings_with_exact_count": sum(exact),
        **{
            f"{name}_offset_ms": summarize(np.abs(offsets_ms[:, i]))
            for i, name in enumerate(("start", "peak", "end"))
        },
    }


def same_kick_scores(recordings: Sequence[Recording], c: int) -> list[RepetitionScore]:
    """Each kick under condition `c` scored against its own clean projection."""
    scores = []
    for recording in recordings:
        reference, reference_reps = recording.tracks[0]
        attempt, attempt_reps = recording.tracks[c]
        for rep in attempt_reps:
            peak_s = attempt.time_of(rep.frames.peak)
            for candidate in reference_reps:
                if abs(reference.time_of(candidate.frames.peak) - peak_s) < SAME_KICK_S:
                    scores += score_repetitions(reference, candidate, attempt, [rep])
    return scores


def summarize_scores(scores: Sequence[RepetitionScore]) -> dict[str, object]:
    """Distribution of the scores and of each metric score."""
    scored = [s for s in scores if s.score is not None]
    values = [s.score for s in scored]
    return {
        "repetitions": len(scores),
        "scored": len(scored),
        "p10": round(float(np.percentile(values, 10)), 1),
        **summarize(values),
        "median_metric_scores": {
            name: round(float(np.median([s.metrics[name].score for s in scored])), 1)
            for name in FRONT_KICK_PROFILE.rules
        },
    }


def main() -> int:
    """Run the benchmark and write `front_kicks.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-files", type=int, help="limit the recordings, for a quick run")
    args = parser.parse_args()
    paths = [p for p in kyokushin_paths(None) if "-S02-" in p.name][: args.max_files]
    with ProcessPoolExecutor() as pool:
        recordings = [r for r in pool.map(measure, [(p, i) for i, p in enumerate(paths)]) if r]
    in_air = [r for r in recordings if r.in_air and r.tracks[0][1]]
    later_kicks, other_athletes = [], []
    for reference in in_air:
        track, reps = reference.tracks[0]
        later_kicks += score_repetitions(track, reps[0], *reference.tracks[0])[1:]
        for other in in_air:
            if other.athlete != reference.athlete:
                other_athletes += score_repetitions(track, reps[0], *other.tracks[0])
    write_result(
        "front_kicks",
        {
            "recordings": len(recordings),
            "recordings_in_air": len(in_air),
            "athletes": len({r.athlete for r in recordings}),
            "segmentation_version": SEGMENTATION_VERSION,
            "scoring_profile": FRONT_KICK_PROFILE.version,
            "noise_seed": "recording index",
            "segmentation": [summarize_segmentation(recordings, c) for c in range(len(CONDITIONS))],
            "scores": {
                **{
                    f"same kick, {fps} fps, {noise} px, {yaw} deg": summarize_scores(
                        same_kick_scores(in_air, c)
                    )
                    for c, (fps, noise, yaw) in enumerate(CONDITIONS)
                },
                "same athlete, later kicks": summarize_scores(later_kicks),
                "other athletes": summarize_scores(other_athletes),
            },
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
