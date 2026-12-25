"""Kick kinematics from optical motion capture: timing, view dependence and triangulation.

Uses CMU Graphics Lab BVH kicks and Kyokushin karate C3D files (Plug-in Gait joint
centres). For every kick it measures:

- timing: kick duration, extension time and peak toe speed, as frames and blur per camera;
- single camera: the error of the image-plane hip and knee angles (the package's
  `compute_angles`) against the 3D angles, as the camera turns away from side-on;
- two cameras: the 3D knee-angle error after triangulating noisy 2D points.

Run in the container (`c3d` is installed per run, see docs/specs/09-public-dataset-benchmarks.md):

    python scripts/benchmarks/mocap_kicks.py [--max-files N]
"""

import argparse
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import (
    DATASETS,
    hip_flexion_3d,
    image_plane_angles,
    knee_flexion,
    look_at,
    project,
    read_bvh,
    summarize,
    triangulate,
    write_result,
)
from scipy.signal import find_peaks

YAWS_DEG = (0, 15, 30, 45, 60, 90)
STEREO_DEG = (30, 45, 60, 90)
NOISE_PX = (2.0, 5.0, 10.0)
EXPOSURES_S = (1 / 1000, 1 / 500, 1 / 250, 1 / 120, 1 / 60)
FRAME_RATES = (30, 60, 120)
CAMERA_DISTANCE_M = 4.0
CAMERA_HEIGHT_M = 1.0
FOCAL_PX = 1400.0  # about 69 degrees horizontal field of view at 1920 x 1080
PIXELS_PER_M = FOCAL_PX / CAMERA_DISTANCE_M
SAMPLE_HZ = 50  # frames per second of motion used for the angle and triangulation errors

CMU_TRIALS = {
    "front": ("135_04", "144_05", "144_06", "144_09", "144_10"),
    "roundhouse": ("135_07",),
    "side": ("135_11",),
    "kick (unspecified)": ("74_03", "74_04", "74_05", "74_06"),
}
CMU_JOINTS = {
    "nose": "Head",
    "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm",
    "left_hip": "LeftUpLeg",
    "right_hip": "RightUpLeg",
    "left_knee": "LeftLeg",
    "right_knee": "RightLeg",
    "left_ankle": "LeftFoot",
    "right_ankle": "RightFoot",
    "left_toe": "LeftToeBase",
    "right_toe": "RightToeBase",
}
KYOKUSHIN_TECHNIQUES = {
    "S02": "front (mae-geri)",
    "S03": "roundhouse low (mawashi-geri gedan)",
    "S04": "roundhouse high (mawashi-geri jodan)",
    "S05": "spinning back (ushiro-mawashi-geri)",
}
KYOKUSHIN_JOINTS = {  # Plug-in Gait segment points; every file has these, unlike LHJC etc.
    "left_shoulder": "LHUP",  # humerus proximal = shoulder joint centre
    "right_shoulder": "RHUP",
    "left_hip": "LFEP",  # femur proximal = hip joint centre
    "right_hip": "RFEP",
    "left_knee": "LFEO",  # femur origin = knee joint centre
    "right_knee": "RFEO",
    "left_ankle": "LTIO",  # tibia origin = ankle joint centre
    "right_ankle": "RTIO",
    "left_toe": "LTOE",
    "right_toe": "RTOE",
}


@dataclass
class Trial:
    """One recording: joint positions in metres in a z-up world."""

    source: str
    technique: str
    rate_hz: float
    joints: dict[str, np.ndarray]  # name -> (T, 3)
    knee_reference: dict[str, np.ndarray] | None = None  # side -> (T,) Plug-in Gait flexion


def load_cmu() -> list[Trial]:
    """Load the CMU kick trials and scale each subject to a 0.85 m leg."""
    trials = []
    for technique, names in CMU_TRIALS.items():
        for name in names:
            subject = DATASETS / "cmu-mocap" / "data" / name.split("_")[0].zfill(3)
            path = subject / f"{name}.bvh"
            joint_names, positions, frame_time = read_bvh(path)
            # BVH is y-up; turn it into a right-handed z-up world.
            positions = positions[..., [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
            joints = {k: positions[:, joint_names.index(v)] for k, v in CMU_JOINTS.items()}
            leg = np.median(
                np.linalg.norm(joints["left_hip"] - joints["left_knee"], axis=-1)
                + np.linalg.norm(joints["left_knee"] - joints["left_ankle"], axis=-1)
            )
            joints = {k: v * (0.85 / leg) for k, v in joints.items()}
            trials.append(Trial(f"cmu:{name}", technique, 1 / frame_time, joints))
    return trials


def kyokushin_paths(max_files: int | None) -> list[Path]:
    """Kyokushin kicks in the air (E01) and at a shield (E02)."""
    root = DATASETS / "kyokushin-karate" / "extracted"
    paths = sorted(p for p in root.rglob("*.c3d") if re.search(r"-S0[2-5]-E0[12]-", p.name))
    return paths[:max_files]


def load_kyokushin(path: Path) -> Trial | None:
    """Load one Kyokushin C3D file; `None` if it lacks the Plug-in Gait outputs."""
    import c3d  # installed per run; not a project dependency

    with path.open("rb") as handle:
        reader = c3d.Reader(handle)
        # Shield trials prefix labels with the athlete code, for example "B0392:LFHD".
        labels = [label.strip().split(":")[-1] for label in reader.point_labels]
        frames = np.stack([points for _, points, _ in reader.read_frames()])
        rate = float(reader.point_rate)
    needed = [*KYOKUSHIN_JOINTS.values(), "LFHD", "RFHD", "LKneeAngles", "RKneeAngles"]
    if any(label not in labels for label in needed):
        return None
    xyz = frames[..., :3] / 1000.0
    xyz[frames[..., 3] < 0] = np.nan  # negative residual marks a missing point
    joints = {k: xyz[:, labels.index(v)] for k, v in KYOKUSHIN_JOINTS.items()}
    joints["nose"] = (xyz[:, labels.index("LFHD")] + xyz[:, labels.index("RFHD")]) / 2
    reference = {
        side: frames[:, labels.index(f"{side[0].upper()}KneeAngles"), 0]
        for side in ("left", "right")
    }
    technique = KYOKUSHIN_TECHNIQUES[re.search(r"-(S0\d)-", path.name).group(1)]
    return Trial(f"kyokushin:{path.stem}", technique, rate, joints, reference)


def find_kicks(trial: Trial) -> list[tuple[str, int, int, int]]:
    """Return (side, start, peak, end) frames for each kick, from ankle height."""
    kicks = []
    for side in ("left", "right"):
        z = trial.joints[f"{side}_ankle"][:, 2]
        rise = z - np.nanpercentile(z, 5)
        rise = np.nan_to_num(rise, nan=0.0)
        peaks, _ = find_peaks(rise, prominence=0.25, distance=int(0.6 * trial.rate_hz))
        for peak in peaks:
            low = np.flatnonzero(rise[:peak] < 0.05)
            high = np.flatnonzero(rise[peak:] < 0.05)
            if len(low) == 0 or len(high) == 0:
                continue
            kicks.append((side, int(low[-1]), int(peak), int(peak + high[0])))
    return kicks


def side_cameras(trial: Trial, side: str, peak: int, yaws: tuple[int, ...]) -> list[np.ndarray]:
    """Cameras around the pelvis at the kick peak; yaw 0 is side-on to the kick direction."""
    j = trial.joints
    pelvis = (j["left_hip"][peak] + j["right_hip"][peak]) / 2
    kick = j[f"{side}_ankle"][peak] - pelvis
    forward = np.array([kick[0], kick[1], 0.0]) / np.linalg.norm(kick[:2])
    lateral = np.cross([0.0, 0.0, 1.0], forward)
    if np.dot(lateral, j[f"{side}_hip"][peak] - pelvis) < 0:
        lateral = -lateral  # look from the kicking leg's side
    cameras = []
    for yaw in yaws:
        a = np.radians(yaw)
        direction = np.cos(a) * lateral + np.sin(a) * forward
        eye = pelvis + CAMERA_DISTANCE_M * direction
        eye[2] = CAMERA_HEIGHT_M
        cameras.append(look_at(eye, pelvis, FOCAL_PX).P)
    return cameras


def measure(trial: Trial, seed: int) -> list[tuple[str, dict[str, list[float]]]]:
    """Measure every kick in one trial; returns (technique, measurements) per kick."""
    rng = np.random.default_rng(seed)
    j = trial.joints
    kicks = []
    for side, start, peak, end in find_kicks(trial):
        stats: dict[str, list[float]] = defaultdict(list)
        kicks.append((trial.technique, stats))
        frames = np.arange(start, end + 1, max(1, round(trial.rate_hz / SAMPLE_HZ)))
        hip, knee, ankle = j[f"{side}_hip"], j[f"{side}_knee"], j[f"{side}_ankle"]
        knee3d = knee_flexion(hip, knee, ankle)
        shoulders = np.stack([j["left_shoulder"], j["right_shoulder"]], 1)
        hips = np.stack([j["left_hip"], j["right_hip"]], 1)
        hip3d = hip_flexion_3d(shoulders, hips, hip, knee)
        chamber = start + int(np.nanargmax(knee3d[start : peak + 1]))
        stats["duration_s"].append((end - start) / trial.rate_hz)
        stats["extension_s"].append((peak - chamber) / trial.rate_hz)
        stats["peak_knee_flexion_deg"].append(float(np.nanmax(knee3d[start : end + 1])))
        stats["peak_hip_flexion_deg"].append(float(np.nanmax(hip3d[start : end + 1])))
        if trial.knee_reference is not None:  # metric units only in the Kyokushin data
            toe = j[f"{side}_toe"][start : end + 1]
            speed = np.linalg.norm(np.diff(toe, axis=0), axis=-1) * trial.rate_hz
            stats["peak_toe_speed_m_s"].append(float(np.nanmax(speed)))
            ref = trial.knee_reference[side][frames]
            stats["knee_vs_plugin_gait_deg"].extend(np.abs(knee3d[frames] - ref))
        for P, yaw in zip(side_cameras(trial, side, peak, YAWS_DEG), YAWS_DEG, strict=True):
            for f in frames:
                angles = image_plane_angles({k: project(P, v[f]) for k, v in j.items()})
                knee2d = angles[f"knee_flexion_{side[0].upper()}"]
                hip2d = angles[f"hip_flexion_{side[0].upper()}"]
                if knee2d is not None:
                    stats[f"knee_error_yaw{yaw}_deg"].append(abs(knee2d - knee3d[f]))
                if hip2d is not None:
                    stats[f"hip_error_yaw{yaw}_deg"].append(abs(abs(hip2d) - hip3d[f]))
        cameras = side_cameras(trial, side, peak, (0, *STEREO_DEG))
        points = np.stack([hip[frames], knee[frames], ankle[frames]], 1)  # (F, 3, 3)
        for noise in NOISE_PX:
            noisy = [
                project(P, points) + rng.normal(0, noise, (len(frames), 3, 2)) for P in cameras
            ]
            mono = knee_flexion(*np.moveaxis(noisy[0], 1, 0))
            stats[f"mono_noise{noise:g}_deg"].extend(np.abs(mono - knee3d[frames]))
            for k, separation in enumerate(STEREO_DEG, start=1):
                P2 = np.stack([cameras[0], cameras[k]])
                tri = np.stack(
                    [
                        triangulate(P2, np.stack([noisy[0][i], noisy[k][i]]))
                        for i in range(len(frames))
                    ]
                )
                error = np.abs(knee_flexion(*np.moveaxis(tri, 1, 0)) - knee3d[frames])
                stats[f"stereo{separation}_noise{noise:g}_deg"].extend(error)
    return kicks


def _task(item: tuple[Trial | Path, int]) -> list[tuple[str, dict[str, list[float]]]]:
    source, seed = item
    trial = load_kyokushin(source) if isinstance(source, Path) else source
    return [] if trial is None else measure(trial, seed)


def analyse(sources: list[Trial] | list[Path]) -> dict[str, object]:
    """Measure all trials in parallel and summarize per technique."""
    merged: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor() as pool:
        for kicks in pool.map(_task, [(s, seed) for seed, s in enumerate(sources)]):
            for technique, stats in kicks:
                merged[technique]["kicks"].append(1)
                for key, values in stats.items():
                    merged[technique][key].extend(values)
    return {technique: _summarize(stats) for technique, stats in sorted(merged.items())}


def _summarize(stats: dict[str, list[float]]) -> dict[str, object]:
    summary: dict[str, object] = {"kicks": len(stats.pop("kicks"))}
    for key, values in stats.items():
        summary[key] = summarize(values)
    if "peak_toe_speed_m_s" in stats:
        speed = float(np.median(stats["peak_toe_speed_m_s"]))
        summary["blur_px_at_median_peak_speed"] = {
            f"1/{round(1 / t)} s": round(speed * t * PIXELS_PER_M, 1) for t in EXPOSURES_S
        }
    extension = float(np.median(stats["extension_s"]))
    duration = float(np.median(stats["duration_s"]))
    summary["frames_at_median"] = {
        f"{fps} fps": {"kick": round(duration * fps, 1), "extension": round(extension * fps, 1)}
        for fps in FRAME_RATES
    }
    return summary


def main() -> int:
    """Run the benchmark and write `mocap_kicks.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-files", type=int, help="limit the Kyokushin files, for a quick run")
    args = parser.parse_args()
    paths = kyokushin_paths(args.max_files)
    result = {
        "setup": {
            "camera_distance_m": CAMERA_DISTANCE_M,
            "camera_height_m": CAMERA_HEIGHT_M,
            "focal_px": FOCAL_PX,
            "image_px": [1920, 1080],
            "noise_seed": "trial index",
            "angle_convention": "angles-v0.1 (geometry.angles.compute_angles)",
            "frames_sampled_hz": SAMPLE_HZ,
        },
        "cmu": {
            "trials": sum(len(v) for v in CMU_TRIALS.values()),
            "techniques": analyse(load_cmu()),
        },
        "kyokushin": {
            "files": len(paths),
            "athletes": len({p.name.split("-")[3] for p in paths}),
            "techniques": analyse(paths),
        },
    }
    write_result("mocap_kicks", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
