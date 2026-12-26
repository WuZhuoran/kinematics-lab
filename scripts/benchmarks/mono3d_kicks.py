"""Does monocular lifting remove the view dependence of single-camera kick angles? (#99)

Kyokushin karate kicks from motion capture (Plug-in Gait joint centres) are projected
into the virtual 1080p cameras of mocap_kicks.py, from side-on (yaw 0) to straight at
the kick (yaw 90), with Gaussian keypoint noise. From the same noisy COCO-17 points it
measures the knee and hip flexion error, against the motion-capture angles, of:

- the image-plane angles (the package's ``compute_angles``);
- FMPose3D and MotionAGFormer-XS lifting the 2D sequence (50 Hz, the kick plus 0.6 s
  either side, so MotionAGFormer has its window), scored at 25 Hz inside the kick;
- two cameras 60 degrees apart (side-on plus yaw 60), triangulated, as a reference.

Projected joint centres are cleaner than a detector's keypoints and the head points
are approximations (forehead and back-of-head markers for eyes and ears), so this
isolates the view geometry; real keypoint errors are in mono3d_mads and mono3d_3dpw.

    python scripts/benchmarks/mono3d_kicks.py [--file-step 3] [--noise 5] [--max-files N]
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import mocap_kicks
import numpy as np
from common import (
    COCO_BODY,
    project,
    summarize,
    triangulate,
    write_result,
)
from mono3d import NAMES, FMPose3D, MotionAGFormer, hips, image_plane_flexion, knees

YAWS = (0, 30, 45, 60, 90)
NOISE_PX = (5.0,)  # default --noise: about RTMPose-m's median keypoint error at 1080p (spec 09)
STEREO_YAW = 60
PAD_S = 0.6
SAMPLE_HZ = 50
SIZE = (1920, 1080)
# Plug-in Gait points for the COCO-17 keypoints that mocap_kicks.py doesn't load.
EXTRA = {
    "left_elbow": "LHUO",  # humerus origin = elbow joint centre
    "right_elbow": "RHUO",
    "left_wrist": "LRAO",  # radius origin = wrist joint centre
    "right_wrist": "RRAO",
    "left_eye": "LFHD",
    "right_eye": "RFHD",
    "left_ear": "LBHD",
    "right_ear": "RBHD",
}
mocap_kicks.KYOKUSHIN_JOINTS.update(EXTRA)
NAMES12 = [COCO_BODY.index(n) for n in NAMES]


def prepare(item: tuple) -> list[dict]:
    """Load one file and build noisy 2D sequences for each kick, yaw and noise level."""
    path, seed, noises = item
    trial = mocap_kicks.load_kyokushin(path)
    if trial is None:
        return []
    rng = np.random.default_rng(seed)
    step = max(1, round(trial.rate_hz / SAMPLE_HZ))
    xyz = np.stack([trial.joints[n] for n in COCO_BODY], 1)  # (T, 17, 3) metres
    out = []
    for side, start, peak, end in mocap_kicks.find_kicks(trial):
        pad = int(PAD_S * trial.rate_hz)
        frames = np.arange(max(0, start - pad), min(len(xyz), end + pad + 1), step)
        if np.isnan(xyz[frames]).any():
            continue
        # Score every second frame inside the kick (25 Hz); the 50 Hz input gives the context.
        inside = (frames >= start) & (frames <= end) & (np.arange(len(frames)) % 2 == 0)
        cams = mocap_kicks.side_cameras(trial, side, peak, (*YAWS, STEREO_YAW))
        gt = xyz[frames][:, NAMES12]
        kick = {
            "technique": trial.technique,
            "side": side,
            "inside": inside,
            "knee": knees(gt),
            "hip": hips(gt),
            "views": {},
        }
        for noise in noises:
            noisy = {
                yaw: project(P, xyz[frames]) + rng.normal(0, noise, (len(frames), 17, 2))
                for yaw, P in zip((*YAWS, "stereo"), cams, strict=True)
            }
            for yaw in YAWS:
                kick["views"][(yaw, noise)] = noisy[yaw].astype(np.float32)
            P2 = np.stack([cams[0], cams[-1]])
            two = np.stack([noisy[0][:, NAMES12], noisy["stereo"][:, NAMES12]], 1)  # (F, 2, 12, 2)
            tri = np.stack([triangulate(P2, two[f]) for f in range(len(frames))])
            kick[("stereo", noise)] = (knees(tri), hips(tri))
        out.append(kick)
    return out


def image_plane(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F, 2) knee and (F, 2) hip flexion in the image plane from (F, 17, 2) points."""
    a = np.stack([image_plane_flexion(dict(zip(COCO_BODY, f, strict=True))) for f in xy])
    return a[:, 0], a[:, 1]


def main() -> int:
    """Run the benchmark and write `mono3d_kicks.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--file-step", type=int, default=3, help="use every n-th file")
    parser.add_argument("--noise", type=float, nargs="+", default=NOISE_PX, help="pixels")
    args = parser.parse_args()
    paths = mocap_kicks.kyokushin_paths(args.max_files)[:: args.file_step]
    lifters = [FMPose3D(), MotionAGFormer()]
    stats: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    kicks = 0
    with ProcessPoolExecutor(4) as pool:
        for prepared in pool.map(prepare, [(p, i, tuple(args.noise)) for i, p in enumerate(paths)]):
            for kick in prepared:
                kicks += 1
                s = 0 if kick["side"] == "left" else 1
                inside, knee_gt, hip_gt = kick["inside"], kick["knee"][:, s], kick["hip"][:, s]
                tech = kick["technique"]
                for (yaw, noise), xy in kick["views"].items():
                    k, h = image_plane(xy[inside])
                    stats[(tech, yaw, noise)]["image-plane_knee"].extend(
                        np.abs(k[:, s] - knee_gt[inside])
                    )
                    stats[(tech, yaw, noise)]["image-plane_hip"].extend(
                        np.abs(h[:, s] - hip_gt[inside])
                    )
                    scores = np.ones(xy.shape[:2], np.float32)
                    for lifter in lifters:
                        p = lifter.lift(xy, scores, SIZE, only=np.flatnonzero(inside))
                        stats[(tech, yaw, noise)][f"{lifter.name}_knee"].extend(
                            np.abs(knees(p)[:, s] - knee_gt[inside])
                        )
                        stats[(tech, yaw, noise)][f"{lifter.name}_hip"].extend(
                            np.abs(hips(p)[:, s] - hip_gt[inside])
                        )
                for noise in args.noise:
                    k, h = kick[("stereo", noise)]
                    stats[(tech, "stereo", noise)]["stereo60_knee"].extend(
                        np.abs(k[inside, s] - knee_gt[inside])
                    )
                    stats[(tech, "stereo", noise)]["stereo60_hip"].extend(
                        np.abs(h[inside, s] - hip_gt[inside])
                    )
            print(f"{kicks} kicks", flush=True)
    result: dict[str, dict] = defaultdict(dict)
    for (tech, yaw, noise), s in sorted(stats.items(), key=str):
        result[tech][f"yaw{yaw}_noise{noise:g}"] = {k: summarize(v) for k, v in s.items()}
    write_result(
        "mono3d_kicks",
        {
            "dataset": "Kyokushin karate kicks (air and shield), Plug-in Gait joint centres",
            "files": len(paths),
            "file_step": args.file_step,
            "kicks": kicks,
            "setup": {
                "yaws_deg": YAWS,
                "noise_px": args.noise,
                "stereo": f"yaw 0 + yaw {STEREO_YAW}",
                "sample_hz": SAMPLE_HZ,
                "image_px": SIZE,
                "camera": "mocap_kicks.py",
            },
            "techniques": result,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
