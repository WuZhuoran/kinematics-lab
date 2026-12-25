"""Kick speed and timing from Taekwon-do IMU recordings (Zenodo 10895669).

Each spreadsheet holds one kick, cut to 0.4 s and sampled at 2 kHz, with foot (2),
shank (3) and thigh (4) accelerometers and velocities integrated by the dataset
authors. For each kick type and stance it reports the peak speed and acceleration of
the faster of the foot and shank sensors, and how long that sensor moves faster than
half its peak speed. From these it derives the frames captured during that window and
the motion blur at peak speed, for a camera 4 m away with a 1400 px focal length
(350 px per metre, as in mocap_kicks.py).

    python scripts/benchmarks/tkd_imu.py
"""

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from common import DATASETS, summarize, write_result

ROOT = DATASETS / "tkd-kick-imu" / "extracted"
PIXELS_PER_M = 1400.0 / 4.0
EXPOSURES_S = (1 / 1000, 1 / 500, 1 / 250, 1 / 120, 1 / 60)
FRAME_RATES = (30, 60, 120)
G = 9.81


def main() -> int:
    """Run the benchmark and write `tkd_imu.json`."""
    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(ROOT.glob("zenodo_*/*/*.xlsx")):
        match = re.match(r"zenodo_(side_kick|turning_kick)_(sport|traditional)", path.parent.name)
        if match is None:
            continue
        kick = f"{match.group(1).replace('_', ' ')}, {match.group(2)} stance"
        sheet = pd.read_excel(path)
        rate = 1.0 / float(np.median(np.diff(sheet["Time"])))
        speeds = {s: sheet[f"resultant_velocity{s}"].to_numpy() for s in (1, 2)}
        sensor = max(speeds, key=lambda s: np.nanmax(speeds[s]))  # 1 foot, 2 shank
        speed = speeds[sensor]
        accel = sheet[f"resultant_acceleration_{sensor}"].to_numpy()
        fast = speed > 0.5 * np.nanmax(speed)
        s = stats[kick]
        s["sensor_is_foot"].append(float(sensor == 1))
        s["rate_hz"].append(rate)
        s["peak_speed_m_s"].append(float(np.nanmax(speed)))
        s["peak_acceleration_g"].append(float(np.nanmax(accel)) / G)
        s["fast_window_s"].append(float(fast.sum()) / rate)
    result = {}
    for kick, s in sorted(stats.items()):
        speed = float(np.median(s["peak_speed_m_s"]))
        window = float(np.median(s["fast_window_s"]))
        result[kick] = {
            "kicks": len(s["peak_speed_m_s"]),
            "share_from_foot_sensor": round(float(np.mean(s["sensor_is_foot"])), 2),
            "rate_hz": round(float(np.median(s["rate_hz"]))),
            "peak_speed_m_s": summarize(s["peak_speed_m_s"]),
            "peak_acceleration_g": summarize(s["peak_acceleration_g"]),
            "fast_window_s": summarize(s["fast_window_s"]),
            "frames_in_fast_window": {f"{fps} fps": round(window * fps, 1) for fps in FRAME_RATES},
            "blur_px_at_median_peak_speed": {
                f"1/{round(1 / t)} s": round(speed * t * PIXELS_PER_M, 1) for t in EXPOSURES_S
            },
        }
    write_result(
        "tkd_imu",
        {
            "dataset": "Taekwon-do kicks, IMU and force plates (Zenodo 10895669)",
            "kicks": result,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
