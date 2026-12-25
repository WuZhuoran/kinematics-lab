"""Log the machine's load, temperatures and disk once per second (SRS-MON-001).

Values are read from `/proc` and `/sys`, which the Jetson's Docker container also
sees, so no extra packages are needed. A value the machine doesn't offer, such as
the GPU load on a laptop, is null.
"""

import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from shutil import disk_usage
from typing import Any, Self

from kinematics_lab.capture.base import Clock, host_monotonic_ns

_SECTOR_BYTES = 512
_FAN = "pwm-fan"


def _block_device(path: Path) -> str:
    """Device number of the disk that holds `path`, as `major:minor`."""
    if sys.platform == "win32":
        return "unknown"
    device = os.stat(path).st_dev
    return f"{os.major(device)}:{os.minor(device)}"


class HealthSampler:
    """Reads one health record at a time. CPU load and write rate cover the time between reads.

    Args:
        data_root: Directory on the disk to watch.
        root: Where `/proc`, `/sys` and `/var` are; tests pass a fake tree.
        clock: Monotonic clock, in nanoseconds.
    """

    def __init__(
        self, data_root: Path, *, root: Path = Path("/"), clock: Clock = host_monotonic_ns
    ) -> None:
        self._data_root = data_root
        self._root = root
        self._clock = clock
        self._disk = _block_device(data_root)
        self._cpu: tuple[int, int] | None = None
        self._written: tuple[int, int] | None = None

    def sample(self) -> dict[str, Any]:
        """Return the current values, ready to be written as JSON."""
        now_ns = self._clock()
        memory = self._memory()
        return {
            "utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "timestamp_ns": now_ns,
            "cpu_percent": self._cpu_percent(),
            "cpu_mhz": self._number("sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1e3),
            "gpu_percent": self._gpu("device/load", 10),
            "gpu_mhz": self._gpu("cur_freq", 1e6),
            "memory_used_mb": memory.get("used"),
            "memory_total_mb": memory.get("total"),
            "swap_used_mb": memory.get("swap"),
            "process_rss_mb": self._process_rss_mb(),
            "temperatures_c": self._temperatures(),
            "throttled": self._throttled(),
            "power_mode": self._power_mode(),
            "disk_free_gb": round(disk_usage(self._data_root).free / 1e9, 3),
            "disk_write_mb_s": self._write_rate(now_ns),
        }

    def _text(self, path: str) -> str | None:
        try:
            return (self._root / path).read_text()
        except OSError:
            # Not offered by this machine, or a sensor that is switched off.
            return None

    def _number(self, path: str, divisor: float) -> float | None:
        text = self._text(path)
        return None if text is None else round(int(text) / divisor, 1)

    def _cpu_percent(self) -> float | None:
        text = self._text("proc/stat")
        if text is None:
            return None
        ticks = [int(value) for value in text.splitlines()[0].split()[1:9]]
        total, idle = sum(ticks), ticks[3] + ticks[4]
        previous, self._cpu = self._cpu, (total, idle)
        if previous is None or total == previous[0]:
            return None
        return round(100 * (1 - (idle - previous[1]) / (total - previous[0])), 1)

    def _gpu(self, name: str, divisor: float) -> float | None:
        devices = sorted((self._root / "sys/class/devfreq").glob("*.gpu"))
        if not devices:
            return None
        return self._number(str((devices[0] / name).relative_to(self._root)), divisor)

    def _memory(self) -> dict[str, float]:
        text = self._text("proc/meminfo")
        if text is None:
            return {}
        kib = {line.split(":")[0]: int(line.split()[1]) for line in text.splitlines()}
        return {
            "used": round((kib["MemTotal"] - kib["MemAvailable"]) / 1024, 1),
            "total": round(kib["MemTotal"] / 1024, 1),
            "swap": round((kib["SwapTotal"] - kib["SwapFree"]) / 1024, 1),
        }

    def _process_rss_mb(self) -> float | None:
        for line in (self._text("proc/self/status") or "").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
        return None

    def _temperatures(self) -> dict[str, float]:
        temperatures = {}
        for zone in sorted((self._root / "sys/class/thermal").glob("thermal_zone*")):
            relative = zone.relative_to(self._root)
            name = self._text(f"{relative}/type")
            value = self._number(f"{relative}/temp", 1e3)
            if name is not None and value is not None:
                temperatures[name.strip().removesuffix("-thermal")] = value
        return temperatures

    def _throttled(self) -> list[str]:
        """Names of the kernel's cooling measures in effect, other than the fan."""
        active = []
        for device in sorted((self._root / "sys/class/thermal").glob("cooling_device*")):
            relative = device.relative_to(self._root)
            name = (self._text(f"{relative}/type") or "").strip()
            if name != _FAN and self._number(f"{relative}/cur_state", 1):
                active.append(name)
        return active

    def _power_mode(self) -> int | None:
        """`nvpmodel` mode: 0 is 15 W, 1 is 25 W and 2 is MAXN SUPER on the Orin Nano Super."""
        text = self._text("var/lib/nvpmodel/status")
        return None if text is None else int(text.strip().removeprefix("pmode:"))

    def _write_rate(self, now_ns: int) -> float | None:
        text = self._text(f"sys/dev/block/{self._disk}/stat")
        if text is None:
            return None
        written = int(text.split()[6]) * _SECTOR_BYTES
        previous, self._written = self._written, (now_ns, written)
        if previous is None or now_ns == previous[0]:
            return None
        return round((written - previous[1]) / 1e6 / ((now_ns - previous[0]) / 1e9), 1)


class HealthLog:
    """Writes a health record per interval to a JSON-lines file from its own thread.

    Args:
        path: File to write, for example `logs/health.jsonl`.
        sampler: Reads the values.
        interval_s: Time between records; slightly under 1 s, so the rate stays at or above 1 Hz.
    """

    def __init__(self, path: Path, sampler: HealthSampler, interval_s: float = 0.95) -> None:
        self._path = path
        self._sampler = sampler
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="kinlab-health", daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        with self._path.open("a", encoding="utf-8") as file:
            while True:
                started = time.monotonic()
                file.write(json.dumps(self._sampler.sample()) + "\n")
                file.flush()
                if self._stop.wait(max(0.0, self._interval_s - (time.monotonic() - started))):
                    return
