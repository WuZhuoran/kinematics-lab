import json
import sys
import threading

import pytest

from kinematics_lab.monitoring import health
from kinematics_lab.monitoring.health import HealthLog, HealthSampler


@pytest.fixture
def jetson(tmp_path, monkeypatch):
    """A fake `/` with the files a Jetson Orin Nano offers."""
    monkeypatch.setattr(health, "_block_device", lambda _: "259:1")
    files = {
        "proc/stat": "cpu  100 0 100 800 0 0 0 0 0 0\ncpu0 1 1 1 1\n",
        "proc/meminfo": "MemTotal: 8192000 kB\nMemAvailable: 6144000 kB\n"
        "SwapTotal: 1024000 kB\nSwapFree: 512000 kB\n",
        "proc/self/status": "Name:\tkinlab\nVmRSS:\t  1048576 kB\n",
        "sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq": "1728000\n",
        "sys/class/devfreq/17000000.gpu/device/load": "578\n",
        "sys/class/devfreq/17000000.gpu/cur_freq": "1020000000\n",
        "sys/class/thermal/thermal_zone0/type": "cpu-thermal\n",
        "sys/class/thermal/thermal_zone0/temp": "51875\n",
        "sys/class/thermal/thermal_zone1/type": "tj-thermal\n",
        "sys/class/thermal/thermal_zone1/temp": "53062\n",
        "sys/class/thermal/cooling_device0/type": "pwm-fan\n",
        "sys/class/thermal/cooling_device0/cur_state": "3\n",
        "sys/class/thermal/cooling_device1/type": "cpu-throttle-alert\n",
        "sys/class/thermal/cooling_device1/cur_state": "0\n",
        "var/lib/nvpmodel/status": "pmode:0002",
        "sys/dev/block/259:1/stat": "1 1 1 1 1 1 1000 1 1 1 1\n",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return tmp_path


needs_posix_names = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows file names can't contain a colon"
)


@needs_posix_names
def test_a_sample_reports_the_jetson_values_with_units(jetson):
    sample = HealthSampler(jetson, root=jetson).sample()

    assert (sample["cpu_mhz"], sample["gpu_mhz"], sample["gpu_percent"]) == (1728.0, 1020.0, 57.8)
    assert (sample["memory_used_mb"], sample["swap_used_mb"]) == (2000.0, 500.0)
    assert sample["process_rss_mb"] == 1024.0
    assert sample["temperatures_c"] == {"cpu": 51.9, "tj": 53.1}
    assert sample["power_mode"] == 2


@needs_posix_names
def test_cpu_load_and_write_rate_cover_the_time_between_samples(jetson):
    times = iter([0, 2_000_000_000])
    sampler = HealthSampler(jetson, root=jetson, clock=lambda: next(times))
    first = sampler.sample()
    (jetson / "proc/stat").write_text("cpu  150 0 100 850 0 0 0 0 0 0\n")
    (jetson / "sys/dev/block/259:1/stat").write_text("1 1 1 1 1 1 401000 1 1 1 1\n")

    second = sampler.sample()

    assert (first["cpu_percent"], first["disk_write_mb_s"]) == (None, None)
    assert (second["cpu_percent"], second["disk_write_mb_s"]) == (50.0, 102.4)


@needs_posix_names
def test_throttling_is_reported_but_the_fan_is_not(jetson):
    (jetson / "sys/class/thermal/cooling_device1/cur_state").write_text("1\n")

    assert HealthSampler(jetson, root=jetson).sample()["throttled"] == ["cpu-throttle-alert"]


def test_values_a_machine_does_not_offer_are_null(tmp_path):
    sample = HealthSampler(tmp_path, root=tmp_path).sample()

    assert sample["gpu_percent"] is None
    assert sample["power_mode"] is None
    assert sample["temperatures_c"] == {}
    assert sample["disk_free_gb"] > 0


def test_the_log_gets_one_json_line_per_interval(tmp_path):
    enough = threading.Event()

    class CountingSampler:
        count = 0

        def sample(self):
            self.count += 1
            if self.count == 3:
                enough.set()
            return {"n": self.count}

    path = tmp_path / "health.jsonl"
    with HealthLog(path, CountingSampler(), interval_s=0.001):
        assert enough.wait(timeout=10)

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [entry["n"] for entry in lines[:3]] == [1, 2, 3]
