#!/usr/bin/env bash
# Run one public-dataset benchmark in the Jetson container and record the environment
# and resource use next to its result (docs/specs/09-public-dataset-benchmarks.md):
#
#   scripts/benchmarks/run-on-jetson.sh halpe_2d python halpe_2d.py
#
# Writes <name>.log, <name>.env.txt and <name>.tegrastats.log to
# $KINLAB_DATA/bench/public-datasets (default ~/kinlab), next to <name>.json.
set -uo pipefail

name=$1
shift
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${KINLAB_DATA:-$HOME/kinlab}/bench/public-datasets"
mkdir -p "$out"

# Timings need an idle board, and other tests (such as soak runs) must not be disturbed:
# wait until no other container is running.
while [ -n "$(docker ps -q)" ]; do
  echo "$(date -Is) waiting for running containers to finish: $(docker ps --format '{{.ID}}' | tr '\n' ' ')"
  sleep 30
done

{
  date -Is
  head -n 1 /etc/nv_tegra_release
  nvpmodel -q 2>/dev/null | head -n 1
  dpkg-query -W -f='${Package} ${Version}\n' tensorrt 2>/dev/null
  git -C "$repo" rev-parse HEAD 2>/dev/null
  echo "command: $*"
} >"$out/$name.env.txt"

rm -f "$out/$name.tegrastats.log"  # tegrastats appends to an existing log
tegrastats --interval 1000 --logfile "$out/$name.tegrastats.log" &
stats_pid=$!
start=$(date +%s)
# c3d and openpyxl read the Kyokushin C3D and IMU spreadsheets, and timm and einops are
# needed by the monocular 3D lifters' upstream code (mono3d.py); they are installed into
# the throwaway container and are not project dependencies.
"$repo/scripts/jetson/kinlab-docker.sh" run bash -c \
  'pip install -q --user c3d openpyxl timm einops 2>/dev/null; cd scripts/benchmarks && "$@"' _ "$@" \
  >"$out/$name.log" 2>&1
code=$?
# tegrastats keeps logging after its parent is killed; stop only this run's logger, not
# loggers that other tests may have started.
pkill -f -- "--logfile $out/$name.tegrastats.log"
wait "$stats_pid" 2>/dev/null

python3 - "$out/$name.tegrastats.log" "$(($(date +%s) - start))" "$code" <<'PY' | tee -a "$out/$name.log"
import re
import sys

ram, gpu, tj, power = [], [], [], []
for line in open(sys.argv[1]):
    for pattern, values in ((r"RAM (\d+)/", ram), (r"GR3D_FREQ (\d+)%", gpu),
                            (r"tj@([\d.]+)C", tj), (r"VDD_IN (\d+)mW", power)):
        match = re.search(pattern, line)
        if match:
            values.append(float(match.group(1)))
peak = lambda v: max(v) if v else float("nan")  # noqa: E731
mean = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
print(f"exit {sys.argv[3]}, wall {sys.argv[2]} s, RAM peak {peak(ram):.0f} MB, "
      f"GPU load mean {mean(gpu):.0f}%, junction peak {peak(tj):.1f} C, "
      f"VDD_IN mean {mean(power) / 1000:.1f} W")
PY
exit $code
