#!/usr/bin/env bash
# Build and run the Kinematics Lab container on the Jetson (decision 0008).
#
#   scripts/jetson/kinlab-docker.sh build
#   scripts/jetson/kinlab-docker.sh run [command ...]     # default: bash
#   scripts/jetson/kinlab-docker.sh test                  # pytest -m "not hardware"
#   KINLAB_TEST_CLIP=/data/clips/clip.mp4 scripts/jetson/kinlab-docker.sh run python -m pytest -m hardware
#   scripts/jetson/kinlab-docker.sh run kinlab nicla --port /dev/ttyACM0   # Nicla Vision on USB
#
# The repository is mounted over the image's editable install, so code changes
# apply without a rebuild; rebuild after changing dependencies. KINLAB_DATA
# (default ~/kinlab) is mounted at /data and holds clips, models and sessions,
# which never enter Git.
set -euo pipefail

image="${KINLAB_IMAGE:-kinlab:jetson}"
data="${KINLAB_DATA:-$HOME/kinlab}"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# The base image's TensorRT doesn't support the Orin GPU (SM 8.7), so use
# JetPack's TensorRT: its Python 3.12 bindings and libraries are mounted and
# put first on the search paths. Engines are built with this version.
host_trt_python=/usr/lib/python3.12/dist-packages/tensorrt
host_lib=/usr/lib/aarch64-linux-gnu
trt=()
if [[ -d "$host_trt_python" ]]; then
  trt=(-v "$host_trt_python:/opt/host-tensorrt/python/tensorrt:ro"
       -e PYTHONPATH=/opt/host-tensorrt/python -e LD_LIBRARY_PATH=/opt/host-tensorrt/lib)
  for lib in "$host_lib"/libnvinfer*.so.* "$host_lib"/libnvonnxparser.so.*; do
    trt+=(-v "$lib:/opt/host-tensorrt/lib/$(basename "$lib"):ro")
  done
fi

run() {
  local tty=()
  [[ -t 0 && -t 1 ]] && tty=(-it)
  mkdir -p "$data/models" "$data/clips" "$data/sessions"
  # Pass a connected Nicla Vision's USB serial port through with the port's
  # group, so the container user can open it. Replugging the board while the
  # container runs needs a new container.
  local nicla=() nicla_port="${KINLAB_NICLA_PORT:-}" link port
  for link in /dev/serial/by-id/usb-Arduino_Nicla_Vision*; do
    [[ -e "$link" ]] || continue
    port="$(readlink -f "$link")"
    nicla+=(--device "$port" --group-add "$(stat -c %g "$port")")
    nicla_port="${nicla_port:-$port}"
  done
  # The health log reads the power mode from this file.
  local power=()
  [[ -f /var/lib/nvpmodel/status ]] && power=(-v /var/lib/nvpmodel:/var/lib/nvpmodel:ro)
  # On the Jetson's own desktop, let windows such as `kinlab view` open on its screen.
  local display=()
  if [[ "${DISPLAY:-}" == :* && -d /tmp/.X11-unix ]]; then
    display=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
  fi
  # Run as the calling user so files written under $data stay theirs; caches go to /tmp.
  docker run --rm "${tty[@]}" --runtime nvidia \
    --user "$(id -u):$(id -g)" -e HOME=/tmp/kinlab-home -e YOLO_CONFIG_DIR=/tmp/kinlab-home/ultralytics \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    "${trt[@]}" "${nicla[@]}" "${power[@]}" "${display[@]}" \
    -e KINLAB_TEST_CLIP="${KINLAB_TEST_CLIP:-}" -e KINLAB_NICLA_PORT="$nicla_port" \
    -v "$repo:/workspace/kinematics-lab" \
    -v "$data:/data" \
    "$image" "$@"
}

case "${1:-}" in
  build)
    docker build -f "$repo/docker/jetson/Dockerfile" -t "$image" "$repo"
    ;;
  run)
    shift
    if [[ $# -eq 0 ]]; then run bash; else run "$@"; fi
    ;;
  test)
    shift
    run python -m pytest -p no:cacheprovider -m "not hardware" "$@"
    ;;
  *)
    echo "usage: $0 build | run [command ...] | test [pytest args ...]" >&2
    exit 2
    ;;
esac
