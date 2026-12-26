#!/usr/bin/env bash
# Build and run the Kinematics Lab container on the Jetson (decision 0008).
#
#   scripts/jetson/kinlab-docker.sh build
#   scripts/jetson/kinlab-docker.sh run [command ...]     # default: bash
#   scripts/jetson/kinlab-docker.sh test                  # pytest -m "not hardware"
#   KINLAB_TEST_CLIP=/data/clips/clip.mp4 scripts/jetson/kinlab-docker.sh run python -m pytest -m hardware
#   scripts/jetson/kinlab-docker.sh run kinlab nicla --port /dev/ttyACM0   # Nicla Vision on USB
#   scripts/jetson/kinlab-docker.sh build-flir            # add Spinnaker for FLIR cameras (decision 0013)
#   scripts/jetson/kinlab-docker.sh flir kinlab flir      # like run, with the FLIR image and cameras
#
# The repository is mounted over the image's editable install, so code changes
# apply without a rebuild; rebuild after changing dependencies. KINLAB_DATA
# (default ~/kinlab) is mounted at /data and holds clips, models and sessions,
# which never enter Git.
set -euo pipefail

image="${KINLAB_IMAGE:-kinlab:jetson}"
flir_image="${KINLAB_FLIR_IMAGE:-kinlab:jetson-flir}"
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

# Options that give the container the FLIR cameras.
flir=()
use_flir() {
  image="$flir_image"
  local device node
  for device in /sys/bus/usb/devices/*; do
    [[ "$(cat "$device/idVendor" 2>/dev/null)" == 1e10 ]] || continue
    node="$(printf '/dev/bus/usb/%03d/%03d' "$(cat "$device/busnum")" "$(cat "$device/devnum")")"
    flir+=(--group-add "$(stat -c %g "$node")")
  done
  if [[ ${#flir[@]} -eq 0 ]]; then
    echo "No FLIR camera found on USB" >&2
    exit 1
  fi
  # A camera gets a new device file when it reconnects, so pass the whole USB
  # directory. The file permissions still decide which devices the user can open.
  # The kernel's plug-in events arrive only on the host's network, and libudev
  # ignores them without /run/udev; without both, a camera isn't found again.
  flir+=(-v /dev/bus/usb:/dev/bus/usb --device-cgroup-rule "c 189:* rmw"
         --network host -v /run/udev:/run/udev:ro)
}

build_flir() {
  local sdk="${KINLAB_FLIR_SDK:-$data/flir-sdk}" context answer
  context="$(mktemp -d)"
  # shellcheck disable=SC2064  # expand now: `context` is gone when the trap runs
  trap "rm -rf '$context'" EXIT
  if ! tar xzf "$sdk"/spinnaker-*-arm64-pkg.tar.gz -C "$context" --strip-components=1 --wildcards \
      '*/libgentl_*.deb' '*/libspinnaker_*.deb' '*/libspinvideo_*.deb' '*/spinupdate_*.deb' ||
    ! tar xzf "$sdk"/spinnaker_python-*-cp312-*aarch64.tar.gz -C "$context" --wildcards '*.whl'; then
    echo "Put the two Spinnaker downloads in $sdk (see docs/development/flir-cameras.md)" >&2
    exit 1
  fi
  if [[ "${KINLAB_FLIR_LICENSE:-}" != accept ]]; then
    dpkg-deb --ctrl-tarfile "$context"/libgentl_*.deb | tar xO ./templates |
      sed -n '/present-flir-eula/,/^Template: .*analytics/p' | sed '$d' | fold -s -w 100 | less
    read -rp 'Type "accept" to accept the FLIR Spinnaker SDK License Agreement: ' answer
    [[ "$answer" == accept ]] || { echo "Not accepted; nothing was built." >&2; exit 1; }
  fi
  docker build -f "$repo/docker/jetson/Dockerfile.flir" --build-arg BASE_IMAGE="$image" \
    --build-arg FLIR_LICENSE_ACCEPTED=true -t "$flir_image" "$context"
}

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
  # Run as the calling user so files written under $data stay theirs; caches go to /tmp.
  docker run --rm "${tty[@]}" --runtime nvidia \
    --user "$(id -u):$(id -g)" -e HOME=/tmp/kinlab-home -e YOLO_CONFIG_DIR=/tmp/kinlab-home/ultralytics \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    "${trt[@]}" "${nicla[@]}" "${flir[@]}" "${power[@]}" \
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
  build-flir)
    build_flir
    ;;
  flir)
    shift
    use_flir
    if [[ $# -eq 0 ]]; then run bash; else run "$@"; fi
    ;;
  test)
    shift
    run python -m pytest -p no:cacheprovider -m "not hardware" "$@"
    ;;
  *)
    echo "usage: $0 build | run [command ...] | test [pytest args ...] | build-flir | flir [command ...]" >&2
    exit 2
    ;;
esac
