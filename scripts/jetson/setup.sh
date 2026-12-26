#!/usr/bin/env bash
# Set up Kinematics Lab on a Jetson with JetPack 7.2 (docs/development/jetson.md).
#
#   scripts/jetson/setup.sh           # check, install what is missing, build, test
#   scripts/jetson/setup.sh --check   # only report versions and problems
#
# Safe to run again: it skips what is already in place. It asks for sudo only to
# install missing packages or to add you to the docker group.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="${KINLAB_DATA:-$HOME/kinlab}"
check_only=false
case "${1:-}" in
  "") ;;
  --check) check_only=true ;;
  *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

# Versions this setup was verified with (#10, #18).
declare -A verified=(
  [nvidia-l4t-core]=39.2.2
  [nvidia-jetpack]=7.2.2
  [cuda-toolkit-13-2]=13.2.2
  [libnvinfer-dev]=11.4.1
  [python3-libnvinfer]=11.4.1
  [nvidia-container-toolkit]=1.19.1
)
problems=0
problem() { echo "PROBLEM: $*" >&2; problems=$((problems + 1)); }

installed_version() { dpkg-query -W -f '${Version}' "$1" 2>/dev/null || true; }

echo "== Versions"
if ! grep -q '^# R39 ' /etc/nv_tegra_release 2>/dev/null; then
  echo "This script needs a Jetson with JetPack 7.2 (Jetson Linux R39)." >&2
  exit 1
fi
missing=()
for package in nvidia-l4t-core nvidia-jetpack cuda-toolkit-13-2 libnvinfer-dev \
  python3-libnvinfer nvidia-container-toolkit; do
  version="$(installed_version "$package")"
  if [[ -z "$version" ]]; then
    echo "$package: missing"
    missing+=("$package")
  elif [[ "$version" == "${verified[$package]}"* ]]; then
    echo "$package: $version"
  else
    echo "$package: $version (verified with ${verified[$package]})"
  fi
done
if command -v docker >/dev/null; then
  docker --version
else
  echo "docker: missing"
  missing+=(docker.io)
fi

if ((${#missing[@]})); then
  if $check_only; then
    problem "missing packages: ${missing[*]}"
  else
    echo "== Installing ${missing[*]}"
    sudo apt-get update
    sudo apt-get install -y "${missing[@]}"
  fi
fi

echo "== Docker access"
if ! id -nG "$USER" | grep -qw docker; then
  if $check_only; then
    problem "$USER is not in the docker group"
  else
    sudo usermod -aG docker "$USER"
    echo "Added $USER to the docker group. Log out and back in, then run this script again."
    exit 1
  fi
elif ! docker info --format '{{json .Runtimes}}' | grep -q nvidia; then
  if $check_only; then
    problem "Docker has no nvidia runtime"
  else
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
  fi
fi

echo "== Data directory $data"
if ! $check_only; then
  mkdir -p "$data"/{clips,models,sessions,consent}
  chmod 750 "$data"/{clips,sessions,consent}
elif [[ ! -d "$data" ]]; then
  problem "$data does not exist"
  data="$HOME"
fi
free_gb=$(($(df --output=avail -B1 "$data" | tail -1) / 1000000000))
echo "$free_gb GB free"
if ! docker image inspect kinlab:jetson >/dev/null 2>&1 && ((free_gb < 45)); then
  problem "the image needs about 45 GB of free space while it is built"
fi

if ((problems)); then
  echo "$problems problems found" >&2
  exit 1
fi
if $check_only; then
  echo "No problems found."
  exit 0
fi

echo "== Building the image"
"$here/kinlab-docker.sh" build

echo "== Smoke test"
"$here/kinlab-docker.sh" run python -c '
import tensorrt, torch
assert torch.cuda.is_available(), "PyTorch cannot use the GPU"
product = (torch.ones(256, 256, device="cuda") @ torch.ones(256, 256, device="cuda"))[0, 0]
assert product.item() == 256
print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name(0))
print("TensorRT", tensorrt.__version__)
'
"$here/kinlab-docker.sh" test -q
echo "Setup complete. Put clips in $data/clips and model weights in $data/models."
