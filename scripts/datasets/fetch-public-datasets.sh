#!/usr/bin/env bash
# Download the public pose and motion-capture datasets described in
# docs/specs/08-public-datasets.md (#90). Run on the Jetson host, not in the container:
#
#   scripts/datasets/fetch-public-datasets.sh                 # every dataset
#   scripts/datasets/fetch-public-datasets.sh halpe aist      # selected datasets
#
# Files go to $KINLAB_DATASETS (default ~/kinlab/datasets), which is outside Git
# and mounted at /data/datasets in the container. Every step can be rerun: wget and
# curl resume partial files, and finished archives are not fetched again.
# Needs wget, curl, unzip and zip; Kyokushin also needs Playwright (see figshare_download.py).
set -uo pipefail

ROOT=${KINLAB_DATASETS:-$HOME/kinlab/datasets}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LOGS=$ROOT/_logs
mkdir -p "$LOGS"

# wget -4: on the Jetson's network wget stalls on IPv6 routes.
get() { # get <dir> <url> [file name]
  mkdir -p "$1"
  if [ $# -ge 3 ]; then wget -4 -q -c -O "$1/$3" "$2"; else (cd "$1" && wget -4 -q -c "$2"); fi
}

gdrive() { # gdrive <output> <file id> [resource key]
  [ -s "$1" ] && return 0
  local url="https://drive.usercontent.google.com/download?id=$2&export=download&confirm=t"
  [ $# -ge 3 ] && url="$url&resourcekey=$3"
  curl -4 -sSL -C - --retry 5 -o "$1.part" "$url"
  # Drive answers with an HTML page when a file is over its download quota.
  if head -c 200 "$1.part" | grep -qi '<!DOCTYPE html'; then
    echo "Google Drive refused $2 (download quota or permissions); try again later" >&2
    rm -f "$1.part"
    return 1
  fi
  mv "$1.part" "$1"
}

gdrive_folder() { # gdrive_folder <folder id> <resource key>: prints "name|file id|resource key"
  curl -4 -sL -m 60 "https://drive.google.com/embeddedfolderview?id=$1&resourcekey=$2" \
    | python3 -c '
import html, re, sys
for m in re.finditer(r"<a href=\"([^\"]+)\"[^>]*>.*?flip-entry-title\">([^<]+)<", sys.stdin.read(), re.S):
    url = html.unescape(m.group(1))
    file_id = re.search(r"/file/d/([^/]+)/", url).group(1)
    key = re.search(r"resourcekey=([^&]+)", url)
    print(html.unescape(m.group(2)).strip(), file_id, key.group(1) if key else "", sep="|")
'
}

fetch_poomsae() {
  # Taekwondo Poomsae (8 Forms), Mendeley Data, CC BY 4.0. The file URL needs a browser
  # session; if this fails, download Data.zip from the dataset page and copy it here.
  local d=$ROOT/tkd-poomsae-mendeley
  [ -s "$d/Data.zip" ] || get "$d" "https://data.mendeley.com/public-files/datasets/bjy7vr4xkt/files/5a5bd049-cee1-4219-823b-b91305fdd63e/file_downloaded" Data.zip
  echo "8447119933de8032296c1d60dc0ba5f5586fe9cd2d8560c267bd1d53a29c7940  $d/Data.zip" | sha256sum -c
  [ -d "$d/Data" ] || (cd "$d" && unzip -q Data.zip)
}

fetch_tkd_imu() {
  # Taekwon-do turning and side kicks: IMU and force plates, Zenodo 10895669, CC BY 4.0.
  local d=$ROOT/tkd-kick-imu record=https://zenodo.org/api/records/10895669
  curl -4 -s "$record" | python3 -c '
import json, sys
for f in json.load(sys.stdin)["files"]:
    print(f["key"])' | while read -r name; do
    get "$d/raw" "$record/files/${name// /%20}/content" "$name"
  done
  for z in "$d"/raw/*.zip; do
    [ -d "$d/extracted/$(basename "$z" .zip)" ] || unzip -q "$z" -d "$d/extracted/$(basename "$z" .zip)"
  done
}

fetch_cmu() {
  # CMU Graphics Lab Motion Capture Database as BVH (mocap.cs.cmu.edu did not respond).
  local d=$ROOT/cmu-mocap
  [ -d "$d/.git" ] || git clone -q --depth 1 https://github.com/una-dinosauria/cmu-mocap.git "$d"
}

fetch_kyokushin() {
  # Kyokushin karate optical motion capture, figshare collection 4981073, CC0.
  # Figshare answers curl and wget with an HTTP 202 bot challenge; use headless Chromium.
  local d=$ROOT/kyokushin-karate
  mkdir -p "$d/raw" "$d/extracted"
  "${PLAYWRIGHT_PYTHON:-$HOME/.local/share/pipx/venvs/playwright/bin/python}" \
    "$HERE/figshare_download.py" 24601574 "$d/raw/B0367.zip" 24601187 "$d/raw/Karate.zip" || return 1
  for z in B0367 Karate; do unzip -qn "$d/raw/$z.zip" -d "$d/extracted"; done
}

fetch_halpe() {
  # Halpe-FullBody annotations and COCO val2017 images. Google Drive often refuses the
  # annotations with a download quota; then use a Hugging Face mirror of the same files.
  local d=$ROOT/halpe-fullbody
  local mirror=https://huggingface.co/datasets/ayh015/HICO-Det_Halpe_HAKE/resolve/main/Annotation/hico-fullbody-pose
  mkdir -p "$d/annotations" "$d/images"
  gdrive "$d/annotations/halpe_val_v1.json" 1FdyCgro2t9_nOhTlMPjEf3c0aLOz9wi6 \
    || get "$d/annotations" "$mirror/halpe_val_v1.json" halpe_val_v1.json
  gdrive "$d/annotations/halpe_train_v1.json" 13vj8H0GZ9yugLPhVVWV9fcH-3RyW5Wk5 \
    || get "$d/annotations" "$mirror/halpe_train_v1.json" halpe_train_v1.json
  get "$d/raw" http://images.cocodataset.org/zips/val2017.zip
  [ -d "$d/images/val2017" ] || unzip -q "$d/raw/val2017.zip" -d "$d/images"
}

fetch_mads() {
  # MADS (Martial Arts, Dancing and Sports), City University of Hong Kong, about 24 GB.
  # The shared folder needs resource keys, so list it and fetch each split-zip part.
  local d=$ROOT/mads
  mkdir -p "$d/raw"
  gdrive_folder 0B0AquUC4V8cFU2otR3l3WWRUVVk 0-KC-rxBAHiIIpylFRCTESNQ >"$d/raw/files.txt"
  while IFS='|' read -r name id key; do
    gdrive "$d/raw/$name" "$id" "$key" || return 1
  done <"$d/raw/files.txt"
  for part in multiview depth; do
    [ -d "$d/$part" ] && continue
    zip -q -s 0 "$d/raw/MADS_$part.zip" --out "$d/raw/joined_$part.zip"
    unzip -q "$d/raw/joined_$part.zip" -d "$d/$part"
    rm "$d/raw/joined_$part.zip"
  done
}

fetch_aist() {
  # AIST++ annotations: 3D keypoints, 2D keypoints, SMPL motions and cameras.
  local d=$ROOT/aistplusplus
  for f in keypoints3d keypoints2d motions cameras; do
    get "$d/raw" "https://github.com/google/aistplusplus_dataset/releases/download/v1.0/$f.zip"
    [ -d "$d/annotations/$f" ] || unzip -q "$d/raw/$f.zip" -d "$d/annotations"
  done
}

fetch_3dpw() {
  # 3D Poses in the Wild, MPI, non-commercial research licence.
  local d=$ROOT/3dpw
  for f in sequenceFiles imageFiles; do
    get "$d/raw" "https://virtualhumans.mpi-inf.mpg.de/3DPW/$f.zip"
    [ -d "$d/$f" ] || unzip -q "$d/raw/$f.zip" -d "$d"
  done
}

all="poomsae tkd_imu cmu kyokushin halpe mads aist 3dpw"
status=0
for name in ${*:-$all}; do
  echo "$(date -Is) start $name" | tee -a "$LOGS/status.log"
  if "fetch_$name" >>"$LOGS/$name.log" 2>&1; then result=ok; else result=failed; status=1; fi
  echo "$(date -Is) $result $name, see $LOGS/$name.log" | tee -a "$LOGS/status.log"
done
du -sh "$ROOT"/*/ 2>/dev/null
exit $status
