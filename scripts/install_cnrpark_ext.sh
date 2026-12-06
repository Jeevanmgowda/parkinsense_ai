#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT="/home/venom/Desktop/ParkSense_AI_Simulation_Real_Integration"
cd "$PROJECT"

if [[ ! -x .venv/bin/python ]]; then
  echo "ParkSense virtual environment missing. Run ./install.sh first." >&2
  exit 1
fi
if ! curl -fsS http://127.0.0.1:8000/api/v1/system/health >/dev/null; then
  echo "ParkSense server is not running. Open another terminal, run ./run.sh, then retry." >&2
  exit 1
fi

FREE_KB=$(df -Pk "$PROJECT" | awk 'NR==2 {print $4}')
if [[ -z "$FREE_KB" || "$FREE_KB" -lt 3145728 ]]; then
  echo "At least 3 GiB free disk space is recommended for the dataset archives and imported images." >&2
  exit 1
fi

RAW="$PROJECT/data/datasets/cnrpark_ext/raw"
LOG="$PROJECT/data/logs/cnrpark_import.log"
mkdir -p "$RAW" "$PROJECT/data/logs"

fetch_zip() {
  local url="$1" dest="$2" minimum_bytes="$3"
  if [[ -s "$dest" ]] && unzip -tq "$dest" >/dev/null 2>&1; then
    echo "Already downloaded and verified: $(basename "$dest")"
    return
  fi
  rm -f "$dest"
  echo "Downloading $(basename "$dest")..."
  curl --fail --location --retry 3 --retry-delay 2 --progress-bar "$url" --output "$dest"
  local size
  size=$(stat -c '%s' "$dest")
  if [[ "$size" -lt "$minimum_bytes" ]]; then
    echo "Download is unexpectedly small ($size bytes): $dest" >&2
    exit 1
  fi
  unzip -tq "$dest"
  echo "Verified: $(basename "$dest") ($((size / 1024 / 1024)) MiB)"
}

# Official CNRPark+EXT download page: https://cnrpark.it/
fetch_zip "https://cnrpark.it/dataset/CNRPark-Patches-150x150.zip" "$RAW/CNRPark-Patches-150x150.zip" 20000000
fetch_zip "https://cnrpark.it/dataset/CNR-EXT-Patches-150x150.zip" "$RAW/CNR-EXT-Patches-150x150.zip" 300000000
fetch_zip "https://cnrpark.it/dataset/splits.zip" "$RAW/splits.zip" 10000000

chmod +x scripts/integrate_cnrpark_ext.py
set -o pipefail
.venv/bin/python scripts/integrate_cnrpark_ext.py 2>&1 | tee "$LOG"

echo
echo "Dataset integration command finished."
echo "Log: $LOG"
echo "Open http://127.0.0.1:8000 -> Dataset Manager"
