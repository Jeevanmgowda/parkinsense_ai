#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$ROOT/docs/architecture/ENVIRONMENT_REPORT.md"
mkdir -p "$(dirname "$OUT")"
{
  echo '# ParkSense AI environment report'
  echo
  echo "Generated: $(date -Is)"
  echo
  echo '## OS and kernel'
  cat /etc/os-release 2>/dev/null || true
  echo
  uname -a
  echo
  echo '## Python'
  python3 --version 2>&1 || true
  echo
  echo '## CPU'
  lscpu 2>/dev/null | grep -E 'Model name|CPU\(s\)|Architecture|Thread|Core|Socket' || true
  echo
  echo '## Memory and disk'
  free -h 2>/dev/null || true
  df -h "$ROOT" 2>/dev/null || true
  echo
  echo '## NVIDIA'
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; else echo 'nvidia-smi unavailable; CPU path selected'; fi
  if command -v nvcc >/dev/null 2>&1; then nvcc --version; else echo 'nvcc unavailable'; fi
  echo
  echo '## Media and audio tools'
  for c in ffmpeg ffprobe espeak-ng espeak piper paplay aplay; do command -v "$c" || echo "$c: unavailable"; done
  echo
  echo '## Node'
  node --version 2>/dev/null || echo 'node unavailable'
  npm --version 2>/dev/null || echo 'npm unavailable'
  echo
  echo '## Python packages'
  python3 - <<'PY'
import importlib.util
mods=['fastapi','uvicorn','numpy','cv2','sqlalchemy','alembic','scipy','shapely','sklearn','pandas','argon2','PIL','multipart','torch','torchvision','onnxruntime','ultralytics','pyttsx3']
for m in mods:
 try:
  found=importlib.util.find_spec(m) is not None
  version=''
  if found:
   x=__import__(m);version=' '+str(getattr(x,'__version__','installed'))
  print(f'- {m}: {"installed" if found else "unavailable"}{version}')
 except Exception as e:print(f'- {m}: import-error {e}')
PY
} > "$OUT"
echo "Wrote $OUT"
