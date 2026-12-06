#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="python3"; [[ -x .venv/bin/python ]] && PY="$ROOT/.venv/bin/python"
HOST="${PARKSENSE_HOST:-127.0.0.1}"; PORT="${PARKSENSE_PORT:-8000}"
if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && "${PARKSENSE_ALLOW_LAN:-0}" != "1" ]]; then echo 'Refusing non-loopback bind: set PARKSENSE_ALLOW_LAN=1 after creating an administrator.' >&2; exit 2; fi
if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" ]]; then
  USERS="$($PY - <<'PY'
import sqlite3, pathlib
p=pathlib.Path('data/parksense_ai.db')
if not p.exists():print(0)
else:
 try:print(sqlite3.connect(p).execute('select count(*) from users').fetchone()[0])
 except Exception:print(0)
PY
)"
  if [[ "$USERS" -lt 1 ]]; then echo 'Create the first administrator on localhost before enabling LAN access.' >&2; exit 2; fi
fi
mkdir -p data/logs
export PARKSENSE_ROOT="$ROOT"
"$PY" -m backend.parksense.jobs.worker >/dev/null 2>&1 & WORKER_PID=$!
cleanup(){ kill "$WORKER_PID" 2>/dev/null || true; wait "$WORKER_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
"$PY" -m uvicorn backend.parksense.main:app --host "$HOST" --port "$PORT" --proxy-headers
