#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="python3"
[[ -x .venv/bin/python ]] && PY="$ROOT/.venv/bin/python"
PYTHONPATH="$ROOT" "$PY" -m pytest -q
if command -v node >/dev/null 2>&1; then node --check frontend/public/app.js; else echo 'Node not found; frontend syntax check skipped.'; fi
"$PY" -m compileall -q backend scripts tests
