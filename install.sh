#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info < (3,10): raise SystemExit('ParkSense AI requires Python 3.10 or newer.')
print('Python OK:',sys.version.split()[0])
PY
if [[ ! -d .venv ]]; then "$PYTHON_BIN" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements/base.txt
.venv/bin/python -m pip install -e .
./scripts/env/inspect_env.sh
printf '\nInstallation complete. Run ./run.sh\n'
