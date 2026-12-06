#!/usr/bin/env bash
# Backwards-compatible setup entry point.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$ROOT/install.sh" "$@"
