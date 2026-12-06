#!/usr/bin/env bash
set -euo pipefail
if command -v espeak-ng >/dev/null 2>&1 || command -v espeak >/dev/null 2>&1; then echo 'Offline eSpeak TTS already available.'; exit 0; fi
if [[ "${1:-}" == "--yes" ]]; then sudo apt-get update && sudo apt-get install -y espeak-ng; else echo 'Audio engine missing. To install: sudo apt-get update && sudo apt-get install -y espeak-ng'; echo 'This script only prints the command unless --yes is provided.'; fi
