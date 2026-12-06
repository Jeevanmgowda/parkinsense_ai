#!/usr/bin/env bash
set -euo pipefail

# Run this on Raspberry Pi OS when preparing a Pi deployment.
# System packages require sudo; the main ParkSense app does not.
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip python3-opencv libcamera-apps
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install fastapi 'uvicorn[standard]' numpy
printf '\nRaspberry Pi prerequisites installed. Copy the ParkSense directory, calibrate the camera, and run ./run.sh.\n'
