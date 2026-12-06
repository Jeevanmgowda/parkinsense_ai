# ParkSense AI — Administrator Guide

## Initial administrator

The first admin can be created from the localhost setup screen or by running `python scripts/create_admin.py` with the active project Python. The web setup is deliberately loopback-only. Passwords are hashed with Argon2id; no default account is shipped.

## Roles

- `viewer`: read-only dashboards and reports.
- `operator`: parking lot/zone/slot operations, video processing and simulation.
- `trainer`: dataset, annotation, training and evaluation operations.
- `admin`: all permissions, user management, system settings and remote-access configuration.

The app enforces role levels in API dependencies. Assign the minimum role needed.

## Runtime paths

- `data/parksense_ai.db`: SQLite application data.
- `data/videos/`: uploaded videos.
- `data/images/`: uploaded images (where applicable).
- `data/datasets/`: dataset image files and imports.
- `data/models/`: local weights and trained models.
- `data/audio/`: synthesized WAV files.
- `data/outputs/`: annotated video and job output.
- `data/sim/`: generated simulation videos.
- `data/logs/`: application/worker logs.

All runtime user data and model weights are excluded from the source ZIP/git by default. Back up the database and any required uploads/weights before moving or updating the project.

## Backups

Stop the application before copying SQLite database and its `-wal` / `-shm` files. Prefer SQLite's backup API or a clean shutdown; never copy a live DB file alone while writes are active. Preserve `data/models`, datasets, videos, audio and outputs separately if needed.

## LAN use

1. Create an administrator over localhost.
2. Use a trusted LAN and firewall.
3. Run with `PARKSENSE_HOST=0.0.0.0 PARKSENSE_ALLOW_LAN=1 ./run.sh`.
4. From another device, open `http://<laptop-LAN-IP>:8000`.
5. Keep the host firewall restrictive and do not forward port 8000 from the public internet.
6. For external access use a VPN or HTTPS reverse proxy/tunnel with strong authentication and review proxy headers/cookie security.

The application uses HTTP-only session cookies and CSRF tokens. A production internet deployment still requires a TLS termination layer, secure proxy configuration, firewall rules, patch management and independent security review.

## Model administration

A model entry is a candidate until evaluated and activated. Verify task compatibility, local weights path, checksum, backend and license. A slot occupancy classifier must never be activated as a vehicle detector. Ultralytics/YOLO model and software licenses must be reviewed before a closed-source or distributed deployment. Checkpoint and source dataset terms are separate.

## System settings

System Configuration controls device preference, detector, tracking, occupancy, upload limits, audio, forecasting, emissions and network settings. Do not increase upload limits without considering disk capacity and request limits. Do not select `cuda` until `torch.cuda.is_available()` and a real CUDA tensor operation pass.
