# ParkSense AI build log

## Build workspace implementation

- Preserved the original prototype under `app/` and legacy hardware adapters under `extras/hardware/`.
- Added a separate FastAPI application under `backend/parksense/`.
- Added SQLAlchemy schema, SQLite WAL/foreign-key setup and Alembic baseline migration.
- Added Argon2id account hashing, database-backed hashed sessions, CSRF enforcement, roles, audit logging, initial-admin locality and a LAN bind guard.
- Added parking lot/zone/slot records, seeded Main Lot from the supplied `config/parking_slots.json`, and versioned polygon calibration.
- Added secure video/image upload services, video metadata extraction and background processing jobs.
- Added Torchvision and optional Ultralytics local-weight detector adapters, a Kalman/Hungarian tracker and geometric slot classification with time dwell/UNKNOWN states.
- Added dataset image and safe ZIP/YOLO-label import, annotation CRUD, dataset split/export, real scikit-learn HOG/HSV RandomForest slot-crop training, optional YOLO training, evaluation records and model registry safeguards.
- Added forecasting data gate and explicit persistence baseline, offline eSpeak synthesis and event notification queue, deterministic simulator, emissions calculation and WebSocket updates.
- Added static 19-page browser UI and API schemas.
- Added scripts, documentation, limitations and licence notes.

## Validation

Command:

```bash
python -m compileall -q backend scripts tests
node --check frontend/public/app.js
PYTHONPATH=. pytest -q
```

Result: **27 passed in 12.19 s**, JavaScript syntax passed and Python compilation passed.

HTTP smoke test by launching `./run.sh`:

- `GET /api/v1/system/health` → HTTP 200
- `GET /` → HTTP 200
- `GET /docs` → HTTP 200

## Known deviations and blockers

See `docs/DEVIATIONS.md`, `docs/BLOCKED_FEATURES.md`, `docs/TEST_RESULTS.md` and `docs/FINAL_ACCEPTANCE_REPORT.md`. In summary: no detector checkpoint or GPU in build container; no real labelled parking media; optional Ultralytics training not installed; full two-stage ByteTrack, forecast backtesting, Piper/ASR, complete dataset versioning, React migration and live webcam path remain incomplete or resource-dependent.
