# ParkSense AI — Product Vision and Architecture

Companion documents (same folder): `…EXISTING_PROJECT_AUDIT.md`, `…TECHNICAL_DECISIONS_AND_MODEL_RESEARCH.md`, `…COMPLETE_IMPLEMENTATION_PROMPT.md` (the authoritative build spec), `…REQUIREMENTS_AND_ACCEPTANCE_MATRIX.md`.

## 1. Product in one paragraph
ParkSense AI is a single-laptop, hardware-free platform that turns parking videos and images into trustworthy occupancy information. It detects and tracks vehicles with a real object detector, maps them onto calibrated slot polygons through a conservative FREE / OCCUPIED / UNKNOWN state machine, stores event-based history, forecasts demand when enough real data exists, announces availability with offline speech, lets you build and evaluate your own detection models, simulates lots for demonstrations, and estimates (never measures) avoided idling emissions. Everything is behind an authenticated browser UI.

## 2. Principles
1. **Honest by construction.** UNKNOWN is a first-class state. No fabricated metrics, no fake audio success, simulation and real data are tagged and never mixed silently.
2. **One integrated application,** not a set of demos: every page reads and writes through the same API, database and job system.
3. **Laptop-scale.** One Python backend, SQLite, worker processes. No Redis, Kafka, Docker requirement or cloud service.
4. **Swap-ready ML.** Detector, tracker, occupancy engine, TTS and forecaster sit behind adapters with a shared internal schema.
5. **Preserve and migrate** the existing prototype's data, routes and behaviours (see the audit).

## 3. Users and permissions

| Role | Can do |
|---|---|
| `viewer` | Read dashboards, analytics, history, play audio previews. No mutation. |
| `operator` | Viewer + upload videos/images, run jobs, edit lots/zones/slots/calibration, run simulation, manage audio settings, acknowledge alerts. |
| `trainer` | Operator + datasets, annotation, training, evaluation, model registry (activate/deactivate models). |
| `admin` | Everything + users, system configuration, retention, audit log, network settings. |

## 4. System context

```
 Browser (React SPA)  ──HTTPS/HTTP──►  FastAPI app (API + WS + static)
        ▲                                   │  enqueue / read status
        │ WebSocket (progress, state)       ▼
        │                         SQLite (WAL)  ◄── workers (spawned processes)
        │                              ▲             ├─ video worker   (detect→track→occupancy)
        └──────────────────────────────┘             ├─ training worker (train / evaluate / export)
                                                      ├─ audio worker   (TTS synth + playback)
                                                      ├─ analytics worker (aggregates, forecasts)
                                                      └─ simulator worker
        Files on disk: data/{videos,images,datasets,models,audio,outputs,sim}   (never raw frames in SQLite)
```

## 5. Module map (target repo layout)

```
ParkSense/
├── backend/parksense/
│   ├── core/            config, logging, paths, errors, hardware probe, licences
│   ├── db/              models.py, session.py, migrations/ (Alembic), repositories/
│   ├── auth/            hashing, sessions, csrf, rbac, audit
│   ├── api/v1/          routers per domain + schemas (pydantic) + deps
│   ├── realtime/        ws hub, topics, message schemas
│   ├── jobs/            queue (DB), worker runner, heartbeats, cancellation
│   ├── ingest/          upload handling, validation, metadata, frame extraction, sampling
│   ├── vision/
│   │   ├── detectors/   base.py (adapter), ultralytics_yolo.py, torchvision_det.py, onnx_runtime.py
│   │   ├── tracking/    kalman.py, bytetrack.py, camera_motion.py
│   │   ├── occupancy/   geometry.py, engine.py, state_machine.py, classical.py (legacy differencing)
│   │   ├── calibration/ versions, polygon validation, homography helpers
│   │   └── render.py    annotated frames/video
│   ├── datasets/        import, validate, split, convert (YOLO/COCO/PKLot XML), export, provenance
│   ├── annotation/      label CRUD, validation, format writers
│   ├── training/        orchestrator, callbacks, checkpoints, resume, logs
│   ├── evaluation/      metrics (P/R/F1/mAP/confusion/latency), reports
│   ├── registry/        model versions, status, activation
│   ├── analytics/       events, sessions, aggregation, reports, emissions
│   ├── forecasting/     features, baseline, gbm, backtest, sufficiency gate
│   ├── audio/           tts adapters, queue, templates, scheduler, playback, history
│   └── simulation/      lot model, scenarios, event generator, synthetic video renderer
├── frontend/            Vite + React + TS (src/pages, components, api client, ws client, design system)
├── legacy/              original static pages (served under /legacy until parity)
├── extras/hardware/     serial/MQTT adapters, Raspberry Pi script (archived, optional)
├── scripts/             env/, datasets/, install, run, demo data, smoke tests
├── tests/               unit/, integration/, e2e/, fixtures/
├── docs/                architecture/, user guide, API reference (generated), runbook
├── config/              defaults (settings.json, seed layout)
└── data/                runtime data (git-ignored)
```
Dependency rule: `vision`, `datasets`, `forecasting`, `audio`, `simulation` import only `core` and their own sub-packages; they never import `api`. The API and workers orchestrate them. This keeps each module testable without a web server.

## 6. Core data flows

### 6.1 Video → occupancy
1. `POST /videos` streams the upload to disk (UUID name), validates, stores metadata (fps, size, frames, duration, codec).
2. `POST /jobs/video` with `{video_id, lot_id, calibration_version, model_id, sample_fps, options}` creates a job (`queued`).
3. A video worker claims it, loads the detector (device auto/forced), loads the calibration, then loops: read sampled frame → detect → filter (class, confidence, size, region) → track → footprint-slot assignment → state machine → batch write (detections JSONL on disk, events in SQLite) → periodic progress + preview → check cancel flag.
4. On finish it writes the annotated MP4, summary stats and `completed`. The UI receives `job.progress` and `job.completed` over the WebSocket and shows results from `GET /jobs/{id}/results`.

### 6.2 Model lifecycle
Dataset (versioned, split) → annotation fixes → training job (checkpoints, logs, metrics streamed) → evaluation job (held-out test split, real metrics only) → registry entry (`pretrained | fine_tuned | custom`, status `candidate → validated → active`) → activation changes the model used by new jobs. A model with no evaluation row is shown as "not evaluated".

### 6.3 Audio lifecycle
Confirmed slot event → analytics emits `PARKING_AVAILABILITY_CHANGED` (payload: lot, zone counts, delta, threshold flags) → audio rules pick a template → queue applies dedupe/coalesce/priority → TTS worker synthesizes a WAV (or records a real failure) → playback in browser or on the server → history row with true status.

### 6.4 Simulation
A scenario (zones, slots, arrival/departure processes, seed, speed) drives a ground-truth state machine. Two outputs: (a) a synthetic event stream tagged `data_origin=simulation`; (b) an optional rendered synthetic video that feeds the **real** video pipeline, so detector output can be compared with ground truth (with the explicit caveat that synthetic success does not prove real-footage accuracy).

## 7. Frontend design system
- Dark and light themes via CSS variables; one accent colour; status colours fixed: FREE green, OCCUPIED red, UNKNOWN amber, forecast blue with hatching, simulation violet with a "SIMULATED" ribbon.
- App shell: left navigation grouped (Operate, Data & Models, Insights, Admin), top bar with lot selector, job tray, connection and user menu.
- Shared components: DataTable (sort/filter/paginate), JobProgress, StatusBadge, ConfirmDialog, EmptyState (with the next action), ErrorPanel (message + request id + retry), CanvasViewer (zoom/pan/overlays), ChartCard.
- Every page defines loading, empty and error states; no dead buttons; demo statistics only inside an explicitly banner-labelled demo mode.
- Accessibility baseline: keyboard navigation for tables, dialogs and the annotation canvas shortcuts; colour is never the only status carrier (icon + text).

## 8. Pages (18) — purpose summary
(Full per-page specs are in the implementation prompt §14.)

| # | Page | Purpose |
|---|---|---|
| 1 | Overview | Current lot state, counts by zone, active jobs, alerts, trend |
| 2 | Live Processing | Run/preview a job: annotated frames, detections, tracks, live counts |
| 3 | Parking Zones | Lots, zones, slot lists, activate/deactivate |
| 4 | Slot Calibration | Draw/edit polygons on a frame, lane polygons, versions |
| 5 | Video Manager | Upload, metadata, thumbnails, reprocess, delete |
| 6 | Dataset Manager | Datasets, versions, import, validation, splits, export |
| 7 | Annotation Studio | Box labelling with zoom/pan, validation, export |
| 8 | Training Laboratory | Configure and start training |
| 9 | Training Monitor | Live curves, logs, checkpoints, cancel/resume |
| 10 | Model Registry | Versions, provenance, activate, compare |
| 11 | Model Evaluation | Metrics, confusion matrix, latency, per-class |
| 12 | Predictive Analytics | Forecasts with data-sufficiency status |
| 13 | Audio Center | Engines, voices, templates, queue, history, test speech |
| 14 | Historical Analytics | Hourly/daily/weekly, sessions, durations |
| 15 | Reports | Generate/download CSV/PDF summaries, emissions report |
| 16 | Simulation | Scenarios, run/replay, ground truth vs detection |
| 17 | User Administration | Users, roles, sessions, audit log |
| 18 | System Configuration | Hardware report, devices, thresholds, retention, network, licences |

## 9. Deployment topology
- **Local:** `./run.sh` binds `127.0.0.1:8000`.
- **LAN:** `PARKSENSE_ALLOW_LAN=1 PARKSENSE_HOST=<iface-ip>` requires an existing admin account; the process refuses otherwise.
- **Internet:** only through a TLS-terminating reverse proxy or a private overlay network; app trusts proxy headers only from a configured address. Step-by-step in `docs/runbook/remote_access.md`.
- **Service:** hardened systemd unit (`NoNewPrivileges`, `ProtectSystem=strict`, writable `data/` only).

## 10. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| No suitable labelled data on the laptop | Training workflow ships and is tested on a tiny synthetic dataset; real training is marked "not yet run" until a dataset is imported |
| GPU/CUDA mismatch | Inspect-then-install procedure; CPU always works |
| AGPL exposure (default detector) | Licence banner, adapter swap, decision flagged to the owner |
| Real-footage accuracy unknown | Evaluation page reports only measured numbers; simulation is labelled |
| Long jobs freezing the UI | Worker processes + WebSocket progress + cancel |
| Scope size | 18 phases with completion criteria; vertical slices, each runnable |
