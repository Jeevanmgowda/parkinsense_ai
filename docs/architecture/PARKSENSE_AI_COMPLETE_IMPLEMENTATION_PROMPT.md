# PARKSENSE AI — COMPLETE IMPLEMENTATION PROMPT
*For a fresh Claude Code session opened in `/home/venom/Desktop/ParkSense_Complete_Project/ParkSense`.*

Read this whole file, then read the four companion documents in `docs/architecture/` (audit, vision, technical decisions, requirements matrix). This file is authoritative where they differ.

---

## 0. Rules of engagement

1. **Build, do not scaffold.** You are done only when §18 (final acceptance) passes. After each phase run its completion checks and record the *actual* output in `docs/architecture/BUILD_LOG.md` (command, exit code, relevant output). Never write "passed" for something you did not run.
2. **Safeguard first.** Before editing: `git status` (if a repo exists) and report it; copy the tree to `../ParkSense_backup_<timestamp>/` (excluding `.venv`); never delete user data; never overwrite `data/parksense.db`, `config/*.json` or `data/videos/*` without migration.
3. **Verify the audit.** The audit was made from an uploaded zip, not from your machine. In Phase 1 re-check its defects D1–D9 against the real tree; if the tree differs, trust the tree and note the difference.
4. **Inspect, then install.** No torch/CUDA/ultralytics/model/dataset downloads before the Phase 2 environment report. Large downloads (> 200 MB) need the user's prior confirmation in the final message of a phase only if they cannot be avoided; otherwise prefer the CPU build and small models.
5. **No fabricated results.** Training metrics, forecasts, latency numbers, dataset counts and audio success must come from executed code. Features blocked by missing data/resources are listed in `docs/BLOCKED_FEATURES.md` with exactly what is missing; they are never shown as working.
6. **Label data origin.** Every observation row carries `data_origin ∈ {live_camera, uploaded_video, simulation, synthetic_fixture}`.
7. **Keep it runnable.** After every phase, `./run.sh` starts and the existing 10 tests (or their migrated successors) pass. Commit (or tag a copy) at each phase boundary if a repo exists; otherwise keep dated snapshots under `../ParkSense_snapshots/`.
8. **No stopping after scaffolding.** If a phase's completion criteria fail, fix them before moving on. If something is genuinely impossible in the environment, document why in `BLOCKED_FEATURES.md` and continue with the remainder.
9. **Make decisions.** Where this prompt gives a default, use it. Where it says "inspect", branch on what you find. Ask the user only when something is impossible to proceed without (e.g., a licence decision in §4.3).

## 1. Objective
Transform the prototype into **ParkSense AI**: a hardware-free, authenticated, browser-operated platform on one Linux laptop that ingests parking videos/images, detects and tracks vehicles with a real model, determines slot occupancy (FREE/OCCUPIED/UNKNOWN), stores event-based history, forecasts demand when data suffices, speaks offline announcements, supports dataset→annotation→training→evaluation→registry workflows, simulates lots, estimates emissions benefits, and exposes 18 integrated pages. Webcam support stays optional.

## 2. Existing project: preserve / change (from the audit)
**Preserve behaviour of:** all current routes (`/`, `/display`, `/calibration`, `/api/status`, `/api/parking`, `/api/parking/history`, `/api/config` GET/POST, `/api/camera/start|stop`, `/api/video/upload`, `/api/videos`, `/api/calibration`, `/api/calibration/save`, `/api/calibration/reference`, `/api/frame.jpg`, `/api/stream.mjpg`, `/api/display`, `/api/emissions`) → keep them working (re-implemented over the new core) and mirrored under `/api/v1`; mark them `deprecated: true` in OpenAPI.
**Reuse:** `CameraSource` ABC, `WebcamSource`, `SyntheticSource` (as test fixture), `config.py` atomic JSON writes, calibration validation logic, `annotate_frame`, emissions formula, `generate_demo_video.py`, `check_camera.py`.
**Fix (defects):** D1 settings save must not drop the reference; D3 processing must never run under the API lock; D4 correct video timing/sampling with true EOF; D5 validate config types → 400 with field-level errors; D6 stream uploads to disk with a hard size cap, unique names, only video files listed; D7 event-based writes.
**Move to `extras/hardware/`:** `app/display/*`, `scripts/raspberry_pi_setup.sh` (not deleted).
**Migrate:** rows of `occupancy_samples`, `slot_events`, `vacancy_announcements` into the new schema with `data_origin='uploaded_video'` unless `source='demo'` (then `synthetic_fixture`); `config/parking_slots.json` → lot "Main Lot", calibration v1; `config/settings.json` → `settings` table.

## 3. Target structure
Exactly as in `PARKSENSE_AI_PRODUCT_VISION_AND_ARCHITECTURE.md` §5. Python package `backend/parksense` (add `pyproject.toml`; keep `app.main:app` importable as a shim that re-exports the new app, so the old `run.sh`/systemd unit keep working).

## 4. Environment and dependencies

### 4.1 Phase-2 inspection (write `ENVIRONMENT_REPORT.md`)
Collect with real commands: `/etc/os-release`, `uname -r`, `python3 --version` (require ≥ 3.10; use the newest available that all wheels support), `lscpu`, `free -h`, `df -h .`, `nvidia-smi` (if present), `nvcc --version` (if present), `pip list` of any existing venv, `ffmpeg -version` (if present), audio stack (`pactl info`, `aplay -l`), `which espeak-ng piper`, `node --version`/`npm --version`. Record absent tools as absent.

### 4.2 Layered requirements (create these files)
- `requirements/base.txt`: fastapi, uvicorn[standard], pydantic v2, sqlalchemy 2, alembic, numpy, opencv-python-headless, scipy, shapely, scikit-learn, pandas, argon2-cffi, python-multipart, websockets, pyyaml, pillow, psutil, orjson. Pin ranges after resolving in the venv; commit a `requirements/lock.txt` (`pip freeze`).
- `requirements/ml.txt`: torch/torchvision (installed by the script in §4.4, not listed blindly), ultralytics, onnxruntime.
- `requirements/audio.txt`: pyttsx3 (optional), sounddevice (optional); espeak-ng/piper are system/binary installs handled by `scripts/install_audio.sh` which **only prints the apt command** unless run with `--yes`.
- `requirements/dev.txt`: pytest, pytest-asyncio, pytest-cov, httpx, ruff, mypy (optional), playwright (E2E, optional).
Verify each package's current licence with `pip show` and write `docs/THIRD_PARTY_LICENSES.md`.

### 4.3 Licence gate
Ultralytics is AGPL-3.0 (see technical decisions §2.2). Implement the `torchvision` adapter in Phase 5 as well and make `detector.default_backend` configurable. In the Phase 5 report state which backend is active and why. Ask the user **once** (end of Phase 5) if they must keep the project closed-source; default to `ultralytics` otherwise.

### 4.4 Torch install procedure (`scripts/install_torch.sh`)
1. Read `ENVIRONMENT_REPORT.md`. No working `nvidia-smi` → install the **CPU** wheels.
2. Working GPU → fetch the official PyTorch "Get Started" selector page *now* and pick the build whose CUDA version ≤ the driver's reported CUDA version; install in `.venv` only.
3. Verify: `python -c "import torch;print(torch.__version__,torch.cuda.is_available())"` and one `cuda` matmul. On failure → reinstall CPU wheels and log why.
4. Never install drivers/CUDA toolkit system-wide.

## 5. Conventions (apply everywhere)
- **IDs:** UUIDv4 strings for entities exposed to the API; integer PKs internally are allowed but never returned.
- **Time:** UTC ISO-8601 in API (`2026-12-06T08:14:57Z`); video-relative times as `timestamp_s` floats.
- **Errors:** every non-2xx returns `{"error":{"code":"VALIDATION_ERROR","message":"…","details":[{"field":"vision.pixel_delta_threshold","issue":"must be an integer 0–255"}],"request_id":"…"}}`. Codes: `VALIDATION_ERROR 400/422`, `UNAUTHENTICATED 401`, `FORBIDDEN 403`, `NOT_FOUND 404`, `CONFLICT 409`, `PAYLOAD_TOO_LARGE 413`, `UNSUPPORTED_MEDIA 415`, `RATE_LIMITED 429`, `JOB_FAILED 500`, `DEPENDENCY_MISSING 503`.
- **Pagination:** `?limit=50&cursor=…` → `{"items":[…],"next_cursor":null}`.
- **Paths:** the API never returns server filesystem paths; files are addressed by id and served by `GET /…/{id}/file`.
- **Config precedence:** env vars (`PARKSENSE_*`) > `data/settings` table > `config/defaults.json`.
- **Logging:** structured JSON lines to `data/logs/parksense.log` (rotating 10 MB × 5) + human console; fields `ts, level, module, request_id, job_id, user_id, msg`. Never log passwords, tokens or full upload contents.
- **Concurrency:** API process is async; anything CPU/GPU-bound or longer than ~100 ms runs in a worker process. SQLite: WAL, `busy_timeout=10000`, one short transaction per write batch, SQLAlchemy engine per process.

---

## 6. Module specifications
Legend per module: **P**urpose · **I**nputs · **O**utputs · **L**ogic · **D**ependencies · **C**onfig · **DB** effects · **API** · **E**rrors · **T**ests · **A**cceptance.

### M1 `core` — configuration, hardware probe, licences
- **P** one source of truth for settings, paths, device selection, licence reporting.
- **I** env vars, `config/defaults.json`, `settings` table. **O** typed `Settings` object; `HardwareReport`; `LicenseReport`.
- **L** `probe_hardware()` returns `{os, kernel, python, cpu_model, cpu_cores, ram_gb, disk_free_gb, gpus:[{name, driver, vram_mb}], torch:{installed, version, cuda_available, cuda_version}, opencv, ffmpeg, audio:{pulse, alsa}, tts_engines:[…]}`; every field null/false when unavailable (no exceptions). `resolve_device(pref)`: `auto` → `cuda:0` only if `torch.cuda.is_available()` and a 1-element CUDA op succeeds, else `cpu`; `cuda` explicitly requested but unusable → `DEPENDENCY_MISSING`.
- **C** `device`, `data_dir`, `max_upload_mb` (default 2048 videos / 25 images), `bind_host`, `allow_lan`. **DB** `settings(key, value_json, updated_by, updated_at)`.
- **API** `GET/PATCH /api/v1/system/config`, `GET /api/v1/system/hardware`, `GET /api/v1/system/licenses`. **E** invalid values → field-level 422.
- **T** config precedence; device resolution with mocked torch; hardware probe on missing tools. **A** `/system/hardware` returns real values on the laptop; no exception paths leak.

### M2 `db` — schema, migrations, repositories
- **P** persistence with migrations. **L** Alembic baseline = new schema (§7); data migration script `scripts/migrate_legacy_db.py` copies legacy tables, is idempotent (records a `legacy_migration` marker row), and never touches the original file (works on a copy, then swaps only on success with a `.bak`).
- **T** fresh create, upgrade from legacy fixture DB, rollback of last revision (`alembic downgrade -1`) on a scratch DB, FK enforcement, index presence. **A** `alembic upgrade head` on an empty and on a legacy DB both succeed; migrated counts equal source counts.

### M3 `auth` — authentication, sessions, RBAC, audit
- **P** secure multi-user access. **I** username/password. **O** session cookie `ps_session` (HttpOnly, SameSite=Lax, Secure when `X-Forwarded-Proto=https` from a trusted proxy), CSRF token returned by `/auth/csrf`, header `X-CSRF-Token` required on POST/PUT/PATCH/DELETE.
- **L** argon2id (library defaults, parameters stored in the hash); passwords ≥ 10 chars, not equal to username; lockout/backoff: 5 failures per (username, IP) in 10 min → 429 with `Retry-After`; session 12 h sliding, absolute 7 d; tokens random 32 bytes, **stored hashed (SHA-256)**; logout deletes row; role check via dependency `require_role("operator")` with ordering viewer < operator < trainer < admin. First run: `scripts/create_admin.py` (interactive password prompt, never an echoed or default password). With zero users the API serves only `/auth/setup-status` and the setup message; **no default credentials exist**.
- **DB** `users, sessions, audit_log`. **API** see §8 "Auth". **E** generic "invalid credentials" (no user enumeration). **T** hashing, lockout, role matrix on every router (parametrised test enumerating all routes from OpenAPI and asserting an unauthenticated request returns 401), CSRF rejection, session expiry. **A** viewer cannot mutate anywhere; every privileged action produces an audit row.

### M4 `jobs` — queue and workers
- **P** run long work outside the API process. **I** job type + params. **O** `jobs` rows, progress events.
- **L** `jobs(status ∈ queued|running|completed|failed|cancelled, progress 0..1, heartbeat_at, cancel_requested)`. Worker runner: `python -m parksense.jobs.worker --types video,training,audio,analytics,simulation`; launched by the API supervisor (`multiprocessing.get_context("spawn")`) with per-type concurrency limits (`video:1 (gpu) / 2 (cpu)`, `training:1`, `audio:1`, `analytics:1`, `simulation:1`). Claim = single atomic `UPDATE … WHERE id=(SELECT … status='queued' ORDER BY priority, created_at LIMIT 1)`; heartbeat every 5 s; startup reaper marks jobs with stale heartbeat (> 60 s) `failed` with `error='worker lost'` (training jobs: `resumable=true` if a checkpoint exists). Cancel: API sets `cancel_requested`; worker polls at batch boundaries; training workers also get SIGTERM after 30 s grace.
- **API** `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`. **T** claim races (two workers, one job), cancel mid-run, reaper, progress monotonic. **A** a 2-minute video job leaves `/api/v1/system/health` responsive (p95 < 200 ms) while running.

### M5 `ingest` — upload, validation, frame extraction
- **P** accept videos/images safely. **I** multipart or raw stream. **O** `video_files`/`images` rows, stored UUID filename, metadata, thumbnail.
- **L** Stream chunks to `data/videos/<uuid>.<ext>` counting bytes; abort at limit (→413) and delete partial file. Extension allow-list `.mp4 .avi .mov .mkv .m4v .webm` (video) and `.jpg .jpeg .png .bmp .webp` (images). Content check: open with OpenCV, read first frame; images re-encoded through Pillow `verify()` then stored. Metadata via OpenCV (`fps, frame_count, width, height`) and `ffprobe` if present (codec, duration); `fps<=0` or `frame_count<=0` → fall back to counting by decode and flag `metadata_estimated`. Original filename is stored only as display text (sanitised). SHA-256 stored; duplicate upload returns `409` with the existing id unless `?allow_duplicate=1`.
  Sampling: `sample_fps` (default 5, max = source fps) → frame indices `round(i·fps/sample_fps)`; `max_side` resize (default 1280, keeps aspect; detections scaled back to source pixels).
  Reprocess = new job on the same `video_id`. Webcam: `camera` source type, opt-in, never started automatically.
- **API** `POST /videos`, `GET /videos`, `GET /videos/{id}`, `GET /videos/{id}/thumbnail`, `GET /videos/{id}/file`, `DELETE /videos/{id}`, `POST /images`, `GET /images`… **T** oversize abort cleans the partial file, bad extension, corrupt file, zero-byte, duplicate hash, sampling index math (including fps < sample_fps), path traversal filename. **A** upload of the generated demo MP4 shows correct metadata in the UI.

### M6 `vision.detectors` — detector adapters
- **P** uniform inference. **I** list of BGR frames. **O** `list[list[Detection]]` (schema in technical decisions §2.5).
- **L** Class map per backend → {car, motorcycle, bus, truck, bicycle}; drop others. Filters applied after the backend: `conf ≥ conf_min` (default 0.35; per-class overrides), box area between `min_box_area_px` (default 400) and 60 % of the frame, box clipped to frame and degenerate boxes (w or h < 4 px) removed, class-agnostic NMS IoU 0.6 across vehicle classes. Batch size from config (default 1 on CPU, 4 on GPU). `load()` failure → `DEPENDENCY_MISSING` with the reason; per-frame inference exception → frame marked `inference_failed`, counted, processing continues; > 5 consecutive failures → job fails with the last error. Warm-up run excluded from timing. Records per-frame latency.
- **C** `detector.backend`, `detector.model_id`, `conf_min`, `iou_nms`, `device`, `half_precision` (GPU only). **DB** none directly (jobs store `model_id`). **T** adapter contract test run against every adapter using a fake adapter plus the real one when weights are present; filter unit tests (clip, area, NMS, class map). **A** on the laptop, a real COCO-pretrained model detects cars in a sample image; adapters are interchangeable via config.
- Pretrained weights: download only on explicit `scripts/fetch_pretrained.py --backend <name>` (prints size + licence first). Register them in the registry as `kind=pretrained`, `evaluation=null`.

### M7 `vision.tracking` — multi-object tracker
- Implements technical decisions §3. **I** detections per frame + frame `dt`. **O** same detections with `track_id`; track table rows on termination (`first_ts, last_ts, class_mode, mean_conf, n_frames, trajectory_json` capped at 600 points, subsampled).
- Params: `high_conf=0.5, low_conf=0.2, match_iou=0.3 (stage 1), 0.5 (stage 2), min_hits=2 (at ≥5 fps; scaled by fps), track_buffer_s=3.0, stationary_px_per_s=12, max_scene_shift_px=40`.
- **T** synthetic trajectories: constant motion keeps ID; 1-s occlusion keeps ID; crossing paths keep IDs; vehicle leaving then a new one entering gets a new ID; duplicates suppressed; low-fps (2 fps) still associates; injected global shift flags `camera_moved`. **A** all pass; tracker throughput ≥ 200 fps on 20 objects on the laptop CPU (measure and log the real number; if lower, report it).

### M8 `vision.occupancy` — slot engine
- Implements technical decisions §4 exactly (footprint ratio 0.40, score weights 0.5/0.3/0.2, `s_accept=0.45`, tie margin 0.05, `t_occupy_s=3`, `t_free_s=5`, stationary gate). **I** tracked detections, calibration, frame timestamp, frame health flags. **O** per-slot `SlotObservation(slot_id, state, confidence, track_id, reason_code, ts)` and confirmed `OccupancyEvent`s.
- Reason codes: `CONFIRMED_VEHICLE, CONFIRMED_EMPTY, NO_DETECTOR_OUTPUT, SLOT_OUTSIDE_FRAME, AMBIGUOUS_OVERLAP, CAMERA_MOVED, NO_CALIBRATION, SLOT_INACTIVE, WARMING_UP`.
- Slots start `UNKNOWN/WARMING_UP`; the initial state is confirmed only after the same interval as any other transition. Timing is wall-clock of the *video* (`timestamp_s`), not frame counts.
- **T** (synthetic polygons and boxes, no model needed): vehicle in lane never occupies a slot; straddling vehicle assigned to higher score; near-tie → both UNKNOWN; moving vehicle never confirms; flicker shorter than the confirmation time causes no event; two events produce a session with correct duration; non-rectangular perspective polygons; inactive slots ignored; `camera_moved` forces UNKNOWN; property test: state sequence never goes FREE↔OCCUPIED without the confirmation interval elapsing. **A** all pass; engine is pure (no I/O) so it runs in unit tests.
- Keep `ClassicalOccupancyEngine` (legacy differencing) behind the same interface; selecting it shows a "low-trust" badge.

### M9 `vision.calibration` — lots, zones, slots, versions
- **P** slot geometry management. **L** A *lot* has zones; a zone has slots and optional `lane` polygons. Calibration is **versioned**: saving creates version n+1 for the lot (immutable rows) and stores `frame_width/height` and an optional reference frame (`calibration_reference_image_id`). Validation: ≥ 3 points; inside frame; polygon simple (non-self-intersecting, via Shapely `is_valid`); area ≥ 100 px²; unique slot ids per lot; overlap between two slots > 30 % of the smaller → warning (not error). Jobs pin a calibration version, so history stays interpretable. Reference-frame comparison for camera movement uses ORB matches against the stored frame (phase correlation fallback).
- **API** §8 "Lots & calibration". **T** validation matrix, versioning immutability, legacy migration, scaling between resolutions. **A** Calibration page can draw, edit, save, and the next job uses the new version.

### M10 `datasets` — dataset management
- **P** versioned datasets. **L** `datasets(name, task=detection, classes[])` → immutable `dataset_versions` (a frozen listing of items + splits + class map). Import: image folder/zip, YOLO-format zip, COCO json, PKLot-style XML (via `scripts/datasets/convert_pklot.py`), and **video → frames** (every Nth frame or scene-change filter, with `source_video_id` provenance). Validation report per version: unreadable images, too small (< 64 px), duplicate hashes, annotations out of bounds, degenerate boxes, unknown class ids, images without labels (allowed, counted as negatives), class imbalance table. Splits: default 70/15/15 **grouped by source video / capture day** to avoid leakage between adjacent frames; seed stored; train/val/test cannot share a group. Export: YOLO zip and COCO json with `data.yaml`. Provenance fields: `source_url, license_text, license_id, acquired_at, sha256, notes`.
- **API** §8 "Datasets". **T** import each format from tiny fixtures, split grouping, invalid-label detection, export→re-import round trip equality, provenance required for non-local sources. **A** a 30-image fixture dataset is created, validated, versioned, split and exported from the UI.

### M11 `annotation` — studio backend
- **L** `annotations(image_id, class_id, x,y,w,h normalised, source ∈ manual|imported|model_suggestion, author, version_counter)`; optimistic concurrency via `If-Match` (ETag = counter). Validation: box within image, w,h ≥ 0.5 % of image side, class exists. Optional **model-assisted suggestions** (`POST /images/{id}/suggest` runs the active detector; results are returned unsaved with `source=model_suggestion`; accepting saves them).
- **T** CRUD, concurrency conflict (409), validation, suggestion not persisted until accepted, export formats. **A** annotate 5 images in the UI and export valid YOLO labels that the training module accepts.

### M12 `training` — training orchestration
- **P** real training runs. **I** `TrainSpec{architecture, init_weights (registry id | "scratch"), dataset_version_id, imgsz(default 640), batch (default `auto` → derive from VRAM/RAM probe, fallback 4), epochs, lr0, optimizer ∈ {auto,SGD,AdamW}, augmentation preset ∈ {none, light, standard} + overrides, device, seed, patience, resume_from}`.
- **L** Preflight: dataset version has train+val items and ≥ 1 labelled box; weights exist; device usable; free disk ≥ 2× estimated checkpoints; else reject with a precise message. Execution in a training worker through `DetectorAdapter.train` with callbacks writing, every epoch: `epoch, train_loss components, val_loss, precision, recall, mAP50, mAP50-95, lr, epoch_time_s, gpu_mem` to `training_metrics`, checkpoint `last` and `best` files to `data/models/<run_id>/`, log lines to `data/logs/train_<run_id>.log`, WebSocket `training.metrics`. **Cancel** → worker stops at the epoch boundary (or SIGTERM), keeps checkpoints, status `cancelled`. **Resume** from `last` when the backend supports it; otherwise return `501 NOT_SUPPORTED` for that backend with a clear message. On success auto-run evaluation on the **test** split and register the model as `custom` (init=scratch) or `fine_tuned` (init=weights).
- **No dataset available:** the page shows "No dataset versions yet" and links to import; `scripts/make_toy_dataset.py` generates a tiny synthetic detection dataset (rendered vehicle-like shapes) **only** to exercise the pipeline; models trained on it are tagged `toy=true` and the UI says "pipeline test, not a usable detector".
- **T** (using the toy dataset, 2 epochs, CPU, imgsz 160): job runs to completion, metrics rows exist, checkpoints written, cancel works, resume works (if supported), preflight rejections. **A** a real run on the toy dataset completes on the laptop and the monitor page shows its real curves.

### M13 `evaluation`
- **L** Evaluates a model on a dataset-version split (default `test`) with fixed `conf=0.001` for mAP and operating `conf=0.35` for P/R/F1; IoU thresholds 0.5 and 0.5:0.95; outputs precision, recall, F1, mAP50, mAP50-95, per-class AP/P/R, confusion matrix (counts, with background row/column), PR curve points, **latency** (median/p95 ms per frame, 100 timed frames after 10 warm-up, batch 1) and **throughput** (fps), device and model version. Stored in `evaluations` with the dataset version hash. Pretrained models can be evaluated on any labelled version; results are stored, never invented. If a class has zero ground-truth instances its metrics are `null` (not 0).
- **T** hand-made predictions/ground truth where metrics are computed by hand (include a test with known mAP), null-class handling, latency measurement plumbing with a fake adapter. **A** evaluation of the toy model produces a stored row visible in the UI with a confusion matrix.

### M14 `registry`
- **L** `model_versions(model_id (stable family id), version (int), kind ∈ pretrained|fine_tuned|custom, architecture, backend, base_model_version_id, dataset_version_id, train_job_id, params_json, created_at, status ∈ candidate|validated|active|archived|failed, deployment ∈ none|active_default|active_lot:<lot_id>, license_id, file_sha256, size_bytes, toy)`. Activation: `POST /models/{id}/activate` requires an evaluation row (or explicit `force=true` from an admin, audited) and swaps the active model per scope atomically; deactivation falls back to the previous active or the configured pretrained default. Deleting a model with jobs referencing it → 409 (archive instead). Files are checksummed on load; mismatch → refuse.
- **T** activation atomicity, fallback, delete protection, checksum mismatch. **A** activate the toy model, run a video job, confirm job records that `model_id/version`.

### M15 `analytics` (+ emissions)
- Implements technical decisions §7 and §10. **L** `EventSink.write(events)` is idempotent per `(source_run_id, slot_id, ts, new_state)`; sessions derived at write time; aggregator job runs every 5 min (and on demand after a video job) building `analytics_summaries` buckets for lot/zone: `avg_occupied, max_occupied, min_free, samples, unknown_share`. Peak occupancy and average availability are computed from buckets. Reports: CSV (events, sessions, summaries) and a PDF/HTML summary (reuse the `pdf` skill or a pure-Python writer) with parameters and data-origin filters printed on page 1.
- Emissions: `emissions_parameter_sets(name, idle_L_per_h, co2_kg_per_L, avoided_search_s, notes, created_by)`; reports reference a set id.
- **API** §8 "Analytics". **T** event idempotency, session pairing incl. censored, bucket maths vs hand-computed, timezone/DST day boundaries (store UTC, bucket by the lot's IANA timezone), emissions numbers equal the legacy calculator on the same inputs. **A** after processing a video the Historical page shows hourly/daily numbers that match a SQL cross-check run in the test.

### M16 `forecasting`
- Implements technical decisions §8. **I** hourly/5-min buckets with `data_origin ∈ {live_camera, uploaded_video}` (simulation only in demo mode). **O** forecast arrays with intervals (quantile or residual-based, state which), model/backtest metadata. **L** `GET /predictions` first evaluates the sufficiency gate and returns `{"status":"insufficient_data","have_days":3.2,"need_days":7}` rather than numbers. Backtest on the latest 20 % chronologically; refit nightly or on demand; store `forecast_runs` (training window, metrics, baseline MAE, skill) and `predictions` rows with `kind='forecast'`.
- **T** leakage test (features at time t use only < t; shuffling future data does not change predictions at t), gate boundaries (6.9 / 7 / 27.9 / 28 days), baseline fallback when skill ≤ 0, chronological split asserts, deterministic output for a seed. **A** with ≥ 28 days of *simulated demo-mode* data the forecast page renders and every chart is stamped SIMULATED; with real data < 7 days it says it cannot forecast.

### M17 `audio` — offline audio intelligence (full specification)
- **P** convert parking events to spoken/sound announcements offline, safely and without spam.
- **Trigger events** (emitted by analytics from confirmed slot events and aggregates):
  `PARKING_AVAILABILITY_CHANGED` (payload `{lot_id, lot_name, ts, total, free, occupied, unknown, delta_free, zones:[{zone_id, name, free, total}], previous_free}`), `PARKING_LOW_AVAILABILITY` (free ≤ `low_threshold`, default 3 or 10 %, whichever larger; emitted on crossing only), `PARKING_FULL`, `PARKING_AVAILABLE_AGAIN`, `JOB_COMPLETED`, `JOB_FAILED`, `SYSTEM_ALERT`, `SCHEDULED_SUMMARY`.
- **Templates** (`audio_templates(event_type, lang, text, enabled)`, Jinja-like `{free}` `{zone_list}` safe substitution, no code execution): default `PARKING_AVAILABILITY_CHANGED`: *"ParkSense update. {free} spaces are currently available. {zone_sentences}"*, with zone sentence *"Zone {name} has {free} spaces available."* (zones with 0 free are omitted unless all are 0). Numbers are rendered as words by a small `num2words`-style helper (no dependency required; implement 0–9999 for en).
- **Queue design** (`audio_queue` table + in-memory heap in the audio worker): fields `priority (CRITICAL=0, HIGH=1, NORMAL=2, LOW=3), dedupe_key, created_at, not_before, text, template_id, voice_id, status`. Rules: (1) *Debounce*: same `dedupe_key` (e.g. `avail:<lot_id>`) within `min_interval_s` (default 30; per-event configurable) → new item dropped, history row `dropped_duplicate`. (2) *Coalesce*: if an item with the same key is still `queued`, replace its text/payload instead of adding. (3) *Significance filter*: `PARKING_AVAILABILITY_CHANGED` speaks only if `|delta_free| ≥ min_delta` (default 2) or the low/full thresholds were crossed. (4) *Quiet hours* (optional window) suppress NORMAL/LOW. (5) *Max queue length* 20, drop lowest priority oldest first. (6) A speaking item is never cut off except by CRITICAL.
- **TTS adapter interface** and engines per technical decisions §9; `healthcheck()` runs a real 1-word synthesis into a temp WAV and checks the file has audio frames (non-silent RMS > 0). Audio files stored as `data/audio/<uuid>.wav`, indexed in `audio_files(duration_s, sample_rate, engine, voice, text_hash, created_at, size_bytes)`; cache by `(text_hash, voice, rate)`; retention default 14 days and 500 MB, oldest first.
- **Controls:** voice, language, rate (0.5–2.0), volume (0–100 → applied at playback), voice preview (`POST /audio/preview`), play/pause/stop (server mode), enable/disable per event type, schedule (`audio_schedules(cron-like "HH:MM" list, event_type, lot_id)` for `SCHEDULED_SUMMARY`), sound alerts: 3 synthesised tones (`info`, `warning`, `critical`) generated with NumPy sine/envelope into WAV at install time (no external assets), mapped per event type.
- **Playback modes:** `browser` (default for remote users; UI fetches `GET /audio/files/{id}` and plays with `<audio>`; UI must handle autoplay restrictions with a visible "Enable sound" button) and `server` (`paplay`→`aplay` fallback chain, subprocess handle kept so stop = terminate, pause = SIGSTOP, resume = SIGCONT). If neither player exists: `DEPENDENCY_MISSING`.
- **History** (`audio_events`: `id, event_type, payload_json, text, priority, dedupe_key, status ∈ queued|synthesized|played|failed|dropped_duplicate|dropped_filtered, error, audio_file_id, created_at, played_at, engine, voice`).
- **Speech commands (optional, `audio.stt.enabled=false` by default):** if a local offline recogniser is installed, accept the fixed phrases "how many spaces", "which zone is free" via browser microphone → server STT; otherwise the card says "not installed". Not part of final acceptance.
- **API** §8 "Audio". **WS** `audio.event`, `audio.playback`. **E** no engine → 503 with install hint, never a 200 without a file; synthesis timeout 20 s → `failed`. **UI** Audio Center §14 page 13.
- **T** queue unit tests (priority, debounce, coalesce, significance, quiet hours, overflow, CRITICAL preemption); template rendering incl. number words and zero-zone omission; WAV validity (frames > 0, duration within ±30 % of expected from word count); a test with a fake adapter that fails (history shows `failed`); API tests; with a real engine installed an integration test marks itself `skip` with reason if no engine exists (never silently passes). **A** a confirmed OCCUPIED→FREE event in a processed video produces a real WAV and a `played`/`synthesized` history row; rapid flapping produces ≤ 1 announcement per `min_interval_s`.

### M18 `simulation`
- **P** ground-truth lot simulator for demos/tests; separate from real inference. **I** `Scenario{lot_layout (zones×rows×cols or from an existing lot), arrival_rate profile per hour, dwell time distribution (lognormal params), speed multiplier ×1…×600, seed, duration, special events}`. **O** (a) ground-truth timeline `sim_events` with `data_origin=simulation`; (b) optional synthetic video (top-down/oblique renderer reusing `SyntheticSource` drawing code, vehicles drawn as car-like sprites with colour/size variety, entering via a lane and parking, optional shadows/noise to make detection non-trivial) written as MP4 plus a ground-truth JSON per frame.
- **L** Discrete-event simulation with a seeded `numpy.random.Generator`; scenario replay with the same seed must reproduce byte-identical event lists. Comparison tool: given a video job over the synthetic video, compute per-slot state agreement with ground truth (time-weighted accuracy, transition delay median/p95, false events) and store as `simulation_comparisons`; the UI prints "synthetic data — not evidence of real-footage accuracy".
- **API** §8 "Simulation". **T** reproducibility, capacity never exceeded, dwell distribution sanity (mean within 10 % over large N), renderer output decodes, ground truth aligns with frames. **A** run scenario "Weekday campus", watch it live, export events, replay identical.

---

## 7. Database schema (SQLite via SQLAlchemy 2 + Alembic)
All tables have `id` (TEXT UUID PK) unless noted, `created_at` (UTC). `FK` = foreign key with `ON DELETE` shown. Indexes listed after each group. Foreign keys ON.

**Identity:** `users(username UNIQUE, password_hash, role CHECK IN (viewer,operator,trainer,admin), is_active, last_login_at)` · `sessions(user_id FK CASCADE, token_hash UNIQUE, expires_at, absolute_expires_at, ip, user_agent)` idx(`expires_at`) · `audit_log(user_id FK SET NULL, action, entity_type, entity_id, detail_json, ip)` idx(`created_at`, `entity_type+entity_id`).

**Parking model:** `lots(name UNIQUE, timezone, description)` · `zones(lot_id FK CASCADE, name, UNIQUE(lot_id,name))` · `slots(zone_id FK CASCADE, lot_id FK, slot_code, orientation_deg NULL, is_active, UNIQUE(lot_id,slot_code))` · `calibration_versions(lot_id FK, version INT, frame_width, frame_height, reference_image_id FK NULL, created_by, note, UNIQUE(lot_id,version))` · `calibration_slots(calibration_id FK CASCADE, slot_id FK, polygon_json, kind CHECK IN (slot,lane))` — lane polygons use `slot_id NULL` plus `label`. idx(`calibration_id`).

**Media & jobs:** `video_files(stored_name UNIQUE, display_name, sha256 UNIQUE, size_bytes, fps, frame_count, width, height, duration_s, codec, metadata_estimated, uploaded_by FK)` · `images(…same style, width, height)` · `jobs(type, status, priority, progress REAL, params_json, result_json, error, worker_id, heartbeat_at, cancel_requested, resumable, started_at, finished_at, created_by FK)` idx(`status,priority,created_at`) · `video_runs(job_id FK, video_id FK, lot_id FK, calibration_id FK, model_version_id FK, sample_fps, started_at, finished_at, frames_processed, frames_failed, annotated_file_name NULL, detections_file_name NULL, data_origin)` · `frame_results(run_id FK CASCADE, frame_index, timestamp_s, n_detections, inference_ms, flags_json)` — *one row per processed frame, no pixels* idx(`run_id,frame_index`); full per-frame detections live in the JSONL file named by the run.

**Tracking & occupancy:** `vehicle_tracks(run_id FK CASCADE, track_no INT, class_name, first_ts, last_ts, n_frames, mean_conf, trajectory_json)` idx(`run_id,track_no`) · `occupancy_events(run_id FK NULL, lot_id, slot_id FK, ts_video_s, ts_utc NULL, old_state, new_state CHECK IN (FREE,OCCUPIED,UNKNOWN), confidence, track_id NULL, reason_code, data_origin, UNIQUE(run_id,slot_id,ts_video_s,new_state))` idx(`lot_id,ts_utc`, `slot_id,ts_utc`) · `parking_sessions(slot_id FK, lot_id, start_ts, end_ts NULL, duration_s NULL, censored BOOL, track_id NULL, run_id, data_origin)` idx(`slot_id,start_ts`) · `analytics_summaries(lot_id, zone_id NULL, bucket CHECK IN (5m,1h,1d), bucket_start, avg_occupied, max_occupied, min_free, samples, unknown_share, data_origin, UNIQUE(lot_id,zone_id,bucket,bucket_start,data_origin))`.
*Wall-clock mapping:* uploaded videos have no real time axis; a run stores `ts_video_s` always and `ts_utc` only if the user supplies `recorded_start_utc` for the video (needed for hourly/weekly analytics and forecasting; without it those views say "no wall-clock time for this source").

**ML:** `datasets(name UNIQUE, task, classes_json, description)` · `dataset_versions(dataset_id FK, version INT, class_map_json, split_seed, content_hash, validation_report_json, frozen_at, provenance_json, UNIQUE(dataset_id,version))` · `dataset_items(version_id FK CASCADE, image_id FK, split CHECK IN (train,val,test), group_key)` idx(`version_id,split`) · `annotations(image_id FK CASCADE, class_name, x,y,w,h REAL (normalised), source, author FK, revision INT)` idx(`image_id`) · `training_jobs(job_id FK, dataset_version_id FK, spec_json, backend, device, status, best_epoch, started_at, finished_at, toy BOOL)` · `training_metrics(training_job_id FK CASCADE, epoch, metrics_json, created_at)` · `model_versions(see M14)` · `evaluations(model_version_id FK, dataset_version_id FK, split, metrics_json, confusion_json, pr_curve_json, latency_ms_median, latency_ms_p95, throughput_fps, device, created_at)` · `predictions(forecast_run_id FK, lot_id, zone_id NULL, target_ts, horizon_min, yhat, lo, hi, kind CHECK(kind='forecast'))` · `forecast_runs(model_name, train_start, train_end, test_start, test_end, mae, rmse, baseline_mae, skill, status, note)`.

**Audio & simulation:** `audio_templates`, `audio_schedules`, `audio_events`, `audio_files`, `audio_settings(key,value_json)` (see M17) · `simulation_scenarios(name, params_json, seed)` · `simulation_runs(scenario_id FK, status, speed, started_at, finished_at, events_count, video_file_id NULL)` · `sim_events(run_id FK CASCADE, ts_s, slot_id, state)` · `simulation_comparisons(run_id FK, video_run_id FK, metrics_json)`.

**Config:** `settings(key PK, value_json, updated_by, updated_at)` · `emissions_parameter_sets(…)` · `legacy_migration(marker PK, done_at, counts_json)`.

**Retention (admin-configurable, enforced by a nightly job that logs what it deleted):** `frame_results` + detection JSONL 30 d; annotated videos 30 d; sessions/events forever; audio files 14 d/500 MB; `audit_log` 365 d; `sessions` expired rows daily; job logs 90 d. Migrations are forward-only in production; each revision must have a tested `downgrade()` for development rollback.

---

## 8. REST API contract (`/api/v1`)
Auth column: **P** public, **V** viewer+, **O** operator+, **T** trainer+, **A** admin. All mutating calls need CSRF. Request/response bodies are JSON unless stated. Common errors per §5 plus the specific ones listed.

### Auth & users
| Method URL | Auth | Request → Response | Errors / side effects |
|---|---|---|---|
| `GET /auth/setup-status` | P | → `{needs_admin:bool}` | — |
| `POST /auth/login` | P | `{username,password}` → `{user:{id,username,role}}` + cookie | 401 generic; 429 lockout; audit `login` |
| `POST /auth/logout` | V | → 204 | deletes session |
| `GET /auth/me` | V | → `{id,username,role,expires_at}` | 401 |
| `GET /auth/csrf` | V | → `{token}` | — |
| `GET/POST /users`, `PATCH/DELETE /users/{id}` | A | user fields (`username, role, is_active, password` on create/reset) → user | 409 duplicate; cannot delete/demote the last admin; audit |
| `GET /users/{id}/sessions`, `DELETE /sessions/{id}` | A | → list / 204 | force logout |
| `GET /audit` | A | filters `user,action,from,to` → page | — |

### Lots & calibration
| `GET/POST /lots`, `GET/PATCH/DELETE /lots/{id}` | V/O | `{name,timezone,description}` | 409 name; delete refused (409) if runs exist (archive flag instead) |
| `GET/POST /lots/{id}/zones`, `PATCH/DELETE /zones/{id}` | V/O | `{name}` | — |
| `GET /lots/{id}/slots`, `POST /lots/{id}/slots`, `PATCH /slots/{id}` | V/O | `{zone_id,slot_code,is_active,orientation_deg}` | 409 code dup |
| `GET /lots/{id}/calibrations`, `GET /calibrations/{id}` | V | → versions / full polygons | — |
| `POST /lots/{id}/calibrations` | O | `{frame_width,frame_height,reference_image_id?,note,slots:[{slot_code,zone,polygon}],lanes:[{label,polygon}]}` → calibration | 422 per-polygon details; creates v+1; audit |
| `POST /calibrations/{id}/validate` | O | → `{errors[],warnings[]}` | dry run |
| `POST /lots/{id}/calibrations/from-frame` | O | `{video_id,frame_index}` → `{reference_image_id}` | grabs a frame for the editor |

### Media
| `POST /videos` (multipart `file`, query `allow_duplicate`, `recorded_start_utc`) | O | → video | 413, 415, 409 duplicate, 422 unreadable |
| `GET /videos`, `GET /videos/{id}`, `GET /videos/{id}/thumbnail`, `GET /videos/{id}/frame?index=n`, `GET /videos/{id}/file` (Range supported) | V | | 404 |
| `PATCH /videos/{id}` `{display_name,recorded_start_utc}`; `DELETE /videos/{id}` | O | | 409 if referenced by a retained run unless `?cascade=1` |
| `POST /images` (multipart, multiple), `GET /images`, `GET /images/{id}/file`, `DELETE /images/{id}` | O/V | | same limits |

### Jobs & processing
| `POST /jobs/video` | O | `{video_id,lot_id,calibration_id?,model_version_id?,sample_fps,max_side,engine:"detection"|"classical",render_annotated:bool,device:"auto"|"cpu"|"cuda"}` → job (202) | 409 if the same video+calibration+model is already queued/running; 503 model/device missing |
| `POST /jobs/image` | O | `{image_id,lot_id,calibration_id?,model_version_id?}` → synchronous-in-worker job (202) with result | |
| `GET /jobs?type=&status=`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel` | V/V/O | job with `progress, eta_s, error` | cancel on finished job → 409 |
| `GET /runs/{id}` summary; `GET /runs/{id}/frames?from=&to=`; `GET /runs/{id}/detections?frame=` (reads JSONL); `GET /runs/{id}/tracks`; `GET /runs/{id}/events`; `GET /runs/{id}/video` (annotated, Range); `GET /runs/{id}/export.csv` | V | | 404; 409 while running (partials allowed for `frames`/`events`) |
| `GET /live/status`, `POST /live/webcam/start|stop` `{device_index}`, `GET /live/stream.mjpg` | V/O | optional webcam preview through the same engine | disabled unless `webcam.enabled` |

### Occupancy
| `GET /lots/{id}/occupancy` | V | → `{ts,source_run_id,data_origin,total,free,occupied,unknown,occupancy_pct,zones:[{id,name,free,occupied,unknown,total}],slots:[{slot_code,zone,state,confidence,track_id,since,reason_code}]}` | when no run has produced data: `{"status":"no_data"}` with 200 |
| `GET /lots/{id}/events?from=&to=&slot=` | V | page of events | |
| `GET /lots/{id}/sessions?from=&to=` | V | page | |

### Datasets & annotation
| `GET/POST /datasets`, `GET/PATCH/DELETE /datasets/{id}` | V/T | `{name,classes[],description}` | delete refused if a version trained a retained model (409) |
| `POST /datasets/{id}/import` (multipart zip or JSON `{video_id,every_n,max_frames}`) + query `format=images|yolo|coco|pklot_xml|video_frames`, `provenance` JSON | T | → job (202) | 413/415; invalid archives reported in job result |
| `GET /datasets/{id}/items?split=&labelled=&cursor=` | V | | |
| `POST /datasets/{id}/versions` `{split:{train,val,test},seed,group_by}` → freezes | T | version + validation report | 422 if empty or a class has zero labels (warning only) |
| `GET /dataset-versions/{id}`, `GET /dataset-versions/{id}/report`, `POST /dataset-versions/{id}/export?format=yolo|coco` (→ job; `GET …/export/{file_id}`) | V/T | | |
| `GET /images/{id}/annotations`, `PUT /images/{id}/annotations` (full replace, `If-Match`), `POST /images/{id}/suggest` | V/T | `{boxes:[{class_name,x,y,w,h}]}` | 409 stale ETag; 422 invalid boxes with indices |

### Training, models, evaluation
| `POST /training/jobs` | T | `TrainSpec` → job | 422 preflight failures listed; 503 device |
| `GET /training/jobs`, `GET /training/jobs/{id}`, `GET /training/jobs/{id}/metrics`, `GET /training/jobs/{id}/log?tail=200`, `POST /training/jobs/{id}/cancel`, `POST /training/jobs/{id}/resume` | V/T | | 501 resume unsupported |
| `GET /models`, `GET /models/{id}`, `PATCH /models/{id}` `{notes,status}`, `POST /models/{id}/activate` `{scope:"default"|"lot",lot_id?,force?}`, `POST /models/{id}/deactivate`, `DELETE /models/{id}` (archive) | V/T | | 409 not evaluated (without force) |
| `POST /models/import` (multipart weights + metadata) | T | → registers `kind=pretrained` after sha256 + loadability check | 422 not loadable |
| `POST /evaluations` `{model_version_id,dataset_version_id,split}` → job; `GET /evaluations`, `GET /evaluations/{id}` | T/V | | |

### Analytics, forecasting, reports, emissions
| `GET /analytics/summary?lot_id&from&to&bucket` | V | buckets | `data_origin` filter param `origin=real|simulation|all` (default real) |
| `GET /analytics/peaks`, `GET /analytics/durations` | V | | |
| `GET /predictions?lot_id&horizon=` | V | forecast or `{status:"insufficient_data",…}` | |
| `POST /predictions/train` | T | → job | 409 insufficient data |
| `GET /reports` , `POST /reports` `{type: occupancy|events|sessions|emissions, lot_id, from, to, format: csv|pdf|html, origin}` → job; `GET /reports/{id}/file` | V/O | | |
| `GET/POST /emissions/parameter-sets`, `GET /emissions/estimate?lot_id&from&to&set_id` | V/A | → estimate + methodology string + `status:"modelled_estimate"` | |

### Audio
| `GET /audio/engines` | V | → `[{name,available,voices[],license?,error?}]` | |
| `GET/PATCH /audio/settings` | V/O | `{enabled,engine,voice,language,rate,volume,playback_mode,low_threshold,min_delta,min_interval_s,quiet_hours}` | 422 |
| `GET/PUT /audio/templates` | V/O | | unsafe placeholders → 422 |
| `POST /audio/preview` `{text?,template_id?,voice,rate}` → `{audio_file_id,duration_s}` | O | | 503 no engine; 504 timeout |
| `POST /audio/announce` `{event_type,payload,priority}` (manual trigger) | O | → audio_event | |
| `GET /audio/files/{id}` (audio/wav, Range) , `DELETE /audio/files/{id}` | V/O | | |
| `POST /audio/playback/{audio_file_id}/play|pause|resume|stop` (server mode) | O | | 409 nothing playing |
| `GET /audio/queue`, `DELETE /audio/queue/{id}`, `GET /audio/history?status=&from=` | V/O | | |
| `GET/POST/DELETE /audio/schedules` | O | | |

### Simulation
| `GET/POST /simulation/scenarios`, `PATCH/DELETE …/{id}` | V/O | | |
| `POST /simulation/runs` `{scenario_id,speed,render_video}` → run; `GET /simulation/runs/{id}`; `POST …/stop`; `GET …/events`; `GET …/video`; `POST …/replay` | V/O | | 409 already running |
| `POST /simulation/runs/{id}/compare` `{video_run_id}` | O | → comparison metrics | |

### System
| `GET /system/health` | P (minimal) | `{status,db,workers:[{type,alive}],version}` | |
| `GET /system/hardware`, `GET /system/config`, `PATCH /system/config`, `GET /system/licenses`, `GET /system/retention`, `POST /system/retention/run` | V/A/A | | |
| `GET /system/blocked-features` | V | → contents of `BLOCKED_FEATURES.md` as JSON | |
Legacy routes remain as thin wrappers (deprecated) and map to lot "Main Lot".

## 9. WebSocket contract
Single endpoint `GET /ws/v1` (cookie auth; origin check against allowed origins; closes with 4401 if unauthenticated). Client → server: `{"op":"subscribe","topics":["job:<id>","lot:<id>:occupancy","training:<id>","audio","system"]}` / `unsubscribe` / `ping`. Server → client envelope `{"topic":"…","type":"…","ts":"…","seq":n,"data":{…}}`; `seq` per topic lets the client detect gaps and refetch. Types:
- `job.progress {job_id,progress,stage,eta_s,frames_done}` (≤ 2 per second) · `job.completed {job_id,run_id}` · `job.failed {job_id,error}` · `job.cancelled`.
- `run.preview {job_id,frame_index,jpeg_base64 or binary frame,detections,slots}` (binary message variant; dropped if the client is behind).
- `lot.occupancy {lot_id,counts,zones,changed_slots[]}` on confirmed changes only.
- `training.metrics {job_id,epoch,metrics}` · `training.log {line}` · `training.status`.
- `audio.event {id,status,text}` · `audio.playback {file_id,state}`.
- `system.alert {level,message}` · `sim.tick {run_id,t,free,occupied}`.
Server caps subscriptions per socket (20) and message rate; a viewer can subscribe only to read topics; reconnect with exponential back-off (client) and resubscribe; heartbeat ping every 20 s.

## 10. Security requirements (acceptance-tested)
Everything in technical decisions §12, plus: security headers (`Content-Security-Policy` without inline scripts, `X-Content-Type-Options`, `Referrer-Policy`, `X-Frame-Options: DENY`); CORS disabled by default (same-origin SPA); upload content sniffing; ZIP imports guarded against zip-slip, symlinks and zip bombs (max members, max expanded size ratio); SQL via ORM/bound parameters only; templates for audio text restricted to a whitelist of fields; subprocess calls (`ffprobe`, `paplay`) use argument lists, never `shell=True`; secrets (session signing salt, if any) generated on first run into `data/secret.key` with mode 0600; startup refuses a non-loopback bind unless an admin exists and `PARKSENSE_ALLOW_LAN=1`; `docs/runbook/remote_access.md` documents reverse proxy (TLS, forwarded headers) and private-overlay setups and states that port-forwarding the raw app port is unsupported.

## 11. Logging and diagnostics
JSON logs (§5). `GET /system/health` plus a Diagnostics section on System Configuration (worker liveness, queue depth, disk, last errors). Every request has `X-Request-ID` echoed in responses and error bodies. Slow queries (> 250 ms) logged at WARNING.

## 12. Test strategy and gates
Layout: `tests/unit`, `tests/integration`, `tests/e2e`, `tests/fixtures` (tiny generated assets only; fixtures are produced by `tests/fixtures/make_fixtures.py`, never large binaries in git). Markers: `@pytest.mark.model` (needs real pretrained weights; auto-skip with a reason if absent), `@pytest.mark.gpu`, `@pytest.mark.audio_engine`, `@pytest.mark.slow`, `@pytest.mark.e2e`. Coverage by area: the 20 areas in the directive each have at least the tests named in their module's **T**. Frontend: Vitest component tests for the shared components and the annotation canvas math; Playwright E2E (if installable) covering login → upload → job → results → calibrate → dataset → annotate → toy-train → evaluate → activate → audio preview → simulate. Rules: coverage report generated (`pytest --cov`) and the real percentage recorded (no threshold is claimed in advance; target ≥ 70 % on `backend/parksense` excluding adapters that need optional engines); `scripts/run_all_tests.sh` prints a summary table (passed/failed/skipped per marker) and writes `docs/TEST_RESULTS.md` containing the raw summary lines, date and environment. Skipped tests must state why; a skip due to a missing dependency is reported under BLOCKED, not as passed.

## 13. Installation, startup, shutdown
- `scripts/env/inspect_env.sh` → `ENVIRONMENT_REPORT.md`. `./install.sh [--cpu|--gpu auto] [--with-audio] [--with-dev] [--no-frontend]` → creates `.venv`, installs layered requirements, runs `install_torch.sh`, builds the frontend if Node ≥ 18 exists (else uses `frontend/dist` if present, else tells the user exactly what is missing), runs `alembic upgrade head`, migrates legacy data (with backup), generates tone WAVs, prompts to create the admin (`scripts/create_admin.py`), and runs `scripts/smoke_test.py`. Idempotent and safe to re-run. Prints the commands it ran and never uses `sudo` except printing suggested `apt` lines.
- `./run.sh [--host H --port P]` → starts uvicorn plus the worker supervisor; waits for `/system/health`; prints URLs; SIGINT/SIGTERM → API stops accepting jobs, running video/audio jobs get 20 s to checkpoint or are re-queued as `queued` with `resumable` set, training workers are signalled to checkpoint, DB closed cleanly. `./stop.sh` finds the PID file (`data/parksense.pid`) and sends SIGTERM, escalating to SIGKILL after 40 s. `deploy/parksense.service` hardened (`NoNewPrivileges=yes`, `ProtectSystem=strict`, `ReadWritePaths=<project>/data`, `Restart=on-failure`, environment file for `PARKSENSE_*`).
- `scripts/demo_data.py` generates demo assets (synthetic video, toy dataset, simulation scenario) — never loads fake "real" history.

---

## 14. Frontend specification
**Stack:** Vite + React 18 + TypeScript (strict), React Router, TanStack Query (server state), a typed API client generated from the OpenAPI schema (`openapi-typescript`), one WebSocket manager (reconnect, resubscribe, per-topic handlers), Recharts for charts, plain `<canvas>` for the viewer/annotation/calibration tools, CSS variables for theming. Built to `frontend/dist`, served by FastAPI at `/`; the legacy pages stay at `/legacy/…`. Global behaviours: 401 → redirect to Login; 403 → inline "requires role X"; 5xx/network → `ErrorPanel` with request id and Retry; destructive actions through `ConfirmDialog`; role-gated controls are *hidden for lack of read access* and *disabled with a tooltip* for lack of write access; all lists paginate; time shown in the lot's timezone with UTC on hover; data-origin badge on every number sourced from simulation/synthetic data.

For each page below: **Purpose · Layout · Data/API · Actions · States (loading/empty/error) · Validation · Permissions**.

1. **Overview** — *Purpose:* current situation at a glance. *Layout:* lot selector; KPI row (total/free/occupied/unknown, occupancy %); zone bars; slot grid coloured by state with reason tooltip; last-24 h occupancy sparkline; active-jobs tray; alert list. *API:* `GET /lots/{id}/occupancy`, `/analytics/summary`, `/jobs?status=running`, WS `lot:<id>:occupancy`. *Actions:* click slot → side panel (state, since, track, recent events); "Open live processing". *States:* empty = "No processed data yet — upload a video" (button); error panel. *Perm:* V.
2. **Live Video Processing** — *Purpose:* start a job and watch it. *Layout:* left form (video, lot, calibration version, model, sample fps, device, annotate on/off), centre preview canvas with boxes/track ids/slot polygons toggles, right panel live counts + log + progress/ETA. *API:* `POST /jobs/video`, WS `job:<id>`, `run.preview`. *Actions:* Start, Cancel, Download annotated video when done, "Open results". *Validation:* required fields; shows the resolved device; warns when the model is `not evaluated`/`toy`. *States:* queued (position), running, failed (error text from job), cancelled. *Perm:* O.
3. **Parking Zones** — lots/zones/slots tree with CRUD, slot active toggle, per-zone counts. *API:* §8 Lots. *Validation:* unique names/codes. *Perm:* V read, O write.
4. **Slot Calibration** — canvas on a chosen frame (from a video via frame picker or an uploaded image); tools: add polygon (click points, close with double-click/Enter), move vertex, move polygon, delete, duplicate, add *lane* polygon, snap-to-grid option, zoom/pan, undo/redo (50 steps), slot-code editor with auto-numbering, zone assignment, overlay of the previous version, validation panel (errors/warnings from `/calibrations/{id}/validate`), "Save as version n+1" with note, version list + restore. *Perm:* O. *Empty:* "Pick a frame to start."
5. **Video Manager** — table (thumbnail, name, duration, fps, resolution, size, uploaded, runs count), drag-and-drop multi-upload with per-file progress and cancel, rename, set recorded start time, preview player, delete (confirm, cascade option), "Process" shortcut. *Errors:* 413/415/409/422 shown per file. *Perm:* V list, O mutate.
6. **Dataset Manager** — datasets list; detail with versions, class list editor, import wizard (source type → file/video → provenance form (source URL, licence, notes; required for non-local sources) → job progress), validation report viewer (counts + clickable offending items), create-version dialog (split ratios, group-by, seed), export buttons, delete/archive. *Perm:* V read, T write.
7. **Annotation Studio** — image strip + canvas (zoom with wheel, pan with drag/space, box draw/resize/move, class hotkeys 1–9, delete, copy previous image's boxes, next/prev, filter unlabelled), class panel, "model suggestions" button (shows ghost boxes to accept/reject), autosave with ETag conflict dialog, validation highlights, progress (labelled/total), export. *Perm:* T edit, V view.
8. **Training Laboratory** — form: architecture (from adapter capabilities), init weights (registry + scratch), dataset version (shows sizes/classes/toy flag), imgsz, batch (auto/manual), epochs, lr, optimizer, augmentation preset (+ advanced overrides), device (shows availability), seed, patience; live preflight check (calls the same validation without starting); Start. Shows a banner when only a toy dataset exists. *Perm:* T.
9. **Training Monitor** — list of jobs; detail with live loss/metric curves, epoch table, log tail with follow toggle, GPU/CPU/RAM gauges (psutil/nvidia-smi if available), checkpoint list, Cancel, Resume, "Evaluate best". *Empty/error states* as standard. *Perm:* V view, T control.
10. **Model Registry** — table (name, version, kind badge pretrained/fine-tuned/custom/toy, status, dataset version, metrics summary or "not evaluated", licence, size, created); compare two versions (side-by-side metrics); activate (scope default/lot) with confirmation; archive; import weights. *Perm:* V, T.
11. **Model Evaluation** — pick model + dataset version + split → run; results: P/R/F1/mAP cards, per-class table, confusion matrix heat-map (counts + normalised toggle), PR curves, latency/throughput with device; history list; export JSON/CSV. Null metrics shown as "n/a (no ground truth)". *Perm:* V, T run.
12. **Predictive Analytics** — lot selector, horizon selector; status card (data days available vs required, coverage %, data origins); forecast chart with interval band hatched blue and observed line solid; peak hours table; expected free spaces; time-to-change estimate; model card (training window, MAE/RMSE, baseline MAE, skill, whether the baseline is being served); "Retrain". When insufficient → only the status card and guidance. *Perm:* V, T retrain.
13. **Audio Center** — tabs: *Status* (engines, availability, voices, licence text, test), *Settings* (enable, engine, voice, language, rate, volume, playback mode, thresholds, quiet hours), *Templates* (edit with placeholder help and live preview), *Queue* (items with priority, cancel), *History* (filterable table with status and error text, replay button for existing files), *Schedules*, *Files* (size, duration, delete), *Test* (type text → Speak, preview each alert tone, stop). Browser "Enable sound" button handles autoplay policy. *Perm:* V view/preview, O change.
14. **Historical Analytics** — filters (lot, zone, range, origin); charts: hourly occupancy profile, daily trend, weekly heat-map (weekday × hour), peak occupancy, average availability; sessions table with duration stats (median/p90/count, excluding censored with a note); export CSV. Requires wall-clock time; otherwise explains why. *Perm:* V.
15. **Reports** — create report (type, lot, range, format, origin) → job → list with download; emissions tab: parameter-set editor, estimate with formula rendering and the "modelled estimate, not a measurement" statement, comparison across sets. *Perm:* V list/download, O create, A edit parameter sets.
16. **Simulation** — scenario list/editor (zones×rows×cols or from lot, arrival profile editor per hour, dwell distribution, seed, duration), run controls (speed slider, pause/stop), live lot view fed by `sim.tick`, event log, ground-truth export, "Render video" and "Run detection on it" with comparison results; persistent SIMULATED ribbon. *Perm:* V view, O run.
17. **User Administration** — users table (role, active, last login), create/edit/reset password (strength meter, min length), deactivate, active sessions with revoke, audit log viewer with filters. Cannot remove the last admin (UI and API). *Perm:* A.
18. **System Configuration** — hardware report (from `/system/hardware`) with a "Re-scan"; device selection; detector backend + thresholds with ranges; tracking and occupancy parameters with defaults and reset; upload limits; retention policy with "Run now" and dry-run preview; network (bind host display, LAN allowed flag display — changing requires restart notice); licences and third-party list; blocked-features list; diagnostics. Settings save with field-level validation. *Perm:* V read, A write.

Login page, a first-run setup page ("create admin" only when `needs_admin`), and a 404 page are also required.

## 15. Documentation to produce
`README.md` (rewritten; accurate quick start), `docs/USER_GUIDE.md` (walkthrough of all pages), `docs/ADMIN_GUIDE.md` (users, retention, backups, upgrades), `docs/runbook/remote_access.md`, `docs/API.md` (generated from OpenAPI + examples), `docs/MODELS_AND_DATASETS.md` (how to import PKLot/CNRPark-EXT with the conversion scripts, licence reminders, the toy dataset disclaimer), `docs/TROUBLESHOOTING.md` (GPU, codecs, audio, ports), `docs/EMISSIONS_METHOD.md`, `docs/BLOCKED_FEATURES.md`, `docs/TEST_RESULTS.md`, `docs/architecture/BUILD_LOG.md`, `docs/THIRD_PARTY_LICENSES.md`. Every command in the docs must have been run during the build; if not run, say so.

---

## 16. Implementation roadmap (18 phases)
At the end of each phase: run its checks, append real output to `BUILD_LOG.md`, make sure `./run.sh` still starts. **Do not start phase n+1 until n's completion criteria hold.**

| Phase | Work | Completion criteria |
|---|---|---|
| **1 Inspect & safeguard** | `git status`, backup copy, run the existing tests on the laptop, re-verify audit D1–D9 against the tree, write findings delta | Backup exists and is restorable (diff check); existing tests result recorded; delta list written |
| **2 Environment & foundation** | `inspect_env.sh`, `ENVIRONMENT_REPORT.md`, new package skeleton, `pyproject.toml`, layered requirements, venv, `core` (config, hardware probe, logging, errors), `/system/health|hardware`, legacy shim keeps old app running | Report written from real commands; `pytest tests/unit/core` passes; legacy `./run.sh` + old routes still work |
| **3 DB & app core** | Alembic schema (§7), repositories, legacy migration script, request-id middleware, error model, settings store | `alembic upgrade head` on empty + on a legacy copy OK; migrated counts match; downgrade -1 works on scratch DB |
| **4 Ingest & frame processing** | Upload streaming, validation, metadata, thumbnails, frame sampler, job queue + worker supervisor, progress via DB | Upload of demo MP4 works; oversized/corrupt/bad-ext rejected with correct codes; a dummy "count frames" job runs in a worker, reports progress, cancels, survives API restart handling (reaper) while API stays responsive |
| **5 Detector integration** | Adapter base, install torch per §4.4, ultralytics + torchvision adapters, pretrained fetch script, filters, device resolution, registry seeding | Real model detects vehicles on a sample image; adapter contract tests green for both backends; latency numbers logged; licence decision recorded |
| **6 Tracking & slot classification** | Tracker, occupancy engine, state machine, classical engine under the same interface, video job end-to-end, event sink, annotated video | Unit suites (M7, M8) green; processing the demo video produces events, tracks, annotated MP4; results API serves them; `ClassicalOccupancyEngine` path also works |
| **7 Calibration UI & API** | Versioned calibration, editor page (canvas), validation, camera-motion check | Draw/edit/save v2 in the browser; next job pins v2; invalid polygons rejected with field errors |
| **8 Dataset manager & annotation** | Importers (images, YOLO, COCO, PKLot XML, video frames), validation, grouped splits, export, annotation API + studio page, model suggestions | Fixture dataset imported, versioned, exported, re-imported equal; 5 images annotated in browser; ETag conflict handled |
| **9 Training & evaluation** | Training orchestrator, toy dataset, metrics storage, cancel/resume, evaluation module, pages 8, 9, 11 | Toy training completes (2 epochs) with real stored metrics; cancel works; evaluation row with confusion matrix; hand-computed metric tests green |
| **10 Model registry** | Registry, activation scopes, import, compare, pages | Activate toy model → next job records its id; activation of unevaluated model blocked; checksum check works |
| **11 Analytics & prediction** | Aggregation job, sessions, reports, forecasting with gate, pages 12, 14, 15 | Aggregates match SQL cross-check; leakage test passes; gate returns `insufficient_data` on < 7 days; demo-mode forecast stamped SIMULATED |
| **12 Audio intelligence** | Adapters, queue, templates, tones, playback, history, scheduler, event wiring, page 13 | Real WAV generated by an installed engine (or the milestone is recorded as BLOCKED with the install command); queue tests green; flapping test limits announcements; UI plays audio in the browser |
| **13 Simulation** | Simulator, scenarios, synthetic video renderer, comparison, page 16 | Reproducible replay test; rendered video decodes and runs through the real pipeline; comparison stored with the disclaimer |
| **14 Dashboard & full frontend** | Remaining pages (1–3, 5, 10, 17, 18), WS client, design system, legacy pages under `/legacy`, a11y pass | All 18 pages reachable; no dead buttons (automated crawl asserts every button/link triggers a request or navigation); Vitest green |
| **15 Auth & remote access** | Users, sessions, CSRF, RBAC on all routers, audit, lockout, bind guard, headers, remote runbook | OpenAPI-driven test: every non-public route 401 unauthenticated; role matrix passes; `PARKSENSE_HOST=0.0.0.0` without admin refuses to start; LAN access tested from a second device **if available** (else recorded as untested) |
| **16 Emissions** | Parameter sets, estimate API, report, docs | Numbers equal legacy calculator on shared inputs; every output states "modelled estimate"; simulation excluded by default |
| **17 Integration testing** | E2E scenarios, full test run, fix defects found, performance sanity | `scripts/run_all_tests.sh` executed; `TEST_RESULTS.md` has real totals; E2E flow green or each failure listed with cause |
| **18 Deployment, docs & final validation** | install.sh from a clean clone/venv, service unit, backups, all docs, final acceptance walk-through | §18 checklist executed item by item with evidence |

## 17. Reporting back
After each phase print: what changed (files), commands run with results, tests (counts, skips and why), deviations from this prompt, open risks. At the end produce `docs/FINAL_ACCEPTANCE_REPORT.md` with the §18 checklist, each line `PASS`/`FAIL`/`BLOCKED` + evidence (command output or screenshot path). Never convert BLOCKED into PASS by reasoning.

## 18. Final acceptance (definition of done)
1. Fresh venv install via `./install.sh` succeeds on the laptop; `./run.sh` starts; `/system/health` is `ok`; dashboard loads after login.
2. Upload a prerecorded video; a video job runs with a **real pretrained detector** on the resolved device; boxes and track ids are visible in the preview and the annotated MP4.
3. Calibration can be created and versioned in the UI; occupancy events are produced and match a hand-checked clip (record the clip, the expected transitions and the observed ones).
4. UNKNOWN is produced for ambiguous/unseen cases and never silently resolved (tests).
5. Simulation runs, replays identically, renders a video that passes through the real pipeline, and is labelled synthetic everywhere.
6. Dataset import → validation → versioning → split → export works; annotation edits persist and export to a trainable format.
7. A real training run completes on at least the toy dataset (and on a real imported dataset if one is available; otherwise "real-data training: not run" is recorded in `BLOCKED_FEATURES.md`). Evaluation produces stored metrics; the registry lists versions with correct kinds and activation works.
8. Analytics persisted from events; hourly/daily/weekly views correct vs SQL; forecasting runs when the sufficiency gate passes and refuses otherwise.
9. An installed offline TTS engine produces real WAV files; availability events drive announcements through the queue with dedupe; the browser plays them. If no engine can be installed, this item is `BLOCKED` with the exact reason.
10. Authentication, roles, CSRF, upload limits, audit log, bind guard verified by tests; remote access works with login over the LAN (tested from a second device or recorded as untested).
11. Emissions estimates reproduce the legacy formula and are labelled as modelled.
12. `docs/TEST_RESULTS.md` contains an actual full-run summary; all documentation exists; every command in README was executed.
13. `BLOCKED_FEATURES.md` lists everything not delivered with reasons (candidates: real-data training without a dataset, GPU acceleration if CUDA is unusable, speech commands, server-side audio playback if no player, LAN test without a second device).
