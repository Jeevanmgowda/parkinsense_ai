# ParkSense AI — Existing Project Audit

**Basis:** the uploaded archive `ParkSense_Complete_Project.zip` (54,687 bytes, 63 entries, 124,264 bytes uncompressed). Every statement below comes from reading those files or from running them. Anything I could not verify is listed in section 9.

## 1. Scope and method

- Listed the archive, extracted it to a scratch directory, and read every Python file, both JSON configs, `setup.sh`, `run.sh`, `deploy/parksense.service`, the tests, the scripts and the README.
- Read the frontend structure and `app.js`; the HTML/CSS/JS files total 545 lines.
- Ran the existing test suite and two behavioural probes (section 6).
- Test environment: Python 3.12.3, 1 CPU core, 3 GB RAM, no NVIDIA GPU, in a sandbox. **This is not your laptop**, so none of it says anything about your hardware.

## 2. What the project is today

A local FastAPI service (`app/main.py`, `create_app()`) plus a vanilla-JS dashboard. A background thread (`app/camera/manager.py`, `CameraManager`) reads a source (synthetic demo, webcam, or a looping video file) and classifies each calibrated slot polygon as FREE / OCCUPIED / UNKNOWN. The classifier (`app/vision/slot_detector.py`) is **reference-image differencing**: grayscale + blur, `absdiff` against one stored empty-lot image, threshold, morphological opening, then the changed-pixel ratio inside each polygon. A slot state is confirmed after N identical consecutive proposals. SQLite stores occupancy samples, slot transitions and vacancy "announcements". `emissions/calculator.py` turns vacancy transitions into a scenario estimate.

**There is no machine learning in the project.** No model, no vehicle detector, no tracker, no training code, no audio, no auth, no job queue.

## 3. Inventory (file → status)

| Path | Lines/bytes | What it does | Verdict |
|---|---|---|---|
| `app/main.py` | 13,053 B | All routes inline: pages, status, parking, history, config, camera start/stop, video upload/list, calibration save/reference, frame.jpg, MJPEG stream, display, emissions | **Refactor** (split into routers; keep route behaviour) |
| `app/config.py` | 3,326 B | Paths, default settings, atomic JSON save, calibration load/save | **Reuse** (atomic-write pattern is good) |
| `app/camera/camera_source.py` | 646 B | `CameraSource` ABC: `open/read/release/reference_frame` | **Reuse** as the base of the new ingestion interface |
| `app/camera/webcam.py` | 1,114 B | OpenCV webcam source | **Reuse** (optional input) |
| `app/camera/video_file.py` | 1,073 B | OpenCV video file; **loops forever** at EOF | **Replace** for job processing (needs EOF, seeking, frame index); keep for live preview |
| `app/camera/synthetic_source.py` | 5,144 B | Rectangles-as-cars scene, 10 hard-coded slots, 6 occupancy patterns | **Reuse** as a deterministic test fixture only. Cars are drawn rectangles, so a real detector will not detect them |
| `app/camera/manager.py` | 8,853 B | Capture thread, state, sampling, transitions, JPEG encode | **Refactor/replace** (see defects D1, D3, D4) |
| `app/vision/slot_detector.py` | 4,729 B | Reference-differencing classifier + temporal confirmation | **Keep as a fallback "classical" classifier**; new engine is detection-based |
| `app/vision/occupancy_classifier.py` | 388 B | Ratio → OCCUPIED/FREE | Reuse inside the fallback |
| `app/vision/preprocessing.py` | 320 B | Gray + blur | Reuse |
| `app/vision/annotation.py` | 1,985 B | Draws slot polygons + counts on a frame | **Extend** (boxes, track IDs) |
| `app/database/database.py` | 4,029 B | 3 tables, raw sqlite3, global lock, new connection per call | **Replace** (migrations, many more entities) but **migrate existing rows** |
| `app/emissions/calculator.py` | 1,542 B | `estimate_potential_savings()`; formula documented | **Reuse**; extend with stored parameter sets |
| `app/display/*` | ~2.8 KB | `DisplayManager`, serial and MQTT adapters | **Dead code** (see D2). Move to `extras/hardware/`, do not delete |
| `app/static/*` | 545 lines | index, calibration, display pages (vanilla JS) | **Replace** for the 18-page app; keep `/display` as a kiosk page |
| `app/api/` | empty directory | — | Fill with routers |
| `config/parking_slots.json` | 860 B | 10 axis-aligned rectangles, 1280×720 | Reuse as the seed layout ("Lot 1 / Zone A, Zone B") |
| `config/settings.json` | 380 B | camera, vision, emissions | Migrate into the settings store |
| `scripts/generate_demo_video.py` | 1,478 B | Writes synthetic mp4 | Reuse |
| `scripts/check_camera.py` | 957 B | Probes a webcam | Reuse |
| `scripts/raspberry_pi_setup.sh` | 552 B | Pi apt/venv setup | Move to `extras/hardware/` (out of scope) |
| `setup.sh`, `run.sh` | 1,127 / 729 B | venv + pip; uvicorn launcher with LAN warning | **Refactor** (hardware checks, auth gate) |
| `deploy/parksense.service` | 485 B | systemd unit | Refactor (hardening, auth env) |
| `tests/*` | 4 files | 10 tests | Keep and extend (see section 6) |
| `requirements.txt` | 134 B | fastapi, uvicorn, numpy, opencv-headless, pytest, httpx | Replace with layered requirement files |
| `.gitignore` | 131 B | ignores venv, db, videos | Extend |

## 4. Classification requested by the directive

- **A. Working** (verified by running): app startup, demo source, calibration save/validation, reference capture, `/api/frame.jpg`, history/emissions endpoints, temporal confirmation logic, DB persistence round-trip, emissions arithmetic.
- **B. Incomplete:** `app/api/` is empty; display adapters are not wired; `data/videos/` is absent from the archive although `.gitignore` references `data/videos/.gitkeep`; no `.git` directory in the archive.
- **C. Defective:** D1–D6 below.
- **D. Reusable:** `CameraSource` ABC, webcam/synthetic sources, `config.py` atomic writes, polygon scaling logic, `annotate_frame`, emissions calculator, calibration validation in `api_save_calibration`.
- **E. Refactor:** `main.py`, `manager.py`, `database.py`, `setup.sh`, `run.sh`, service unit.
- **F. Replace:** `VideoFileSource` for jobs, frontend, DB schema.
- **G. New:** everything in the directive that does not appear above (detector, tracker, jobs, datasets, annotation, training, registry, prediction, audio, simulator v2, auth, WebSocket).

## 5. Defects (reproduced or directly evident in code)

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| **D1** | High | **Saving any setting wipes the empty-lot reference.** `CameraManager.update_settings()` builds a new `SlotDetector` without a reference, so every slot becomes UNKNOWN until the source is restarted or a reference is recaptured. | Probe: before `POST /api/config` → 6 free / 4 occupied / 0 unknown; after → 0 / 0 / **10 unknown** |
| **D2** | Medium | `DisplayManager`, `SerialDisplayAdapter`, `MQTTDisplayAdapter` are never imported or called outside `app/display/`. README presents them as features. | `grep` over `app/` found no usages |
| **D3** | High | Frame processing, annotation and JPEG encoding run **while holding the manager lock**, and `state()`/`raw_jpeg()` take the same lock. Heavy inference would stall every API call. | `manager.py::_capture_loop` |
| **D4** | Medium | Video playback speed is wrong: one frame is read per `detection_interval_seconds` (0.2 s default), so a 30 fps clip runs at 5 fps, about 6× slow motion, and frames are not skipped. Looping at EOF means a video never "finishes". | `_capture_loop`, `VideoFileSource.read` |
| **D5** | Medium | Non-numeric config values cause an unhandled **500**, not a 400. | Probe: `pixel_delta_threshold: "abc"` → `ValueError` |
| **D6** | Medium | Upload reads the entire body into memory (`await request.body()`) before checking the 500 MB limit; overwrites an existing file with the same name silently; `/api/videos` lists every file in the folder, not only videos. | `api_video_upload`, `api_videos` |
| D7 | Low | DB writes a sample every 5 s regardless of change, which contradicts the event-based design the directive requires; a new SQLite connection per call. | `database.py`, `manager.py` |
| D8 | Low | Confidence is a heuristic (`0.5 + 2·|ratio − threshold|`), not a calibrated probability, so the UI must not present it as one. | `slot_detector.py` |
| D9 | Info | No authentication anywhere; `run.sh` only prints a warning for `0.0.0.0`. | `run.sh`, `main.py` |

**Fundamental limitation of the current classifier (design, not a bug):** differencing against one empty frame flags shadows, lighting change, rain, pedestrians, a moved camera and any object as "occupied", and it cannot tell a car in a lane from a car in a bay. It is the reason the directive asks for a real detector.

## 6. Test results (actually executed)

- `pytest -q` in the sandbox: **10 passed, 1 warning** (a Starlette deprecation notice about `httpx` in `TestClient`), 1.17 s.
- Coverage by area: detector 4, emissions 2, database 1, API 3. **Not covered at all:** camera manager threading, video upload, MJPEG stream, config endpoint validation, `annotate_frame`, the display adapters, scripts.
- These results do not show the tests pass on your machine; run them there (Phase 1 of the implementation prompt does).

## 7. Dependencies

`fastapi>=0.110,<1`, `uvicorn[standard]>=0.27,<1`, `numpy>=1.24,<3`, `opencv-python-headless>=4.8,<5`, `pytest`, `httpx`. Installed versions in my sandbox are not representative of yours. No torch, no ONNX, no TTS, no scipy, no ORM.

## 8. Preservation rules for the rebuild

1. Take a full copy of the directory (and `git stash`/commit if a repo exists) before touching anything.
2. Keep all existing routes working under their current URLs until the new UI reaches parity, then deprecate them with a documented redirect or an `/api/v1` mapping.
3. Migrate existing `data/parksense.db` rows (`occupancy_samples`, `slot_events`, `vacancy_announcements`) into the new schema; never drop the old file.
4. Import `config/parking_slots.json` as the first calibration version of a default lot.

## 9. Not verified (could not be, from the upload)

- **Git state and uncommitted changes:** the archive has no `.git` directory.
- **Your machine:** OS, kernel, CPU, RAM, disk, NVIDIA GPU, driver, CUDA, existing torch/OpenCV. The implementation prompt makes these checks the first action.
- **Frontend behaviour in a browser:** I read the JS but did not render the pages.
- **The existing `data/parksense.db`:** not in the archive, so migration of real data is untested.
- **Webcam paths and the optional serial/MQTT adapters:** not exercised (no hardware, no broker).
