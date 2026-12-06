# ParkSense AI — Technical Decisions and Model Research

Every item is tagged:
- **[V]** verified this session from a source I retrieved (named in the line).
- **[K]** from my general knowledge, **not** re-verified now. The implementation session must confirm these before relying on them.
- **[D]** an engineering decision I made (a choice, not a fact).

No benchmark numbers are claimed anywhere. Speed and accuracy are measured on your hardware in Phase 5 and Phase 9 of the implementation prompt.

---

## 1. Decision register (summary)

| # | Topic | Decision | Alternative kept behind an adapter |
|---|---|---|---|
| T1 | Detector | Ultralytics YOLO (small/nano COCO-pretrained), via `DetectorAdapter` [D] | torchvision detectors; ONNX Runtime CPU runner |
| T2 | Tracker | In-house ByteTrack-style tracker (Kalman + two-stage IoU association, Hungarian) [D] | Ultralytics built-in trackers (only if T1 is active) |
| T3 | Occupancy | Footprint-polygon intersection + Hungarian assignment + time-based hysteresis [D] | Existing reference-differencing classifier as a "classical fallback" |
| T4 | Backend | FastAPI (kept), SQLAlchemy 2 + Alembic on SQLite WAL [D] | — |
| T5 | Jobs | DB-backed job table + `multiprocessing` worker processes (spawn) [D] | Celery/Redis rejected (too heavy for one laptop) |
| T6 | Realtime | One authenticated WebSocket `/ws/v1` with topic subscriptions [D] | SSE for read-only dashboards |
| T7 | Frontend | Vite + React + TypeScript SPA served by FastAPI [D] | Existing vanilla pages kept at `/legacy/*` until parity |
| T8 | Forecasting | Seasonal-naive baseline + gradient-boosted trees (scikit-learn) with a data-sufficiency gate [D] | Statistical models if data is sparse |
| T9 | TTS | Piper if installable, else espeak-ng CLI, behind `TTSAdapter` [D]; licences **[K], verify** | pyttsx3 wrapper |
| T10 | Auth | argon2id, DB-backed sessions in HttpOnly cookies, CSRF token, 4 roles [D] | — |
| T11 | Datasets | PKLot (primary), CNRPark-EXT (secondary), COCO vehicle subset (detector) [D] | MetaPKLot (candidate) |

**One decision that is yours, not mine:** T1 carries a copyleft licence (section 2.2). If you may not publish the whole project under AGPL-3.0, switch the default adapter to the torchvision one before the final delivery. The adapter makes this a config change, not a rewrite.

---

## 2. Vehicle detection

### 2.1 Requirements (from the directive)
Cars, motorcycles, buses, trucks, optional bicycles; CPU fallback; GPU when genuinely usable; fine-tunable on a laptop; exportable; no proprietary cloud API.

### 2.2 Licence facts that decide the choice
- **[V]** Ultralytics states that its YOLO code, models, and trained or fine-tuned models are AGPL-3.0 by default, and that you must open-source the whole project under AGPL-3.0 or buy an Enterprise License; swapping in your own dataset does not change the licence of the resulting model (ultralytics.com/license and their licensing blog post).
- **[V]** The same page lists internal business tools and commercial products as Enterprise-licence cases; academic research and university course projects are described as covered by AGPL-3.0 if fully open.
- **[K]** torchvision's detection code is BSD-3-Clause; the licence terms of its pretrained weights should be read before shipping (not verified).

### 2.3 Candidate comparison (qualitative; no measured numbers)

| Candidate | Pretrained COCO vehicle classes | Fine-tune API | CPU viability | Export | Licence | Complexity |
|---|---|---|---|---|---|---|
| Ultralytics YOLO (n/s sizes) | Yes **[K]** | One package: train/val/predict/export **[K]** | n/s sizes usable on CPU at reduced fps **[K]**, to be measured | ONNX, others **[K]** | **AGPL-3.0 [V]** | Low |
| torchvision Faster R-CNN / RetinaNet / SSDlite | Yes **[K]** | Manual training loop (we write it) | Heavier models slow; SSDlite lighter **[K]** | ONNX via torch **[K]** | Code BSD-3 **[K]**, weights: verify | Medium |
| RT-DETR (original repo) | Yes **[K]** | Separate repo and tooling | Heavy | ONNX **[K]** | Apache-2.0 **[K]**, verify | Medium-high |
| YOLOX | Yes **[K]** | Separate repo | OK | ONNX **[K]** | Apache-2.0 **[K]**, verify | Medium |

### 2.4 Decision [D]
Primary: Ultralytics YOLO nano or small, because one library covers inference, fine-tuning, validation metrics and export, which is exactly the Training Laboratory scope. Alternative: torchvision adapter with the same internal schema. A licence banner is shown in the UI and in `docs/`, and `GET /api/v1/system/licenses` reports it.

### 2.5 Adapter contract
```
class DetectorAdapter(Protocol):
    name: str; version: str
    def load(self, weights: ModelRef, device: DeviceSpec) -> None
    def warmup(self) -> None
    def detect(self, frames: list[np.ndarray], conf: float, iou: float, classes: list[str]) -> list[list[Detection]]
    def train(self, spec: TrainSpec, callbacks: TrainCallbacks) -> TrainResult   # optional capability
    def evaluate(self, spec: EvalSpec) -> EvalResult                             # optional capability
    def export(self, fmt: str) -> Path                                           # optional capability
    capabilities: set[str]   # {"detect","train","evaluate","export"}
```
Internal `Detection` schema (identical regardless of backend): `frame_index, timestamp_s, bbox_xyxy (float, pixels in source frame), class_name ∈ {car, motorcycle, bus, truck, bicycle}, confidence, track_id (null before tracking), model_id, model_version`. Backend class names are mapped to this set by a table in config; unknown classes are dropped and counted.

---

## 3. Tracking [D]

Own implementation (no AGPL coupling): constant-velocity Kalman filter per track; two-stage association as in ByteTrack (high-confidence detections matched first, low-confidence second to rescue occluded vehicles); IoU cost with Hungarian assignment (`scipy.optimize.linear_sum_assignment`).

| Concern | Handling |
|---|---|
| Occlusion | Lost tracks kept for `track_buffer_s` (seconds, converted to frames using effective fps), not a fixed frame count |
| Entering/leaving | New track needs `min_hits` confirmations; track ends after the buffer expires or exit at the frame border |
| Duplicate detections | Class-agnostic NMS for vehicle classes before tracking |
| ID instability | Appearance-free by default; optional re-link of a lost track to a new one if centre distance and size ratio are within limits and the gap is short |
| Low fps | Kalman step uses real `dt` between frames; association gate widens with `dt` |
| Camera shake | Global-motion estimate (phase correlation on downscaled gray); compensate track predictions; if shift exceeds a limit, flag frames `camera_moved` and force affected slots UNKNOWN |

Acceptance is measured with synthetic fixtures (known trajectories) in tests; no claim about real-footage MOT accuracy until a labelled clip is evaluated.

---

## 4. Slot occupancy engine [D]

1. **Footprint:** a vehicle's ground contact is better approximated by the lower part of its box than by the full box, because perspective makes boxes overlap neighbouring bays. Footprint = bottom 40 % of the box (configurable `footprint_height_ratio`).
2. **Geometry per (vehicle, slot):** `a = area(footprint ∩ slot)`; `overlap_vehicle = a / area(footprint)`; `coverage_slot = a / area(slot)`; `center_inside` = footprint centroid inside the slot polygon; `iou` as a tie-break. Computed with Shapely (**[K]** BSD-3; verify) or an OpenCV polygon clip if Shapely is unavailable.
3. **Score** `s = 0.5·overlap_vehicle + 0.3·coverage_slot + 0.2·center_inside`.
4. **Assignment:** Hungarian over the score matrix; a pair is accepted only if `s ≥ s_accept` (default 0.45). One vehicle maps to at most one slot, so a vehicle straddling two bays goes to the higher score; a near tie (`|Δs| < 0.05`) marks both slots `UNKNOWN` for that frame instead of guessing.
5. **Lane exclusion:** the calibration may contain `lane` polygons. A vehicle whose footprint centroid lies in a lane and whose best slot score is below `s_accept` is not counted anywhere. Additionally, a vehicle must be **stationary** (track speed under `stationary_px_per_s` for `t_occupy_s`) before it can confirm OCCUPIED; moving vehicles never confirm a slot.
6. **Temporal state machine per slot** (time-based, not frame-count based, so it behaves the same at any fps):
   - `FREE → OCCUPIED`: assigned stationary vehicle for ≥ `t_occupy_s` (default 3 s).
   - `OCCUPIED → FREE`: no assigned vehicle for ≥ `t_free_s` (default 5 s) **and** the slot region is visible in the frame.
   - Any state → `UNKNOWN` when: detector failed on the frame, slot polygon is partly outside the image, the near-tie ambiguity above persists, `camera_moved` is set, no calibration applies to this video, or the slot is flagged inactive/occluded by the operator.
   - `UNKNOWN → FREE/OCCUPIED` only after the same confirmation interval as above. An uncertain frame never silently becomes a confident class.
7. **Output per slot:** `slot_id, state, confidence (tracker/detector-derived, documented as a score not a probability), track_id, last_change_ts, reason_code`.
8. **Event rule:** a database event is written only on a confirmed state change (section 7), never per frame.

The existing reference-differencing classifier stays available as `ClassicalOccupancyEngine` for videos with no usable detector, clearly labelled in the UI as "low-trust".

---

## 5. Video processing [D]

- **Formats:** whatever OpenCV/FFmpeg opens: validated by extension allow-list **and** by opening with `cv2.VideoCapture` and reading the first frame **and** a size cap enforced while streaming the upload to disk (fixes audit D6).
- **Jobs:** `video_jobs` rows with `queued → running → (completed | failed | cancelled)`. A worker process claims a job atomically (`UPDATE … WHERE status='queued'`), reads frames at `target_fps` sampling, runs detect → track → occupancy, writes results in batches, updates `progress` every N frames, and checks a `cancel_requested` flag each batch.
- **Not on the web loop:** workers are separate processes; the API only enqueues and reads status. Concurrency limit default 1 GPU job, 1–2 CPU jobs.
- **Recovery:** on startup, `running` jobs older than a heartbeat timeout are re-queued or failed with a reason.
- **Outputs:** annotated MP4 (written once), per-frame detections stored as compressed JSONL on disk (not raw frames in SQLite), and aggregated events in SQLite.
- **Live preview:** workers push JPEG previews to the API through a bounded queue; the API exposes them as MJPEG or as WebSocket binary messages. Previews drop frames when the client is slow.

---

## 6. Datasets

### 6.1 PKLot
- **[V]** 12,417 images at 1280×720 from two lots (UFPR, PUCPR) in sunny, cloudy and rainy conditions; ~695,900 segmented parking-space images; one XML per image with each space's coordinates and occupied/vacant label (official page `web.inf.ufpr.br/vri/…`).
- **[V]** The official page says the database is licensed under **CC BY 4.0** and that the paper (Almeida et al., Expert Systems with Applications 42(11), 2015) must be cited. Note: the older readme PDF says "available for research purposes under request", which conflicts with the page; the current page wins, but record the date you checked.
- **[V]** A dataset card for the Hugging Face copy lists a 4.6 GB archive and says the images contain daylight only. A third-party Roboflow copy also lists CC BY 4.0; use the official source for downloads.
- **Task fit:** slot-level occupancy, **not** vehicle boxes. To train a vehicle detector from it, convert each XML space into a box/rotated-box with class `occupied_space`/`vacant_space`, or use it to train/evaluate a slot-crop classifier. This is a conversion with a loss of meaning, so the prompt labels results as "slot occupancy", not "vehicle detection".

### 6.2 CNRPark-EXT
- **[V]** 144,965 labelled parking-space patches from 9 cameras (Pisa, Italy), 164 parking spaces; full images 1000×750 downsampled from 2592×1944 for privacy; patches are 150×150 (cnrpark.it and papers).
- **[V, third-party copy of the download page]** Patches zip ~449.5 MB, full images ~1.1 GB, plus splits file.
- **Licence: not verified from the official site.** Roboflow mirrors by third parties list ODbL, which is not the owners' statement. The implementation session must read `cnrpark.it` and record the exact terms before any use beyond local experiments.

### 6.3 MetaPKLot (candidate)
**[V]** A Hugging Face dataset page describes a harmonised set built from PKLot, CNRPark-EXT and PLds with 2,265,974 labelled samples, vehicle segmentation polygons and COCO-style annotations. Its licence and size were not confirmed here. Treat as optional and check licence first.

### 6.4 COCO (vehicle subset for detector fine-tuning)
**[K]** COCO has car, motorcycle, bus, truck and bicycle classes; annotations are CC BY 4.0, images carry Flickr licences. Not re-verified this session.

### 6.5 Rules
No dataset is downloaded automatically. `scripts/datasets/prepare_dataset.py` prints source URL, size, licence text location and asks for `--accept-license` before downloading. Provenance (URL, checksum, licence, date) is stored in `datasets.provenance`.

---

## 7. Analytics and events [D]

- **Events** (`occupancy_events`): written only on confirmed slot state change. Fields: `event_id, lot_id, slot_id, ts, old_state, new_state, source_run_id, data_origin`.
- **Sessions** (`parking_sessions`): opened at `FREE→OCCUPIED` (with `track_id` if present), closed at `OCCUPIED→FREE`; duration = close − open. A session still open at job end stays open and is marked `censored` rather than guessed.
- **Aggregates** (`analytics_summaries`): 5-min, hourly, daily buckets built by a scheduled job from events (not from per-frame data). Retention defaults: raw frame detections 30 days, 5-min buckets 1 year, hourly/daily forever. Configurable.
- **Data origin tag** on every row: `live_camera | uploaded_video | simulation | synthetic_fixture`. Forecasts and reports must filter on it.

---

## 8. Forecasting [D]

- **Targets:** occupied-slot count per zone and lot at horizons 15, 30, 60 min and next 24 h; derived: expected free slots, peak hours (top-k hours of historical mean), time until the free count crosses a threshold (from the forecast curve, reported as an interval).
- **Features:** hour-of-day and day-of-week (cyclical encoding), lags (1, 2, 4, 24 h, same time last week), rolling mean/max, holiday flag if a calendar is configured.
- **Models:** baseline **seasonal-naive** (same hour last week); candidate **HistGradientBoostingRegressor** (scikit-learn **[K]**). The deployed forecaster must beat the baseline on the holdout or the baseline is served and the UI says so.
- **Leakage control:** chronological split (train earliest, validate middle, test latest); expanding-window cross-validation; features computed using only data before the prediction time; no shuffling.
- **Metrics:** MAE, RMSE, and skill score vs baseline = 1 − MAE_model / MAE_baseline.
- **Data-sufficiency gate (engineering defaults, configurable):** under 7 days of real history → refuse and report "cannot forecast reliably yet"; 7–27 days → forecast labelled *low confidence*; ≥ 28 days with ≥ 80 % time coverage → normal. Simulation and fixture data are excluded unless the user explicitly enables a "demo forecast" mode, which stamps every chart "SIMULATED".
- Every forecast row stores `kind = forecast`, model version and training window, so it cannot be confused with observations.

---

## 9. Audio [D]

- **Adapter** `TTSAdapter`: `list_voices()`, `synthesize(text, voice, rate, volume, lang) -> WavFile`, `healthcheck()`.
- **Engines (licences [K], verify at install and print them in the Audio Center):** Piper neural TTS (offline, needs a downloaded voice model, so it's an explicit optional download), espeak-ng (small, robotic, widely packaged on Linux), pyttsx3 as a thin wrapper on top of espeak-ng. If no engine passes `healthcheck()`, the Audio Center says "no TTS engine available" with install instructions and **never** returns fake success.
- **Playback:** two modes. Browser playback (WAV streamed to the client; works for remote users) and server playback (`paplay`/`aplay` subprocess, controllable for stop/pause by process signals). Pause on a subprocess is implemented with `SIGSTOP/SIGCONT`.
- **Queue:** priority queue (`CRITICAL > HIGH > NORMAL > LOW`), per-key debounce (same `dedupe_key` within `min_interval_s` is dropped and counted), coalescing (a newer `PARKING_AVAILABILITY_CHANGED` replaces an older queued one), max queue length, currently speaking item is not interrupted unless the new item is `CRITICAL`.
- **Speech commands (optional, off by default):** Vosk (offline, **[K]**, verify licence and model download). Not required for any acceptance criterion.
- **Honesty rule:** the audio history stores `status ∈ {queued, synthesized, played, failed, dropped_duplicate}` with real error text.

---

## 10. Emissions [D]

Keep the existing formula (it is correct and already documented) and add stored, versioned parameter sets:

```
potential_wait_saved_h  = N_vacancy_events × avoided_search_s / 3600
potential_fuel_L        = potential_wait_saved_h × idle_fuel_L_per_h
potential_CO2_kg        = potential_fuel_L × CO2_kg_per_L
```
`N_vacancy_events` counts confirmed `OCCUPIED→FREE` events with `data_origin ≠ simulation` unless the user selects a scenario view. Defaults as in `config/settings.json` (0.8 L/h, 2.31 kg/L, 180 s) are **assumptions, not measurements**; each report prints the parameter set id and the sentence "modelled estimate, not a measurement". **[K]** 2.31 kg CO₂/L is a commonly used petrol factor; confirm the factor and cite a source for the region you report in.

---

## 11. Hardware and CUDA compatibility procedure

The next session must **inspect first, install second**:
1. Run `scripts/env/inspect_env.sh` → writes `docs/architecture/ENVIRONMENT_REPORT.md` (OS, kernel, Python, CPU, RAM, disk, `nvidia-smi` if present, driver version, max CUDA version shown by the driver, existing torch/OpenCV).
2. If `nvidia-smi` is missing or fails → CPU path, no further GPU attempts.
3. If it works → choose the PyTorch wheel index from the **current official PyTorch install selector** (fetched at that time, not from memory) matching the driver's supported CUDA version; install into the project venv only.
4. Verify with a real tensor operation on `cuda`; if it fails, uninstall and reinstall the CPU build and record why.
5. Never `apt install` drivers or CUDA toolkits automatically.

Torch/ONNX/Ultralytics installs are **Phase 5**, not part of this architecture phase.

---

## 12. Security decisions [D]
argon2id hashes; random 256-bit session tokens stored hashed; cookies `HttpOnly; SameSite=Lax; Secure` when behind TLS; CSRF token header on state-changing requests; login rate limit; upload limits enforced on the stream; filenames never used as paths (UUID storage names); API never returns filesystem paths; audit log on every privileged action. Network: default bind `127.0.0.1`; non-loopback bind refuses to start unless at least one admin exists and `PARKSENSE_ALLOW_LAN=1`; internet exposure only via a TLS reverse proxy or a private overlay network, documented step by step, never by `0.0.0.0` alone.
