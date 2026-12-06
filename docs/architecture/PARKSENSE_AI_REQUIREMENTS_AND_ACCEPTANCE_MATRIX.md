# ParkSense AI — Requirements and Acceptance Matrix

References: **M#** = module in the implementation prompt §6; **§** = section of that prompt; **P#** = roadmap phase (§16); **UI#** = page number (§14). "Evidence" is what the final report must attach. Status column starts as `NOT STARTED` and is updated only with executed evidence.

## A. The 20 capabilities from the directive

| ID | Requirement | Module / implementation | API dependencies | Tests | Acceptance criterion | UI | Phase | Status |
|---|---|---|---|---|---|---|---|---|
| R01 | Accept prerecorded videos | M5 streaming upload, validation, metadata | `POST /videos`, `GET /videos…` | oversize abort, bad ext, corrupt, duplicate, traversal | Demo MP4 uploads, metadata correct, bad files rejected with 413/415/422 | 5 | P4 | NOT STARTED |
| R02 | Accept uploaded images | M5 image path | `POST /images` | image verify, size limit | A JPEG/PNG appears in list and can be used in an image job | 5, 7 | P4 | NOT STARTED |
| R03 | Extract frames | M5 sampler; M10 video→frames import | `GET /videos/{id}/frame`, dataset import | sampling index maths | Selected frame returned; every-Nth import yields expected count | 4, 6 | P4, P8 | NOT STARTED |
| R04 | Real vehicle detection | M6 adapters (ultralytics, torchvision) | `POST /jobs/video`, `GET /runs/{id}/detections` | contract tests; `@model` real-weights test | Real pretrained model detects cars in a sample image/video; schema fields complete | 2 | P5 | NOT STARTED |
| R05 | Multi-object tracking | M7 | `GET /runs/{id}/tracks` | synthetic trajectory suite | IDs stable through 1-s occlusion; new vehicle ⇒ new ID | 2 | P6 | NOT STARTED |
| R06 | Slot occupancy detection | M8 | `GET /lots/{id}/occupancy`, `/events` | state-machine + geometry suites | Hand-checked clip transitions match; ambiguous ⇒ UNKNOWN | 1, 2 | P6 | NOT STARTED |
| R07 | Parking-lot layout management | M9 lots/zones/slots | `/lots`, `/zones`, `/slots` | CRUD, uniqueness | Lot with two zones created in UI; codes unique | 3 | P7 | NOT STARTED |
| R08 | Polygon calibration | M9 versioned calibration | `/lots/{id}/calibrations`, `/validate` | validation matrix, versioning | Draw → save v2 → next job pins v2; invalid polygon rejected with details | 4 | P7 | NOT STARTED |
| R09 | Utilisation calculation | M8 + M15 | `/lots/{id}/occupancy`, `/analytics/summary` | counts vs hand data | total = free+occupied+unknown; pct matches | 1, 14 | P6, P11 | NOT STARTED |
| R10 | Historical data | M15, §7 tables | `/analytics/*`, `/lots/{id}/events|sessions` | idempotent writes, bucket maths | Aggregates equal SQL cross-check | 14 | P11 | NOT STARTED |
| R11 | Train custom models | M12 | `POST /training/jobs`, `/training/jobs/{id}/…` | toy-dataset run, preflight rejects, cancel/resume | Toy run completes with stored real metrics; real-data run `BLOCKED` unless dataset imported | 8, 9 | P9 | NOT STARTED |
| R12 | Evaluate models | M13 | `POST /evaluations`, `GET /evaluations/{id}` | hand-computed mAP/F1, null-class | Evaluation row incl. confusion matrix and latency | 11 | P9 | NOT STARTED |
| R13 | Model versions | M14 | `/models…` | activation atomicity, delete protection, checksum | Activation changes the model recorded by the next job | 10 | P10 | NOT STARTED |
| R14 | Predictive analytics | M16 | `/predictions`, `/predictions/train` | leakage, gate boundaries, baseline fallback | `<7 d` ⇒ "insufficient data"; demo forecasts stamped SIMULATED | 12 | P11 | NOT STARTED |
| R15 | Offline audio announcements | M17 | `/audio/*` | queue suite, template, WAV validity, failure path | Real WAV from an installed engine; failure recorded honestly | 13 | P12 | NOT STARTED |
| R16 | Configurable sound alerts | M17 tones | `/audio/settings`, `/audio/preview` | tone generation validity | Three tones playable; mapping per event configurable | 13 | P12 | NOT STARTED |
| R17 | Simulate activity | M18 | `/simulation/*` | determinism, capacity, renderer decodes | Replay identical; video processed by real pipeline; comparison saved | 16 | P13 | NOT STARTED |
| R18 | Management dashboard | Frontend §14 | all | Vitest + crawl "no dead controls" + E2E | 18 pages reachable; every control issues a request or navigates | 1–18 | P14 | NOT STARTED |
| R19 | Authenticated remote access | M3 + §10 | `/auth/*`, `/users` | 401 sweep over OpenAPI, role matrix, CSRF, lockout, bind guard | Login works from second device or recorded "untested" | 17 | P15 | NOT STARTED |
| R20 | Environmental benefit estimate | M15 emissions | `/emissions/*` | equals legacy calculator, labelling test | Output always carries "modelled estimate"; params stored by set id | 15 | P16 | NOT STARTED |

## B. Detailed behaviour requirements

| ID | Requirement | Where | Test | Acceptance |
|---|---|---|---|---|
| B01 | Detection schema fields: frame id, timestamp, bbox, class, confidence, track id, model version | M6, tech §2.5 | schema test on every adapter | All fields present and typed in JSONL and API |
| B02 | Invalid detections filtered (class, conf, area, clip, NMS) | M6 | filter unit tests | Counts of dropped detections reported in run summary |
| B03 | Inference failure handling | M6, M4 | fake failing adapter | Frame flagged; >5 consecutive ⇒ job `failed` with error |
| B04 | Vehicle in lane never counts as occupying | M8 | lane test | No event produced |
| B05 | Vehicle straddling slots → one slot; tie → UNKNOWN | M8 | geometry tests | Deterministic assignment |
| B06 | Temporal confirmation for FREE/OCCUPIED/UNKNOWN | M8 | flicker property test | No transition shorter than confirmation time |
| B07 | Perspective, non-identical polygons | M8, M9 | trapezoid fixtures | Correct assignment on non-rectangular polygons |
| B08 | Manual review/calibration adjustment | M9, UI4 | version tests, E2E | Edit and re-run without code changes |
| B09 | Long jobs never block the API | M4 | latency probe during job | p95 `/system/health` < 200 ms while a job runs |
| B10 | Progress, cancellation, error recovery | M4 | cancel + reaper tests | Cancel within one batch; stale jobs reaped |
| B11 | Annotated video/live preview from real outputs | M6/M8 render | frame-diff test (boxes present when detections exist) | Preview shows model output only |
| B12 | Dataset validation (invalid annotations, imbalance) | M10 | bad-fixture test | Report lists every defect class |
| B13 | Leak-free splits (grouped) | M10 | group-overlap assertion | No group in two splits |
| B14 | Dataset provenance and licence recorded | M10 | provenance-required test | Non-local imports rejected without it |
| B15 | Annotation CRUD, zoom/pan, validation, export | M11, UI7 | API tests, canvas-math Vitest | Exported labels load in training |
| B16 | Training config options (arch, weights, dataset, imgsz, batch, epochs, lr, optimizer, augmentation, device) | M12 | spec validation tests | All fields honoured and stored in `spec_json` |
| B17 | Checkpoints, logs, stop/resume | M12 | toy run | `best`/`last` files exist; resume continues epoch count |
| B18 | Metrics: P, R, F1, mAP50/50-95, confusion, per-class, loss curves, latency, throughput | M12, M13 | hand-computed | All stored; null where undefined |
| B19 | Registry distinguishes pretrained / fine-tuned / custom | M14 | kind assignment tests | Kind derived from init weights and origin |
| B20 | No fabricated metrics; "not yet run" labels | M12–M14, UI | UI test for empty states | Unevaluated models show "not evaluated" |
| B21 | Forecast features, chronological split, no leakage | M16 | leakage test | Pass |
| B22 | Observation vs detection vs forecast vs simulation clearly distinguished | §7 `data_origin`, UI badges | UI test per chart | Each chart shows origin/kind |
| B23 | Event-based writes (no per-frame duplicates) | M15 | idempotency test | Re-running the same job adds 0 duplicate events |
| B24 | Audio queue: priority, dedupe, coalesce, quiet hours | M17 | queue suite | Flapping ⇒ ≤ 1 announcement per interval |
| B25 | Low-availability threshold | M17 | crossing test | Single announcement on crossing |
| B26 | Playback stop/pause (server mode) / browser play | M17 | process-signal test with a fake player | State transitions correct |
| B27 | Audio history with true status | M17 | failure test | `failed` + error text stored |
| B28 | No audio claimed without a real file | M17 | adapter-missing test | 503, no history row `played` |
| B29 | Simulation separated from inference | M18, `data_origin` | filter tests | Reports default to `real` only |
| B30 | Synthetic video exercises the real pipeline | M18 | integration | Run created from simulated video |
| B31 | Emissions formula and stored parameters | M15 | arithmetic tests | Matches legacy calculator |
| B32 | Passwords hashed (argon2id), sessions hashed | M3 | DB inspection test | No plaintext/ reversible tokens in DB |
| B33 | Role restrictions (viewer read-only; trainer for ML; admin for users) | M3 | role matrix | Matrix passes for every route |
| B34 | Upload limits and content validation, zip-slip protection | M5, M10, §10 | malicious fixtures | Rejected with 4xx, nothing written outside `data/` |
| B35 | Safe network binding | §10, §13 | startup test | Non-loopback bind without admin refuses |
| B36 | API never exposes filesystem paths | §5 | schema scan of responses | No `/home/` or `data/` path strings in JSON |
| B37 | Audit logging of privileged actions | M3 | audit tests | Row per action |
| B38 | Legacy routes still work (deprecated) | §2, §8 | migrated legacy API tests | Old tests pass unchanged |
| B39 | Legacy data migrated without loss | M2 | counts equal | Migration idempotent |
| B40 | Hardware/CUDA validation before install | §4 | script dry-run on machine without GPU | CPU path chosen; never installs CUDA toolkit |
| B41 | Installation and startup scripts work | §13 | clean-venv install | `install.sh` then `run.sh` OK; evidence logged |
| B42 | Blocked features declared | §0, §18 | doc exists and `/system/blocked-features` returns it | Nothing blocked is shown as working |

## C. Directive test categories → test locations

| Directive category | Location | Marker |
|---|---|---|
| 1 Vision unit | `tests/unit/vision` | — |
| 2 Detection adapter | `tests/unit/vision/detectors` | `model` for real weights |
| 3 Tracking | `tests/unit/vision/tracking` | — |
| 4 Slot classification | `tests/unit/vision/occupancy` | — |
| 5 Calibration | `tests/unit/vision/calibration` | — |
| 6 Video ingestion | `tests/integration/ingest` | — |
| 7 Dataset validation | `tests/unit/datasets` | — |
| 8 Annotation | `tests/integration/annotation` | — |
| 9 Training workflow | `tests/integration/training` | `slow` |
| 10 Evaluation | `tests/unit/evaluation` | — |
| 11 Registry | `tests/integration/registry` | — |
| 12 Forecasting | `tests/unit/forecasting` | — |
| 13 Audio generation | `tests/integration/audio` | `audio_engine` |
| 14 Audio queue | `tests/unit/audio` | — |
| 15 Simulation | `tests/unit/simulation`, `tests/integration/simulation` | — |
| 16 API | `tests/integration/api` | — |
| 17 Database | `tests/integration/db` | — |
| 18 Authentication | `tests/integration/auth` | — |
| 19 Frontend integration | `frontend/src/**/*.test.tsx` | — |
| 20 End-to-end | `tests/e2e` | `e2e` |

Fixture policy: synthetic fixtures (generated, tiny) for 1, 3–8, 10–12, 14–15, 17–18; real pretrained weights only for the `model` marker; real TTS engine only for `audio_engine`; real GPU only for `gpu`. A skipped marker is reported as `BLOCKED`, never as passed.
