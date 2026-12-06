# ParkSense AI — Final acceptance report

## Summary

The delivered ZIP contains a runnable local-first web application and tests. It is a substantial implementation of the supplied architecture, but it is **not yet a validated production-grade deep-learning parking detector**. The missing detector weights, labelled real-world data, some specified modules, and target-laptop/network verification are explicitly recorded below.

## Capability matrix

| ID | Capability | Delivery status | Evidence / qualification |
|---|---|---|---|
| R01 | Prerecorded video upload and processing | PASS (software path) | MP4 upload/background worker integration test; job/result persistence; HTTP smoke test. The fallback is low-trust if no detector. |
| R02 | Uploaded images | PARTIAL | Image import into datasets and secured file access exist; standalone image-analysis job is not implemented. |
| R03 | Frame extraction | PARTIAL | Video worker extracts sampled frames for inference/output. Dedicated video-to-dataset frame import and arbitrary frame retrieval are not complete. |
| R04 | Real vehicle detection | BLOCKED | Torchvision and optional Ultralytics adapters exist; no pretrained weights bundled or activated, no real footage benchmark. |
| R05 | Multi-object tracking | PARTIAL | Kalman + Hungarian/IoU tracker tested on deterministic trajectories; two-stage ByteTrack rescue, camera-motion compensation and labelled real MOT evaluation remain. |
| R06 | Slot occupancy | PARTIAL | Polygon footprint score, ambiguity handling, dwell and UNKNOWN reasons implemented/tested. Global one-to-one slot assignment and lane polygons are incomplete; no real detector weights. |
| R07 | Lot/zone/slot management | PASS (API/UI core) | Create lot/zone/slot and list/status paths; seeded Main Lot. Full CRUD polish not verified in a browser. |
| R08 | Polygon calibration | PARTIAL | Browser polygon canvas, version persistence and test; full validation suite and calibration version pinning on every processing job require further work. |
| R09 | Utilization | PASS (current-state calculation) | Total/free/occupied/unknown counts and API summaries. |
| R10 | Historical data | PARTIAL | Event-based occupancy storage, history endpoints, legacy data import; full interval rollups and report aggregation are incomplete. |
| R11 | Custom model training | PARTIAL | Actual scikit-learn synthetic/labelled slot-crop training; optional Ultralytics detector training path requires local YOLO dataset, weights and dependency. Toy model is not a vehicle detector. |
| R12 | Model evaluation | PARTIAL | Evaluation endpoint/service and metrics records exist; complete mAP suite, latency p50/p95 and benchmark automation are not verified. |
| R13 | Model version registry | PASS (core safeguards) | Candidate registration, task validation, path checks, evaluation guard and activation config; end-to-end real detector activation remains blocked by missing weights/evaluation. |
| R14 | Predictive analytics | PARTIAL | Real-history ≥7-day gate and persistence baseline; validated seasonal-naive/gradient-boosting chronological backtesting is not implemented. |
| R15 | Offline audio announcements | PASS (synthesis path) | eSpeak-generated non-empty WAV, event-linked synthesis and audio record state; speaker playback on target laptop unverified. |
| R16 | Configurable sound alerts | PARTIAL | Event-driven voice notification and queue/dedupe exist; three configurable distinct alert tones and full sound mapping not complete. |
| R17 | Parking simulation | PARTIAL | Deterministic event simulation and synthetic MP4 generation tested. Full generated video reprocessing/ground-truth comparison workflow is incomplete. |
| R18 | Management dashboard | PARTIAL | 19 page navigation areas and API-connected views exist; React/Vite stack not used. Browser-rendered E2E check was attempted but container browser networking was blocked by policy, so visual/no-dead-controls audit remains unverified. |
| R19 | Authenticated remote access | PARTIAL | Argon2 password hashes, sessions, CSRF, roles, setup locality, login limiter, authenticated WebSocket and LAN startup guard tested. Second device and public reverse-proxy deployment untested. |
| R20 | Environmental estimate | PASS (formula) | Legacy formula retained, configurable inputs, unit test; explicitly modelled not measured. |

## Detailed requirements

The build's automated tests cover a subset of the supplied B01–B42 requirements. The updated run was **32 passed in 14.96 seconds**; frontend JavaScript syntax and Python compilation passed. A Playwright page-navigation test was attempted but blocked by the container's browser network policy, so it is not counted as passing. See `TEST_RESULTS.md` for actual commands and outcomes. All incomplete areas above must remain labelled partial or blocked in future development, not presented as passed merely because routes or forms exist.

## Target-user-machine verification still required

1. Run `./install.sh` in a fresh venv on the user's Linux laptop.
2. Review `docs/architecture/ENVIRONMENT_REPORT.md` generated on that laptop.
3. Confirm CPU/GPU setup and install an appropriate PyTorch build.
4. Review model and dataset licenses.
5. Add/activate a compatible pretrained detector checkpoint.
6. Process an actual representative parking video with calibration and hand-check the outputs.
7. Collect labelled test data and report real precision/recall/mAP and slot accuracy.
8. Verify TTS playback through actual speakers.
9. Verify LAN access from another authorized device.
10. Configure secure TLS/VPN/tunnel before any external internet access.

## Completion statement

The project is delivered as a functional local software foundation with tested API and simulated/test workflows. It is not represented as a fully validated AI detector, custom-trained vehicle model, reliable forecaster or production remote service until the resource-dependent acceptance items above have passed.


## Dual-mode user workflow update

An additional implementation pass adds an explicit Start Here page and two separately labelled operating workflows:

- Simulation Mode now has an interactive live controller with start/pause/resume/stop, browser-rendered moving cars, live occupancy metrics, event feed, synthetic MP4 output, and restoration of pre-run slot states. Every event is tagged `simulation`.
- Real-World Integration now supports uploaded footage, a decoded first-frame endpoint for source-resolution calibration, background video processing, and optional USB-camera MJPEG processing. USB camera classical fallback requires an explicit empty-space reference and remains low-trust.

The acceptance tests for live simulation and real-video frame extraction are included in the updated test suite. See `docs/TEST_RESULTS.md` and `docs/SIMULATION_AND_REAL_INTEGRATION_GUIDE.md` for exact commands and interpretation.


## Dual operating-mode update

Implemented after the initial acceptance snapshot:

- Start Here landing view explicitly separates Simulation Mode and Real-World Integration.
- Interactive simulation supports start, pause, resume and stop; browser canvas displays moving synthetic traffic and parking-bay state; event feed and live summary update from the simulation controller.
- Simulation events retain `data_origin=simulation`; original slot states are restored when a run stops; an MP4 is generated and decodes in automated tests.
- Real-world video workflow uploads an actual video, serves a decoded frame from that asset for source-resolution calibration, then uses the existing background processing pipeline.
- Optional local USB webcam integration exposes status, start, reference capture, stop and an annotated MJPEG endpoint. Physical camera access is not available in the build container and was not claimed as tested.
- OpenAPI was regenerated from the current FastAPI application and includes 68 paths; the actual `./run.sh` passed a clean-copy smoke test on port 8766 (health/root/OpenAPI HTTP 200).

Updated automated suite: **32 passed**. Audio Center history also exposes browser playback controls for successfully synthesized WAV announcements. `node --check frontend/public/app.js` and Python compilation passed. Browser visual testing remains blocked by the build container's browser navigation policy.
