# ParkSense AI — Test and smoke-test results

## Test environment

The tests ran in the assistant's Linux build container, not on the user's laptop. Environment facts captured in `architecture/ENVIRONMENT_REPORT.md`.

- Python: 3.13.5
- PyTorch: 2.10.0+cpu
- torchvision: 0.25.0+cpu
- NVIDIA/CUDA: not available in this container
- `espeak`: available
- `espeak-ng`/Piper: not available
- Ultralytics/ONNX Runtime: not installed

## Executed checks

| Check | Command / action | Result |
|---|---|---|
| Python syntax compilation | `python -m compileall -q backend scripts tests` | PASS |
| Frontend JavaScript syntax | `node --check frontend/public/app.js` | PASS |
| Automated test suite | `PYTHONPATH=. pytest -q` | **32 passed** |
| FastAPI health endpoint | Started `./run.sh`, GET `/api/v1/system/health` | HTTP 200; status `ok` |
| Main frontend | GET `/` | HTTP 200 |
| Swagger documentation | GET `/docs` | HTTP 200 |
| WebSocket authentication | Integration test | PASS with session; unauthenticated rejected |
| Initial administrator locality | Integration test | PASS; non-loopback blocked |
| Legacy database import idempotence | Integration test | PASS |
| Dataset ZIP traversal defense | Integration test | PASS; traversal rejected |
| Active detector backend binding | Integration test | PASS; client cannot select an incompatible backend for registered weights |
| Model backend/task validation | Integration test | PASS; invalid backend/task pairs rejected |
| Synthetic RandomForest training | Integration test | PASS; real scikit-learn training and metrics generated on labelled synthetic fixtures |
| Batch simulation video | Integration test | PASS; generated MP4 decodes |
| Interactive live simulation lifecycle | Integration test | PASS; start/pause/resume/stop and synthetic event provenance verified |
| Simulation state restoration | Integration test | PASS; pre-run parking states restored after stop |
| Simulation MP4 output | Integration test | PASS; generated interactive-run MP4 decodes |
| Real video frame extraction for calibration | Integration test | PASS; first frame returned at source dimensions |
| Live USB camera API | Integration test | PASS; status and lifecycle API surface verified (physical device not present) |
| Offline TTS | Integration test | PASS; eSpeak generated non-empty WAV |
| Uploaded-video worker | Integration test | PASS using explicitly low-trust fallback because detector weights are absent |

The latest recorded automated test output after interactive simulation and real-video calibration integration was:

```text
32 passed in 14.96s
```

The application now exposes separate Start Here, Simulation Mode and Real-World Integration workflows. An automated integration test verifies the routes and mode-specific frontend content.

A Playwright browser smoke attempt was also made, but the container browser policy blocked navigation to the local test server (`net::ERR_BLOCKED_BY_ADMINISTRATOR`). Therefore no browser-rendered visual/E2E pass is claimed.

A clean-copy startup test used the actual `./run.sh` on port 8766 and returned health HTTP 200, root HTTP 200 and an OpenAPI schema with 68 paths.

The separate HTTP smoke test returned:

```text
GET /api/v1/system/health  -> 200
GET /                     -> 200
GET /docs                 -> 200
```

## What these results do not establish

- They do not establish that a pretrained deep-learning detector is active; there is no bundled detector checkpoint.
- They do not establish real-world vehicle/slot accuracy; no user parking video or independent labelled test dataset was provided.
- They do not establish CUDA or GPU performance; the environment has CPU-only PyTorch.
- They do not establish audible speaker output; WAV synthesis is verified, but physical speaker/browser playback on the user's laptop is not.
- They do not establish remote access from another device; that requires the user's LAN.
- They do not establish forecasting quality; only the data gate and baseline behaviour are verified.
- They do not establish a clean internet-connected virtual-environment installation; package download availability differs by environment.
