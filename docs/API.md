# ParkSense AI API Reference

The canonical request/response schema is [`API_OPENAPI.json`](API_OPENAPI.json), generated from the running FastAPI application. Interactive Swagger UI is available at `/docs` while the service runs.

Most `/api/v1` business routes require a session cookie. State-changing operations require `X-CSRF-Token`. Roles are enforced server-side. The public health/setup/login endpoints are exceptions.

| Method | Path | Operation |
|---|---|---|
| `GET` | `/api/config` | Legacy Config |
| `GET` | `/api/emissions` | Legacy Emissions |
| `GET` | `/api/parking` | Legacy Parking |
| `GET` | `/api/parking/history` | Legacy History |
| `GET` | `/api/status` | Legacy Status |
| `GET` | `/api/v1/analytics/history` | Analytics History |
| `GET` | `/api/v1/analytics/summary` | Analytics |
| `GET` | `/api/v1/audio` | Audio History |
| `POST` | `/api/v1/audio/preview` | Audio Preview |
| `GET` | `/api/v1/audio/status` | Audio Status |
| `GET` | `/api/v1/audio/{audio_id}/file` | Audio File |
| `POST` | `/api/v1/audio/{audio_id}/played` | Audio Played |
| `GET` | `/api/v1/auth/csrf` | Csrf |
| `POST` | `/api/v1/auth/login` | Login |
| `POST` | `/api/v1/auth/logout` | Logout |
| `GET` | `/api/v1/auth/me` | Me |
| `POST` | `/api/v1/auth/setup` | Setup |
| `GET` | `/api/v1/auth/setup-status` | Setup Status |
| `GET` | `/api/v1/dataset-images/{image_id}/annotations` | Get Annotations |
| `PUT` | `/api/v1/dataset-images/{image_id}/annotations` | Put Annotations |
| `GET` | `/api/v1/dataset-images/{image_id}/file` | Dataset Image File |
| `GET` | `/api/v1/datasets` | Datasets |
| `POST` | `/api/v1/datasets` | New Dataset |
| `POST` | `/api/v1/datasets/{dataset_id}/archive` | Dataset Archive |
| `GET` | `/api/v1/datasets/{dataset_id}/export/yolo` | Export Dataset |
| `GET` | `/api/v1/datasets/{dataset_id}/images` | Dataset Images |
| `POST` | `/api/v1/datasets/{dataset_id}/images` | Dataset Image |
| `POST` | `/api/v1/datasets/{dataset_id}/split` | Split Dataset Route |
| `GET` | `/api/v1/emissions` | Emissions |
| `POST` | `/api/v1/evaluations` | Evaluate Model |
| `GET` | `/api/v1/jobs` | Jobs |
| `POST` | `/api/v1/jobs/video` | Create Video Job |
| `GET` | `/api/v1/jobs/{job_id}` | Job Detail |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | Cancel Job |
| `GET` | `/api/v1/jobs/{job_id}/output` | Job Output |
| `GET` | `/api/v1/lots` | Lots |
| `POST` | `/api/v1/lots` | Create Lot |
| `GET` | `/api/v1/lots/{lot_id}/calibrations` | Calibrations |
| `POST` | `/api/v1/lots/{lot_id}/calibrations` | Save Calibration |
| `POST` | `/api/v1/lots/{lot_id}/zones` | Create Zone |
| `GET` | `/api/v1/models` | Models |
| `POST` | `/api/v1/models` | Register Model |
| `POST` | `/api/v1/models/{model_id}/activate` | Activate Model |
| `GET` | `/api/v1/occupancy` | Occupancy |
| `GET` | `/api/v1/occupancy/events` | Occupancy Events |
| `POST` | `/api/v1/predictions` | Predictions |
| `GET` | `/api/v1/simulation` | Simulation List |
| `POST` | `/api/v1/simulation/run` | Simulation |
| `GET` | `/api/v1/simulation/live/status` | Interactive simulation status and current snapshot |
| `POST` | `/api/v1/simulation/live/start` | Start interactive live simulation |
| `POST` | `/api/v1/simulation/live/pause` | Pause interactive simulation |
| `POST` | `/api/v1/simulation/live/resume` | Resume interactive simulation |
| `POST` | `/api/v1/simulation/live/stop` | Stop simulation and restore pre-run slot states |
| `GET` | `/api/v1/live/camera/status` | Local USB camera status |
| `POST` | `/api/v1/live/camera/start` | Start local USB camera processing |
| `POST` | `/api/v1/live/camera/capture-reference` | Capture empty-bay reference for low-trust fallback |
| `POST` | `/api/v1/live/camera/stop` | Stop local USB camera |
| `GET` | `/api/v1/live/camera/stream.mjpg` | Annotated local camera MJPEG stream |
| `GET` | `/api/v1/simulation/{run_id}/video` | Simulation Video |
| `GET` | `/api/v1/slots` | Get Slots |
| `PATCH` | `/api/v1/slots/{slot_id}` | Update Slot |
| `GET` | `/api/v1/system/blocked-features` | Blocked |
| `GET` | `/api/v1/system/config` | Get Sys Config |
| `PATCH` | `/api/v1/system/config` | Patch Sys Config |
| `GET` | `/api/v1/system/hardware` | Hardware |
| `GET` | `/api/v1/system/health` | Health |
| `GET` | `/api/v1/system/licenses` | Licenses |
| `GET` | `/api/v1/training/runs` | Training Runs |
| `POST` | `/api/v1/training/runs` | Start Training |
| `GET` | `/api/v1/users` | Users |
| `POST` | `/api/v1/users` | Create User |
| `GET` | `/api/v1/videos` | Videos |
| `POST` | `/api/v1/videos` | Upload Video |
| `DELETE` | `/api/v1/videos/{video_id}` | Delete Video |
| `GET` | `/api/v1/videos/{video_id}/file` | Video File |
| `GET` | `/api/v1/videos/{video_id}/frame` | Extract a decoded video frame for source-resolution calibration |
| `POST` | `/api/v1/zones/{zone_id}/slots` | Create Slot |
| `GET` | `/api/videos` | Legacy Videos |

## Authentication flow

1. Call `GET /api/v1/auth/setup-status`. If `needs_admin=true`, create the initial administrator using `POST /api/v1/auth/setup` from localhost.
2. Otherwise call `POST /api/v1/auth/login` with username and password. The response sets an HTTP-only `ps_session` cookie and returns a CSRF token.
3. Send the CSRF token in `X-CSRF-Token` for state-changing operations. `GET /api/v1/auth/csrf` rotates the token for an authenticated session.
4. `POST /api/v1/auth/logout` invalidates the session.

## WebSocket

`/ws/events` requires an authenticated session cookie. It emits periodic parking totals, per-slot state and recent job summaries. The frontend reconnects after a dropped connection.

## Data and confidence conventions

- `FREE`, `OCCUPIED`, `UNKNOWN` are the only slot states.
- Detection confidence is a model score, not a calibrated probability.
- Job results expose `detector_mode`, `low_trust` and `fallback_reason` where applicable.
- Source provenance (`uploaded_video`, `live_camera`, `simulation`, `synthetic_fixture`, legacy import) must remain visible.
- Forecast responses may report `insufficient_data`, `low_confidence`, `ready` or `simulated`; do not treat a persistence baseline as a trained predictive model.

## Operating modes

Use **Simulation Mode** for the no-hardware interactive parking-lot demonstration. The controller emits simulated arrivals/departures and restores the lot's pre-run state on stop. These events carry `data_origin=simulation`.

Use **Real-World Integration** to upload footage, extract a real decoded frame for calibration, then submit the video for background processing. An optional local USB camera is available. Camera and uploaded-video outputs carry their own source origin. Network RTSP/ONVIF camera profiles are not implemented in this build.
