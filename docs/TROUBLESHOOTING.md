# Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `./run.sh` says Python module missing | Base dependencies not installed in `.venv` | Run `./install.sh`; inspect `.venv/bin/python -m pip check`. |
| Port 8000 already in use | Another server is running | Inspect `ss -ltnp | grep 8000`; stop only the intended ParkSense process or set `PARKSENSE_PORT`. |
| Browser shows admin setup again | App is using a different root/data directory or DB was moved | Check `PARKSENSE_ROOT`, `data/parksense_ai.db` and startup working directory. |
| Upload fails | Unsupported/corrupt media, size cap or disk full | Check extension, decode the first frame with FFmpeg/OpenCV, check configured max size and free disk. |
| Video job uses low-trust fallback | No detector weights or selected backend failed to load | Install compatible backend, place weights locally, register/evaluate/activate a vehicle detection model. Read the job fallback reason. |
| CUDA requested but CPU used | CPU-only PyTorch, invalid driver/runtime or no NVIDIA GPU | Run hardware report and `python -c 'import torch; print(torch.cuda.is_available())'`; install official compatible wheel. |
| Model cannot load | Architecture/checkpoint mismatch or missing optional dependency | Review model backend, task, checkpoint path, checksum and installed package version. Do not rename incompatible weights. |
| Forecast says insufficient | Less than seven days of real event history | Continue collecting valid timestamped observations; simulation data does not count as real. |
| Forecast is persistence baseline | No validated forecasting model/backtest available | Treat it as a baseline only; do not report accuracy. |
| No voice engine | Neither eSpeak-NG nor eSpeak found | Install `espeak-ng` or `espeak`, restart app, check Audio Center. |
| WAV exists but no sound | Headless browser, muted tab, no audio output device | Open audio in a user browser, unmute, verify speakers and check audio device. |
| LAN refuses startup | Guard environment variable/admin requirement not met | Create admin on localhost first; then explicitly set `PARKSENSE_ALLOW_LAN=1`. |
| `401` API responses | Session expired or not logged in | Sign in again. |
| `403 CSRF` | Missing/expired CSRF token | Refresh page/session and retry; do not disable CSRF protection. |
| `UNKNOWN` slot | Unhealthy frame, calibration mismatch, ambiguity, camera movement or no reliable detection | Review reason code, frame dimensions, calibration polygon and detector readiness. |

For diagnostics see `/api/v1/system/health`, `/api/v1/system/hardware`, `data/logs/` and `docs/architecture/ENVIRONMENT_REPORT.md`.
