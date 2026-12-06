# ParkSense AI — Simulation and Real-World Integration Guide

This application has two deliberately separate operating modes. Choose **Simulation Mode** to understand the application without any camera or parking footage. Choose **Real-World Integration** when you have an actual video or a USB camera pointed at a parking area.

## 1. Start the application

```bash
./install.sh
./run.sh
```

Open `http://127.0.0.1:8000/`. On first launch, create the administrator account. There are no default credentials.

The first page is **Start Here**. It shows two large workflows:

- **Simulation Mode** — synthetic cars and ground-truth parking events; no hardware required.
- **Real-World Integration** — uploaded parking footage and an optional local USB webcam.

## 2. Simulation Mode — see the system working

1. Open **Simulation Mode** in the left navigation.
2. Leave the default lot selected. The seeded demonstration lot contains ten parking bays (A1–A5 and B1–B5).
3. Keep the defaults initially: seed `42`, duration `90` seconds, speed `4×`, arrivals `4` per simulated minute.
4. Select **Start live simulation**.
5. Watch the lot canvas. Parked cars appear inside bays, moving traffic travels through the aisle, and bay outlines change between green (FREE) and red (OCCUPIED).
6. Watch the event feed for vehicle arrivals and departures. Pause, resume and stop are available while the scenario runs.
7. When the scenario completes or is stopped, the app creates a synthetic MP4 that can be opened from the simulation page.
8. If offline TTS is installed and audio is enabled, confirmed scenario changes can generate speech WAVs. Open Audio Center to inspect the announcement history and use its Play controls to hear successfully synthesized WAV files.

All data from this mode is tagged `simulation`. The simulator stores simulation events separately and restores the parking slot states that were present before the run when it stops. Synthetic simulation results must never be presented as real-world accuracy evidence.

## 3. Real-World Integration — process an actual parking video

### A. Upload footage

1. Open **Real-World Integration**.
2. Select a video captured from a fixed camera view of the parking area.
3. Wait for upload confirmation. The file is stored locally under `data/videos/` using an internal random filename.
4. Confirm its actual resolution and duration in the video list.

For reliable geometry, use the same fixed camera position and resolution for calibration and analysis. A camera that moves after calibration requires recalibration.

### B. Calibrate actual parking spaces

1. In the video list, choose **Calibrate on this frame**.
2. The calibration page loads a decoded frame from the uploaded video. This is the actual video image, not a blank drawing template.
3. Select the correct parking lot.
4. Click around the visible corners of each bay to draw a polygon. Use one polygon per physical space. Name spaces consistently (for example A1, A2, B1) and assign their zone.
5. Draw around the parking bay, not the driving aisle. Avoid overlapping polygons where possible.
6. Click **Save calibration version**.

Coordinates are stored in the resolution of the loaded frame. Existing slot polygons are scaled from the previous calibration dimensions when a different resolution is loaded; inspect each polygon before saving.

### C. Select a vehicle detector

1. Open **Model Registry**.
2. Review the available model candidates and local checkpoint status.
3. A vehicle detector can only be activated after its actual checkpoint is present and it has evaluation evidence on a labelled vehicle-detection test split.
4. The application does not bundle large pretrained model weights. The documented download script is opt-in.
5. Until a valid model is active, video processing may use the classical reference-comparison fallback. Results are explicitly marked **LOW TRUST** and are not deep-learning detections.

### D. Process the video

1. Return to **Real-World Integration**.
2. Select **Process video** beside the uploaded asset.
3. The processing job appears in **Job Monitor**.
4. Open the completed job to inspect status and result information. Download the annotated MP4 from the job result when available.
5. Review the detection mode. Do not treat `classical_fallback` as a validated AI model.

Uploaded-video events are tagged `uploaded_video` and are kept separate from simulation events.

## 4. Optional live USB webcam integration

A webcam is optional. It must be able to see the actual bays for its output to be meaningful.

1. Calibrate the lot for the webcam's actual frame dimensions and camera angle.
2. Open **Real-World Integration**.
3. Under **Connect a local USB camera**, choose device index `0` for the first camera (try `1` for a second camera).
4. Select **Start USB camera**.
5. The processed MJPEG view appears in the page.
6. If a compatible deep-learning vehicle detector is not active and the page reports low-trust mode, clear the bays and click **Capture empty-space reference**. The reference is taken from the next camera frame.
7. Inspect the view and the FREE/OCCUPIED/UNKNOWN counts. A reference-comparison result is labelled low-trust; it is not equivalent to vehicle-object detection.
8. Click **Stop camera** when finished.

The new application currently supports a local USB camera and uploaded video files. RTSP/ONVIF network-camera connection profiles are not yet implemented. Do not expose the local development server to the public internet.

## 5. Understand the detector modes

| Mode | What it does | How to interpret it |
|---|---|---|
| Active pretrained/custom detector | Runs a selected local vehicle-detection checkpoint, tracking and slot mapping | Actual model inference; accuracy still requires site-specific labelled evaluation |
| Classical fallback | Compares calibrated slot regions with a reference/background | Low-trust heuristic; sensitive to lighting, shadows and camera movement |
| Simulation | Uses the seeded scenario engine to generate known arrivals/departures and bay states | Synthetic ground truth only; not camera inference |

A model file being present is not enough to establish accuracy. Check model provenance, licence, evaluation dataset, metrics and inference logs.

## 6. Audio

- Open **Audio Center** to check the local speech engine.
- A working eSpeak/eSpeak-NG binary can generate WAV files offline.
- The simulation can create scenario announcement WAVs when enabled.
- Uploaded-video processing can also synthesize announcements from confirmed availability transitions when the audio setting is enabled.
- WAV synthesis and physical speaker playback are separate things. The browser must play the file before the UI can record a browser playback event.

## 7. Important separation rules

- A live simulation cannot run concurrently with a real video-processing job or USB camera session.
- A video-processing job cannot be started while the live simulation or USB camera is active.
- Simulation state is restored after the run; simulation events remain in history and retain their `simulation` origin tag.
- Real footage events retain `uploaded_video` or `live_camera` origin tags.
- Forecasting requires sufficient real observations. Synthetic simulation history must not silently satisfy the real-history forecasting gate.
- Potential fuel and CO₂ values are modelled estimates, not direct measurements.

## 8. Troubleshooting

**The simulator says there are not enough slots:** open Parking Zones and confirm at least two active slots exist. A fresh install seeds ten demo spaces.

**The real-video calibration canvas is blank:** upload a valid video, choose **Calibrate on this frame**, or choose the video from the calibration page's frame selector and click **Load first frame**.

**The detector is not ready:** inspect System Configuration and Model Registry. Install a compatible optional ML backend, acquire permitted weights, evaluate on a labelled test split, and only then activate the detector.

**The USB camera cannot open:** check `/dev/video*`, Linux camera permissions, device index, and whether another application is using the webcam. Uploaded-video integration remains available without a webcam.

**There is no speech audio:** check Audio Center status and install `espeak-ng` or `espeak`. WAV generation can work even if the machine has no speaker output device.
