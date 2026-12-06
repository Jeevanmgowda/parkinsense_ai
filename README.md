ParkSense AI
Local-first computer vision for parking occupancy monitoring, live simulation, and parking-lot analytics.

ParkSense AI turns camera footage into per-space parking status. It combines calibrated parking-space polygons, an occupancy classifier, optional vehicle detection and tracking, temporal confirmation, event history, analytics, and a browser-based dashboard. It also includes a deterministic simulation mode so the application can be demonstrated and its software workflows exercised without a physical parking camera.
Project status: active development / research prototype. ParkSense has a working local application and a dataset-trained slot-occupancy classifier. It is not yet a production-validated parking system: every target site and camera must be calibrated and tested with representative local footage before operational use.

Contents
- Why ParkSense
- What it does
- How it works
- Model and evaluation
- Quick start
- Run the two operating modes
- Configure real parking footage
- Models and datasets
- Testing
- Technology stack
- Project structure
- API and security
- Current limitations
- Roadmap
- Documentation
- Data, model, and software licensing
Why ParkSense
Finding an available parking space is a small but repeated source of congestion, wasted time, and unnecessary vehicle movement. ParkSense is designed to make parking occupancy visible to operators and drivers using existing camera views rather than requiring a sensor in every individual bay.

The system focuses on three things:
1. Per-space visibility: report whether each calibrated bay is FREE, OCCUPIED, or UNKNOWN.
2. Operational context: retain occupancy events and provide live status, history, utilization summaries, and modelled emissions estimates.
3. Honest uncertainty: do not silently turn an uncertain prediction into a free-space claim. Low-confidence or invalid observations can remain UNKNOWN.
What it does
Area	Capabilities	Current status
Parking-space calibration	Draw and save individual parking-bay polygons against a decoded source-video frame	Implemented
Real video processing	Upload footage, create a background processing job, inspect progress and retrieve annotated output	Implemented
Slot occupancy ML	Random Forest classifier using HSV colour histograms and HOG features from calibrated slot crops	Implemented and integrated into the video worker
Optional vehicle detection	Detector adapters for Torchvision SSDLite and optional Ultralytics YOLO backends	Adapters implemented; no pretrained vehicle checkpoint is bundled
Object tracking	Detection association and track persistence for the vehicle-detection path	Core implementation; real-site validation remains
Decision logic	Confidence thresholding, occupancy/free dwell times, and explicit UNKNOWN outcomes	Implemented
Simulation	Browser-based parking lot with moving vehicles, live events, controls, and generated simulation video	Implemented
Live USB camera	Local camera lifecycle and annotated MJPEG stream	API/UI path implemented; verify against the target physical camera
Dataset workflow	Dataset records, image imports, annotations, train/validation/test splits, and YOLO export	Core workflow implemented
Model lifecycle	Register, evaluate, and activate models with task-specific settings	Core workflow implemented
Analytics	Current occupancy, historical events, utilisation summaries, and modelled emissions estimates	Core functionality implemented; report depth can be expanded
Audio	Local speech synthesis through eSpeak/eSpeak-NG when installed	Optional; target-device playback must be checked
Forecasting	Minimum-history gate and clearly identified persistence baseline	Baseline only; not a validated ML forecaster


Occupancy states
State	Meaning
FREE	The configured inference path considers the bay available.
OCCUPIED	The configured inference path considers the bay occupied.
UNKNOWN	Evidence is missing, ambiguous, outside the calibrated frame, or below the configured confidence requirement.


SIMULATED and LOW TRUST are provenance/quality labels, not occupancy states. Simulation events are kept separate from real-camera events.
How it works
High-level architecture
```mermaid
flowchart TD
    A[Video source] --> B[Frame decoding and sampling]
    A2[Interactive simulator] --> S[Simulation event stream]
    B --> C[Camera calibration and slot polygons]
    C --> D[Per-slot crop and polygon mask]
    D --> E[HSV histogram + HOG features]
    E --> F[Random Forest slot classifier]
    B -. optional .-> G[Vehicle detector]
    G --> H[Object tracker]
    F --> I[Occupancy decision engine]
    H -. vehicle evidence .-> I
    I --> J[Confidence and dwell-time checks]
    J --> K[FREE / OCCUPIED / UNKNOWN]
    K --> L[(SQLite event and state store)]
    L --> M[Dashboard, history, analytics and audio]
    S --> L
```
Real-video inference
1. A video is uploaded or a supported local USB-camera path is started.
2. The source frame is decoded. The operator calibrates the parking spaces by drawing polygons around individual bays.
3. For each calibrated slot, ParkSense makes a padded crop, applies the slot polygon mask, and prepares the image features used by the trained classifier.
4. The active slot classifier estimates free or occupied for each crop. Confidence and temporal dwell rules reduce rapid state changes; uncertain predictions can become UNKNOWN.
5. When a vehicle detector is also active, the system can add vehicle detections and tracking overlays. The slot classifier remains an independent occupancy path.
6. Confirmed state changes are saved as events and exposed to the dashboard and analytics.
The video worker reports its inference mode. The principal modes are:
- ml_slot_classifier — slot occupancy classifier only.
- vehicle_plus_ml_slot_classifier — slot classifier and an active vehicle detector.
- deep_learning — vehicle-detector path without the independent slot classifier.
- classical_fallback — low-trust reference/image-comparison fallback when no applicable ML model is active.
Simulation
Simulation Mode creates synthetic arrivals and departures, updates bay states, streams events to the UI, and can generate an MP4. Simulation data is tagged separately from uploaded-video and live-camera data. It is useful for demonstrating the interface and exercising application workflows; it is not evidence of real-camera inference accuracy.
Model and evaluation
Slot-occupancy classifier
The integrated occupancy model is a scikit-learn RandomForestClassifier trained on MetaPKLot-derived parking-slot crops.
Property	Value
Task	Per-slot vacant/occupied classification
Model family	Random Forest (scikit-learn)
Feature pipeline	hsv-hog-v1
Input preparation	Calibrated polygon crop, padding, polygon mask and background fill
Feature vector	1,892 features
Classes	free, occupied
Runtime artifact	data/models/slot_classifier_dataset_2.joblib
Runtime backend	sklearn_slot_classifier
Registry task	slot_occupancy


Recorded grouped held-out evaluation
The current imported MetaPKLot occupancy dataset contains 6,300 prepared slot crops across nine camera sources. The recorded split and evaluation were:
Split / measure	Result
Training samples	4,372
Validation samples	1,252
Test samples	676
Training groups	144
Held-out test groups	21
Accuracy	97.34%
Occupied precision	97.40%
Occupied recall	95.97%
Occupied F1-score	96.68%


The evaluation used a grouped train/test split rather than treating adjacent samples as independent random observations. The test set contained 676 samples from 21 held-out groups.

Interpretation: these are results from the recorded MetaPKLot-derived evaluation. They are not a guarantee of 97.34% accuracy on a new car park, a different camera, a different mounting angle, night footage, rain, shadows, or severe occlusion. A new deployment needs its own labelled footage, calibration, and held-out local evaluation.
Vehicle-detection model status
ParkSense contains detector adapters for Torchvision SSDLite and optional Ultralytics YOLO. A pretrained vehicle-detection checkpoint is not bundled or automatically activated. The occupancy classifier does not require a vehicle detector; vehicle detection is an optional complementary source of evidence and overlay information.

Custom detector training requires a labelled vehicle dataset, compatible starting weights, optional dependencies, compute resources, and a review of the model/library licences. Do not describe the slot classifier as a vehicle detector: they solve different tasks.
Quick start
Requirements
- Linux recommended (Ubuntu/Debian are the primary documented environment).
- Python 3.10 or newer.
- 8 GB RAM recommended; more memory is helpful for larger videos and training.
- FFmpeg/OpenCV-compatible video decoding.
- CPU execution is supported. GPU acceleration is optional and depends on a compatible PyTorch/CUDA environment and detector backend.
- Node.js is not required to run the current static browser frontend.
Install
chmod +x install.sh run.sh
./install.sh
The installer creates .venv, installs the base Python dependencies, and installs ParkSense in editable mode.
Start
./run.sh
The launcher starts the FastAPI application and its background job worker. By default, the service binds to localhost on port 8000.

Open these local endpoints:
Page	URL
Main application / Start Here	http://127.0.0.1:8000/
API documentation	http://127.0.0.1:8000/docs
Health check	http://127.0.0.1:8000/api/v1/system/health
Entry display	http://127.0.0.1:8000/display
Slot calibration	http://127.0.0.1:8000/calibration


First launch
On the first visit, create the initial administrator account from localhost. There are no default credentials. Use a strong unique password. After sign-in, select Simulation Mode to explore the application without a camera, or Real-World Integration to process actual footage.
Optional offline audio
On Debian/Ubuntu:
sudo apt-get update
sudo apt-get install -y espeak-ng
Audio synthesis is optional. Confirm browser playback and the physical audio output on the target machine.
Run the two operating modes
A. Simulation Mode
1. Sign in and open Simulation Mode.
2. Start the live simulation.
3. Observe moving synthetic vehicles, free/occupied bay changes, counters, and the event feed.
4. Use pause, resume, and stop to control the scenario.
5. Inspect the generated simulation video and historical events.
Simulation is intended for demonstrations and software-path validation. Its events remain marked as simulated.
B. Real-World Integration
1. Open Real-World Integration and upload a parking video.
2. Select Calibrate on this frame for the uploaded video.
3. Draw a polygon around each parking bay at the source frame's resolution. Avoid including the driving aisle or neighbouring bays.
4. Save the calibration and return to the video workflow.
5. Submit the video for background processing.
6. Monitor the job and inspect the output, detector_mode, low_trust, and any fallback reason.
Use a fixed camera view. Recalibrate after any camera movement, zoom change, or mounting adjustment. For credible site evaluation, hand-label a representative portion of local footage and compare the predictions against it.
Optional USB camera
A local USB-camera workflow is available through the application. Check device permissions and the camera index on the target Linux machine. The API exposes camera status, start/stop, reference capture, and an annotated MJPEG stream. The physical camera must be tested on the deployment machine.

RTSP/ONVIF network-camera profiles are not included in the current implementation.
Models and datasets
Importing and preparing data
The application includes Dataset Manager and Annotation Studio workflows for image upload, annotation storage, dataset splitting, and YOLO-format export. Slot occupancy labels and vehicle detection labels are different:
- Slot occupancy: occupied_space / occupied and vacant_space / free.
- Vehicle detection: object classes such as car, motorcycle, bus, and truck, represented with bounding boxes.
The MetaPKLot-derived data used for the current occupancy classifier was prepared as polygon-masked parking-space crops. A separate vehicle-detection image dataset was also prepared, but a completed and validated local vehicle-detection checkpoint is not part of this release.
Verify the integrated occupancy model
When the local database and model artifact from the training/import workflow are present, run:
.venv/bin/python scripts/verify_occupancy_classifier.py
The verifier checks the model bundle, feature version, registry row, grouped evaluation metadata, and recorded score. It does not run a new training cycle or validate accuracy on a new facility.
Activate the slot classifier
1. Start ParkSense and sign in with a trainer/admin-capable account.
2. Open Model Registry.
3. Confirm that ParkSense Slot Occupancy Classifier has an available artifact and grouped held-out evaluation metadata.
4. Activate the slot_occupancy model.
5. Process a video calibrated for the same camera view and inspect the reported inference mode.
The occupancy classifier has its own activation setting and can run without a vehicle detector. If both models are active, the job can report vehicle_plus_ml_slot_classifier.
Optional vehicle detector dependencies
The base installation does not force-install large detector packages or download weights. Review the optional dependency and licensing requirements before installing:
.venv/bin/pip install -r requirements/ml.txt
For the optional Torchvision checkpoint helper:
.venv/bin/python scripts/fetch_pretrained.py --backend torchvision
The helper is opt-in. It registers a downloaded checkpoint as a candidate; it does not automatically claim that the model has passed a representative evaluation or activate it.
Testing
Run the project test suite and static checks from the repository root:
.venv/bin/python -m pytest -q
node --check frontend/public/app.js
.venv/bin/python -m compileall -q backend scripts tests
The latest occupancy-runtime patch verification recorded 34 passing tests in a clean extracted project copy. The verification included Python compilation, frontend JavaScript syntax, model activation and settings persistence, and uploaded-MP4 processing through the slot-classifier runtime. Test results from a build container do not replace checks on the actual target laptop, camera, GPU, or network.

For the most current test scope and limitations, see [TEST_RESULTS.md](docs/TEST_RESULTS.md) and [ML_SLOT_OCCUPANCY_INTEGRATION.md](docs/ML_SLOT_OCCUPANCY_INTEGRATION.md).
Technology stack
Layer	Technologies
Backend API	Python, FastAPI, Uvicorn, Pydantic
Persistence	SQLite, SQLAlchemy, Alembic
Computer vision	OpenCV, Shapely, NumPy, SciPy
Slot classification	scikit-learn Random Forest, HSV histograms, HOG
Optional vehicle detection	Torchvision SSDLite; optional Ultralytics YOLO
Tracking	Kalman-based prediction and detection association
Frontend	Static HTML, CSS, JavaScript
Live updates	WebSockets
Background work	Dedicated Python job worker
Security	Argon2 password hashing, session authentication, CSRF protection, role checks
Audio	eSpeak / eSpeak-NG (optional)


Project structure
ParkSense_AI_Simulation_Real_Integration/
├── backend/parksense/
│   ├── analytics/          # Historical and emissions analytics
│   ├── audio/              # Local speech synthesis and audio queue
│   ├── auth/               # Authentication and security helpers
│   ├── core/               # Configuration, hardware probe and logging
│   ├── datasets/           # Dataset management
│   ├── db/                 # SQLAlchemy models and database setup
│   ├── evaluation/         # Model evaluation services
│   ├── forecasting/        # Forecast gates and baseline service
│   ├── ingest/             # Video and image ingestion
│   ├── jobs/               # Background video/training worker
│   ├── simulation/         # Synthetic parking-lot simulation
│   ├── training/           # Slot and optional detector training
│   └── vision/
│       ├── detectors/      # Vehicle detector adapters
│       ├── occupancy/      # Classical and ML slot occupancy engines
│       └── tracking/       # Vehicle tracking
├── frontend/               # Browser interface and static assets
├── config/                 # Application and parking-slot configuration
├── data/                   # Local database, datasets, models, videos and outputs
├── docs/                   # Guides, API, limitations, tests and model notes
├── scripts/                # Setup, verification, migration and model helpers
├── requirements/           # Base, ML, audio and development dependencies
├── tests/                  # Automated tests
├── install.sh              # Environment setup
└── run.sh                  # API + background worker launcher
Runtime data under data/ and local model artifacts are intentionally excluded from version control. A fresh clone therefore needs its own administrator setup, source footage, dataset/model artifacts, and any optional weights.
API and security
The FastAPI OpenAPI schema is available at /docs while the application is running. The detailed endpoint list and authentication flow are in [API.md](docs/API.md).

Key API areas include:
- /api/v1/auth/* — setup, login, logout, and current session.
- /api/v1/videos/* — upload, retrieve, and extract source frames.
- /api/v1/lots/*, /api/v1/zones/*, /api/v1/slots/* — parking geometry and slot status.
- /api/v1/jobs/* — background processing and job output.
- /api/v1/datasets/* and /api/v1/dataset-images/* — dataset and annotation workflows.
- /api/v1/models/*, /api/v1/evaluations, /api/v1/training/runs — model lifecycle.
- /api/v1/simulation/* — simulation lifecycle and generated video.
- /api/v1/analytics/*, /api/v1/predictions, /api/v1/emissions — analytics and estimates.
- /ws/events — authenticated live event stream.
Deployment safety
- The default bind address is 127.0.0.1.
- LAN binding is guarded and requires explicit configuration after creating the first administrator locally.
- Do not expose the development server directly to the public internet.
- For remote access, use a properly configured HTTPS reverse proxy or secure VPN, firewall rules, strong credentials, and an appropriate update/backup process.
- Review dataset, model, and dependency licences before redistribution or commercial deployment.
To deliberately enable LAN binding on a trusted network after creating the initial administrator locally:
PARKSENSE_HOST=0.0.0.0 PARKSENSE_ALLOW_LAN=1 ./run.sh
This does not configure TLS, authentication at a reverse proxy, a VPN, or public internet security for you.
Current limitations
ParkSense is a substantial prototype, but the following boundaries matter:
1. Site transfer is unproven. The 97.34% result is from a grouped held-out MetaPKLot-derived test split. New facilities need local calibration and independently labelled validation.
2. No vehicle checkpoint is bundled. Vehicle-detector adapters exist, but an appropriate local checkpoint must be obtained, evaluated, and activated separately.
3. RTSP/ONVIF is not implemented. The current real-camera path is uploaded video plus an optional local USB camera.
4. Forecasting is not a trained predictive model. The service applies a minimum-history gate and a transparent persistence baseline; validate a future forecasting model with chronological backtesting before using it operationally.
5. Tracking and camera robustness need field evaluation. Camera-motion compensation, difficult occlusion cases, and broad multi-camera validation are not established by the current tests.
6. Emissions are estimates. They are calculated from configurable assumptions and are not direct fuel or CO₂ measurements.
7. Physical device checks remain necessary. Verify camera access, GPU/CUDA, audio playback, LAN behaviour, and resource use on the actual deployment hardware.
The detailed status is maintained in [BLOCKED_FEATURES.md](docs/BLOCKED_FEATURES.md), [DEVIATIONS.md](docs/DEVIATIONS.md), and [FINAL_ACCEPTANCE_REPORT.md](docs/FINAL_ACCEPTANCE_REPORT.md).
Roadmap
The next development stages should prioritize reliability and deployment readiness over unrelated features.
- [ ] Build a repeatable local-site benchmark with precision, recall, F1, false-free rate, false-occupied rate, UNKNOWN rate, FPS, and p95 latency.
- [ ] Validate the hybrid slot-classifier and vehicle-detector workflow across day/night, weather, shadow, occlusion, and camera-angle changes.
- [ ] Add RTSP/ONVIF camera profiles, secure credential handling, stream-health checks, and reconnect logic.
- [ ] Add camera-movement detection, calibration versioning, and explicit recalibration workflows.
- [ ] Improve occupancy history rollups, dwell-time analysis, turnover, and zone-utilization reports.
- [ ] Develop and backtest an availability forecaster using real, chronological occupancy history.
- [ ] Add an ESP32/MQTT entrance display for physical parking guidance.
- [ ] Expand multi-camera and multi-lot operations after single-site reliability is measured.
Documentation
Document	Purpose
[START_HERE.md](docs/START_HERE.md)	First launch and guided navigation
[SIMULATION_AND_REAL_INTEGRATION_GUIDE.md](docs/SIMULATION_AND_REAL_INTEGRATION_GUIDE.md)	Step-by-step simulation and real-video workflows
[USER_GUIDE.md](docs/USER_GUIDE.md)	Application usage
[ADMIN_GUIDE.md](docs/ADMIN_GUIDE.md)	Users, roles, backups, and administration
[API.md](docs/API.md)	API endpoints and authentication
[MODELS_AND_DATASETS.md](docs/MODELS_AND_DATASETS.md)	Model backends, datasets, and licence cautions
[ML_SLOT_OCCUPANCY_INTEGRATION.md](docs/ML_SLOT_OCCUPANCY_INTEGRATION.md)	MetaPKLot classifier runtime integration and verification
[TEST_RESULTS.md](docs/TEST_RESULTS.md)	Automated test and smoke-test evidence
[FINAL_ACCEPTANCE_REPORT.md](docs/FINAL_ACCEPTANCE_REPORT.md)	Capability matrix and acceptance boundaries
[BLOCKED_FEATURES.md](docs/BLOCKED_FEATURES.md)	Incomplete and resource-dependent features
[TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)	Common setup and runtime issues
[EMISSIONS_METHOD.md](docs/EMISSIONS_METHOD.md)	Assumptions behind environmental estimates


Data, model, and software licensing
The project contains an MIT licence for the ParkSense-authored code. That licence does not automatically grant rights to third-party datasets, pretrained weights, model architectures, or optional dependencies.
- The MetaPKLot-derived dataset used in the local occupancy experiment is not bundled in the source repository. Verify the exact source publisher's terms and any attribution requirements before copying, redistributing, or using it commercially.
- Review the licence and provenance of every detector checkpoint independently of the code that loads it.
- Ultralytics YOLO is an optional dependency with AGPL-3.0 licensing considerations. Review the current licence and determine whether it is compatible with the intended distribution/deployment model before installing or distributing it.
- Keep dataset source, version, licence, checksum, and preprocessing/split provenance with each experiment.
See LICENSE and [MODELS_AND_DATASETS.md](docs/MODELS_AND_DATASETS.md). When in doubt, obtain permission or choose a dataset/model with terms suitable for the intended use.
ParkSense AI — make parking occupancy visible, measurable, and actionable.
