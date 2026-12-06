# MetaPKLot slot-occupancy classifier runtime integration

This patch connects the already-trained scikit-learn Random Forest slot classifier to the real uploaded-video processing path.

## What it changes

- Adds an independent `occupancy_classifier` setting. It can be active alongside a vehicle detector; activating one task no longer deactivates the other.
- Allows a `slot_occupancy` / `sklearn_slot_classifier` registry candidate to activate when its stored metrics prove that it was evaluated on held-out ParkSense camera/day groups.
- Loads the model bundle (`model`, `classes`, `feature_version`) in the video worker.
- Crops each calibrated parking-space polygon using the same padding, polygon mask, median background fill, and `hsv-hog-v1` feature extractor used by the MetaPKLot converter/training path.
- Applies confidence thresholding and occupancy/free dwell times. Uncertain predictions produce `UNKNOWN`, not a forced FREE state.
- Uses the ML slot classifier without requiring a vehicle detector. If both models are active, the slot classifier provides per-bay occupancy while the detector adds vehicle boxes.
- Updates the Model Registry UI so the grouped-evaluation slot model can be activated.

## What it does not change

- Does not modify or delete `data/datasets`, the MetaPKLot source archives, the SQLite database, the trained model artifact, or the existing training split.
- Does not train another model. It uses the existing registry record and `data/models/slot_classifier_dataset_2.joblib`.
- Does not guarantee transfer to an unseen parking facility. The 97.34% result is the grouped held-out dataset evaluation, not a local-facility acceptance result. Calibrate the target camera and validate on local footage before operational deployment.

## Apply

Stop the currently running ParkSense app (Ctrl+C in its terminal). If the worker was launched separately, stop that process too. Back up the four source files before extraction:

```bash
cd "/home/venom/Desktop/ParkSense_AI_Simulation_Real_Integration"
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p "$HOME/parksense_backup_$STAMP"
cp --parents backend/parksense/core/config.py backend/parksense/main.py backend/parksense/jobs/processor.py frontend/public/app.js "$HOME/parksense_backup_$STAMP/"
```

Extract this ZIP into the project root (adjust the ZIP path if your browser saved it elsewhere):

```bash
unzip -o "$HOME/Downloads/ParkSense_Occupancy_Classifier_Runtime_Patch.zip" -d .
```

## Verify and restart

```bash
.venv/bin/python scripts/verify_occupancy_classifier.py
.venv/bin/python -m pytest -q
node --check frontend/public/app.js
.venv/bin/python -m compileall -q backend scripts tests
```

Start ParkSense using the project's normal launcher:

```bash
./run.sh
```

`run.sh` starts both the API and background worker. Open the Model Registry, confirm that **ParkSense Slot Occupancy Classifier** shows its checkpoint as available, and activate it. The API will only enable activation when the grouped train/test metadata and the model artifact are present.

Then go to Video Processing, select a clip recorded from the camera used for slot calibration, and queue it. The completed job should report `ml_slot_classifier` (classifier only) or `vehicle_plus_ml_slot_classifier` (both models active).

## Rollback

Stop ParkSense, then restore the backed-up files from the directory printed by the `STAMP` command. This patch adds one new Python module and one test file; remove these only if you also want to revert the integration completely:

```bash
rm -f backend/parksense/vision/occupancy/ml_classifier.py
rm -f tests/test_ml_classifier_runtime.py
rm -f scripts/verify_occupancy_classifier.py
rm -f docs/ML_SLOT_OCCUPANCY_INTEGRATION.md
```

The active registry setting is stored in `data/parksense_ai.db` under `occupancy_classifier`; rollback of the source code alone will not make that setting usable. Restore the database backup as well if rolling back after activation.
