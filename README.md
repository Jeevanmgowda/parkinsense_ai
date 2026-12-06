# ParkSense MetaPKLot / CNRPark-EXT Integration Patch

This patch uses the dataset already downloaded and extracted on the user's laptop. It does **not** download anything.

## Expected extracted layout

```text
data/datasets/MetaPKLot/
├── CNRPark-EXT/
│   └── camera1/ ... camera9/ ... images
└── annotations/extracted/
    ├── cars/   ... nine COCO JSON files
    └── spots/  ... nine COCO JSON files
```

The terminal inspection supplied by the user confirmed:

- `cars` COCO JSON: category `car`, `category_id=1`, bounding boxes and `car_id`.
- `spots` COCO JSON: `category_id=0` is `empty`; `category_id=1` is `occupied`; annotations include polygons and bounding boxes.
- COCO image records point to files under `CNRPark-EXT/...`.

## What the converter creates

1. **Vehicle detection dataset**: full-scene images with COCO car boxes converted to YOLO `car` labels. Images are grouped by camera/weather/day. The generated local YOLO layout is under `data/datasets/metapklot_vehicle_yolo/` and contains `dataset.yaml`, images and labels with group-based train/validation/test splits. Source images are hard-linked where possible to avoid another local image copy.
2. **Slot occupancy dataset**: polygon-masked parking-space crops, balanced to at most 350 `vacant_space` and 350 `occupied_space` samples per camera by default. Each crop is a single image with a full-image YOLO annotation. This format is compatible with ParkSense's image-annotation importer and slot crop classifier.
3. **ParkSense Dataset Manager imports**: two database datasets, one for vehicles and one for parking-space crops. Camera-by-camera ZIP batches stay below the application's upload limit.
4. **Group-aware classifier training patch**: updates `train_slot_classifier_from_dataset()` to respect the imported camera/weather/day split. This prevents different parking-space crops from the same group being randomly distributed between train and test.

## Commands

From the project root:

```bash
cd "/home/venom/Desktop/ParkSense_AI_Simulation_Real_Integration"
```

Extract this patch into the project root so `scripts/` merges with the existing scripts directory. Then:

```bash
chmod +x scripts/integrate_metapklot.py scripts/patch_group_aware_slot_training.py
.venv/bin/python scripts/patch_group_aware_slot_training.py
```

Create the converted archives and the vehicle-training directory without uploading:

```bash
.venv/bin/python scripts/integrate_metapklot.py --prepare-only
```

Review:

```bash
cat data/datasets/MetaPKLot/parksense_import/conversion_manifest.json
cat data/datasets/metapklot_vehicle_yolo/dataset.yaml
```

Then, with ParkSense running at `http://127.0.0.1:8000`, upload both datasets:

```bash
.venv/bin/python scripts/integrate_metapklot.py --upload
```

If the prepare-only conversion already ran and its archives are still present, `--upload` reuses them rather than repeating crop generation. Use `--rebuild` to force regeneration.

The script prompts for the existing ParkSense username and password. The account must have the `trainer` or `admin` role. Credentials are not placed on the command line.

To import and then queue actual training of the parking-space crop classifier:

```bash
.venv/bin/python scripts/integrate_metapklot.py --upload --train-occupancy-classifier
```

Only use the training flag after the group-aware patch was successfully installed. The ParkSense worker must be running (normally it is started by `./run.sh`). The script reports the queued training job ID. The classifier is an occupancy classifier for parking-space crops; it is **not** a vehicle detector.

## Important constraints

- The default occupancy cap is 350 samples per class per camera (up to 6,300 crop images total). Use `--max-spots-per-camera-per-class 0` only if you intentionally want every spot annotation; this can create a much larger import.
- All original full-frame images are used for the local vehicle YOLO dataset by default. Use `--max-vehicle-frames-per-camera 100` for a smaller test import.
- The API importer stores a second copy of imported images in ParkSense's data store. Ensure you have several GB of free disk space before uploading both datasets.
- The script creates resumable `import_state.json` state after each successful camera batch. Do not delete that file if an import is interrupted. Rerunning `--upload` skips completed batches.
- If the same-named dataset already exists in the application but has images and there is no local import state, the script stops to prevent duplicates.
- CNRPark-EXT's underlying usage/redistribution terms must be checked against the upstream dataset terms before redistribution or commercial use. The app import metadata deliberately records this as a verification item instead of asserting an unverified licence.
- The occupancy trainer uses the axis-aligned full-patch annotation created by the converter, then the ParkSense feature extractor works on that crop. The source polygon is used to mask the crop background. This is a practical first classifier dataset, not a claim of state-of-the-art deep-learning accuracy.
- The vehicle detector YAML is prepared for a compatible YOLO training backend, but actual detector training still needs an approved framework, base checkpoint and licence review. The COCO car annotations are not parking-occupancy labels.

## Source mapping verified from the provided annotation inspection

- Vehicle JSON categories: `car` (`category_id=1`).
- Parking JSON categories: `empty` (`category_id=0`) and `occupied` (`category_id=1`).
- Vehicle task output class: `car`.
- Occupancy task output classes: `vacant_space` (`0`) and `occupied_space` (`1`).

No training accuracy is claimed by this converter. Metrics are produced only when a real training job is executed and evaluated.
