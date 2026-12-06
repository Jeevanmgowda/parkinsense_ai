# Models, datasets and licensing notes

## Detector adapters

### Torchvision SSDLite MobileNetV3 Large

Implemented adapter: `backend/parksense/vision/detectors/torchvision_detector.py`. The adapter loads only a user-local checkpoint and does not silently download weights. COCO class IDs are mapped to bicycle, car, motorcycle, bus and truck. This is the default backend in this delivery because the supplied research flags AGPL licensing for Ultralytics and the owner has not indicated that the entire project must be AGPL.

`torchvision` detection code is BSD-3-Clause. The exact pretrained checkpoint terms and the dataset/weight provenance must be verified separately before redistribution or commercial use. The code's license does not automatically settle weights' terms.

Optional explicit fetch:

```bash
.venv/bin/python scripts/fetch_pretrained.py --backend torchvision
```

The downloader is opt-in, prints the source and licence caveat, and registers the checkpoint as a candidate. Do not mark it validated until evaluated on a relevant held-out set.

### Ultralytics YOLO adapter and trainer

Implemented as an optional adapter in `backend/parksense/vision/detectors/ultralytics_detector.py`; training uses the optional package only when installed. The supplied research document states that Ultralytics code, models and trained/fine-tuned models are AGPL-3.0 by default and describes an Enterprise licensing path. Review the current official licence at use time. Do not assume changing the training dataset removes the model/library licence obligation.

### Model interface

Detector implementations return the shared `Detection` structure with frame index, timestamp, pixel-space XYXY box, class, confidence, track ID (initially unset), model ID and model version. Unknown classes are excluded. A confidence value is a detector score, not a calibrated probability.

## Dataset candidates from the supplied research

| Dataset | Task fit | Supplied research notes | Usage caution |
|---|---|---|---|
| PKLot | Parking-space occupied/vacant classification and slot geometry | 12,417 1280×720 images; XML per image with slot polygons and occupied/vacant labels; research cites CC BY 4.0 and asks for paper citation. | This is not a vehicle bounding-box dataset. It can support slot-crop classification or slot polygon/label evaluation. Use the official source and recheck terms at acquisition. |
| CNRPark-EXT | Parking-space patches | Research cites about 144,965 labelled 150×150 parking-space patches across 9 cameras / 164 spaces. | Official license was not verified in the supplied document. Do not use beyond permitted local evaluation until the owner terms are confirmed. |
| COCO vehicle classes | General vehicle object detection | General dataset classes include car, motorcycle, bus, truck and bicycle. | Source dataset and checkpoint provenance/license must be checked. It is not parking-slot occupancy ground truth. |
| MetaPKLot candidate | Potential combined slot/segmentation data | Supplied research reports a third-party dataset card with a large harmonized dataset and COCO-style segmentation. | Size and license were not confirmed. Treat as optional; inspect the actual publisher and license before downloading. |

No large dataset is included in this project ZIP. Do not automatically download datasets. Record source URL, exact license text, acquisition time, checksum and notes when importing data.

## Label conventions

- Vehicle detector: COCO-like classes `car`, `motorcycle`, `bus`, `truck`, optional `bicycle`; YOLO box labels are class index plus normalized center x/y and width/height.
- Slot classifier: class labels `occupied_space`/`occupied` and `vacant_space`/`free`. These are not vehicle classes.
- Synthetic toy slot classifier: labels generated synthetic crops and must remain labelled `synthetic_fixture`.

## Model evaluation expectations

Use an independent held-out test set. Group video-derived frames by source video/capture day before splitting to prevent adjacent-frame leakage. Report per-class precision/recall, F1, mAP at defined IoU thresholds, confusion matrix, inference latency and throughput. Keep training, validation and test provenance. A model is a candidate until evidence-based evaluation and human review.
