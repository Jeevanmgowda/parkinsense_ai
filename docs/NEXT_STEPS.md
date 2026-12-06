# MetaPKLot Integration — Next Steps

1. Apply the group-aware training patch.
2. Run the converter in prepare-only mode to validate input paths and generate archives.
3. Inspect `conversion_manifest.json` and the generated `dataset.yaml`.
4. With the ParkSense server running, upload the vehicle and occupancy datasets.
5. Confirm both dataset entries in Dataset Manager.
6. Queue slot-occupancy classifier training only after the group-aware patch is installed.
7. After occupancy training is evaluated on held-out groups, separately select and configure an approved vehicle detector backend/checkpoint for the prepared `metapklot_vehicle_yolo/dataset.yaml`.

The two datasets train different tasks. Do not train the parking-slot classifier with the `car` bounding-box dataset, and do not use slot polygons as vehicle bounding boxes.
