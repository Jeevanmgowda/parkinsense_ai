ParkSense AI - CNRPark+EXT dataset integration utility

Copy/extract these scripts into:
/home/venom/Desktop/ParkSense_AI_Simulation_Real_Integration

Then run:
  chmod +x scripts/install_cnrpark_ext.sh
  ./scripts/install_cnrpark_ext.sh

Prerequisites:
- ParkSense is installed in .venv.
- The ParkSense server is running at http://127.0.0.1:8000.
- The first administrator account has been created.
- At least 3 GiB free disk space is recommended.
- A trainer/admin username and password are needed during import.

The installer downloads the official CNRPark and CNR-EXT patch ZIPs and the
published split/label lists, converts the labels to ParkSense slot-occupancy
annotations, uploads the data through the authenticated API in safe shards,
and creates camera/day-grouped train/validation/test splits.

This is a parking-space occupancy dataset, not a vehicle bounding-box dataset.
It is suitable for a slot-occupancy classifier, not for training a general
vehicle detector. The dataset is under ODbL 1.0 according to the official site.
The source attribution and license are recorded in ParkSense dataset provenance.

Import progress is recorded at:
  data/datasets/cnrpark_ext/import_state.json

Log:
  data/logs/cnrpark_import.log

If an import is interrupted, rerunning the installer resumes previously
confirmed shards. It stops rather than duplicating a dataset if its local
resume state does not match the server database.
