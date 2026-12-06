#!/usr/bin/env python3
"""Verify the trained slot-occupancy model and its grouped evaluation metadata."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import sys

import joblib

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'parksense_ai.db'
DEFAULT_MODEL = ROOT / 'data' / 'models' / 'slot_classifier_dataset_2.joblib'


def main() -> int:
    if not DB.is_file():
        print(f'ERROR: database not found: {DB}')
        return 2
    if not DEFAULT_MODEL.is_file():
        print(f'ERROR: trained classifier not found: {DEFAULT_MODEL}')
        return 2

    artifact = joblib.load(DEFAULT_MODEL)
    model = artifact.get('model') if isinstance(artifact, dict) else None
    if model is None:
        print('ERROR: model bundle does not contain a classifier.')
        return 2
    print('Artifact:', DEFAULT_MODEL.relative_to(ROOT))
    print('Feature version:', artifact.get('feature_version'))
    print('Classes:', list(getattr(model, 'classes_', artifact.get('classes', []))))
    print('Feature count:', getattr(model, 'n_features_in_', 'unknown'))

    with sqlite3.connect(DB) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT public_id,name,task,backend,status,weights_relpath,evaluation_json "
            "FROM model_versions WHERE task='slot_occupancy' ORDER BY id DESC"
        ).fetchall()

    match = None
    for row in rows:
        if row['weights_relpath'] and (ROOT / row['weights_relpath']).resolve() == DEFAULT_MODEL.resolve():
            match = row
            break
    if match is None:
        print('ERROR: no slot_occupancy registry row points to the trained classifier artifact.')
        return 2

    metrics = json.loads(match['evaluation_json'] or '{}')
    grouped = (
        str(metrics.get('split_method', '')).startswith('ParkSense grouped')
        and int(metrics.get('train_samples', 0) or 0) > 0
        and int(metrics.get('test_samples', 0) or 0) > 0
        and int(metrics.get('train_groups', 0) or 0) > 0
        and int(metrics.get('test_groups', 0) or 0) > 0
    )
    print('Registry model:', match['name'])
    print('Registry ID:', match['public_id'])
    print('Registry status:', match['status'])
    print('Grouped held-out evaluation:', 'PASS' if grouped else 'FAIL')
    print('Test accuracy:', metrics.get('accuracy'))
    print('Test samples:', metrics.get('test_samples'))
    print('Train/test groups:', metrics.get('train_groups'), '/', metrics.get('test_groups'))
    if not grouped:
        print('ERROR: this model does not meet the grouped-evaluation activation gate.')
        return 2
    print('READY: the runtime integration can activate this slot-occupancy classifier.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
