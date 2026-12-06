from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from backend.parksense.vision.occupancy.ml_classifier import MLSlotOccupancyEngine


def _bundle(path):
    rng = np.random.default_rng(19)
    X = rng.normal(size=(24, 1892)).astype(np.float32)
    y = np.array(['free', 'occupied'] * 12)
    model = RandomForestClassifier(n_estimators=12, max_depth=8, random_state=19)
    model.fit(X, y)
    joblib.dump({
        'model': model,
        'classes': list(model.classes_),
        'feature_version': 'hsv-hog-v1',
        'data_origin': 'test_fixture',
    }, path)


def test_ml_slot_classifier_loads_and_classifies_calibrated_polygon(tmp_path):
    model_path = tmp_path / 'slot_classifier.joblib'
    _bundle(model_path)
    slots = [{
        'id': 'A1',
        'name': 'A1',
        'active': True,
        'polygon': [[20, 20], [120, 20], [120, 80], [20, 80]],
    }]
    engine = MLSlotOccupancyEngine(
        slots, model_path, probability_threshold=0.5,
        occupy_seconds=0, free_seconds=0,
    )
    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    crop = engine._polygon_crop(frame, slots[0]['polygon'])
    assert crop is not None
    assert crop.ndim == 3

    observations = engine.process(frame, timestamp_s=1.0)
    assert len(observations) == 1
    assert observations[0].slot_id == 'A1'
    assert observations[0].state in {'FREE', 'OCCUPIED', 'UNKNOWN'}
    assert observations[0].reason_code in {'ML_SLOT_CLASSIFIER', 'MODEL_UNCERTAIN'}


def test_ml_slot_classifier_rejects_incompatible_feature_version(tmp_path):
    model_path = tmp_path / 'bad_bundle.joblib'
    _bundle(model_path)
    artifact = joblib.load(model_path)
    artifact['feature_version'] = 'unknown-feature-layout'
    joblib.dump(artifact, model_path)
    with pytest.raises(RuntimeError, match='feature version'):
        MLSlotOccupancyEngine([], model_path)
