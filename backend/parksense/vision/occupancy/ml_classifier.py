from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import numpy as np

from ..types import SlotObservation


@dataclass
class _SlotState:
    current: str = 'UNKNOWN'
    candidate: str = 'UNKNOWN'
    since: float = 0.0
    confidence: float | None = None
    reason: str = 'WARMING_UP'


class MLSlotOccupancyEngine:
    """Per-slot Random Forest inference using the exact HSV+HOG training features.

    Input crops reproduce the MetaPKLot integration crop convention: padded slot
    bounding box, polygon mask, and median fill outside the polygon.
    """

    FEATURE_VERSION = 'hsv-hog-v1'

    def __init__(
        self,
        slots: list[dict],
        model_path: str | Path,
        probability_threshold: float = 0.65,
        occupy_seconds: float = 3.0,
        free_seconds: float = 5.0,
    ):
        model_path = Path(model_path).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f'Occupancy classifier artifact not found: {model_path}')

        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict):
            raise RuntimeError('Unsupported occupancy model artifact: expected a model bundle.')
        if artifact.get('feature_version') != self.FEATURE_VERSION:
            raise RuntimeError(
                f"Unsupported occupancy feature version: {artifact.get('feature_version')!r}; "
                f'expected {self.FEATURE_VERSION!r}.'
            )
        model = artifact.get('model')
        if model is None or not hasattr(model, 'predict_proba'):
            raise RuntimeError('Occupancy model must expose predict_proba().')
        if int(getattr(model, 'n_features_in_', 0)) != 1892:
            raise RuntimeError(
                f"Occupancy model feature count is {getattr(model, 'n_features_in_', None)!r}; expected 1892."
            )
        classes = [str(x) for x in getattr(model, 'classes_', artifact.get('classes', []))]
        if not {'free', 'occupied'}.issubset(set(classes)):
            raise RuntimeError(f'Occupancy model classes are incompatible: {classes!r}')

        self.slots = slots
        self.model = model
        self.classes = classes
        self.threshold = float(np.clip(probability_threshold, 0.50, 0.99))
        self.occupy_seconds = max(0.0, float(occupy_seconds))
        self.free_seconds = max(0.0, float(free_seconds))
        self.states = {str(slot['id']): _SlotState() for slot in slots}

        # Import the same implementation used by training, avoiding feature drift.
        from ...training.service import _features
        self._features = _features

    @staticmethod
    def _polygon_crop(frame: np.ndarray, polygon: list) -> np.ndarray | None:
        """Build the padded, polygon-masked crop used during MetaPKLot training."""
        if frame is None or frame.ndim != 3 or len(polygon) < 3:
            return None
        h, w = frame.shape[:2]
        pts_float = np.asarray(polygon, dtype=np.float32)
        if pts_float.ndim != 2 or pts_float.shape[1] != 2 or not np.isfinite(pts_float).all():
            return None

        min_x, min_y = pts_float.min(axis=0)
        max_x, max_y = pts_float.max(axis=0)
        bw, bh = float(max_x - min_x), float(max_y - min_y)
        if bw <= 3 or bh <= 3:
            return None
        # A calibrated polygon outside its source frame is not trustworthy.
        if min_x < 0 or min_y < 0 or max_x >= w or max_y >= h:
            return None

        pad = max(2, int(round(max(bw, bh) * 0.035)))
        x0 = max(0, int(np.floor(min_x)) - pad)
        y0 = max(0, int(np.floor(min_y)) - pad)
        x1 = min(w, int(np.ceil(max_x)) + pad)
        y1 = min(h, int(np.ceil(max_y)) + pad)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None

        crop = frame[y0:y1, x0:x1].copy()
        points = np.round(pts_float - np.asarray([x0, y0], dtype=np.float32)).astype(np.int32)
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        inside = crop[mask > 0]
        if len(inside) <= 20:
            return None
        fill = np.median(inside, axis=0).astype(np.uint8)
        crop[mask == 0] = fill
        return crop

    def _predict(self, crop: np.ndarray) -> tuple[str, float | None, str]:
        features = self._features(crop).reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0]
        p = {label: float(probabilities[i]) for i, label in enumerate(self.classes)}
        p_free = p.get('free', 0.0)
        p_occupied = p.get('occupied', 0.0)
        confidence = max(p_free, p_occupied)

        if p_occupied >= self.threshold and p_occupied > p_free:
            return 'OCCUPIED', confidence, 'ML_SLOT_CLASSIFIER'
        if p_free >= self.threshold and p_free > p_occupied:
            return 'FREE', confidence, 'ML_SLOT_CLASSIFIER'
        return 'UNKNOWN', confidence, 'MODEL_UNCERTAIN'

    def process(self, frame: np.ndarray, timestamp_s: float) -> list[SlotObservation]:
        h, w = frame.shape[:2]
        outputs: list[SlotObservation] = []
        for slot in self.slots:
            sid = str(slot['id'])
            state = self.states[sid]
            crop = self._polygon_crop(frame, slot.get('polygon') or []) if slot.get('active', True) else None

            if not slot.get('active', True):
                proposed, confidence, reason = 'UNKNOWN', None, 'SLOT_INACTIVE'
            elif crop is None:
                proposed, confidence, reason = 'UNKNOWN', None, 'SLOT_OUTSIDE_FRAME_OR_INVALID_POLYGON'
            else:
                proposed, confidence, reason = self._predict(crop)

            if proposed != state.candidate:
                state.candidate = proposed
                state.since = float(timestamp_s)
            state.confidence = confidence
            state.reason = reason

            dwell_required = self.occupy_seconds if proposed == 'OCCUPIED' else self.free_seconds
            if proposed == 'UNKNOWN':
                # Unknown is immediate; never preserve a stale FREE/OCCUPIED state
                # when the model cannot provide a confident classification.
                state.current = 'UNKNOWN'
            elif float(timestamp_s) - state.since >= dwell_required:
                state.current = proposed

            outputs.append(
                SlotObservation(
                    slot_id=sid,
                    state=state.current,
                    confidence=state.confidence,
                    track_id=None,
                    reason_code=state.reason,
                    timestamp_s=float(timestamp_s),
                )
            )
        return outputs
