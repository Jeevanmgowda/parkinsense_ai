from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

import cv2
import numpy as np

from .occupancy_classifier import OccupancyThresholds, classify_changed_ratio
from .preprocessing import grayscale_blur


class SlotDetector:
    """Reference-image parking occupancy detector for a fixed camera.

    A reference image must depict the calibrated lot with all relevant spaces empty.
    Each ROI is compared against that reference. The result is smoothed over several
    frames before a state is reported as confirmed.
    """

    def __init__(self, calibration: dict[str, Any], settings: dict[str, Any]) -> None:
        self.calibration = calibration
        self.slots = calibration.get("slots", [])
        vision = settings.get("vision", {})
        self.thresholds = OccupancyThresholds(
            pixel_delta_threshold=int(vision.get("pixel_delta_threshold", 28)),
            occupancy_ratio_threshold=float(vision.get("occupancy_ratio_threshold", 0.10)),
        )
        self.consecutive_frames = max(1, int(vision.get("consecutive_frames", 3)))
        self.reference: np.ndarray | None = None
        self._histories: dict[str, deque[str]] = defaultdict(
            lambda: deque(maxlen=self.consecutive_frames)
        )
        self._confirmed: dict[str, str] = {}

    def set_calibration(self, calibration: dict[str, Any]) -> None:
        self.calibration = calibration
        self.slots = calibration.get("slots", [])
        self._histories.clear()
        self._confirmed.clear()

    def set_reference(self, reference: np.ndarray | None) -> None:
        self.reference = reference.copy() if reference is not None else None
        self._histories.clear()
        self._confirmed.clear()

    def _scaled_polygon(self, slot: dict[str, Any], frame: np.ndarray) -> np.ndarray:
        points = np.asarray(slot["polygon"], dtype=np.float32)
        source_width = max(1, int(self.calibration.get("frame_width", frame.shape[1])))
        source_height = max(1, int(self.calibration.get("frame_height", frame.shape[0])))
        sx = frame.shape[1] / source_width
        sy = frame.shape[0] / source_height
        points[:, 0] *= sx
        points[:, 1] *= sy
        return np.round(points).astype(np.int32)

    def process(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if self.reference is None or not self.slots:
            return [
                {"id": slot.get("id", f"S{index + 1}"), "status": "UNKNOWN",
                 "changed_ratio": None, "confidence": 0.0}
                for index, slot in enumerate(self.slots)
            ]

        reference = self.reference
        if reference.shape[:2] != frame.shape[:2]:
            reference = cv2.resize(reference, (frame.shape[1], frame.shape[0]))

        current_gray = grayscale_blur(frame)
        reference_gray = grayscale_blur(reference)
        difference = cv2.absdiff(current_gray, reference_gray)
        # A small morphological opening suppresses isolated sensor noise.
        _, binary = cv2.threshold(
            difference, self.thresholds.pixel_delta_threshold, 255, cv2.THRESH_BINARY
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        results: list[dict[str, Any]] = []
        for index, slot in enumerate(self.slots):
            slot_id = str(slot.get("id", f"S{index + 1}"))
            polygon = self._scaled_polygon(slot, frame)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            area = int(cv2.countNonZero(mask))
            if area < 10:
                results.append({"id": slot_id, "status": "UNKNOWN", "changed_ratio": None,
                                "confidence": 0.0})
                continue
            changed = cv2.countNonZero(cv2.bitwise_and(binary, binary, mask=mask))
            changed_ratio = changed / area
            proposed = classify_changed_ratio(changed_ratio, self.thresholds)
            history = self._histories[slot_id]
            history.append(proposed)
            if len(history) == self.consecutive_frames and all(x == proposed for x in history):
                self._confirmed[slot_id] = proposed
            status = self._confirmed.get(slot_id, "UNKNOWN")
            margin = abs(changed_ratio - self.thresholds.occupancy_ratio_threshold)
            confidence = min(1.0, 0.5 + margin * 2.0)
            results.append({
                "id": slot_id,
                "status": status,
                "changed_ratio": round(float(changed_ratio), 4),
                "confidence": round(float(confidence), 3) if status != "UNKNOWN" else 0.0,
            })
        return results
