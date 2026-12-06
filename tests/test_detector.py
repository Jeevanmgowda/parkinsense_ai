import numpy as np
import cv2

from app.vision.slot_detector import SlotDetector


def make_detector():
    calibration = {
        "frame_width": 100,
        "frame_height": 100,
        "slots": [{"id": "A1", "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]]}],
    }
    settings = {"vision": {
        "pixel_delta_threshold": 25,
        "occupancy_ratio_threshold": 0.10,
        "consecutive_frames": 3,
    }}
    return SlotDetector(calibration, settings)


def test_no_reference_returns_unknown():
    detector = make_detector()
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    result = detector.process(frame)
    assert result[0]["status"] == "UNKNOWN"


def test_empty_reference_converges_to_free():
    detector = make_detector()
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    detector.set_reference(frame)
    result = None
    for _ in range(3):
        result = detector.process(frame)
    assert result[0]["status"] == "FREE"
    assert result[0]["changed_ratio"] == 0.0


def test_changed_vehicle_region_converges_to_occupied():
    detector = make_detector()
    reference = np.full((100, 100, 3), 100, dtype=np.uint8)
    occupied = reference.copy()
    cv2.rectangle(occupied, (25, 25), (75, 75), (10, 10, 10), -1)
    detector.set_reference(reference)
    result = None
    for _ in range(3):
        result = detector.process(occupied)
    assert result[0]["status"] == "OCCUPIED"
    assert result[0]["changed_ratio"] > 0.10


def test_temporal_smoothing_keeps_previous_state_until_new_state_stable():
    detector = make_detector()
    reference = np.full((100, 100, 3), 100, dtype=np.uint8)
    occupied = reference.copy()
    cv2.rectangle(occupied, (25, 25), (75, 75), (10, 10, 10), -1)
    detector.set_reference(reference)
    for _ in range(3):
        result = detector.process(reference)
    assert result[0]["status"] == "FREE"
    result = detector.process(occupied)
    assert result[0]["status"] == "FREE"
    result = detector.process(occupied)
    assert result[0]["status"] == "FREE"
    result = detector.process(occupied)
    assert result[0]["status"] == "OCCUPIED"
