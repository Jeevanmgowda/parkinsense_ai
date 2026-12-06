from __future__ import annotations

from typing import Any

import cv2
import numpy as np


COLORS = {
    "FREE": (65, 205, 125),
    "OCCUPIED": (70, 75, 235),
    "UNKNOWN": (30, 190, 230),
}


def annotate_frame(frame: np.ndarray, calibration: dict[str, Any], slots: list[dict[str, Any]]) -> np.ndarray:
    output = frame.copy()
    by_id = {item["id"]: item for item in slots}
    source_width = max(1, int(calibration.get("frame_width", frame.shape[1])))
    source_height = max(1, int(calibration.get("frame_height", frame.shape[0])))
    for index, slot in enumerate(calibration.get("slots", [])):
        slot_id = str(slot.get("id", f"S{index + 1}"))
        points = np.asarray(slot.get("polygon", []), dtype=np.float32)
        if len(points) < 3:
            continue
        points[:, 0] *= frame.shape[1] / source_width
        points[:, 1] *= frame.shape[0] / source_height
        polygon = np.round(points).astype(np.int32)
        status = by_id.get(slot_id, {}).get("status", "UNKNOWN")
        color = COLORS.get(status, COLORS["UNKNOWN"])
        overlay = output.copy()
        cv2.fillPoly(overlay, [polygon], color)
        output = cv2.addWeighted(overlay, 0.14, output, 0.86, 0)
        cv2.polylines(output, [polygon], True, color, 3, cv2.LINE_AA)
        x, y = polygon[0]
        label = f"{slot_id}  {status}"
        cv2.putText(output, label, (int(x) + 5, max(22, int(y) + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    free_count = sum(item.get("status") == "FREE" for item in slots)
    occupied_count = sum(item.get("status") == "OCCUPIED" for item in slots)
    unknown_count = sum(item.get("status") == "UNKNOWN" for item in slots)
    cv2.rectangle(output, (24, 90), (400, 150), (18, 24, 31), -1)
    cv2.putText(output, f"FREE {free_count}   OCCUPIED {occupied_count}   UNKNOWN {unknown_count}",
                (38, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (245, 248, 250), 2, cv2.LINE_AA)
    return output
