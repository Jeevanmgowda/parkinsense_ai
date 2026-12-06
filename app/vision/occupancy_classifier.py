from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OccupancyThresholds:
    pixel_delta_threshold: int = 28
    occupancy_ratio_threshold: float = 0.10


def classify_changed_ratio(changed_ratio: float, thresholds: OccupancyThresholds) -> str:
    if changed_ratio >= thresholds.occupancy_ratio_threshold:
        return "OCCUPIED"
    return "FREE"
