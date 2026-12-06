from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .camera_source import CameraSource


SLOT_LAYOUT = [
    {"id": "A1", "polygon": [[100, 115], [285, 115], [285, 330], [100, 330]]},
    {"id": "A2", "polygon": [[315, 115], [500, 115], [500, 330], [315, 330]]},
    {"id": "A3", "polygon": [[530, 115], [715, 115], [715, 330], [530, 330]]},
    {"id": "A4", "polygon": [[745, 115], [930, 115], [930, 330], [745, 330]]},
    {"id": "A5", "polygon": [[960, 115], [1145, 115], [1145, 330], [960, 330]]},
    {"id": "B1", "polygon": [[100, 385], [285, 385], [285, 620], [100, 620]]},
    {"id": "B2", "polygon": [[315, 385], [500, 385], [500, 620], [315, 620]]},
    {"id": "B3", "polygon": [[530, 385], [715, 385], [715, 620], [530, 620]]},
    {"id": "B4", "polygon": [[745, 385], [930, 385], [930, 620], [745, 620]]},
    {"id": "B5", "polygon": [[960, 385], [1145, 385], [1145, 620], [960, 620]]}
]


class SyntheticSource(CameraSource):
    """Deterministic parking-lot scene for demos and repeatable tests."""

    WIDTH = 1280
    HEIGHT = 720

    def __init__(self, fps: float = 10.0) -> None:
        self.fps = fps
        self.frame_number = 0
        self.last_frame_time = 0.0
        self._opened = False
        self.layout = SLOT_LAYOUT
        self.patterns = [
            {0, 2, 5, 8},
            {0, 2, 4, 5, 8},
            {2, 4, 5, 7},
            {1, 2, 5, 7, 9},
            {1, 3, 6, 9},
            {0, 3, 6, 8, 9},
        ]

    def open(self) -> bool:
        self._opened = True
        self.frame_number = 0
        self.last_frame_time = 0.0
        return True

    def _background(self) -> np.ndarray:
        frame = np.zeros((self.HEIGHT, self.WIDTH, 3), dtype=np.uint8)
        frame[:] = (48, 53, 57)
        # Subtle asphalt texture keeps the scene visually grounded but stable.
        for y in range(0, self.HEIGHT, 48):
            cv2.line(frame, (0, y), (self.WIDTH, y), (51, 56, 60), 1)
        cv2.rectangle(frame, (35, 40), (1245, 675), (77, 83, 85), 3)
        cv2.putText(frame, "PARKSENSE  /  SYNTHETIC LOT CAMERA", (50, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (225, 230, 232), 2, cv2.LINE_AA)
        for index, slot in enumerate(self.layout):
            points = np.array(slot["polygon"], dtype=np.int32)
            cv2.polylines(frame, [points], True, (190, 196, 198), 3, cv2.LINE_AA)
            x, y = points[0]
            cv2.putText(frame, slot["id"], (x + 8, y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 225, 226), 2, cv2.LINE_AA)
        cv2.putText(frame, "ENTRANCE  ->", (1040, 675), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (190, 200, 200), 2, cv2.LINE_AA)
        return frame

    def render(self, occupied_indices: set[int]) -> np.ndarray:
        frame = self._background()
        car_colors = [
            (76, 112, 153), (68, 83, 117), (115, 118, 120),
            (58, 91, 78), (120, 88, 64), (80, 80, 138),
        ]
        for index in sorted(occupied_indices):
            if index >= len(self.layout):
                continue
            poly = np.array(self.layout[index]["polygon"], dtype=np.int32)
            x, y, w, h = cv2.boundingRect(poly)
            inset_x = max(18, int(w * 0.19))
            inset_y = max(22, int(h * 0.13))
            left, right = x + inset_x, x + w - inset_x
            top, bottom = y + inset_y, y + h - inset_y
            color = car_colors[index % len(car_colors)]
            # Body, roof and windows are intentionally stable for reference differencing.
            cv2.rectangle(frame, (left, top), (right, bottom), color, -1, cv2.LINE_AA)
            cv2.rectangle(frame, (left + 8, top + 18), (right - 8, bottom - 18),
                          tuple(max(0, c - 18) for c in color), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (left + 13, top + 28), (right - 13, top + 70),
                          (115, 145, 158), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (left + 13, bottom - 70), (right - 13, bottom - 28),
                          (105, 133, 145), -1, cv2.LINE_AA)
            cv2.rectangle(frame, (left - 3, top + 28), (left + 5, top + 65), (25, 27, 29), -1)
            cv2.rectangle(frame, (right - 5, bottom - 65), (right + 3, bottom - 28), (25, 27, 29), -1)
        return frame

    def current_occupancy(self) -> set[int]:
        # Change the scenario every 12 seconds at 10 frames/second.
        scenario = (self.frame_number // 120) % len(self.patterns)
        return self.patterns[scenario]

    def reference_frame(self) -> np.ndarray:
        return self.render(set())

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if not self._opened:
            return False, None
        target_interval = 1.0 / self.fps
        now = time.monotonic()
        wait = target_interval - (now - self.last_frame_time)
        if wait > 0:
            time.sleep(wait)
        self.last_frame_time = time.monotonic()
        self.frame_number += 1
        return True, self.render(self.current_occupancy())

    def release(self) -> None:
        self._opened = False
