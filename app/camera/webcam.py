from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .camera_source import CameraSource


class WebcamSource(CameraSource):
    def __init__(self, device_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.device_index = int(device_index)
        self.width = width
        self.height = height
        self.capture: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self.capture = cv2.VideoCapture(self.device_index)
        if not self.capture.isOpened():
            self.release()
            return False
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self.capture is None:
            return False, None
        ok, frame = self.capture.read()
        return (ok and frame is not None), frame if ok else None

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
