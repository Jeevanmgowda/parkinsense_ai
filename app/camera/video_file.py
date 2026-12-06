from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera_source import CameraSource


class VideoFileSource(CameraSource):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.capture: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            self.release()
            return False
        return True

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        if self.capture is None:
            return False, None
        ok, frame = self.capture.read()
        if not ok:
            # Loop prerecorded clips for unattended demonstrations.
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
        return (ok and frame is not None), frame if ok else None

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
