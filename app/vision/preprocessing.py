from __future__ import annotations

import cv2
import numpy as np


def grayscale_blur(image: np.ndarray) -> np.ndarray:
    """Normalize an image before region-level reference differencing."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.GaussianBlur(gray, (5, 5), 0)
