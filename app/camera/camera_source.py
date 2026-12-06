from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class CameraSource(ABC):
    """Common interface implemented by camera/video sources."""

    @abstractmethod
    def open(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        raise NotImplementedError

    @abstractmethod
    def release(self) -> None:
        raise NotImplementedError

    def reference_frame(self) -> Optional[np.ndarray]:
        """Return a known-empty reference when the source can provide one."""
        return None
