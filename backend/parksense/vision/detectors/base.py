from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from ..types import Detection
class DetectorAdapter(ABC):
    name='base'; version='0'; capabilities={'detect'}
    @abstractmethod
    def load(self, weights_path: str|None=None, device: str='cpu'): ...
    @abstractmethod
    def detect(self, frame: np.ndarray, frame_index:int=0, timestamp_s:float=0.0, confidence:float=.35) -> list[Detection]: ...
    def health(self): return {'backend':self.name,'loaded':bool(getattr(self,'loaded',False))}
