from __future__ import annotations
from pathlib import Path
from .base import DetectorAdapter
from ..types import Detection
class UltralyticsDetector(DetectorAdapter):
    name='ultralytics_yolo'; version='local'
    def __init__(self): self.model=None; self.loaded=False
    def load(self,weights_path=None,device='cpu'):
        try:
            from ultralytics import YOLO
            if not weights_path or not Path(weights_path).is_file(): raise FileNotFoundError('Provide a local .pt checkpoint; weights are not downloaded automatically.')
            self.model=YOLO(str(weights_path)); self.device=device; self.loaded=True
        except Exception as exc: self.loaded=False; raise RuntimeError(f'Ultralytics detector unavailable: {exc}') from exc
    def detect(self,frame,frame_index=0,timestamp_s=0.0,confidence=.35):
        if not self.loaded: raise RuntimeError('Detector not loaded')
        names={'car','motorcycle','bus','truck','bicycle'}; out=[]
        r=self.model.predict(frame,device=self.device,conf=confidence,verbose=False)[0]
        for b in r.boxes:
            cls=int(b.cls.item()); label=str(r.names.get(cls,'')).lower()
            if label not in names: continue
            x1,y1,x2,y2=[float(x) for x in b.xyxy[0].tolist()]
            out.append(Detection(frame_index,timestamp_s,(x1,y1,x2,y2),label,float(b.conf.item()),model_id='local-yolo',model_version=self.version))
        return out
