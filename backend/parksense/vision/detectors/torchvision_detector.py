from __future__ import annotations
from pathlib import Path
import numpy as np
from .base import DetectorAdapter
from ..types import Detection

COCO_VEHICLE_CLASSES={2:'bicycle',3:'car',4:'motorcycle',6:'bus',8:'truck'}
class TorchvisionSSDDetector(DetectorAdapter):
    name='torchvision_ssdlite'; version='torchvision'
    def __init__(self): self.model=None; self.device='cpu'; self.torch=None; self.loaded=False; self.weights_source=None
    def load(self, weights_path: str|None=None, device='cpu'):
        try:
            import torch
            from torchvision.models.detection import ssdlite320_mobilenet_v3_large
            self.torch=torch; self.device=device
            if device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
            self.model=ssdlite320_mobilenet_v3_large(weights=None,weights_backbone=None)
            path=Path(weights_path).expanduser() if weights_path else None
            if path and path.exists():
                obj=torch.load(path,map_location=device,weights_only=False)
                state=obj.get('model_state_dict',obj) if isinstance(obj,dict) else obj
                self.model.load_state_dict(state,strict=True); self.weights_source=str(path)
            else:
                raise FileNotFoundError('No local COCO-compatible SSDLite checkpoint configured. Run scripts/fetch_pretrained.py --backend torchvision after reviewing its licence/size.')
            self.model.to(device).eval(); self.loaded=True
        except Exception as exc:
            self.model=None; self.loaded=False
            raise RuntimeError(f'Torchvision detector unavailable: {exc}') from exc
    def detect(self,frame,frame_index=0,timestamp_s=0.0,confidence=.35):
        if not self.loaded or self.model is None: raise RuntimeError('Detector is not loaded with local weights')
        torch=self.torch
        image=torch.from_numpy(np.ascontiguousarray(frame[:,:,::-1])).permute(2,0,1).float()/255.0
        with torch.inference_mode(): out=self.model([image.to(self.device)])[0]
        result=[]
        for box,label,score in zip(out['boxes'].detach().cpu().numpy(),out['labels'].detach().cpu().numpy(),out['scores'].detach().cpu().numpy()):
            cname=COCO_VEHICLE_CLASSES.get(int(label))
            if cname not in {'car','motorcycle','bus','truck','bicycle'} or float(score)<confidence: continue
            x1,y1,x2,y2=map(float,box)
            x1=max(0,min(frame.shape[1]-1,x1)); x2=max(0,min(frame.shape[1],x2)); y1=max(0,min(frame.shape[0]-1,y1)); y2=max(0,min(frame.shape[0],y2))
            if x2-x1<4 or y2-y1<4: continue
            result.append(Detection(frame_index,timestamp_s,(x1,y1,x2,y2),cname,float(score),model_id='local-torchvision',model_version=self.version))
        return self._nms(result,.6)
    @staticmethod
    def _nms(dets,iou_thr):
        kept=[]
        for d in sorted(dets,key=lambda x:x.confidence,reverse=True):
            x1,y1,x2,y2=d.bbox_xyxy; area=(x2-x1)*(y2-y1); suppress=False
            for k in kept:
                a1,b1,a2,b2=k.bbox_xyxy; iw=max(0,min(x2,a2)-max(x1,a1)); ih=max(0,min(y2,b2)-max(y1,b1)); inter=iw*ih
                union=area+(a2-a1)*(b2-b1)-inter
                if union>0 and inter/union>iou_thr: suppress=True; break
            if not suppress: kept.append(d)
        return kept
