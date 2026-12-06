from __future__ import annotations

from dataclasses import dataclass, field
import math
import uuid

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..types import Detection


def iou(a, b) -> float:
    x1=max(float(a[0]),float(b[0])); y1=max(float(a[1]),float(b[1]))
    x2=min(float(a[2]),float(b[2])); y2=min(float(a[3]),float(b[3]))
    inter=max(0.0,x2-x1)*max(0.0,y2-y1)
    aa=max(0.0,float(a[2])-float(a[0]))*max(0.0,float(a[3])-float(a[1]))
    bb=max(0.0,float(b[2])-float(b[0]))*max(0.0,float(b[3])-float(b[1]))
    union=aa+bb-inter
    return inter/union if union>0 else 0.0


@dataclass
class Track:
    id: str
    bbox: tuple[float,float,float,float]
    class_name: str
    last_ts: float
    hits: int = 1
    missed: float = 0.0
    centers: list[tuple[float,float,float]] = field(default_factory=list)
    confidence: float = 0.0
    kalman: cv2.KalmanFilter | None = None
    predicted_bbox: tuple[float,float,float,float] | None = None


class MultiObjectTracker:
    """IoU/Hungarian association with a constant-velocity Kalman prediction per track."""
    def __init__(self, buffer_s=3.0, match_iou=.3, min_hits=2):
        self.buffer_s=float(buffer_s); self.match_iou=float(match_iou); self.min_hits=int(min_hits)
        self.tracks: dict[str,Track]={}

    @staticmethod
    def _new_kalman(bbox, ts):
        x1,y1,x2,y2=bbox; k=cv2.KalmanFilter(4,2)
        k.transitionMatrix=np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]],np.float32)
        k.measurementMatrix=np.array([[1,0,0,0],[0,1,0,0]],np.float32)
        k.processNoiseCov=np.eye(4,dtype=np.float32)*.03
        k.measurementNoiseCov=np.eye(2,dtype=np.float32)*2.0
        k.errorCovPost=np.eye(4,dtype=np.float32)*10
        k.statePost=np.array([[(x1+x2)/2],[(y1+y2)/2],[0],[0]],np.float32)
        return k

    @staticmethod
    def _bbox_from_center(old_bbox, center):
        x1,y1,x2,y2=old_bbox; cx,cy=center
        w=x2-x1; h=y2-y1
        return (float(cx-w/2),float(cy-h/2),float(cx+w/2),float(cy+h/2))

    def _predict(self, track: Track, timestamp_s: float):
        dt=max(1e-3,min(2.0,float(timestamp_s-track.last_ts)))
        k=track.kalman
        if k is None:
            track.predicted_bbox=track.bbox; return track.predicted_bbox
        k.transitionMatrix=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],np.float32)
        pred=k.predict(); track.predicted_bbox=self._bbox_from_center(track.bbox,(float(pred[0,0]),float(pred[1,0])))
        return track.predicted_bbox

    def update(self, detections: list[Detection], timestamp_s: float):
        active=list(self.tracks.values())
        predicted=[self._predict(t,timestamp_s) for t in active]
        matched_d=set(); matched_t=set()
        if detections and active:
            cost=np.full((len(detections),len(active)),1e6,dtype=np.float64)
            for di,d in enumerate(detections):
                for ti,t in enumerate(active):
                    if d.class_name != t.class_name: continue
                    score=iou(d.bbox_xyxy,predicted[ti])
                    if score>=self.match_iou: cost[di,ti]=1.0-score
            rows,cols=linear_sum_assignment(cost)
            for di,ti in zip(rows.tolist(),cols.tolist()):
                if cost[di,ti]>=1e5: continue
                d=detections[di]; t=active[ti]
                x1,y1,x2,y2=d.bbox_xyxy; cx=(x1+x2)/2; cy=(y1+y2)/2
                if t.kalman is not None:
                    t.kalman.correct(np.array([[cx],[cy]],np.float32))
                t.bbox=tuple(float(v) for v in d.bbox_xyxy);t.predicted_bbox=t.bbox
                t.last_ts=float(timestamp_s);t.hits+=1;t.missed=0;t.confidence=float(d.confidence)
                t.centers.append((float(timestamp_s),cx,cy));t.centers=t.centers[-12:]
                d.track_id=t.id;matched_d.add(di);matched_t.add(ti)
        # Create one track for every unmatched detection.
        for di,d in enumerate(detections):
            if di in matched_d: continue
            x1,y1,x2,y2=d.bbox_xyxy;cx=(x1+x2)/2;cy=(y1+y2)/2;tid=str(uuid.uuid4())[:8]
            tr=Track(tid,tuple(float(v) for v in d.bbox_xyxy),d.class_name,float(timestamp_s),1,0,
                     [(float(timestamp_s),cx,cy)],float(d.confidence),self._new_kalman(d.bbox_xyxy,timestamp_s),tuple(d.bbox_xyxy))
            self.tracks[tid]=tr;d.track_id=tid
        # Age tracks not matched in this frame; predicted positions provide temporary occlusion tolerance.
        for ti,t in enumerate(active):
            if ti in matched_t: continue
            t.missed=max(0.0,float(timestamp_s-t.last_ts))
            if t.predicted_bbox is not None: t.bbox=t.predicted_bbox
        for tid,t in list(self.tracks.items()):
            if t.missed>self.buffer_s:self.tracks.pop(tid,None)
        return detections

    def speed(self, track_id: str | None) -> float:
        t=self.tracks.get(track_id or '')
        if not t or len(t.centers)<2:return float('inf')
        a=t.centers[0];b=t.centers[-1];dt=max(1e-6,b[0]-a[0])
        return math.hypot(b[1]-a[1],b[2]-a[2])/dt
