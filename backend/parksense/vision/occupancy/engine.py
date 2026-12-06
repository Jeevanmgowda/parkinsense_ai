from __future__ import annotations
from dataclasses import dataclass
from shapely.geometry import Polygon, box as sbox, Point
from ..types import Detection, SlotObservation

@dataclass
class State:
    current:str='UNKNOWN'; candidate:str='UNKNOWN'; since:float=0.0; confidence:float|None=None; track_id:str|None=None; reason:str='WARMING_UP'; last_change:float=0.0
class OccupancyEngine:
    def __init__(self,slots:list[dict],params:dict|None=None):
        self.slots=slots; self.p=params or {}; self.states={s['id']:State() for s in slots}; self.footprint=float(self.p.get('footprint_height_ratio',.4)); self.threshold=float(self.p.get('score_threshold',.45)); self.tie=float(self.p.get('tie_margin',.05)); self.t_occ=float(self.p.get('occupy_seconds',3)); self.t_free=float(self.p.get('free_seconds',5))
        self.polys={s['id']:Polygon(s['polygon']) for s in slots}
    def update(self,detections:list[Detection],timestamp_s:float,frame_shape,track_speeds:dict[str,float]|None=None,frame_healthy=True,camera_moved=False):
        h,w=frame_shape[:2]; candidates=[]
        for d in detections:
            x1,y1,x2,y2=d.bbox_xyxy; fy=y2-(y2-y1)*self.footprint
            fp=Polygon([(x1,fy),(x2,fy),(x2,y2),(x1,y2)])
            if not fp.is_valid or fp.area<=0: continue
            scores=[]
            for sid,poly in self.polys.items():
                inter=fp.intersection(poly).area
                ov=inter/max(fp.area,1e-6); cov=inter/max(poly.area,1e-6)
                cen=fp.centroid; inside=1.0 if poly.contains(cen) else 0.0
                score=.5*ov+.3*cov+.2*inside
                if score>=self.threshold:scores.append((score,sid))
            scores.sort(reverse=True)
            if not scores: continue
            if len(scores)>1 and abs(scores[0][0]-scores[1][0])<self.tie:
                candidates.extend([(None,scores[0][1],scores[0][0]),(None,scores[1][1],scores[1][0])]);continue
            candidates.append((d,scores[0][1],scores[0][0]))
        assigned={}
        for d,sid,score in sorted(candidates,key=lambda x:x[2],reverse=True):
            if d is None: assigned[sid]=('UNKNOWN',None,None,'AMBIGUOUS_OVERLAP'); continue
            speed=(track_speeds or {}).get(d.track_id,float('inf'))
            if speed<=float(self.p.get('stationary_px_per_s',12)):
                assigned[sid]=('OCCUPIED',score,d.track_id,'CONFIRMED_VEHICLE')
            else:
                assigned[sid]=('UNKNOWN',score,d.track_id,'MOVING_VEHICLE')
        outputs=[]
        for slot in self.slots:
            sid=slot['id']; poly=self.polys[sid]; st=self.states[sid]
            outside=poly.bounds[0]<0 or poly.bounds[1]<0 or poly.bounds[2]>w or poly.bounds[3]>h
            if not slot.get('active',True): proposed=('UNKNOWN',None,None,'SLOT_INACTIVE')
            elif not frame_healthy: proposed=('UNKNOWN',None,None,'NO_DETECTOR_OUTPUT')
            elif camera_moved: proposed=('UNKNOWN',None,None,'CAMERA_MOVED')
            elif outside: proposed=('UNKNOWN',None,None,'SLOT_OUTSIDE_FRAME')
            else: proposed=assigned.get(sid,('FREE',.5,None,'CONFIRMED_EMPTY'))
            state,conf,tid,reason=proposed
            if state != st.candidate:
                st.candidate=state; st.since=timestamp_s; st.confidence=conf;st.track_id=tid;st.reason=reason
            dwell=timestamp_s-st.since
            required=self.t_occ if state=='OCCUPIED' else self.t_free if state=='FREE' else 0.0
            # UNKNOWN is immediate on loss of trustworthy frame conditions; positive states need dwell.
            if state=='UNKNOWN' or dwell>=required:
                if st.current!=state:
                    st.current=state;st.last_change=timestamp_s
            outputs.append(SlotObservation(sid,st.current,st.confidence,st.track_id,st.reason,timestamp_s))
        return outputs
