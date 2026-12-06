from __future__ import annotations
import json, random, math
from datetime import datetime, timezone
from pathlib import Path
import cv2, numpy as np
from sqlalchemy import select
from ..core.config import data_root
from ..db.models import ParkingSlot,ParkingZone,ParkingLot,OccupancyEvent,SimulationRun

def run_simulation(db,lot:ParkingLot,seed=42,duration_min=30,arrival_rate=.12):
    rng=random.Random(seed);slots=[s for z in lot.zones for s in z.slots if s.active]
    if not slots:raise ValueError('Create at least one active parking slot before running simulation')
    occupied=set();events=[];ticks=max(1,int(duration_min*2))
    state={s.id:'FREE' for s in slots}
    for t in range(ticks):
        if rng.random()<arrival_rate and len(occupied)<len(slots):
            s=rng.choice([x for x in slots if x.id not in occupied]);occupied.add(s.id);state[s.id]='OCCUPIED';events.append((s,'FREE','OCCUPIED',t*30))
        if occupied and rng.random()<arrival_rate*.8:
            sid=rng.choice(list(occupied));occupied.remove(sid);s=next(x for x in slots if x.id==sid);state[sid]='FREE';events.append((s,'OCCUPIED','FREE',t*30))
    for s,old,new,offset in events:
        s.state=new;s.reason_code='SIMULATION';s.confidence=1.0
        db.add(OccupancyEvent(lot_id=lot.id,slot_id=s.id,old_state=old,new_state=new,data_origin='simulation'))
    result={'ticks':ticks,'events':len(events),'total_slots':len(slots),'occupied_final':len(occupied),'free_final':len(slots)-len(occupied),'seed':seed,'data_origin':'simulation'}
    row=SimulationRun(seed=seed,scenario_json=json.dumps({'duration_min':duration_min,'arrival_rate':arrival_rate,'lot_id':lot.public_id}),result_json=json.dumps(result));db.add(row);db.commit();db.refresh(row)
    video=render_simulation_video(slots,state,row.public_id)
    result['video_file']=video.name;return row,result

def render_simulation_video(slots,state,run_id):
    path=data_root()/'sim'/f'{run_id}.mp4';path.parent.mkdir(parents=True,exist_ok=True)
    W,H=1280,720;writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),8,(W,H))
    if not writer.isOpened():raise RuntimeError('Could not create synthetic simulation MP4 (FFmpeg codec unavailable)')
    polys=[json.loads(s.polygon_json) for s in slots]
    for frame in range(32):
        img=np.full((H,W,3),(36,42,48),np.uint8)
        cv2.putText(img,'PARKSENSE AI — SIMULATED PARKING LOT',(32,42),cv2.FONT_HERSHEY_SIMPLEX,.8,(230,240,245),2)
        for s,poly in zip(slots,polys):
            pts=np.array(poly,dtype=np.int32);is_occ=(state.get(s.id)=='OCCUPIED' and (frame//8)%2==0);color=(40,55,210) if is_occ else (50,175,80)
            cv2.polylines(img,[pts],True,color,3);x,y=pts[0];cv2.putText(img,s.name,(int(x+5),int(y+24)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            if is_occ:
                x1,y1=pts.min(axis=0);x2,y2=pts.max(axis=0);cx=int((x1+x2)/2);cy=int((y1+y2)/2)
                cv2.rectangle(img,(cx-28,cy-48),(cx+28,cy+48),(90,120,190),-1);cv2.circle(img,(cx,cy-35),10,(45,45,45),-1)
        cv2.putText(img,'SYNTHETIC DATA — NOT REAL DETECTION',(32,H-24),cv2.FONT_HERSHEY_SIMPLEX,.65,(180,80,220),2);writer.write(img)
    writer.release();return path
