from __future__ import annotations
from datetime import datetime, timedelta, timezone
import math
import numpy as np
from sqlalchemy import select
from ..db.models import OccupancyEvent, Forecast

def forecast_gate(events:list[OccupancyEvent],min_days=7,normal_days=28,coverage_min=.8,now=None):
    now=now or datetime.now(timezone.utc)
    real=[e for e in events if e.data_origin in {'live_camera','uploaded_video'}]
    if not real:return {'status':'insufficient_data','message':'No real parking history is available. At least 7 days are required.','days':0,'coverage':0.0}
    ts=[]
    for e in real:
        t=e.timestamp
        if t.tzinfo is None:t=t.replace(tzinfo=timezone.utc)
        ts.append(t)
    start=min(ts);days=max(0.0,(now-start).total_seconds()/86400)
    hours=max(1,int((now-start).total_seconds()/3600));coverage=min(1.0,len(ts)/max(hours,1))
    if days<min_days:return {'status':'insufficient_data','message':'Cannot forecast reliably yet: less than the configured minimum of 7 days of real observations.','days':round(days,2),'coverage':round(coverage,3)}
    return {'status':'low_confidence' if days<normal_days or coverage<coverage_min else 'ready','days':round(days,2),'coverage':round(coverage,3)}

def make_forecast(events:list[OccupancyEvent],total_slots:int,min_days=7,normal_days=28,coverage_min=.8,demo=False):
    gate=forecast_gate(events,min_days,normal_days,coverage_min)
    if gate['status']=='insufficient_data' and not demo:return {**gate,'forecast':[],'kind':'forecast','data_origin':'live_camera'}
    if demo:
        hourly=[{'horizon_min':m,'expected_occupied':None,'expected_free':None,'kind':'forecast','data_origin':'simulation','label':'SIMULATED — based on demonstration scenario'} for m in (15,30,60)]
        return {'status':'simulated','forecast':hourly,'gate':gate,'kind':'forecast','data_origin':'simulation'}
    # Event history is sparse by nature. Use most recent transitions as observations only;
    # do not manufacture a trained regression model. Seasonal-naive requires bucketed data; until enough buckets exist return a transparent baseline.
    real=sorted([e for e in events if e.data_origin in {'live_camera','uploaded_video'}],key=lambda x:x.timestamp)
    last_state={}
    for e in real:last_state[e.slot_id]=e.new_state
    occupied=sum(1 for s in last_state.values() if s=='OCCUPIED');free=max(0,total_slots-occupied)
    return {**gate,'status':gate['status'],'kind':'forecast','data_origin':'live_camera','baseline':'last-confirmed-occupancy','model':'seasonal_naive_placeholder_until_hourly_history','forecast':[{'horizon_min':m,'expected_occupied':occupied,'expected_free':free,'kind':'forecast','data_origin':'live_camera'} for m in (15,30,60)],'warning':'Insufficient time-bucket density for a validated gradient-boosting model; serving a persistence baseline, not a trained forecast model.'}
