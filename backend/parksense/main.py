from __future__ import annotations
import hashlib, json, os, secrets, shutil, time, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, Request, Depends, UploadFile, File, HTTPException, Header, Body, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func, desc
from sqlalchemy.orm import Session

from .core.config import project_root, data_root, ensure_data_dirs, load_config, defaults
from .core.hardware import probe_hardware, resolve_device
from .core.logging import configure_logging
from .db.models import (Base, User, Session as LoginSession, AuditLog, ParkingLot, ParkingZone, ParkingSlot,
    CalibrationVersion, VideoFile, ImageFile, Job, OccupancyEvent, Dataset, DatasetImage, Annotation,
    TrainingRun, ModelVersion, Evaluation, Forecast, AudioEvent, SimulationRun, Setting, now_utc)
from .db.session import make_engine, make_session_factory, initialize
from .auth.security import hash_password, verify_password, token_hash, create_session, current_session, audit
from .ingest.service import save_upload
from .jobs.processor import process_video_job
from .vision.detectors import build_detector
from .datasets.service import create_dataset, import_image_folder, split_dataset, import_dataset_archive
from .annotation.service import save_annotations, export_yolo
from .training.service import train_slot_classifier
from .evaluation.service import detection_metrics, evaluate_detector_on_dataset
from .forecasting.service import make_forecast
from .audio.tts import discover_tts
from .audio.queue import AnnouncementQueue
from .analytics.emissions import estimate_emissions
from .simulation.service import run_simulation
from .simulation.live import LiveSimulationController
from .live_camera import LiveCameraController

ROLE_LEVEL={'viewer':0,'operator':1,'trainer':2,'admin':3}
PUBLIC_AUTH_PATHS={'/api/v1/auth/setup-status','/api/v1/auth/setup','/api/v1/auth/login','/api/v1/system/health','/api/v1/system/blocked-features'}


def _json(obj): return json.loads(obj) if obj else {}
def _dt(dt): return dt.isoformat().replace('+00:00','Z') if dt else None

def _user_payload(user):return {'id':user.public_id,'username':user.username,'role':user.role,'active':user.active}

def _record_job(db,kind,params,origin='uploaded_video'):
    row=Job(type=kind,status='queued',progress=0,params_json=json.dumps(params),data_origin=origin)
    db.add(row);db.commit();db.refresh(row);return row

def _job_payload(j):return {'id':j.public_id,'type':j.type,'status':j.status,'progress':j.progress,'params':_json(j.params_json),'result':_json(j.result_json),'error':j.error,'data_origin':j.data_origin,'created_at':_dt(j.created_at),'started_at':_dt(j.started_at),'finished_at':_dt(j.finished_at)}

def _lot_payload(lot):
    return {'id':lot.public_id,'name':lot.name,'location':lot.location,'zones':[{'id':z.public_id,'name':z.name,'slots':[{'id':s.public_id,'name':s.name,'polygon':_json(s.polygon_json),'active':s.active,'state':s.state,'confidence':s.confidence,'reason_code':s.reason_code} for s in z.slots]} for z in lot.zones]}

def _slot_counts(lot):
    slots=[s for z in lot.zones for s in z.slots if s.active]
    return {'total':len(slots),'free':sum(s.state=='FREE' for s in slots),'occupied':sum(s.state=='OCCUPIED' for s in slots),'unknown':sum(s.state=='UNKNOWN' for s in slots)}

def _get_lot(db,public_id=None):
    return db.scalar(select(ParkingLot).where(ParkingLot.public_id==public_id)) if public_id else db.scalar(select(ParkingLot).order_by(ParkingLot.id))

def create_app(root_dir: Path|str|None=None, start_demo: bool=False):
    root=Path(root_dir or project_root()).resolve()
    os.environ['PARKSENSE_ROOT']=str(root)
    ensure_data_dirs()
    (root/'data').mkdir(parents=True,exist_ok=True)
    engine=make_engine(root/'data'/'parksense_ai.db');initialize(engine);SessionFactory=make_session_factory(engine)
    logger=configure_logging(root/'data'/'logs')
    cfg=load_config()
    app=FastAPI(title='ParkSense AI',version='2.0.0',description='Hardware-free parking intelligence, AI/ML model lifecycle, predictive analytics and offline audio.')
    app.state.root=root;app.state.engine=engine;app.state.SessionFactory=SessionFactory;app.state.config=cfg;app.state.logger=logger
    login_failures: dict[str,list[float]] = {}
    app.state.announcement_queue=AnnouncementQueue(cfg['audio']['min_interval_s'])
    app.state.live_simulation=LiveSimulationController(SessionFactory, root)
    app.state.live_camera=LiveCameraController(SessionFactory, root)
    static_dir=root/'frontend'
    if static_dir.exists(): app.mount('/assets',StaticFiles(directory=static_dir/'public',check_dir=False),name='assets')

    # Idempotent first-lot seed; original JSON calibration is preserved as version 1.
    with SessionFactory() as db:
        lot=db.scalar(select(ParkingLot).limit(1))
        if not lot:
            lot=ParkingLot(name='Main Lot',location='Local demonstration environment');db.add(lot);db.flush()
            slots_cfg={}
            try:slots_cfg=json.loads((root/'config'/'parking_slots.json').read_text())
            except Exception:pass
            raw_slots=slots_cfg.get('slots',[]) if isinstance(slots_cfg,dict) else []
            groups={}
            for item in raw_slots:
                sid=str(item.get('id','SLOT'));prefix=sid[:1] or 'A';groups.setdefault(prefix,[]).append(item)
            if not groups: groups={'A':[{'id':f'A{i+1}','polygon':[[20+i*100,20],[110+i*100,20],[110+i*100,140],[20+i*100,140]]} for i in range(5)]}
            all_cal=[]
            for gname,items in groups.items():
                z=ParkingZone(lot_id=lot.id,name=f'Zone {gname}');db.add(z);db.flush()
                for item in items:
                    s=ParkingSlot(zone_id=z.id,name=str(item.get('id','SLOT')),polygon_json=json.dumps(item.get('polygon',[])),state='UNKNOWN',reason_code='WARMING_UP');db.add(s)
                    all_cal.append({'id':s.public_id,'name':s.name,'polygon':item.get('polygon',[]),'active':True})
            db.flush();db.add(CalibrationVersion(lot_id=lot.id,version=1,calibration_json=json.dumps({'frame_width':slots_cfg.get('frame_width',1280),'frame_height':slots_cfg.get('frame_height',720),'slots':all_cal})))
            db.commit()
        # Seed settings without overriding saved values.
        for key,value in cfg.items():
            if db.get(Setting,key) is None:db.add(Setting(key=key,value_json=json.dumps(value)))
        db.commit()
        # Database settings are authoritative across process restarts; defaults only seed missing keys.
        for stored in db.scalars(select(Setting)):
            cfg[stored.key]=_json(stored.value_json)

    def get_db():
        db=SessionFactory()
        try:yield db
        finally:db.close()

    def auth_user(request:Request,db:Session=Depends(get_db)):
        raw=request.cookies.get('ps_session');result=current_session(db,raw)
        if not result:raise HTTPException(401,detail={'code':'UNAUTHENTICATED','message':'Login required'})
        user,sess=result
        request.state.user=user;request.state.session=sess
        return user

    def role(minimum='viewer'):
        def dep(user:User=Depends(auth_user)):
            if ROLE_LEVEL.get(user.role,-1)<ROLE_LEVEL[minimum]:raise HTTPException(403,detail={'code':'FORBIDDEN','message':f'{minimum} role required'})
            return user
        return dep

    def check_csrf(request:Request, db:Session, raw_token:str|None):
        if not raw_token:raise HTTPException(403,detail={'code':'CSRF_REQUIRED','message':'Missing X-CSRF-Token'})
        raw=request.cookies.get('ps_session');sess=db.get(LoginSession,token_hash(raw)) if raw else None
        if not sess or not secrets.compare_digest(sess.csrf_hash,token_hash(raw_token)):
            raise HTTPException(403,detail={'code':'CSRF_INVALID','message':'Invalid CSRF token'})

    def audit_event(db,user,action,entity='',details=None):
        audit(db,user,action,entity,details)

    @app.get('/',response_class=HTMLResponse,include_in_schema=False)
    async def index():
        p=static_dir/'index.html'
        return HTMLResponse(p.read_text() if p.exists() else '<h1>ParkSense AI frontend missing</h1>')

    @app.get('/login',include_in_schema=False)
    async def login_page():return await index()
    @app.get('/display',include_in_schema=False)
    async def display_page():return await index()
    @app.get('/calibration',include_in_schema=False)
    async def calibration_page():return await index()

    # Authentication: first admin is created explicitly from loopback only; no default credentials.
    def check_login_rate(request: Request):
        key=(request.client.host if request.client else 'unknown')
        now=time.time(); window=[t for t in login_failures.get(key,[]) if now-t<900]
        if len(window)>=8: raise HTTPException(429,'Too many login attempts. Try again in 15 minutes.')
        login_failures[key]=window
        return key

    @app.get('/api/v1/auth/setup-status')
    def setup_status(db:Session=Depends(get_db)):
        return {'needs_admin':db.scalar(select(func.count(User.id)))==0}

    @app.post('/api/v1/auth/setup')
    def setup(payload:dict=Body(...),request:Request=None,db:Session=Depends(get_db)):
        peer=request.client.host if request and request.client else None
        if peer not in {'127.0.0.1','::1','localhost','testclient'}:raise HTTPException(403,'Initial administrator setup is restricted to a loopback connection. Use scripts/create_admin.py for local console setup.')
        if db.scalar(select(func.count(User.id)))>0:raise HTTPException(409,'Administrator already exists')
        username=str(payload.get('username','')).strip().lower();password=str(payload.get('password',''))
        if len(username)<3 or len(username)>80:raise HTTPException(422,'Username must be 3–80 characters')
        if len(password)<10 or password.lower()==username:raise HTTPException(422,'Password must be at least 10 characters and must not equal username')
        user=User(username=username,password_hash=hash_password(password),role='admin');db.add(user);db.commit();db.refresh(user)
        raw,csrf,sess=create_session(db,user);db.commit();audit_event(db,user,'admin.setup','user',{'username':username});db.commit()
        response=JSONResponse({'user':_user_payload(user),'csrf_token':csrf});response.set_cookie('ps_session',raw,httponly=True,samesite='lax',secure=(request.headers.get('x-forwarded-proto')=='https'),max_age=12*3600,path='/');return response

    @app.post('/api/v1/auth/login')
    def login(payload:dict=Body(...),request:Request=None,db:Session=Depends(get_db)):
        rate_key=check_login_rate(request)
        username=str(payload.get('username','')).strip().lower();password=str(payload.get('password',''))
        # Generic failure prevents user enumeration.
        user=db.scalar(select(User).where(User.username==username))
        if not user or not user.active or not verify_password(user.password_hash,password):
            login_failures.setdefault(rate_key,[]).append(time.time());raise HTTPException(401,'Invalid username or password')
        login_failures.pop(rate_key,None)
        raw,csrf,sess=create_session(db,user);user.last_login=now_utc();audit_event(db,user,'auth.login','session',{});db.commit()
        response=JSONResponse({'user':_user_payload(user),'csrf_token':csrf});response.set_cookie('ps_session',raw,httponly=True,samesite='lax',secure=(request.headers.get('x-forwarded-proto')=='https'),max_age=12*3600,path='/');return response

    @app.get('/api/v1/auth/csrf')
    def csrf(user:User=Depends(auth_user),request:Request=None,db:Session=Depends(get_db)):
        sess=request.state.session;value=secrets.token_urlsafe(32);sess.csrf_hash=token_hash(value);db.commit();return {'csrf_token':value}

    @app.get('/api/v1/auth/me')
    def me(user:User=Depends(auth_user)):return {'user':_user_payload(user)}

    @app.post('/api/v1/auth/logout')
    def logout(request:Request,user:User=Depends(auth_user),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);sess=request.state.session;db.delete(sess);audit_event(db,user,'auth.logout','session',{});db.commit();r=JSONResponse({'logged_out':True});r.delete_cookie('ps_session',path='/');return r

    # Public system diagnostics.
    @app.get('/api/v1/system/health')
    def health():return {'status':'ok','application':'ParkSense AI','version':'2.0.0','timestamp':_dt(now_utc())}
    @app.get('/api/v1/system/blocked-features')
    def blocked():
        p=root/'docs'/'BLOCKED_FEATURES.md';return {'items':p.read_text() if p.exists() else 'See docs/BLOCKED_FEATURES.md'}
    @app.get('/api/v1/system/hardware')
    def hardware(user:User=Depends(auth_user)):return probe_hardware()
    @app.get('/api/v1/system/licenses')
    def licenses(user:User=Depends(auth_user)):
        return {'items':[{'component':'ParkSense application','license':'MIT (project default)','status':'project-owned source'},{'component':'torchvision detection code','license':'BSD-3-Clause','status':'verify installed package and pretrained weight terms before redistribution'},{'component':'Ultralytics adapter','license':'AGPL-3.0','status':'optional; distribution may require AGPL compliance or commercial licence'},{'component':'PKLot','license':'CC BY 4.0 as stated in supplied research document','status':'cite original paper and verify current official terms before import'},{'component':'CNRPark-EXT','license':'unverified in supplied research document','status':'do not use beyond local evaluation until official terms verified'}]}
    @app.get('/api/v1/system/config')
    def get_sys_config(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        vals={r.key:_json(r.value_json) for r in db.scalars(select(Setting))};return {'settings':vals or app.state.config}
    @app.patch('/api/v1/system/config')
    def patch_sys_config(payload:dict,request:Request,user:User=Depends(role('admin')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        allowed={'device','detector','tracking','occupancy','occupancy_classifier','video','audio','forecasting','emissions','network'}
        for key,val in payload.items():
            if key not in allowed or not isinstance(val,(dict,str,int,float,bool)):raise HTTPException(422,f'Invalid setting: {key}')
            if isinstance(val,dict):
                base=app.state.config.get(key,{})
                for sub,v in val.items():
                    if sub not in base:raise HTTPException(422,f'Unknown setting {key}.{sub}')
                    base[sub]=v
                app.state.config[key]=base
            else:app.state.config[key]=val
            row=db.get(Setting,key)
            if row:row.value_json=json.dumps(app.state.config[key])
            else:db.add(Setting(key=key,value_json=json.dumps(app.state.config[key])))
        audit_event(db,user,'settings.update','system',{'keys':list(payload)});db.commit();return {'saved':True,'settings':app.state.config}

    # Parking lot / zone / slot management.
    @app.get('/api/v1/lots')
    def lots(user:User=Depends(auth_user),db:Session=Depends(get_db)):return {'items':[_lot_payload(x) for x in db.scalars(select(ParkingLot))]}
    @app.post('/api/v1/lots')
    def create_lot(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);name=str(payload.get('name','')).strip()
        if not name:raise HTTPException(422,'Lot name is required')
        row=ParkingLot(name=name,location=str(payload.get('location','')));db.add(row);db.commit();db.refresh(row);audit_event(db,user,'lot.create','lot',{'name':name});db.commit();return _lot_payload(row)
    @app.post('/api/v1/lots/{lot_id}/zones')
    def create_zone(lot_id:str,payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);lot=_get_lot(db,lot_id)
        if not lot:raise HTTPException(404,'Lot not found')
        row=ParkingZone(lot_id=lot.id,name=str(payload.get('name','Zone')));db.add(row);db.commit();db.refresh(row);return {'id':row.public_id,'name':row.name}
    @app.post('/api/v1/zones/{zone_id}/slots')
    def create_slot(zone_id:str,payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);zone=db.scalar(select(ParkingZone).where(ParkingZone.public_id==zone_id))
        if not zone:raise HTTPException(404,'Zone not found')
        poly=payload.get('polygon');name=str(payload.get('name','')).strip()
        if not name or not isinstance(poly,list) or len(poly)<3:raise HTTPException(422,'Slot needs a name and polygon with at least three points')
        try:
            from shapely.geometry import Polygon
            polygon=Polygon(poly)
            if not polygon.is_valid or polygon.area<10:raise ValueError()
        except Exception:raise HTTPException(422,'Invalid slot polygon')
        s=ParkingSlot(zone_id=zone.id,name=name,polygon_json=json.dumps(poly),state='UNKNOWN');db.add(s);db.commit();db.refresh(s);return {'id':s.public_id,'name':s.name,'polygon':poly,'state':s.state}
    @app.get('/api/v1/slots')
    def get_slots(lot_id:str|None=None,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        q=select(ParkingSlot).join(ParkingZone)
        if lot_id:
            lot=_get_lot(db,lot_id)
            if not lot:raise HTTPException(404,'Lot not found')
            q=q.where(ParkingZone.lot_id==lot.id)
        return {'items':[{'id':s.public_id,'zone_id':s.zone.public_id,'name':s.name,'polygon':_json(s.polygon_json),'active':s.active,'state':s.state,'confidence':s.confidence,'reason_code':s.reason_code} for s in db.scalars(q)]}
    @app.patch('/api/v1/slots/{slot_id}')
    def update_slot(slot_id:str,payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);s=db.scalar(select(ParkingSlot).where(ParkingSlot.public_id==slot_id))
        if not s:raise HTTPException(404,'Slot not found')
        if 'name' in payload:s.name=str(payload['name'])
        if 'active' in payload:s.active=bool(payload['active'])
        if 'polygon' in payload:
            from shapely.geometry import Polygon
            try:p=Polygon(payload['polygon']);assert p.is_valid and p.area>=10
            except Exception:raise HTTPException(422,'Invalid polygon')
            s.polygon_json=json.dumps(payload['polygon']);s.state='UNKNOWN';s.reason_code='CALIBRATION_CHANGED'
        db.commit();return {'updated':True,'id':s.public_id}
    @app.get('/api/v1/lots/{lot_id}/calibrations')
    def calibrations(lot_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        lot=_get_lot(db,lot_id)
        if not lot:raise HTTPException(404,'Lot not found')
        rows=db.scalars(select(CalibrationVersion).where(CalibrationVersion.lot_id==lot.id).order_by(desc(CalibrationVersion.version)))
        return {'items':[{'id':r.public_id,'version':r.version,'calibration':_json(r.calibration_json),'created_at':_dt(r.created_at)} for r in rows]}
    @app.post('/api/v1/lots/{lot_id}/calibrations')
    def save_calibration(lot_id:str,payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);lot=_get_lot(db,lot_id)
        if not lot:raise HTTPException(404,'Lot not found')
        width=int(payload.get('frame_width',1280));height=int(payload.get('frame_height',720));slots=payload.get('slots',[])
        if width<1 or height<1 or not isinstance(slots,list):raise HTTPException(422,'Frame dimensions and slot list are required')
        existing=db.scalar(select(CalibrationVersion).where(CalibrationVersion.lot_id==lot.id).order_by(desc(CalibrationVersion.version)))
        ver=(existing.version+1) if existing else 1
        cleaned=[]
        from shapely.geometry import Polygon
        for item in slots:
            name=str(item.get('name') or item.get('id') or '').strip();poly=item.get('polygon')
            try:p=Polygon(poly);valid=p.is_valid and p.area>=10 and all(0<=float(x)<width and 0<=float(y)<height for x,y in poly)
            except Exception:valid=False
            if not name or not valid:raise HTTPException(422,f'Invalid slot polygon: {name}')
            cleaned.append({'id':item.get('id') or str(uuid.uuid4()),'name':name,'zone':str(item.get('zone') or name[:1] or 'A'),'polygon':poly,'active':bool(item.get('active',True))})
        # Retire omitted spaces while preserving their database identity and historical references.
        for z in lot.zones:
            for existing_slot in z.slots: existing_slot.active=False
        # Apply the new version without deleting historical slot identities.
        for item in cleaned:
            zone_name=str(item['zone'] or 'A')
            zone=db.scalar(select(ParkingZone).where(ParkingZone.lot_id==lot.id,ParkingZone.name==f'Zone {zone_name}'))
            if not zone:zone=ParkingZone(lot_id=lot.id,name=f'Zone {zone_name}');db.add(zone);db.flush()
            s=db.scalar(select(ParkingSlot).where(ParkingSlot.zone_id==zone.id,ParkingSlot.name==item['name']))
            if not s:s=ParkingSlot(zone_id=zone.id,name=item['name'],polygon_json=json.dumps(item['polygon']));db.add(s)
            s.polygon_json=json.dumps(item['polygon']);s.active=item['active'];s.state='UNKNOWN';s.reason_code='CALIBRATION_CHANGED'
        row=CalibrationVersion(lot_id=lot.id,version=ver,calibration_json=json.dumps({'frame_width':width,'frame_height':height,'slots':cleaned}));db.add(row);audit_event(db,user,'calibration.save','lot',{'version':ver,'slots':len(cleaned)});db.commit();return {'saved':True,'version':ver,'slots':len(cleaned)}

    # Videos and background processing.
    @app.post('/api/v1/videos')
    async def upload_video(file:UploadFile=File(...),user:User=Depends(role('operator')),db:Session=Depends(get_db),request:Request=None,csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);row=await save_upload(file,'video',int(app.state.config['video']['max_upload_mb'])*1024*1024,db,root/'data');audit_event(db,user,'video.upload','video',{'id':row.public_id,'bytes':row.size_bytes});db.commit()
        return {'id':row.public_id,'filename':row.original_name,'size_bytes':row.size_bytes,'width':row.width,'height':row.height,'fps':row.fps,'frame_count':row.frame_count,'duration_s':row.duration_s}
    @app.get('/api/v1/videos')
    def videos(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'items':[{'id':v.public_id,'filename':v.original_name,'size_bytes':v.size_bytes,'width':v.width,'height':v.height,'fps':v.fps,'frame_count':v.frame_count,'duration_s':v.duration_s,'created_at':_dt(v.created_at)} for v in db.scalars(select(VideoFile).order_by(desc(VideoFile.created_at)))]}
    @app.get('/api/v1/videos/{video_id}/file')
    def video_file(video_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        v=db.scalar(select(VideoFile).where(VideoFile.public_id==video_id))
        if not v:raise HTTPException(404,'Video not found')
        return FileResponse(root/'data'/'videos'/v.storage_name,filename=v.original_name)

    @app.get('/api/v1/videos/{video_id}/frame')
    def video_frame(video_id:str,time_s:float=Query(0.0,ge=0),user:User=Depends(auth_user),db:Session=Depends(get_db)):
        """Return an actual decoded video frame for real-world slot calibration."""
        v=db.scalar(select(VideoFile).where(VideoFile.public_id==video_id))
        if not v:raise HTTPException(404,'Video not found')
        path=root/'data'/'videos'/v.storage_name
        cap=cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():raise HTTPException(422,'Uploaded video cannot be decoded')
            if time_s>0:cap.set(cv2.CAP_PROP_POS_MSEC,float(time_s)*1000)
            ok,frame=cap.read()
            if not ok or frame is None:raise HTTPException(416,'Requested frame is outside the video')
            success,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,90])
            if not success:raise HTTPException(500,'Could not encode video frame')
            return Response(content=encoded.tobytes(),media_type='image/jpeg',headers={'Cache-Control':'no-store'})
        finally:cap.release()
    @app.delete('/api/v1/videos/{video_id}')
    def delete_video(video_id:str,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);v=db.scalar(select(VideoFile).where(VideoFile.public_id==video_id))
        if not v:raise HTTPException(404,'Video not found')
        (root/'data'/'videos'/v.storage_name).unlink(missing_ok=True);db.delete(v);db.commit();return {'deleted':True}
    @app.post('/api/v1/jobs/video')
    def create_video_job(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        if app.state.live_simulation.is_running():raise HTTPException(409,'Stop the running simulation before processing real parking footage. Simulation and real data modes are kept separate.')
        if app.state.live_camera.is_running():raise HTTPException(409,'Stop live camera processing before starting an uploaded-video job.')
        v=db.scalar(select(VideoFile).where(VideoFile.public_id==payload.get('video_id')))
        if not v:raise HTTPException(404,'Video not found')
        lot=_get_lot(db,payload.get('lot_id'))
        if not lot:raise HTTPException(404,'Parking lot not found')
        # Runtime models are selected from the administrator-controlled registry config.
        # Vehicle detection and per-slot occupancy classification are independent tasks.
        detector_cfg=app.state.config.get('detector',{})
        backend=str(detector_cfg.get('backend','torchvision'))
        detector_rel=detector_cfg.get('weights_path')
        detector_path=None
        if detector_rel:
            if backend not in {'torchvision','ultralytics'}:
                raise HTTPException(409,'The configured vehicle detector backend is unsupported.')
            resolved=(root/str(detector_rel)).resolve()
            if root not in resolved.parents or not resolved.is_file():
                raise HTTPException(409,'Configured detector checkpoint is missing or outside the project directory')
            detector_path=resolved

        occupancy_cfg=app.state.config.get('occupancy_classifier',{})
        occupancy_rel=occupancy_cfg.get('weights_path')
        occupancy_path=None
        if occupancy_rel:
            resolved=(root/str(occupancy_rel)).resolve()
            if root not in resolved.parents or not resolved.is_file():
                raise HTTPException(409,'Configured occupancy-classifier artifact is missing or outside the project directory')
            occupancy_path=resolved

        allow_fallback=bool(payload.get('allow_classical_fallback',True))
        if detector_path is None and occupancy_path is None and not allow_fallback:
            raise HTTPException(409,'No active vehicle detector or slot-occupancy classifier is configured. Activate a model or allow the labelled classical fallback.')

        params={
            'video_id':v.public_id,
            'lot_id':lot.public_id,
            'sample_fps':float(payload.get('sample_fps',5)),
            'backend':backend,
            'device':resolve_device(app.state.config.get('device','auto')),
            'allow_classical_fallback':allow_fallback,
        }
        if detector_path is not None:
            params.update({'backend':backend,'weights_path':str(detector_path)})
        if occupancy_path is not None:
            params.update({
                'occupancy_classifier_path':str(occupancy_path),
                'occupancy_classifier_threshold':float(occupancy_cfg.get('probability_threshold',0.65)),
                'occupancy_classifier_occupy_seconds':float(occupancy_cfg.get('occupy_seconds',3.0)),
                'occupancy_classifier_free_seconds':float(occupancy_cfg.get('free_seconds',5.0)),
            })
        job=_record_job(db,'video',params,'uploaded_video');audit_event(db,user,'video.process','job',{'job_id':job.public_id});db.commit();return _job_payload(job)
    @app.get('/api/v1/jobs')
    def jobs(user:User=Depends(auth_user),db:Session=Depends(get_db),limit:int=Query(50,ge=1,le=200)):
        return {'items':[_job_payload(j) for j in db.scalars(select(Job).order_by(desc(Job.created_at)).limit(limit))]}
    @app.get('/api/v1/jobs/{job_id}')
    def job_detail(job_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        j=db.scalar(select(Job).where(Job.public_id==job_id))
        if not j:raise HTTPException(404,'Job not found')
        return _job_payload(j)
    @app.post('/api/v1/jobs/{job_id}/cancel')
    def cancel_job(job_id:str,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);j=db.scalar(select(Job).where(Job.public_id==job_id))
        if not j:raise HTTPException(404,'Job not found')
        j.cancel_requested=True;db.commit();return {'cancel_requested':True}
    @app.get('/api/v1/jobs/{job_id}/output')
    def job_output(job_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        j=db.scalar(select(Job).where(Job.public_id==job_id))
        if not j:raise HTTPException(404,'Job not found')
        result=_json(j.result_json);name=result.get('output_file')
        path=root/'data'/'outputs'/str(name)
        if not name or not path.is_file():raise HTTPException(404,'Processed output is not available')
        return FileResponse(path,media_type='video/mp4',filename='parksense_annotated.mp4')

    # Occupancy, analytics and emissions.
    @app.get('/api/v1/occupancy')
    def occupancy(lot_id:str|None=None,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        lot=_get_lot(db,lot_id)
        if not lot:raise HTTPException(404,'Lot not found')
        counts=_slot_counts(lot);total=counts['total'];counts['occupancy_pct']=round(counts['occupied']/total*100,1) if total else 0
        counts['lot_id']=lot.public_id;counts['slots']=[{'id':s.public_id,'name':s.name,'zone':s.zone.name,'state':s.state,'confidence':s.confidence,'reason_code':s.reason_code} for z in lot.zones for s in z.slots if s.active];return counts
    @app.get('/api/v1/occupancy/events')
    def occupancy_events(user:User=Depends(auth_user),db:Session=Depends(get_db),limit:int=Query(100,ge=1,le=1000)):
        rows=db.scalars(select(OccupancyEvent).order_by(desc(OccupancyEvent.timestamp)).limit(limit))
        return {'items':[{'id':e.public_id,'slot_id':e.slot_id,'old_state':e.old_state,'new_state':e.new_state,'timestamp':_dt(e.timestamp),'data_origin':e.data_origin,'source_run_id':e.source_run_id} for e in rows]}
    @app.get('/api/v1/analytics/summary')
    def analytics(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        lot=_get_lot(db);counts=_slot_counts(lot) if lot else {'total':0,'free':0,'occupied':0,'unknown':0}
        real=db.scalar(select(func.count(OccupancyEvent.id)).where(OccupancyEvent.data_origin.in_(['live_camera','uploaded_video']))) or 0
        sim=db.scalar(select(func.count(OccupancyEvent.id)).where(OccupancyEvent.data_origin=='simulation')) or 0
        return {'parking':counts,'real_event_count':real,'simulation_event_count':sim,'occupancy_pct':round(counts['occupied']/counts['total']*100,1) if counts['total'] else 0}
    @app.get('/api/v1/analytics/history')
    def analytics_history(user:User=Depends(auth_user),db:Session=Depends(get_db),limit:int=Query(100,ge=1,le=1000)):
        rows=list(db.scalars(select(OccupancyEvent).where(OccupancyEvent.data_origin.in_(['live_camera','uploaded_video'])).order_by(desc(OccupancyEvent.timestamp)).limit(limit)))
        return {'items':[{'timestamp':_dt(r.timestamp),'slot_id':r.slot_id,'state':r.new_state,'origin':r.data_origin} for r in reversed(rows)]}
    @app.get('/api/v1/emissions')
    def emissions(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        n=db.scalar(select(func.count(OccupancyEvent.id)).where(OccupancyEvent.old_state=='OCCUPIED',OccupancyEvent.new_state=='FREE',OccupancyEvent.data_origin!='simulation')) or 0
        params=app.state.config['emissions'];return {'status':'scenario_estimate','result':estimate_emissions(n,params),'note':'modelled estimate, not a measurement'}

    # Dataset and annotation lifecycle.
    @app.get('/api/v1/datasets')
    def datasets(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        out=[]
        for d in db.scalars(select(Dataset).order_by(desc(Dataset.created_at))):
            n=db.scalar(select(func.count(DatasetImage.id)).where(DatasetImage.dataset_id==d.id)) or 0
            out.append({'id':d.public_id,'name':d.name,'task':d.task,'format':d.format,'version':d.version,'license':d.license_name,'images':n,'provenance':_json(d.provenance_json)})
        return {'items':out}
    @app.post('/api/v1/datasets')
    def new_dataset(payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        name=str(payload.get('name','')).strip()
        if not name:raise HTTPException(422,'Dataset name required')
        d=create_dataset(db,name,payload.get('task','vehicle_detection'),payload.get('format','images'),payload.get('license','unspecified'),payload.get('provenance',{}));audit_event(db,user,'dataset.create','dataset',{'id':d.public_id});db.commit();return {'id':d.public_id,'name':d.name}
    @app.post('/api/v1/datasets/{dataset_id}/archive')
    async def dataset_archive(dataset_id:str,file:UploadFile=File(...),request:Request=None,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        d=db.scalar(select(Dataset).where(Dataset.public_id==dataset_id))
        if not d: raise HTTPException(404,'Dataset not found')
        if Path(file.filename or '').suffix.lower()!='.zip': raise HTTPException(415,'Dataset import must be a ZIP archive')
        tmp_dir=root/'data'/'imports';tmp_dir.mkdir(parents=True,exist_ok=True);archive=tmp_dir/f'{uuid.uuid4().hex}.zip';size=0
        try:
            with archive.open('wb') as out:
                while True:
                    chunk=await file.read(1024*1024)
                    if not chunk:break
                    size+=len(chunk)
                    if size>1024*1024*1024: raise HTTPException(413,'Dataset ZIP exceeds 1 GiB upload limit')
                    out.write(chunk)
            if not zipfile.is_zipfile(archive): raise HTTPException(415,'Uploaded file is not a valid ZIP archive')
            try: result=import_dataset_archive(db,d,archive)
            except ValueError as exc: raise HTTPException(422,str(exc))
            audit_event(db,user,'dataset.archive_import','dataset',{'dataset_id':d.public_id,**result});db.commit()
            return {'dataset_id':d.public_id,**result}
        finally:
            archive.unlink(missing_ok=True)

    @app.post('/api/v1/datasets/{dataset_id}/images')
    async def dataset_image(dataset_id:str,file:UploadFile=File(...),request:Request=None,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);d=db.scalar(select(Dataset).where(Dataset.public_id==dataset_id))
        if not d:raise HTTPException(404,'Dataset not found')
        row=await save_upload(file,'image',25*1024*1024,db,root/'data');dest=root/'data'/'datasets'/f'{d.public_id}_{row.storage_name}';shutil.copy2(root/'data'/'images'/row.storage_name,dest)
        di=DatasetImage(dataset_id=d.id,image_id=row.id,storage_name=dest.name,width=row.width,height=row.height,group_key=Path(row.original_name).stem);db.add(di);db.commit();db.refresh(di);return {'id':di.public_id,'filename':row.original_name,'width':di.width,'height':di.height}
    @app.get('/api/v1/datasets/{dataset_id}/images')
    def dataset_images(dataset_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        d=db.scalar(select(Dataset).where(Dataset.public_id==dataset_id))
        if not d:raise HTTPException(404,'Dataset not found')
        return {'items':[{'id':i.public_id,'width':i.width,'height':i.height,'split':i.split,'annotation_count':db.scalar(select(func.count(Annotation.id)).where(Annotation.image_row_id==i.id)) or 0} for i in db.scalars(select(DatasetImage).where(DatasetImage.dataset_id==d.id))]}
    @app.get('/api/v1/dataset-images/{image_id}/file')
    def dataset_image_file(image_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        i=db.scalar(select(DatasetImage).where(DatasetImage.public_id==image_id))
        if not i:raise HTTPException(404,'Image not found')
        return FileResponse(root/'data'/'datasets'/i.storage_name)
    @app.get('/api/v1/dataset-images/{image_id}/annotations')
    def get_annotations(image_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        i=db.scalar(select(DatasetImage).where(DatasetImage.public_id==image_id))
        if not i:raise HTTPException(404,'Image not found')
        return {'items':[{'id':a.public_id,'class_name':a.class_name,'bbox':_json(a.bbox_json)} for a in db.scalars(select(Annotation).where(Annotation.image_row_id==i.id))]}
    @app.put('/api/v1/dataset-images/{image_id}/annotations')
    def put_annotations(image_id:str,payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);i=db.scalar(select(DatasetImage).where(DatasetImage.public_id==image_id))
        if not i:raise HTTPException(404,'Image not found')
        try:n=save_annotations(db,i.id,payload.get('items',[]))
        except ValueError as e:raise HTTPException(422,str(e))
        return {'saved':True,'count':n}
    @app.post('/api/v1/datasets/{dataset_id}/split')
    def split_dataset_route(dataset_id:str,payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);d=db.scalar(select(Dataset).where(Dataset.public_id==dataset_id))
        if not d:raise HTTPException(404,'Dataset not found')
        return split_dataset(db,d,int(payload.get('seed',42)))
    @app.get('/api/v1/datasets/{dataset_id}/export/yolo')
    def export_dataset(dataset_id:str,user:User=Depends(role('trainer')),db:Session=Depends(get_db)):
        d=db.scalar(select(Dataset).where(Dataset.public_id==dataset_id))
        if not d:raise HTTPException(404,'Dataset not found')
        path,classes=export_yolo(db,d.id);shutil.make_archive(str(path),'zip',path);return FileResponse(str(path)+'.zip',filename=f'{d.name}_yolo.zip',media_type='application/zip')

    # Training and model registry. Toy slot classifier is genuine sklearn training on labelled synthetic patches.
    @app.post('/api/v1/training/runs')
    def start_training(payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);task=payload.get('task','toy_slot_classifier')
        if task not in {'toy_slot_classifier','yolo_detector'}:raise HTTPException(422,'Unsupported training task')
        params={'task':task,'dataset_id':payload.get('dataset_id'),'seed':int(payload.get('seed',7)),'samples':int(payload.get('samples',120)),'epochs':int(payload.get('epochs',2)),'base_weights':payload.get('base_weights'),'dataset_yaml':payload.get('dataset_yaml'),'device':resolve_device(app.state.config.get('device','auto'))}
        ds=db.scalar(select(Dataset).where(Dataset.public_id==params['dataset_id'])) if params['dataset_id'] else None
        if params['dataset_id'] and not ds: raise HTTPException(404,'Training dataset not found')
        if task=='yolo_detector':
            if not params['base_weights'] or not params['dataset_yaml']: raise HTTPException(422,'Vehicle-detector fine-tuning requires local base_weights and dataset_yaml paths')
            resolved=[]
            for raw_path in (params['base_weights'],params['dataset_yaml']):
                p=(root/str(raw_path)).resolve()
                if root not in p.parents or not p.is_file(): raise HTTPException(422,'Training paths must reference existing files inside the project directory')
                resolved.append(p)
            try: __import__('ultralytics')
            except Exception: raise HTTPException(409,'Optional Ultralytics package is not installed. Review AGPL-3.0 terms and install requirements/ml.txt first.')
        job=_record_job(db,'training',params,'synthetic_fixture' if task=='toy_slot_classifier' and not ds else 'uploaded_dataset')
        tr=TrainingRun(job_id=job.id,dataset_id=ds.id if ds else None,task=task,spec_json=json.dumps(params));db.add(tr);db.commit();return _job_payload(job)
    @app.get('/api/v1/training/runs')
    def training_runs(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'items':[{'id':r.public_id,'job_id':db.get(Job,r.job_id).public_id,'task':r.task,'spec':_json(r.spec_json),'metrics':_json(r.metrics_json)} for r in db.scalars(select(TrainingRun).order_by(desc(TrainingRun.created_at)))]}
    @app.get('/api/v1/models')
    def models(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'items':[{'id':m.public_id,'name':m.name,'version':m.version,'kind':m.kind,'backend':m.backend,'task':m.task,'status':m.status,'license':m.license_name,'evaluation':_json(m.evaluation_json),'weights_available':bool(m.weights_relpath and (root/m.weights_relpath).exists())} for m in db.scalars(select(ModelVersion).order_by(desc(ModelVersion.created_at)))]}
    @app.post('/api/v1/models')
    def register_model(payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);name=str(payload.get('name','')).strip();backend=str(payload.get('backend','torchvision'));rel=payload.get('weights_relpath')
        if not name:raise HTTPException(422,'Model name is required')
        if backend not in {'torchvision','ultralytics','sklearn_slot_classifier'}:raise HTTPException(422,'Unsupported model backend')
        task=str(payload.get('task','vehicle_detection'))
        if task not in {'vehicle_detection','slot_occupancy'}:raise HTTPException(422,'Unsupported model task')
        if backend == 'sklearn_slot_classifier' and task != 'slot_occupancy':raise HTTPException(422,'The scikit-learn slot classifier can only be registered for slot_occupancy')
        if backend in {'torchvision','ultralytics'} and task != 'vehicle_detection':raise HTTPException(422,'Vehicle detection backends must be registered for vehicle_detection')
        kind=str(payload.get('kind','pretrained'))
        if kind not in {'pretrained','fine_tuned','custom'}:raise HTTPException(422,'Unsupported model kind')
        checksum=None
        if rel:
            p=(root/str(rel)).resolve()
            if root not in p.parents or not p.is_file():raise HTTPException(422,'Weights path must point to an existing file inside the project')
            checksum=hashlib.sha256(p.read_bytes()).hexdigest()
            rel=p.relative_to(root).as_posix()
        m=ModelVersion(name=name,version=str(payload.get('version','1.0.0')),kind=kind,backend=backend,task=task,weights_relpath=rel,checksum=checksum,license_name=str(payload.get('license','unknown')));db.add(m);db.commit();db.refresh(m);return {'id':m.public_id,'name':m.name,'checksum':m.checksum}
    @app.post('/api/v1/models/{model_id}/activate')
    def activate_model(model_id:str,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        m=db.scalar(select(ModelVersion).where(ModelVersion.public_id==model_id))
        if not m:raise HTTPException(404,'Model not found')

        if m.task=='vehicle_detection':
            if m.backend not in {'torchvision','ultralytics'}:
                raise HTTPException(409,'Vehicle detection activation requires a torchvision or ultralytics model.')
            if m.status not in {'validated','active'}:
                raise HTTPException(409,'Vehicle detector must be evaluated against a labelled test split before activation.')
            setting_key='detector'
            setting_value={'backend':m.backend,'model_id':m.public_id,'weights_path':m.weights_relpath}
        elif m.task=='slot_occupancy':
            if m.backend!='sklearn_slot_classifier':
                raise HTTPException(409,'Slot occupancy activation requires the sklearn_slot_classifier backend.')
            metrics=_json(m.evaluation_json)
            split_method=str(metrics.get('split_method',''))
            grouped_test_ok=(
                split_method.startswith('ParkSense grouped')
                and int(metrics.get('train_samples',0) or 0)>0
                and int(metrics.get('test_samples',0) or 0)>0
                and int(metrics.get('train_groups',0) or 0)>0
                and int(metrics.get('test_groups',0) or 0)>0
            )
            if not grouped_test_ok:
                raise HTTPException(409,'Slot classifier needs held-out camera/day-group evaluation metrics before activation. Retrain using the grouped ParkSense split.')
            if m.status not in {'candidate','validated','active'}:
                raise HTTPException(409,'Slot classifier is not in an activatable registry state.')
            setting_key='occupancy_classifier'
            setting_value={
                'backend':'sklearn_slot_classifier',
                'model_id':m.public_id,
                'weights_path':m.weights_relpath,
                'probability_threshold':0.65,
                'occupy_seconds':3.0,
                'free_seconds':5.0,
            }
        else:
            raise HTTPException(409,f'Unsupported model task for activation: {m.task}')

        model_path=(root/m.weights_relpath).resolve() if m.weights_relpath else None
        if not model_path or root not in model_path.parents or not model_path.is_file():
            raise HTTPException(409,'Model weights are not available inside the project directory')

        # Only one active version per task; a vehicle detector and occupancy classifier
        # can therefore be active simultaneously.
        for other in db.scalars(select(ModelVersion).where(ModelVersion.status=='active',ModelVersion.task==m.task)):
            if other.id!=m.id:other.status='candidate'
        m.status='active'
        app.state.config[setting_key]=setting_value
        row=db.get(Setting,setting_key)
        if row:row.value_json=json.dumps(setting_value)
        else:db.add(Setting(key=setting_key,value_json=json.dumps(setting_value)))
        audit_event(db,user,'model.activate','model',{'model_id':m.public_id,'task':m.task,'backend':m.backend})
        db.commit()
        return {'activated':True,'id':m.public_id,'task':m.task,'setting':setting_key}
    @app.post('/api/v1/evaluations')
    def evaluate_model(payload:dict,request:Request,user:User=Depends(role('trainer')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        m=db.scalar(select(ModelVersion).where(ModelVersion.public_id==payload.get('model_id')))
        d=db.scalar(select(Dataset).where(Dataset.public_id==payload.get('dataset_id')))
        if not m:raise HTTPException(404,'Model not found')
        if not d:raise HTTPException(404,'Dataset not found')
        if m.task!='vehicle_detection':raise HTTPException(409,'Detection evaluation requires a vehicle-detection model')
        if d.task!='vehicle_detection':raise HTTPException(409,'Choose a dataset whose task is vehicle_detection')
        try:
            device=resolve_device(app.state.config.get('device','auto'))
            metrics=evaluate_detector_on_dataset(db,m,d,root,device,confidence=float(payload.get('confidence',.25)))
        except ValueError as exc:raise HTTPException(422,str(exc))
        except Exception as exc:raise HTTPException(409,f'Model inference/evaluation failed: {exc}')
        e=Evaluation(model_id=m.id,metrics_json=json.dumps(metrics));db.add(e)
        m.evaluation_json=json.dumps(metrics)
        # 'validated' means evaluated against a stored labelled test split, not that a
        # universal quality threshold was achieved. Metrics remain visible for review.
        m.status='validated' if metrics.get('test_images_evaluated',0)>0 else 'candidate'
        audit_event(db,user,'model.evaluate','model',{'model_id':m.public_id,'dataset_id':d.public_id,'f1':metrics.get('f1')})
        db.commit();db.refresh(e);return {'id':e.public_id,'metrics':metrics,'validation_meaning':'Evaluated against this stored labelled test split; inspect metrics before operational use.'}

    # Forecasting.
    @app.post('/api/v1/predictions')
    def predictions(payload:dict|None=None,request:Request=None,user:User=Depends(auth_user),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        lot=_get_lot(db);ev=list(db.scalars(select(OccupancyEvent).order_by(OccupancyEvent.timestamp)))
        total=_slot_counts(lot)['total'] if lot else 0
        result=make_forecast(ev,total,demo=bool((payload or {}).get('demo',False)))
        row=Forecast(kind='forecast',data_origin=result.get('data_origin','live_camera'),payload_json=json.dumps(result));db.add(row);db.commit();return result

    # Offline audio.
    @app.get('/api/v1/audio/status')
    def audio_status(user:User=Depends(auth_user)):
        engine=discover_tts();return {'available':bool(engine),'engine':engine.name if engine else None,'binary':getattr(engine,'binary',None) if engine else None,'voices':engine.list_voices() if engine else [],'install_hint':'Install espeak-ng for offline speech. This build can use espeak if available.'}
    @app.post('/api/v1/audio/preview')
    def audio_preview(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);text=str(payload.get('text','')).strip()
        if not text:raise HTTPException(422,'Announcement text required')
        engine=discover_tts()
        if not engine:raise HTTPException(503,'No offline TTS engine available')
        eid=str(uuid.uuid4());out=root/'data'/'audio'/f'{eid}.wav'
        try:engine.synthesize(text,out,voice=str(payload.get('voice','')),rate=int(payload.get('rate',160)),volume=float(payload.get('volume',1)),lang=str(payload.get('lang','en')));status='synthesized';err=None
        except Exception as e:status='failed';err=str(e)
        row=AudioEvent(public_id=eid,text=text,status=status,engine=engine.name,wav_relpath=f'data/audio/{eid}.wav' if status=='synthesized' else None,error=err);db.add(row);db.commit()
        if status=='failed':raise HTTPException(500,err)
        return {'id':eid,'status':status,'engine':engine.name,'audio_url':f'/api/v1/audio/{eid}/file','playback_status_note':'Synthesis is verified; browser playback is recorded only when the user confirms playback.'}
    @app.get('/api/v1/audio')
    def audio_history(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'items':[{'id':a.public_id,'text':a.text,'status':a.status,'engine':a.engine,'error':a.error,'created_at':_dt(a.created_at)} for a in db.scalars(select(AudioEvent).order_by(desc(AudioEvent.created_at)).limit(100))]}
    @app.get('/api/v1/audio/{audio_id}/file')
    def audio_file(audio_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        a=db.scalar(select(AudioEvent).where(AudioEvent.public_id==audio_id))
        if not a or not a.wav_relpath:raise HTTPException(404,'Audio file not found')
        return FileResponse(root/a.wav_relpath,media_type='audio/wav')
    @app.post('/api/v1/audio/{audio_id}/played')
    def audio_played(audio_id:str,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);a=db.scalar(select(AudioEvent).where(AudioEvent.public_id==audio_id))
        if not a or not a.wav_relpath:raise HTTPException(404,'Audio file not found')
        a.status='played';db.commit();return {'status':'played','confirmation':'Reported by browser client; not independently measured by server.'}

    # Optional real-world USB webcam integration. Uploaded videos remain available when no camera exists.
    @app.get('/api/v1/live/camera/status')
    def live_camera_status(user:User=Depends(auth_user)):
        return app.state.live_camera.status()

    @app.post('/api/v1/live/camera/start')
    def live_camera_start(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        if app.state.live_simulation.is_running():raise HTTPException(409,'Stop simulation before starting a real camera source.')
        active_job=db.scalar(select(Job).where(Job.status.in_(['queued','running']),Job.type=='video'))
        if active_job:raise HTTPException(409,'Wait for the uploaded-video processing job to finish.')
        lot=_get_lot(db,payload.get('lot_id'))
        if not lot:raise HTTPException(404,'Parking lot not found')
        try:return app.state.live_camera.start(lot.public_id,int(payload.get('device_index',0)),bool(payload.get('allow_classical_fallback',True)))
        except RuntimeError as exc:raise HTTPException(409,str(exc))

    @app.post('/api/v1/live/camera/capture-reference')
    def live_camera_reference(request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        try:return app.state.live_camera.capture_reference()
        except RuntimeError as exc:raise HTTPException(409,str(exc))

    @app.post('/api/v1/live/camera/stop')
    def live_camera_stop(request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        return app.state.live_camera.stop()

    @app.get('/api/v1/live/camera/stream.mjpg')
    def live_camera_stream(user:User=Depends(auth_user)):
        import asyncio
        async def frames():
            while app.state.live_camera.is_running():
                jpg=app.state.live_camera.jpeg()
                if jpg:
                    yield b'--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n'+jpg+b'\r\n'
                await asyncio.sleep(.08)
        return StreamingResponse(frames(),media_type='multipart/x-mixed-replace; boundary=frame',headers={'Cache-Control':'no-store','Pragma':'no-cache'})

    # Interactive software-only simulation. Unlike the batch renderer, this updates the UI in real time.
    @app.get('/api/v1/simulation/live/status')
    def simulation_live_status(user:User=Depends(auth_user)):
        return app.state.live_simulation.status()

    @app.post('/api/v1/simulation/live/start')
    def simulation_live_start(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        if app.state.live_simulation.is_running():raise HTTPException(409,'A simulation is already running')
        if app.state.live_camera.is_running():raise HTTPException(409,'Stop live camera processing before starting simulation.')
        # A real processing job and a simulation must not write to the same slot state concurrently.
        active_job=db.scalar(select(Job).where(Job.status.in_(['queued','running']),Job.type=='video'))
        if active_job:raise HTTPException(409,'Wait for the real video-processing job to finish before starting a simulation')
        lot=_get_lot(db,payload.get('lot_id'))
        if not lot:raise HTTPException(404,'Parking lot not found')
        try:
            result=app.state.live_simulation.start(
                lot_id=lot.public_id,
                seed=int(payload.get('seed',42)),
                duration_s=max(15,min(900,int(payload.get('duration_s',90)))),
                speed=max(1.0,min(12.0,float(payload.get('speed',4.0)))),
                arrival_rate_per_min=max(0.2,min(20.0,float(payload.get('arrival_rate_per_min',4.0)))),
                audio_enabled=bool(payload.get('audio_enabled',True)),
            )
        except RuntimeError as exc:raise HTTPException(409,str(exc))
        return result

    @app.post('/api/v1/simulation/live/pause')
    def simulation_live_pause(request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        if not app.state.live_simulation.is_running():raise HTTPException(409,'No live simulation is running')
        return app.state.live_simulation.pause()

    @app.post('/api/v1/simulation/live/resume')
    def simulation_live_resume(request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        if not app.state.live_simulation.is_running():raise HTTPException(409,'No live simulation is running')
        return app.state.live_simulation.resume()

    @app.post('/api/v1/simulation/live/stop')
    def simulation_live_stop(request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token)
        return app.state.live_simulation.stop()

    # Software-only parking simulation.
    @app.post('/api/v1/simulation/run')
    def simulation(payload:dict,request:Request,user:User=Depends(role('operator')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);lot=_get_lot(db,payload.get('lot_id'))
        if not lot:raise HTTPException(404,'Parking lot not found')
        try:row,result=run_simulation(db,lot,int(payload.get('seed',42)),int(payload.get('duration_min',30)),float(payload.get('arrival_rate',.12)))
        except Exception as e:raise HTTPException(422,str(e))
        return {'id':row.public_id,'status':row.status,'result':result,'video_url':f'/api/v1/simulation/{row.public_id}/video'}
    @app.get('/api/v1/simulation')
    def simulation_list(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'items':[{'id':r.public_id,'seed':r.seed,'scenario':_json(r.scenario_json),'result':_json(r.result_json),'status':r.status,'created_at':_dt(r.created_at)} for r in db.scalars(select(SimulationRun).order_by(desc(SimulationRun.created_at)).limit(50))]}
    @app.get('/api/v1/simulation/{run_id}/video')
    def simulation_video(run_id:str,user:User=Depends(auth_user),db:Session=Depends(get_db)):
        r=db.scalar(select(SimulationRun).where(SimulationRun.public_id==run_id))
        if not r:raise HTTPException(404,'Simulation not found')
        p=root/'data'/'sim'/f'{run_id}.mp4'
        if not p.exists():raise HTTPException(404,'Simulation video unavailable')
        return FileResponse(p,media_type='video/mp4',filename='parksense_simulation.mp4')

    # User administration.
    @app.get('/api/v1/users')
    def users(user:User=Depends(role('admin')),db:Session=Depends(get_db)):
        return {'items':[_user_payload(u) for u in db.scalars(select(User).order_by(User.username))]}
    @app.post('/api/v1/users')
    def create_user(payload:dict,request:Request,user:User=Depends(role('admin')),db:Session=Depends(get_db),csrf_token:str|None=Header(None,alias='X-CSRF-Token')):
        check_csrf(request,db,csrf_token);username=str(payload.get('username','')).strip().lower();password=str(payload.get('password',''));r=str(payload.get('role','viewer'))
        if r not in ROLE_LEVEL or len(password)<10 or len(username)<3:raise HTTPException(422,'Invalid username, password or role')
        if db.scalar(select(User).where(User.username==username)):raise HTTPException(409,'Username already exists')
        u=User(username=username,password_hash=hash_password(password),role=r);db.add(u);audit_event(db,user,'user.create','user',{'username':username,'role':r});db.commit();db.refresh(u);return _user_payload(u)

    # Legacy endpoint compatibility (authenticated read / operator write).
    @app.get('/api/status')
    def legacy_status(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        lot=_get_lot(db);counts=_slot_counts(lot) if lot else {'total':0,'free':0,'occupied':0,'unknown':0};return {'application':'ParkSense AI','version':'2.0.0','camera':{'running':False,'mode':'uploaded_video','total':counts['total'],'free':counts['free'],'occupied':counts['occupied'],'unknown':counts['unknown']},'database_integrity':'ok'}
    @app.get('/api/parking')
    def legacy_parking(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        lot=_get_lot(db);c=_slot_counts(lot) if lot else {'total':0,'free':0,'occupied':0,'unknown':0};return {**c,'occupancy_pct':round(c['occupied']/c['total']*100,1) if c['total'] else 0,'slots':[],'source':'database','camera_running':False}
    @app.get('/api/parking/history')
    def legacy_history(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        rows=db.scalars(select(OccupancyEvent).order_by(desc(OccupancyEvent.timestamp)).limit(200));return {'samples':[{'timestamp':e.timestamp.timestamp(),'total':_slot_counts(_get_lot(db))['total'],'free':0,'occupied':0,'unknown':0,'occupancy_pct':0,'source':e.data_origin} for e in rows]}
    @app.get('/api/config')
    def legacy_config(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'settings':app.state.config,'calibration':_lot_payload(_get_lot(db)) if _get_lot(db) else {}}
    @app.get('/api/videos')
    def legacy_videos(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        return {'videos':[v.original_name for v in db.scalars(select(VideoFile))]}
    @app.get('/api/emissions')
    def legacy_emissions(user:User=Depends(auth_user),db:Session=Depends(get_db)):
        n=db.scalar(select(func.count(OccupancyEvent.id)).where(OccupancyEvent.old_state=='OCCUPIED',OccupancyEvent.new_state=='FREE',OccupancyEvent.data_origin!='simulation')) or 0;return {'status':'scenario_estimate',**estimate_emissions(n,app.state.config['emissions'])}

    @app.websocket('/ws/events')
    async def realtime_events(websocket: WebSocket):
        raw=websocket.cookies.get('ps_session')
        with SessionFactory() as auth_db: authenticated=current_session(auth_db,raw) is not None
        if not authenticated:
            await websocket.close(code=4401);return
        await websocket.accept()
        try:
            while True:
                with SessionFactory() as tx:
                    jrows=list(tx.scalars(select(Job).order_by(desc(Job.created_at)).limit(12)))
                    lot=_get_lot(tx);counts=_slot_counts(lot) if lot else {'total':0,'free':0,'occupied':0,'unknown':0}
                    sim_state=app.state.live_simulation.status()
                    camera_state=app.state.live_camera.status()
                    operating_mode='simulation' if sim_state.get('running') else 'live_camera' if camera_state.get('running') else 'real' if any(j.type=='video' and j.status=='running' for j in jrows) else 'idle'
                    payload={'type':'snapshot','timestamp':_dt(now_utc()),'operating_mode':operating_mode,'simulation':sim_state,'live_camera':camera_state,'parking':counts,'slots':[{'id':s.public_id,'name':s.name,'state':s.state,'reason_code':s.reason_code} for z in lot.zones for s in z.slots if s.active] if lot else [],'jobs':[{'id':j.public_id,'type':j.type,'status':j.status,'progress':j.progress} for j in jrows]}
                await websocket.send_json(payload)
                await __import__('asyncio').sleep(2.0)
        except WebSocketDisconnect:
            return

    return app

app=create_app()
