from __future__ import annotations
import json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import cv2
from sqlalchemy import select
from ..core.config import data_root, project_root
from ..services import settings_service
from ..db.models import Job, VideoFile, ParkingLot, ParkingZone, ParkingSlot, OccupancyEvent, ParkingSession, AudioEvent
from ..vision.detectors import build_detector
from ..vision.tracking.tracker import MultiObjectTracker
from ..vision.occupancy.engine import OccupancyEngine
from ..vision.occupancy.classical import ClassicalOccupancyEngine
from ..vision.occupancy.ml_classifier import MLSlotOccupancyEngine
from ..db.models import uid

def _save_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')

def process_video_job(SessionFactory, job_public_id: str):
    from ..core.logging import configure_logging
    db=SessionFactory(); job=db.scalar(select(Job).where(Job.public_id==job_public_id))
    if not job: db.close(); return
    try:
        params=json.loads(job.params_json); video=db.scalar(select(VideoFile).where(VideoFile.public_id==params['video_id']))
        if not video: raise RuntimeError('Video record not found')
        job.status='running';job.started_at=datetime.now(timezone.utc);job.progress=0;db.commit()
        video_path=data_root()/'videos'/video.storage_name
        cap=cv2.VideoCapture(str(video_path))
        if not cap.isOpened():raise RuntimeError('Video cannot be opened')
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 0); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps<=0: fps=25.0
        sample_fps=min(max(.1,float(params.get('sample_fps',5))),fps)
        step=max(1,round(fps/sample_fps)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        lot=db.scalar(select(ParkingLot).where(ParkingLot.public_id==params.get('lot_id'))) if params.get('lot_id') else db.scalar(select(ParkingLot))
        if not lot: raise RuntimeError('No parking lot configured')
        slots=[]; slot_rows=[]
        for z in lot.zones:
            for s in z.slots:
                slots.append({'id':s.public_id,'name':s.name,'polygon':json.loads(s.polygon_json),'active':s.active});slot_rows.append(s)
        if not slots: raise RuntimeError('No calibrated parking slots exist. Add slots in Parking Zones or Calibration first.')
        cfg=settings_service.get(db)
        det=None
        ml_occ=None
        detector_error=None
        detector_mode='classical_fallback'
        low_trust=True
        fallback_reason=None

        # A detector is optional when the independently trained slot classifier is active.
        backend=params.get('backend')
        weights=params.get('weights_path')
        if backend and weights:
            try:
                det=build_detector(backend,weights,params.get('device','cpu'))
            except Exception as exc:
                detector_error=f'{type(exc).__name__}: {exc}'

        classifier_rel=params.get('occupancy_classifier_path')
        if classifier_rel:
            classifier_path=(project_root()/str(classifier_rel)).resolve()
            if project_root() not in classifier_path.parents or not classifier_path.is_file():
                raise RuntimeError('Configured occupancy-classifier path is missing or outside the project directory.')
            ml_occ=MLSlotOccupancyEngine(
                slots,
                classifier_path,
                probability_threshold=float(params.get('occupancy_classifier_threshold',0.65)),
                occupy_seconds=float(params.get('occupancy_classifier_occupy_seconds',3.0)),
                free_seconds=float(params.get('occupancy_classifier_free_seconds',5.0)),
            )

        if ml_occ is not None:
            detector_mode='vehicle_plus_ml_slot_classifier' if det is not None else 'ml_slot_classifier'
            low_trust=False
            fallback_reason=detector_error
        elif det is not None:
            detector_mode='deep_learning'
            low_trust=False
        elif params.get('allow_classical_fallback',True):
            detector_mode='classical_fallback'
            low_trust=True
            fallback_reason=detector_error or 'No active vehicle detector or slot-occupancy classifier is configured.'
        else:
            raise RuntimeError(detector_error or 'No active vehicle detector or slot-occupancy classifier is configured, and classical fallback is disabled.')

        tracker=MultiObjectTracker(buffer_s=cfg['tracking']['track_buffer_s'],match_iou=cfg['tracking']['match_iou'])
        occ=OccupancyEngine(slots,cfg['occupancy'])
        classical=ClassicalOccupancyEngine(slots)
        output_name=f'{job.public_id}.mp4'; output_path=data_root()/'outputs'/output_name; output_path.parent.mkdir(parents=True,exist_ok=True)
        writer=cv2.VideoWriter(str(output_path),cv2.VideoWriter_fourcc(*'mp4v'),max(1,sample_fps),(width,height))
        frame_index=0; processed=0; event_count=0; detections_total=0; audio_event_count=0; start=time.time(); jsonl=data_root()/'outputs'/f'{job.public_id}.jsonl'
        from ..audio.queue import AnnouncementQueue
        from ..audio.tts import discover_tts
        announcement_queue=AnnouncementQueue(cfg['audio'].get('min_interval_s',30))
        first=None
        while True:
            ok,frame=cap.read()
            if not ok: break
            if first is None:
                first=frame.copy();classical.set_reference(first)
            use_frame=(frame_index%step==0)
            if use_frame:
                ts=frame_index/fps
                if ml_occ is not None:
                    ds=[]
                    if det is not None:
                        ds=det.detect(frame,frame_index,ts,cfg['detector']['confidence'])
                        ds=tracker.update(ds,ts)
                        detections_total+=len(ds)
                        for d in ds:_save_jsonl(jsonl,d.to_dict())
                    observations=ml_occ.process(frame,ts)
                    overlay=frame.copy()
                    for d in ds:
                        x1,y1,x2,y2=map(int,d.bbox_xyxy)
                        cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,170,20),2)
                        cv2.putText(overlay,f'{d.class_name} {d.track_id or ""} {d.confidence:.2f}',(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,170,20),1)
                    for o in observations:
                        row=next(s for s in slots if s['id']==o.slot_id)
                        pts=__import__('numpy').array(row['polygon'],dtype='int32')
                        color=(50,200,90) if o.state=='FREE' else (40,60,220) if o.state=='OCCUPIED' else (20,180,230)
                        cv2.polylines(overlay,[pts],True,color,2)
                        x,y=pts[0]
                        conf=f' {o.confidence:.2f}' if o.confidence is not None else ''
                        cv2.putText(overlay,f'{row["name"]}: {o.state}{conf} ML',(int(x),int(y-5)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1)
                elif det is not None:
                    ds=det.detect(frame,frame_index,ts,cfg['detector']['confidence'])
                    ds=tracker.update(ds,ts)
                    speeds={tid:tracker.speed(tid) for tid in tracker.tracks}
                    observations=occ.update(ds,ts,frame.shape,speeds)
                    detections_total+=len(ds)
                    for d in ds:_save_jsonl(jsonl,d.to_dict())
                    overlay=frame.copy()
                    for d in ds:
                        x1,y1,x2,y2=map(int,d.bbox_xyxy);cv2.rectangle(overlay,(x1,y1),(x2,y2),(255,170,20),2);cv2.putText(overlay,f'{d.class_name} {d.track_id or ""} {d.confidence:.2f}',(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,170,20),1)
                    for o in observations:
                        row=next(s for s in slots if s['id']==o.slot_id);pts=__import__('numpy').array(row['polygon'],dtype='int32')
                        color=(50,200,90) if o.state=='FREE' else (40,60,220) if o.state=='OCCUPIED' else (20,180,230)
                        cv2.polylines(overlay,[pts],True,color,2);x,y=pts[0];cv2.putText(overlay,f'{row["name"]}: {o.state}',(int(x),int(y-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
                else:
                    observations_raw=classical.process(frame);observations=[];overlay=frame.copy()
                    for raw in observations_raw:
                        observations.append(type('Obs',(),{'slot_id':raw['slot_id'],'state':raw['state'],'confidence':raw['confidence'],'track_id':None,'reason_code':'LOW_TRUST_CLASSICAL'})())
                        row=next(s for s in slots if s['id']==raw['slot_id']);pts=__import__('numpy').array(row['polygon'],dtype='int32');color=(50,200,90) if raw['state']=='FREE' else (40,60,220)
                        cv2.polylines(overlay,[pts],True,color,2);x,y=pts[0];cv2.putText(overlay,f'{row["name"]}: {raw["state"]} (LOW TRUST)',(int(x),int(y-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
                availability_changed=False
                with SessionFactory() as tx:
                    for o in observations:
                        slot=tx.scalar(select(ParkingSlot).where(ParkingSlot.public_id==o.slot_id))
                        if not slot:continue
                        old=slot.state
                        # Classical mode is low-trust, but explicitly labelled; eventing still records the fallback result.
                        if old!=o.state:
                            slot.state=o.state;slot.confidence=o.confidence;slot.reason_code=o.reason_code;slot.last_change_at=datetime.now(timezone.utc)
                            if old!='UNKNOWN' and o.state!='UNKNOWN':
                                tx.add(OccupancyEvent(lot_id=lot.id,slot_id=slot.id,old_state=old,new_state=o.state,source_run_id=job.public_id,data_origin=job.data_origin))
                                event_count+=1; availability_changed=True
                    tx.commit()
                if availability_changed and cfg.get('audio',{}).get('enabled',True):
                    # Announcements are generated only from confirmed occupancy transitions.
                    with SessionFactory() as tx:
                        free_count=tx.query(ParkingSlot).join(ParkingZone).filter(ParkingZone.lot_id==lot.id,ParkingSlot.active.is_(True),ParkingSlot.state=='FREE').count()
                    queued=announcement_queue.enqueue(f'Parking update. {free_count} spaces are currently available.', 'PARKING_AVAILABILITY_CHANGED', priority='NORMAL', payload={'lot_id':lot.public_id,'free_slots':free_count})
                    if queued.get('status')=='queued':
                        item=announcement_queue.pop(); engine=discover_tts(); audio_id=str(uuid.uuid4())
                        if engine:
                            audio_path=data_root()/'audio'/f'{audio_id}.wav'
                            try:
                                engine.synthesize(item['text'],audio_path,voice=cfg['audio'].get('voice',''),rate=cfg['audio'].get('rate',160),volume=cfg['audio'].get('volume',1.0))
                                status='synthesized'; rel=f'data/audio/{audio_id}.wav'; err=None
                            except Exception as audio_exc:
                                status='failed'; rel=None; err=f'{type(audio_exc).__name__}: {audio_exc}'
                        else:
                            status='unavailable'; rel=None; err='No offline TTS engine is installed.'
                        with SessionFactory() as tx:
                            tx.add(AudioEvent(public_id=audio_id,text=item['text'],status=status,engine=engine.name if engine else 'none',wav_relpath=rel,error=err,dedupe_key=item['key']))
                            tx.commit(); audio_event_count+=1
                writer.write(overlay);processed+=1
                if processed%5==0:
                    with SessionFactory() as tx:
                        j=tx.scalar(select(Job).where(Job.public_id==job_public_id))
                        if j and j.cancel_requested:
                            j.status='cancelled';j.finished_at=datetime.now(timezone.utc);tx.commit();break
                        if j:
                            j.progress=min(.99,frame_index/max(1,total));j.result_json=json.dumps({'processed_frames':processed,'detections':detections_total,'events':event_count,'detector_mode':detector_mode});tx.commit()
            frame_index+=1
        cap.release();writer.release()
        with SessionFactory() as tx:
            j=tx.scalar(select(Job).where(Job.public_id==job_public_id))
            if j and j.status!='cancelled':
                j.status='completed';j.progress=1.0;j.finished_at=datetime.now(timezone.utc)
                j.result_json=json.dumps({'processed_frames':processed,'source_frames':frame_index,'detections':detections_total,'occupancy_events':event_count,'audio_events':audio_event_count,'detector_mode':detector_mode,'low_trust':low_trust,'fallback_reason':fallback_reason if low_trust else None,'output_file':output_name,'processing_seconds':round(time.time()-start,2),'sample_fps':sample_fps})
            tx.commit()
    except Exception as exc:
        with SessionFactory() as tx:
            j=tx.scalar(select(Job).where(Job.public_id==job_public_id))
            if j:j.status='failed';j.error=f'{type(exc).__name__}: {exc}';j.finished_at=datetime.now(timezone.utc);tx.commit()
    finally: db.close()

def process_training_job(SessionFactory, job_public_id: str):
    from ..training.service import train_slot_classifier, train_slot_classifier_from_dataset, train_yolo_detector
    from ..db.models import TrainingRun, ModelVersion
    from ..core.config import project_root
    db=SessionFactory()
    try:
        j=db.scalar(select(Job).where(Job.public_id==job_public_id))
        if not j:return
        params=json.loads(j.params_json); task=params.get('task','toy_slot_classifier')
        j.status='running';j.started_at=datetime.now(timezone.utc);j.progress=.05;db.commit()
        if task=='toy_slot_classifier' or task=='slot_classifier':
            if params.get('dataset_id'):
                from ..db.models import Dataset
                ds=db.scalar(select(Dataset).where(Dataset.public_id==params['dataset_id']))
                if not ds: raise RuntimeError('Training dataset not found')
                result=train_slot_classifier_from_dataset(db,ds.id,seed=int(params.get('seed',7)))
            else:
                result=train_slot_classifier(seed=int(params.get('seed',7)),n_samples=int(params.get('samples',120)))
            rel=Path(result['model_path']).resolve().relative_to(project_root()).as_posix()
            model=ModelVersion(name='ParkSense Slot Occupancy Classifier',version=f"slot-{int(time.time())}",kind='custom',backend='sklearn_slot_classifier',task='slot_occupancy',weights_relpath=rel,checksum=__import__('hashlib').sha256(Path(result['model_path']).read_bytes()).hexdigest(),status='candidate',license_name='scikit-learn BSD-3-Clause',evaluation_json=json.dumps(result['metrics']))
            db.add(model)
            result['model_path']=rel
        elif task=='yolo_detector':
            result=train_yolo_detector(params['dataset_yaml'],params['base_weights'],data_root()/'models'/'training',epochs=int(params.get('epochs',2)),device=str(params.get('device','cpu')))
            best=Path(result['save_dir'])/'weights'/'best.pt'
            if best.exists():
                rel=best.resolve().relative_to(project_root()).as_posix()
                model=ModelVersion(name='ParkSense Custom Vehicle Detector',version=f"custom-{int(time.time())}",kind='fine_tuned',backend='ultralytics',task='vehicle_detection',weights_relpath=rel,checksum=__import__('hashlib').sha256(best.read_bytes()).hexdigest(),status='candidate',license_name='AGPL-3.0',evaluation_json=json.dumps(result.get('metrics',{})))
                db.add(model)
                result['model_path']=rel
            result['disclaimer']='Detector training executed by the installed optional Ultralytics package; verify its AGPL-3.0 licensing.'
        else:raise RuntimeError(f'Unsupported training task: {task}')
        tr=db.scalar(select(TrainingRun).where(TrainingRun.job_id==j.id))
        if tr:tr.metrics_json=json.dumps(result.get('metrics',{}))
        j.progress=1;j.status='completed';j.finished_at=datetime.now(timezone.utc);j.result_json=json.dumps(result);db.commit()
    except Exception as exc:
        db.rollback();j=db.scalar(select(Job).where(Job.public_id==job_public_id))
        if j:j.status='failed';j.error=f'{type(exc).__name__}: {exc}';j.finished_at=datetime.now(timezone.utc);db.commit()
    finally:db.close()

def run_worker(SessionFactory, poll_seconds=1.0, once=False):
    while True:
        db=SessionFactory()
        try:
            job=db.scalar(select(Job).where(Job.status=='queued').order_by(Job.created_at).limit(1))
            if job:
                jid=job.public_id; kind=job.type
                # SQLite conditional update keeps claims exclusive across worker processes.
                from sqlalchemy import update
                result=db.execute(update(Job).where(Job.id==job.id,Job.status=='queued').values(status='running',started_at=datetime.now(timezone.utc)))
                db.commit()
                if result.rowcount != 1: jid=None
            else: jid=None;kind=None
        finally: db.close()
        if jid:
            if kind=='video':process_video_job(SessionFactory,jid)
            elif kind=='training':process_training_job(SessionFactory,jid)
            else:
                with SessionFactory() as tx:
                    j=tx.scalar(select(Job).where(Job.public_id==jid))
                    if j:j.status='failed';j.error=f'No worker handler for job type {kind}';j.finished_at=datetime.now(timezone.utc);tx.commit()
        elif once:return
        else: time.sleep(poll_seconds)
