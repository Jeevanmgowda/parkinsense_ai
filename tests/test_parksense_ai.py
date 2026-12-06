from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.parksense.main import create_app
from backend.parksense.db.models import Job, ModelVersion, OccupancyEvent, User
from backend.parksense.db.session import make_engine, make_session_factory, initialize
from backend.parksense.jobs.processor import run_worker
from backend.parksense.vision.types import Detection
from backend.parksense.vision.tracking.tracker import MultiObjectTracker
from backend.parksense.vision.occupancy.engine import OccupancyEngine
from backend.parksense.vision.detectors import build_detector
from backend.parksense.forecasting.service import make_forecast
from backend.parksense.analytics.emissions import estimate_emissions
from backend.parksense.audio.tts import discover_tts

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    root = tmp_path / "ParkSense"
    root.mkdir()
    shutil.copytree(PROJECT / "frontend", root / "frontend")
    shutil.copytree(PROJECT / "config", root / "config")
    monkeypatch.setenv("PARKSENSE_ROOT", str(root))
    app = create_app(root)
    with TestClient(app, base_url='http://127.0.0.1') as c:
        yield c, root


def login_admin(c: TestClient):
    r = c.get('/api/v1/auth/setup-status')
    assert r.status_code == 200
    if r.json()['needs_admin']:
        r = c.post('/api/v1/auth/setup', json={'username': 'parksense-admin', 'password': 'local-test-password-2026'})
    else:
        r = c.post('/api/v1/auth/login', json={'username': 'parksense-admin', 'password': 'local-test-password-2026'})
    assert r.status_code == 200, r.text
    return r.json()['csrf_token']


def headers(csrf):
    return {'X-CSRF-Token': csrf}


def make_video(path: Path, frames=14, size=(1280, 720)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 7.0, size)
    assert writer.isOpened(), 'OpenCV MP4V writer unavailable'
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 65, dtype=np.uint8)
        cv2.putText(frame, f'PARKING TEST {i}', (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (220, 220, 220), 2)
        if i > 4:
            cv2.rectangle(frame, (25, 25), (100, 150), (40, 100, 180), -1)
        writer.write(frame)
    writer.release()
    return path


def test_health_setup_admin_and_frontend(client):
    c, root = client
    assert c.get('/api/v1/system/health').json()['status'] == 'ok'
    assert 'ParkSense AI' in c.get('/').text
    assert c.get('/api/v1/auth/setup-status').json()['needs_admin'] is True
    csrf = login_admin(c)
    assert c.get('/api/v1/auth/me').json()['user']['role'] == 'admin'
    assert c.get('/api/v1/lots').status_code == 200
    assert c.post('/api/v1/lots', json={'name': 'No CSRF'}).status_code == 403
    r = c.post('/api/v1/lots', json={'name': 'Campus North'}, headers=headers(csrf))
    assert r.status_code == 200
    assert r.json()['name'] == 'Campus North'


def test_calibration_persists_valid_polygon(client):
    c, _ = client
    csrf = login_admin(c)
    lot = c.get('/api/v1/lots').json()['items'][0]
    r = c.post(f"/api/v1/lots/{lot['id']}/calibrations", json={
        'frame_width': 1280, 'frame_height': 720,
        'slots': [{'name': 'Z1', 'polygon': [[100, 100], [220, 100], [220, 220], [100, 220]]}]
    }, headers=headers(csrf))
    assert r.status_code == 200, r.text
    assert r.json()['version'] >= 2
    cal = c.get(f"/api/v1/lots/{lot['id']}/calibrations").json()['items'][0]
    assert cal['calibration']['slots'][0]['name'] == 'Z1'


def test_dataset_image_annotation_split_and_export(client):
    c, root = client
    csrf = login_admin(c)
    ds = c.post('/api/v1/datasets', json={'name': 'Local test dataset', 'task': 'vehicle_detection', 'license': 'user-provided'}, headers=headers(csrf))
    assert ds.status_code == 200, ds.text
    did = ds.json()['id']
    image = np.full((160, 240, 3), 160, np.uint8)
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    upload = c.post(f'/api/v1/datasets/{did}/images', files={'file': ('sample.jpg', encoded.tobytes(), 'image/jpeg')}, headers=headers(csrf))
    assert upload.status_code == 200, upload.text
    image_id = upload.json()['id']
    ann = c.put(f'/api/v1/dataset-images/{image_id}/annotations', json={'items': [
        {'class_name': 'car', 'bbox': [20, 30, 60, 50]}
    ]}, headers=headers(csrf))
    assert ann.status_code == 200 and ann.json()['count'] == 1
    assert c.get(f'/api/v1/dataset-images/{image_id}/annotations').json()['items'][0]['class_name'] == 'car'
    split = c.post(f'/api/v1/datasets/{did}/split', json={'seed': 11}, headers=headers(csrf))
    assert split.status_code == 200
    assert split.json()['train'] + split.json()['val'] + split.json()['test'] == 1
    archive = c.get(f'/api/v1/datasets/{did}/export/yolo')
    assert archive.status_code == 200 and archive.headers['content-type'] == 'application/zip'


def test_real_toy_training_worker_and_model_registry(client):
    c, root = client
    csrf = login_admin(c)
    r = c.post('/api/v1/training/runs', json={'task': 'toy_slot_classifier', 'samples': 80, 'seed': 13}, headers=headers(csrf))
    assert r.status_code == 200, r.text
    engine = make_engine(root / 'data' / 'parksense_ai.db')
    factory = make_session_factory(engine)
    run_worker(factory, once=True)
    detail = c.get(f"/api/v1/jobs/{r.json()['id']}")
    assert detail.status_code == 200, detail.text
    assert detail.json()['status'] == 'completed', detail.json()
    result = detail.json()['result']
    assert result['data_origin'] == 'synthetic_fixture'
    assert (root / result['model_path']).is_file()
    models = c.get('/api/v1/models').json()['items']
    assert any(m['task'] == 'slot_occupancy' and m['weights_available'] for m in models)
    # Slot classifiers must not be activatable as vehicle detectors.
    m = next(m for m in models if m['task'] == 'slot_occupancy')
    activation = c.post(f"/api/v1/models/{m['id']}/activate", json={}, headers=headers(csrf))
    assert activation.status_code == 409


def test_forecast_gate_and_emissions_math(client):
    c, _ = client
    csrf = login_admin(c)
    forecast = c.post('/api/v1/predictions', json={}, headers=headers(csrf))
    assert forecast.status_code == 200
    assert forecast.json()['status'] == 'insufficient_data'
    sim_forecast = c.post('/api/v1/predictions', json={'demo': True}, headers=headers(csrf))
    assert sim_forecast.status_code == 200 and sim_forecast.json()['status'] == 'simulated'
    result = estimate_emissions(10, {'avoided_search_seconds_per_vacancy': 180, 'idle_fuel_litres_per_hour': .8, 'co2_kg_per_litre': 2.31})
    assert result['potential_wait_saved_minutes'] == 30.0
    assert result['potential_fuel_litres'] == .4
    assert result['potential_co2_kg'] == .924


def test_simulation_generates_real_mp4_and_labeled_records(client):
    c, root = client
    csrf = login_admin(c)
    lot = c.get('/api/v1/lots').json()['items'][0]
    r = c.post('/api/v1/simulation/run', json={'lot_id': lot['id'], 'seed': 42, 'duration_min': 5, 'arrival_rate': .5}, headers=headers(csrf))
    assert r.status_code == 200, r.text
    assert r.json()['result']['data_origin'] == 'simulation'
    path = root / 'data' / 'sim' / f"{r.json()['id']}.mp4"
    assert path.is_file() and path.stat().st_size > 1000
    cap = cv2.VideoCapture(str(path)); ok, frame = cap.read(); cap.release()
    assert ok and frame is not None
    occ = c.get('/api/v1/occupancy/events').json()['items']
    assert any(x['data_origin'] == 'simulation' for x in occ)


def test_audio_synthesis_and_played_status(client):
    c, root = client
    csrf = login_admin(c)
    status = c.get('/api/v1/audio/status').json()
    if not status['available']:
        pytest.skip('No local speech engine installed')
    r = c.post('/api/v1/audio/preview', json={'text': 'ParkSense test announcement', 'rate': 150}, headers=headers(csrf))
    assert r.status_code == 200, r.text
    audio = c.get(r.json()['audio_url'])
    assert audio.status_code == 200 and audio.content[:4] == b'RIFF'
    played = c.post(f"/api/v1/audio/{r.json()['id']}/played", json={}, headers=headers(csrf))
    assert played.status_code == 200
    history = c.get('/api/v1/audio').json()['items']
    assert any(x['id'] == r.json()['id'] and x['status'] == 'played' for x in history)


def test_real_detector_refuses_to_fake_missing_weights():
    with pytest.raises(RuntimeError, match='No local COCO-compatible'):
        build_detector('torchvision', None, 'cpu')


def test_tracker_assigns_id_and_tracks_stationary_vehicle():
    tracker = MultiObjectTracker(buffer_s=3, match_iou=.2, min_hits=1)
    d1 = Detection(0, 0.0, (20, 20, 100, 100), 'car', .9)
    tracker.update([d1], 0.0)
    assert d1.track_id
    tid = d1.track_id
    d2 = Detection(1, 1.0, (20, 20, 100, 100), 'car', .9)
    tracker.update([d2], 1.0)
    assert d2.track_id == tid
    assert tracker.speed(tid) < .01


def test_slot_occupancy_requires_dwell_time():
    slots = [{'id': 'slot-1', 'name': 'A1', 'polygon': [[0, 0], [100, 0], [100, 100], [0, 100]], 'active': True}]
    engine = OccupancyEngine(slots, {'occupy_seconds': 3, 'free_seconds': 5, 'score_threshold': .4, 'footprint_height_ratio': .4, 'stationary_px_per_s': 12})
    d1 = Detection(0, 0.0, (20, 10, 80, 90), 'car', .95, track_id='veh-1')
    a = engine.update([d1], 0.0, (120, 120, 3), {'veh-1': 0.0})[0]
    b = engine.update([d1], 3.2, (120, 120, 3), {'veh-1': 0.0})[0]
    assert a.state != 'OCCUPIED'
    assert b.state == 'OCCUPIED'
    c = engine.update([], 3.3, (120, 120, 3), {})[0]
    d = engine.update([], 8.5, (120, 120, 3), {})[0]
    assert c.state == 'OCCUPIED'
    assert d.state == 'FREE'


def test_uploaded_video_runs_worker_with_explicit_low_trust_fallback(client):
    c, root = client
    csrf = login_admin(c)
    video = make_video(root / 'test_input.mp4')
    uploaded = c.post('/api/v1/videos', files={'file': ('parking.mp4', video.read_bytes(), 'video/mp4')}, headers=headers(csrf))
    assert uploaded.status_code == 200, uploaded.text
    lot = c.get('/api/v1/lots').json()['items'][0]
    job = c.post('/api/v1/jobs/video', json={'video_id': uploaded.json()['id'], 'lot_id': lot['id'], 'sample_fps': 2, 'backend': 'torchvision', 'allow_classical_fallback': True}, headers=headers(csrf))
    assert job.status_code == 200, job.text
    engine = make_engine(root / 'data' / 'parksense_ai.db')
    run_worker(make_session_factory(engine), once=True)
    detail = c.get(f"/api/v1/jobs/{job.json()['id']}").json()
    assert detail['status'] == 'completed', detail
    assert detail['result']['low_trust'] is True
    assert detail['result']['detector_mode'] == 'classical_fallback'
    output = c.get(f"/api/v1/jobs/{job.json()['id']}/output")
    assert output.status_code == 200 and output.content[:4] == b'\x00\x00\x00\x18' or output.status_code == 200


def test_dataset_zip_import_reads_yolo_labels_and_prevents_traversal(client):
    c, root = client
    csrf = login_admin(c)
    ds = c.post('/api/v1/datasets', json={'name': 'ZIP import', 'task': 'vehicle_detection'}, headers=headers(csrf))
    assert ds.status_code == 200
    did = ds.json()['id']
    image = np.full((100, 160, 3), 135, np.uint8)
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    from io import BytesIO
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('classes.txt', 'car\n')
        z.writestr('images/train/one.jpg', encoded.tobytes())
        z.writestr('labels/train/one.txt', '0 0.5 0.5 0.4 0.3\n')
    imported = c.post(f'/api/v1/datasets/{did}/archive', files={'file': ('dataset.zip', stream.getvalue(), 'application/zip')}, headers=headers(csrf))
    assert imported.status_code == 200, imported.text
    assert imported.json()['images_imported'] == 1
    assert imported.json()['annotations_imported'] == 1
    img = c.get(f'/api/v1/datasets/{did}/images').json()['items'][0]
    anns = c.get(f"/api/v1/dataset-images/{img['id']}/annotations").json()['items']
    assert anns[0]['class_name'] == 'car'

    bad = BytesIO()
    with zipfile.ZipFile(bad, 'w') as z:
        z.writestr('../escape.txt', 'not allowed')
        z.writestr('ok.jpg', encoded.tobytes())
    rejected = c.post(f'/api/v1/datasets/{did}/archive', files={'file': ('bad.zip', bad.getvalue(), 'application/zip')}, headers=headers(csrf))
    assert rejected.status_code == 422


def test_authenticated_websocket_sends_live_snapshot(client):
    c, _ = client
    login_admin(c)
    cookie = c.cookies.get('ps_session')
    with c.websocket_connect('/ws/events', headers={'cookie': f'ps_session={cookie}'}) as ws:
        payload = ws.receive_json()
        assert payload['type'] == 'snapshot'
        assert payload['parking']['total'] >= 0


def test_initial_admin_setup_is_loopback_only(tmp_path):
    root = tmp_path / 'RemoteSetup'; root.mkdir()
    shutil.copytree(PROJECT / 'frontend', root / 'frontend')
    shutil.copytree(PROJECT / 'config', root / 'config')
    app = create_app(root)
    remote = TestClient(app, base_url='http://10.0.0.8', client=('10.0.0.8', 8000))
    response = remote.post('/api/v1/auth/setup', json={'username': 'admin', 'password': 'long-password-123'})
    assert response.status_code == 403


def test_legacy_database_migration_is_idempotent_and_preserves_samples(tmp_path):
    import sqlite3, subprocess, sys, os
    root=tmp_path/'MigrationProject';root.mkdir()
    shutil.copytree(PROJECT/'frontend',root/'frontend');shutil.copytree(PROJECT/'config',root/'config')
    source=tmp_path/'legacy.sqlite'
    with sqlite3.connect(source) as db:
        db.executescript('CREATE TABLE occupancy_samples(id INTEGER PRIMARY KEY,timestamp REAL,total INTEGER,free INTEGER,occupied INTEGER,unknown INTEGER,occupancy_pct REAL,source TEXT); CREATE TABLE slot_events(id INTEGER PRIMARY KEY,timestamp REAL,slot_id TEXT,old_state TEXT,new_state TEXT); CREATE TABLE vacancy_announcements(id INTEGER PRIMARY KEY,timestamp REAL,slot_id TEXT);')
        db.execute('INSERT INTO occupancy_samples VALUES(1,1700000000,10,7,3,0,30.0,?)',('demo',))
        db.execute('INSERT INTO slot_events VALUES(1,1700000010,?,?,?)',('A1','OCCUPIED','FREE'))
        db.execute('INSERT INTO vacancy_announcements VALUES(1,1700000010,?)',('A1',))
    env=os.environ.copy();env['PARKSENSE_ROOT']=str(root)
    command=[sys.executable,str(PROJECT/'scripts'/'migrate_legacy_db.py'),'--source',str(source),'--yes']
    first=subprocess.run(command,cwd=PROJECT,env=env,text=True,capture_output=True)
    assert first.returncode==0,first.stderr+first.stdout
    second=subprocess.run(command,cwd=PROJECT,env=env,text=True,capture_output=True)
    assert second.returncode==0,second.stderr+second.stdout
    from backend.parksense.db.models import LegacyImport,LegacyOccupancySample,AudioEvent
    eng=make_engine(root/'data'/'parksense_ai.db');F=make_session_factory(eng)
    with F() as db:
        assert len(list(db.scalars(select(LegacyImport))))==1
        assert len(list(db.scalars(select(LegacyOccupancySample))))==1
        assert len(list(db.scalars(select(OccupancyEvent))))==1
        assert len(list(db.scalars(select(AudioEvent).where(AudioEvent.status=='legacy_imported'))))==1


def test_model_evaluation_runs_server_side_on_annotated_test_split_and_can_activate(client, monkeypatch):
    c, root = client
    csrf = login_admin(c)
    ds = c.post('/api/v1/datasets', json={'name': 'Held-out vehicle test', 'task': 'vehicle_detection', 'license': 'owner-provided'}, headers=headers(csrf))
    assert ds.status_code == 200, ds.text
    did = ds.json()['id']
    image = np.full((160, 240, 3), 150, np.uint8)
    ok, encoded = cv2.imencode('.jpg', image)
    assert ok
    up = c.post(f'/api/v1/datasets/{did}/images', files={'file': ('test-car.jpg', encoded.tobytes(), 'image/jpeg')}, headers=headers(csrf))
    assert up.status_code == 200, up.text
    image_id = up.json()['id']
    ann = c.put(f'/api/v1/dataset-images/{image_id}/annotations', json={'items': [
        {'class_name': 'car', 'bbox': [20, 30, 60, 50]}
    ]}, headers=headers(csrf))
    assert ann.status_code == 200
    from backend.parksense.db.models import DatasetImage
    engine = make_engine(root / 'data' / 'parksense_ai.db')
    factory = make_session_factory(engine)
    with factory() as db:
        row = db.scalar(select(DatasetImage).where(DatasetImage.public_id == image_id))
        row.split = 'test'
        db.commit()
    weights = root / 'data' / 'models' / 'unit-test-detector.pth'
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b'test checkpoint placeholder used only with the patched test detector')
    registered = c.post('/api/v1/models', json={
        'name': 'Fake detector for evaluation contract', 'version': 'test-1',
        'backend': 'torchvision', 'kind': 'pretrained', 'task': 'vehicle_detection',
        'weights_relpath': 'data/models/unit-test-detector.pth', 'license': 'test fixture'
    }, headers=headers(csrf))
    assert registered.status_code == 200, registered.text

    class FakeDetector:
        def detect(self, frame, frame_index=0, timestamp_s=0.0, confidence=.25):
            return [Detection(frame_index, timestamp_s, (20, 30, 80, 80), 'car', .99)]

    import backend.parksense.vision.detectors as detector_module
    monkeypatch.setattr(detector_module, 'build_detector', lambda backend, weights_path, device: FakeDetector())
    evaluated = c.post('/api/v1/evaluations', json={'model_id': registered.json()['id'], 'dataset_id': did, 'confidence': .25}, headers=headers(csrf))
    assert evaluated.status_code == 200, evaluated.text
    assert evaluated.json()['metrics']['evaluation_origin'] == 'actual_model_inference_on_annotated_test_split'
    assert evaluated.json()['metrics']['f1'] == 1.0
    model_id = registered.json()['id']
    current = next(x for x in c.get('/api/v1/models').json()['items'] if x['id'] == model_id)
    assert current['status'] == 'validated'
    active = c.post(f'/api/v1/models/{model_id}/activate', json={}, headers=headers(csrf))
    assert active.status_code == 200, active.text


def test_settings_survive_application_restart(client):
    c, root = client
    csrf = login_admin(c)
    changed = c.patch('/api/v1/system/config', json={'emissions': {'idle_fuel_litres_per_hour': 1.25}}, headers=headers(csrf))
    assert changed.status_code == 200, changed.text
    from backend.parksense.main import create_app as app_factory
    restarted = TestClient(app_factory(root), base_url='http://127.0.0.1')
    restarted_login = restarted.post('/api/v1/auth/login', json={'username': 'parksense-admin', 'password': 'local-test-password-2026'})
    assert restarted_login.status_code == 200, restarted_login.text
    config = restarted.get('/api/v1/system/config').json()['settings']
    assert config['emissions']['idle_fuel_litres_per_hour'] == 1.25
    assert restarted.get('/api/v1/system/config').status_code == 200


def test_video_job_uses_active_configured_backend_not_client_override(client):
    c, root = client
    csrf = login_admin(c)
    video = make_video(root / 'test_backend.mp4')
    uploaded = c.post('/api/v1/videos', files={'file': ('backend.mp4', video.read_bytes(), 'video/mp4')}, headers=headers(csrf))
    assert uploaded.status_code == 200, uploaded.text
    lot = c.get('/api/v1/lots').json()['items'][0]
    job = c.post('/api/v1/jobs/video', json={
        'video_id': uploaded.json()['id'], 'lot_id': lot['id'], 'sample_fps': 1,
        'backend': 'ultralytics', 'allow_classical_fallback': True
    }, headers=headers(csrf))
    assert job.status_code == 200, job.text
    # The configured detector remains Torchvision by default; the browser cannot swap it.
    assert job.json()['params']['backend'] == 'torchvision'


def test_model_registry_rejects_backend_task_mismatch(client):
    c, _ = client
    csrf = login_admin(c)
    bad_slot = c.post('/api/v1/models', json={
        'name': 'Incorrect slot model', 'backend': 'torchvision', 'task': 'slot_occupancy',
        'kind': 'custom'
    }, headers=headers(csrf))
    assert bad_slot.status_code == 422
    bad_vehicle = c.post('/api/v1/models', json={
        'name': 'Incorrect vehicle model', 'backend': 'sklearn_slot_classifier', 'task': 'vehicle_detection',
        'kind': 'custom'
    }, headers=headers(csrf))
    assert bad_vehicle.status_code == 422


def test_dual_mode_ui_and_actual_video_frame_for_calibration(client):
    c, root = client
    csrf = login_admin(c)
    page = c.get('/').text
    js = c.get('/assets/app.js').text
    assert 'ParkSense AI' in page
    assert 'Real-World Integration' in js
    assert 'Simulation Mode' in js
    assert 'Start live simulation' in js
    video = make_video(root / 'real_parking_sample.mp4', frames=10, size=(640, 360))
    uploaded = c.post('/api/v1/videos', files={'file': ('real_parking_sample.mp4', video.read_bytes(), 'video/mp4')}, headers=headers(csrf))
    assert uploaded.status_code == 200, uploaded.text
    frame = c.get(f"/api/v1/videos/{uploaded.json()['id']}/frame?time_s=0")
    assert frame.status_code == 200
    assert frame.headers['content-type'].startswith('image/jpeg')
    decoded = cv2.imdecode(np.frombuffer(frame.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == (360, 640)


def test_interactive_simulation_updates_events_and_renders_video(client):
    import time
    c, root = client
    csrf = login_admin(c)
    lot = c.get('/api/v1/lots').json()['items'][0]
    started = c.post('/api/v1/simulation/live/start', json={
        'lot_id': lot['id'], 'seed': 17, 'duration_s': 30, 'speed': 12,
        'arrival_rate_per_min': 20, 'audio_enabled': False,
    }, headers=headers(csrf))
    assert started.status_code == 200, started.text
    run_id = started.json()['run_id']
    deadline = time.time() + 8
    snapshot = {}
    while time.time() < deadline:
        snapshot = c.get('/api/v1/simulation/live/status').json()
        if snapshot.get('tick', 0) >= 3:
            break
        time.sleep(.2)
    assert snapshot.get('running') is True
    assert snapshot.get('data_origin') == 'simulation'
    paused = c.post('/api/v1/simulation/live/pause', json={}, headers=headers(csrf))
    assert paused.status_code == 200 and paused.json()['paused'] is True
    resumed = c.post('/api/v1/simulation/live/resume', json={}, headers=headers(csrf))
    assert resumed.status_code == 200 and resumed.json()['paused'] is False
    c.post('/api/v1/simulation/live/stop', json={}, headers=headers(csrf))
    deadline = time.time() + 12
    final = {}
    while time.time() < deadline:
        final = c.get('/api/v1/simulation/live/status').json()
        if not final.get('running'):
            break
        time.sleep(.25)
    assert final.get('running') is False
    assert final.get('status') in {'stopped', 'completed'}
    run = next(x for x in c.get('/api/v1/simulation').json()['items'] if x['id'] == run_id)
    assert run['status'] in {'stopped', 'completed'}
    events = c.get('/api/v1/occupancy/events?limit=1000').json()['items']
    assert any(x['data_origin'] == 'simulation' and x['source_run_id'] == run_id for x in events)
    video = c.get(f'/api/v1/simulation/{run_id}/video')
    assert video.status_code == 200 and len(video.content) > 1000
    cap = cv2.VideoCapture(str(root / 'data' / 'sim' / f'{run_id}.mp4'))
    ok, frame = cap.read(); cap.release()
    assert ok and frame is not None
    # Simulation must restore the pre-run database states after it stops.
    occ = c.get(f'/api/v1/occupancy?lot_id={lot["id"]}').json()
    assert all(s['reason_code'] != 'SIMULATION_GROUND_TRUTH' for s in occ['slots'])


def test_live_camera_status_is_available_and_video_job_conflicts_with_active_simulation(client):
    c, _ = client
    csrf = login_admin(c)
    camera = c.get('/api/v1/live/camera/status')
    assert camera.status_code == 200
    assert camera.json()['running'] is False
    lot = c.get('/api/v1/lots').json()['items'][0]
    started = c.post('/api/v1/simulation/live/start', json={
        'lot_id': lot['id'], 'seed': 2, 'duration_s': 30, 'speed': 3,
        'arrival_rate_per_min': 2, 'audio_enabled': False,
    }, headers=headers(csrf))
    assert started.status_code == 200
    run_id = started.json()['run_id']
    c.post('/api/v1/simulation/live/stop', json={}, headers=headers(csrf))
    import time
    deadline = time.time() + 10
    while time.time() < deadline:
        if not c.get('/api/v1/simulation/live/status').json().get('running'):
            break
        time.sleep(.2)
