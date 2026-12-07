from __future__ import annotations
from datetime import datetime, timezone
import uuid
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONType = JSON().with_variant(JSONB(), "postgresql")

def now_utc(): return datetime.now(timezone.utc)
def uid(): return str(uuid.uuid4())
class Base(DeclarativeBase): pass

class User(Base):
    __tablename__='users'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    username: Mapped[str]=mapped_column(String(80),unique=True,index=True)
    password_hash: Mapped[str]=mapped_column(String(255))
    role: Mapped[str]=mapped_column(String(20),default='admin')
    active: Mapped[bool]=mapped_column(Boolean,default=True)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    last_login: Mapped[datetime|None]=mapped_column(DateTime(timezone=True),nullable=True)

class Session(Base):
    __tablename__='sessions'
    token_hash: Mapped[str]=mapped_column(String(64),primary_key=True)
    csrf_hash: Mapped[str]=mapped_column(String(64))
    user_id: Mapped[int]=mapped_column(ForeignKey('users.id',ondelete='CASCADE'),index=True)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    expires_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),index=True)
    user: Mapped[User]=relationship()

class AuditLog(Base):
    __tablename__='audit_log'
    id: Mapped[int]=mapped_column(primary_key=True)
    actor_user_id: Mapped[int|None]=mapped_column(ForeignKey('users.id'),nullable=True)
    action: Mapped[str]=mapped_column(String(120))
    entity: Mapped[str]=mapped_column(String(120),default='')
    details_json: Mapped[str]=mapped_column(Text,default='{}')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc,index=True)

class ParkingLot(Base):
    __tablename__='parking_lots'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    name: Mapped[str]=mapped_column(String(120))
    location: Mapped[str]=mapped_column(String(255),default='')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    zones: Mapped[list['ParkingZone']]=relationship(back_populates='lot',cascade='all, delete-orphan')

class ParkingZone(Base):
    __tablename__='parking_zones'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    lot_id: Mapped[int]=mapped_column(ForeignKey('parking_lots.id',ondelete='CASCADE'),index=True)
    name: Mapped[str]=mapped_column(String(120))
    lot: Mapped[ParkingLot]=relationship(back_populates='zones')
    slots: Mapped[list['ParkingSlot']]=relationship(back_populates='zone',cascade='all, delete-orphan')
    __table_args__=(UniqueConstraint('lot_id','name'),)

class ParkingSlot(Base):
    __tablename__='parking_slots'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    zone_id: Mapped[int]=mapped_column(ForeignKey('parking_zones.id',ondelete='CASCADE'),index=True)
    name: Mapped[str]=mapped_column(String(80))
    polygon_json: Mapped[str]=mapped_column(Text)
    active: Mapped[bool]=mapped_column(Boolean,default=True)
    state: Mapped[str]=mapped_column(String(16),default='UNKNOWN')
    confidence: Mapped[float|None]=mapped_column(Float,nullable=True)
    reason_code: Mapped[str]=mapped_column(String(80),default='NO_CALIBRATION')
    last_change_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    zone: Mapped[ParkingZone]=relationship(back_populates='slots')
    __table_args__=(UniqueConstraint('zone_id','name'),)

class CalibrationVersion(Base):
    __tablename__='calibration_versions'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    lot_id: Mapped[int]=mapped_column(ForeignKey('parking_lots.id',ondelete='CASCADE'),index=True)
    version: Mapped[int]=mapped_column(Integer)
    calibration_json: Mapped[str]=mapped_column(Text)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    __table_args__=(UniqueConstraint('lot_id','version'),)

class VideoFile(Base):
    __tablename__='video_files'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    original_name: Mapped[str]=mapped_column(String(255))
    storage_name: Mapped[str]=mapped_column(String(100),unique=True)
    sha256: Mapped[str]=mapped_column(String(64),index=True)
    size_bytes: Mapped[int]=mapped_column(Integer)
    width: Mapped[int|None]=mapped_column(Integer,nullable=True)
    height: Mapped[int|None]=mapped_column(Integer,nullable=True)
    fps: Mapped[float|None]=mapped_column(Float,nullable=True)
    frame_count: Mapped[int|None]=mapped_column(Integer,nullable=True)
    duration_s: Mapped[float|None]=mapped_column(Float,nullable=True)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class ImageFile(Base):
    __tablename__='image_files'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    original_name: Mapped[str]=mapped_column(String(255))
    storage_name: Mapped[str]=mapped_column(String(100),unique=True)
    sha256: Mapped[str]=mapped_column(String(64),index=True)
    size_bytes: Mapped[int]=mapped_column(Integer)
    width: Mapped[int]=mapped_column(Integer); height: Mapped[int]=mapped_column(Integer)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class Job(Base):
    __tablename__='jobs'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True,index=True)
    type: Mapped[str]=mapped_column(String(40),index=True)
    status: Mapped[str]=mapped_column(String(20),default='queued',index=True)
    progress: Mapped[float]=mapped_column(Float,default=0.0)
    params_json: Mapped[str]=mapped_column(Text,default='{}')
    result_json: Mapped[str]=mapped_column(Text,default='{}')
    error: Mapped[str|None]=mapped_column(Text,nullable=True)
    cancel_requested: Mapped[bool]=mapped_column(Boolean,default=False)
    data_origin: Mapped[str]=mapped_column(String(30),default='uploaded_video')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc,index=True)
    started_at: Mapped[datetime|None]=mapped_column(DateTime(timezone=True),nullable=True)
    finished_at: Mapped[datetime|None]=mapped_column(DateTime(timezone=True),nullable=True)

class OccupancyEvent(Base):
    __tablename__='occupancy_events'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    lot_id: Mapped[int]=mapped_column(ForeignKey('parking_lots.id'),index=True)
    slot_id: Mapped[int]=mapped_column(ForeignKey('parking_slots.id'),index=True)
    old_state: Mapped[str]=mapped_column(String(16)); new_state: Mapped[str]=mapped_column(String(16))
    source_run_id: Mapped[str|None]=mapped_column(String(36),nullable=True)
    data_origin: Mapped[str]=mapped_column(String(30),default='uploaded_video')
    timestamp: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc,index=True)

class ParkingSession(Base):
    __tablename__='parking_sessions'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    slot_id: Mapped[int]=mapped_column(ForeignKey('parking_slots.id'),index=True)
    track_id: Mapped[str|None]=mapped_column(String(80),nullable=True)
    started_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    ended_at: Mapped[datetime|None]=mapped_column(DateTime(timezone=True),nullable=True)
    censored: Mapped[bool]=mapped_column(Boolean,default=False)
    data_origin: Mapped[str]=mapped_column(String(30),default='uploaded_video')

class Dataset(Base):
    __tablename__='datasets'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    name: Mapped[str]=mapped_column(String(160))
    task: Mapped[str]=mapped_column(String(40),default='vehicle_detection')
    format: Mapped[str]=mapped_column(String(40),default='images')
    version: Mapped[int]=mapped_column(Integer,default=1)
    provenance_json: Mapped[str]=mapped_column(Text,default='{}')
    license_name: Mapped[str]=mapped_column(String(120),default='unspecified')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class DatasetImage(Base):
    __tablename__='dataset_images'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    dataset_id: Mapped[int]=mapped_column(ForeignKey('datasets.id',ondelete='CASCADE'),index=True)
    image_id: Mapped[int|None]=mapped_column(ForeignKey('image_files.id'),nullable=True)
    storage_name: Mapped[str]=mapped_column(String(100))
    width: Mapped[int]=mapped_column(Integer); height: Mapped[int]=mapped_column(Integer)
    split: Mapped[str]=mapped_column(String(16),default='unassigned')
    group_key: Mapped[str]=mapped_column(String(120),default='')

class Annotation(Base):
    __tablename__='annotations'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    image_row_id: Mapped[int]=mapped_column(ForeignKey('dataset_images.id',ondelete='CASCADE'),index=True)
    class_name: Mapped[str]=mapped_column(String(80))
    bbox_json: Mapped[str]=mapped_column(Text)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class TrainingRun(Base):
    __tablename__='training_runs'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    job_id: Mapped[int]=mapped_column(ForeignKey('jobs.id'),index=True)
    dataset_id: Mapped[int|None]=mapped_column(ForeignKey('datasets.id'),nullable=True)
    task: Mapped[str]=mapped_column(String(40))
    spec_json: Mapped[str]=mapped_column(Text)
    metrics_json: Mapped[str]=mapped_column(Text,default='{}')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class ModelVersion(Base):
    __tablename__='model_versions'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    name: Mapped[str]=mapped_column(String(160))
    version: Mapped[str]=mapped_column(String(80))
    kind: Mapped[str]=mapped_column(String(24),default='pretrained')
    backend: Mapped[str]=mapped_column(String(40))
    task: Mapped[str]=mapped_column(String(40),default='vehicle_detection')
    weights_relpath: Mapped[str|None]=mapped_column(String(500),nullable=True)
    checksum: Mapped[str|None]=mapped_column(String(64),nullable=True)
    status: Mapped[str]=mapped_column(String(20),default='candidate')
    license_name: Mapped[str]=mapped_column(String(120),default='unknown')
    evaluation_json: Mapped[str]=mapped_column(Text,default='{}')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)
    __table_args__=(UniqueConstraint('name','version'),)

class Evaluation(Base):
    __tablename__='evaluations'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    model_id: Mapped[int]=mapped_column(ForeignKey('model_versions.id'),index=True)
    metrics_json: Mapped[str]=mapped_column(Text)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class Forecast(Base):
    __tablename__='forecasts'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    kind: Mapped[str]=mapped_column(String(20),default='forecast')
    data_origin: Mapped[str]=mapped_column(String(30),default='live_camera')
    payload_json: Mapped[str]=mapped_column(Text)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class AudioEvent(Base):
    __tablename__='audio_events'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    text: Mapped[str]=mapped_column(Text)
    status: Mapped[str]=mapped_column(String(24))
    engine: Mapped[str]=mapped_column(String(40),default='none')
    wav_relpath: Mapped[str|None]=mapped_column(String(500),nullable=True)
    error: Mapped[str|None]=mapped_column(Text,nullable=True)
    dedupe_key: Mapped[str|None]=mapped_column(String(160),nullable=True)
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class SimulationRun(Base):
    __tablename__='simulation_runs'
    id: Mapped[int]=mapped_column(primary_key=True)
    public_id: Mapped[str]=mapped_column(String(36),default=uid,unique=True)
    seed: Mapped[int]=mapped_column(Integer)
    scenario_json: Mapped[str]=mapped_column(Text)
    result_json: Mapped[str]=mapped_column(Text,default='{}')
    status: Mapped[str]=mapped_column(String(20),default='completed')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)

class Setting(Base):
    __tablename__='settings'
    key: Mapped[str]=mapped_column(String(120),primary_key=True)
    value_json: Mapped[str]=mapped_column(Text)
    updated_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc,onupdate=now_utc)

Index('ix_occupancy_events_timestamp_origin','occupancy_events.timestamp','occupancy_events.data_origin')


class LegacyOccupancySample(Base):
    __tablename__='legacy_occupancy_samples'
    id: Mapped[int]=mapped_column(primary_key=True)
    source_hash: Mapped[str]=mapped_column(String(64),index=True)
    legacy_id: Mapped[str]=mapped_column(String(80),default='')
    timestamp: Mapped[datetime]=mapped_column(DateTime(timezone=True),index=True)
    total: Mapped[int]=mapped_column(Integer)
    free: Mapped[int]=mapped_column(Integer)
    occupied: Mapped[int]=mapped_column(Integer)
    unknown: Mapped[int]=mapped_column(Integer)
    occupancy_pct: Mapped[float]=mapped_column(Float)
    source: Mapped[str]=mapped_column(String(40),default='legacy_import')

class LegacyImport(Base):
    __tablename__='legacy_imports'
    id: Mapped[int]=mapped_column(primary_key=True)
    source_hash: Mapped[str]=mapped_column(String(64),unique=True,index=True)
    source_path: Mapped[str]=mapped_column(String(500))
    report_json: Mapped[str]=mapped_column(Text)
    imported_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=now_utc)


class OccupancySnapshot(Base):
    __tablename__ = 'occupancy_snapshots'
    id: Mapped[int] = mapped_column(primary_key=True)
    public_id: Mapped[str] = mapped_column(String(36), default=uid, unique=True)
    lot_id: Mapped[int] = mapped_column(ForeignKey('parking_lots.id', ondelete='CASCADE'), index=True)
    free: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    occupancy_pct: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(40), default='video')
    data_origin: Mapped[str] = mapped_column(String(30), default='uploaded_video')
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


class EmissionSaving(Base):
    __tablename__ = 'emission_savings'
    id: Mapped[int] = mapped_column(primary_key=True)
    public_id: Mapped[str] = mapped_column(String(36), default=uid, unique=True)
    lot_id: Mapped[int] = mapped_column(ForeignKey('parking_lots.id', ondelete='CASCADE'), index=True)
    slot_id: Mapped[int | None] = mapped_column(ForeignKey('parking_slots.id', ondelete='SET NULL'), nullable=True, index=True)
    search_seconds_unguided: Mapped[float] = mapped_column(Float)
    search_seconds_guided: Mapped[float] = mapped_column(Float)
    fuel_litres_saved: Mapped[float] = mapped_column(Float)
    co2_kg_saved: Mapped[float] = mapped_column(Float)
    data_origin: Mapped[str] = mapped_column(String(30), default='uploaded_video')
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


class ScenarioRun(Base):
    __tablename__ = 'scenario_runs'
    id: Mapped[int] = mapped_column(primary_key=True)
    public_id: Mapped[str] = mapped_column(String(36), default=uid, unique=True)
    lot_id: Mapped[int | None] = mapped_column(ForeignKey('parking_lots.id', ondelete='SET NULL'), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(160), default='Scenario')
    params_json: Mapped[dict] = mapped_column(JSONType, default=dict)
    guided_json: Mapped[dict] = mapped_column(JSONType, default=dict)
    unguided_json: Mapped[dict] = mapped_column(JSONType, default=dict)
    savings_json: Mapped[dict] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


class Alert(Base):
    __tablename__ = 'alerts'
    id: Mapped[int] = mapped_column(primary_key=True)
    public_id: Mapped[str] = mapped_column(String(36), default=uid, unique=True)
    lot_id: Mapped[int | None] = mapped_column(ForeignKey('parking_lots.id', ondelete='CASCADE'), nullable=True, index=True)
    level: Mapped[str] = mapped_column(String(20), default='info')
    category: Mapped[str] = mapped_column(String(40), default='system')
    message: Mapped[str] = mapped_column(Text)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


Index('ix_occupancy_events_lot_timestamp', 'occupancy_events.lot_id', 'occupancy_events.timestamp')
Index('ix_occupancy_events_slot_timestamp', 'occupancy_events.slot_id', 'occupancy_events.timestamp')
Index('ix_occupancy_snapshots_lot_created', 'occupancy_snapshots.lot_id', 'occupancy_snapshots.created_at')
Index('ix_emission_savings_lot_created', 'emission_savings.lot_id', 'emission_savings.created_at')
