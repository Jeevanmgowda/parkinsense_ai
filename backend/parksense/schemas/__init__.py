from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class AuthCredentials(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


class CreateUserRequest(BaseModel):
    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=10, max_length=256)
    role: str = Field(default="viewer")


class CreateLotRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    location: str = Field(default="", max_length=255)


class CreateZoneRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class CreateSlotRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    polygon: list[list[float]] = Field(min_length=3)
    active: bool = True


class UpdateSlotRequest(BaseModel):
    name: str | None = None
    polygon: list[list[float]] | None = None
    active: bool | None = None


class CalibrationSlotItem(BaseModel):
    id: str | None = None
    name: str
    zone: str = "A"
    polygon: list[list[float]]
    active: bool = True


class SaveCalibrationRequest(BaseModel):
    frame_width: int = Field(default=1280, ge=1)
    frame_height: int = Field(default=720, ge=1)
    slots: list[CalibrationSlotItem] = Field(default_factory=list)


class VideoJobRequest(BaseModel):
    video_id: str
    lot_id: str | None = None
    sample_fps: float = Field(default=5.0, gt=0, le=60)
    backend: str | None = None
    allow_classical_fallback: bool = True
    device: str | None = None


class CreateDatasetRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    task: str = "vehicle_detection"
    format: str = "images"
    license: str = "unspecified"
    provenance: dict[str, Any] = Field(default_factory=dict)


class AnnotationItem(BaseModel):
    class_name: str
    bbox: list[float] = Field(min_length=4, max_length=4)


class SaveAnnotationsRequest(BaseModel):
    items: list[AnnotationItem] = Field(default_factory=list)


class SplitDatasetRequest(BaseModel):
    seed: int = 42


class TrainingRunRequest(BaseModel):
    task: str = "toy_slot_classifier"
    dataset_id: str | None = None
    seed: int = 7
    samples: int = Field(default=120, ge=20, le=50000)
    base_weights: str | None = None
    dataset_yaml: str | None = None
    epochs: int = Field(default=2, ge=1, le=300)


class RegisterModelRequest(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    version: str = Field(default="1.0.0", max_length=80)
    kind: str = "pretrained"
    backend: str = "torchvision"
    task: str = "vehicle_detection"
    weights_relpath: str | None = None
    license: str = "unknown"


class EvaluationRequest(BaseModel):
    model_id: str
    dataset_id: str
    confidence: float = Field(default=0.25, gt=0.0, lt=1.0)


class PredictionRequest(BaseModel):
    demo: bool = False
    lot_id: str | None = None


class AudioPreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    voice: str = ""
    rate: int = Field(default=160, ge=60, le=400)


class CameraStartRequest(BaseModel):
    lot_id: str | None = None
    device_index: int = Field(default=0, ge=0)
    allow_classical_fallback: bool = True


class LiveSimulationStartRequest(BaseModel):
    lot_id: str | None = None
    seed: int = 42
    duration_s: float = Field(default=90.0, ge=5.0, le=3600.0)
    speed: float = Field(default=4.0, ge=0.5, le=20.0)
    arrival_rate_per_min: float = Field(default=4.0, ge=0.1, le=60.0)
    audio_enabled: bool = True


class SimulationRunRequest(BaseModel):
    lot_id: str | None = None
    seed: int = 42
    slots: int = Field(default=10, ge=1, le=500)
    duration_s: int = Field(default=6, ge=1, le=600)
    fps: int = Field(default=6, ge=1, le=30)
