from __future__ import annotations

import hashlib
import json

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...core.hardware import resolve_device
from ...db.models import Dataset, Evaluation, Job, ModelVersion, TrainingRun, User
from ...evaluation.service import evaluate_detector_on_dataset
from ...schemas import EvaluationRequest, RegisterModelRequest, TrainingRunRequest
from ...services import settings_service
from ..deps import audit_event, auth_user, get_db, jload, job_payload, record_job, require_csrf, require_role

router = APIRouter(prefix="/api/v1", tags=["models"])


@router.post("/training/runs")
def start_training(
    payload: TrainingRunRequest,
    request: Request,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    task = payload.task
    if task not in {"toy_slot_classifier", "yolo_detector"}:
        raise HTTPException(422, "Unsupported training task")
    root = request.app.state.root
    cfg = settings_service.get(db)
    params = {
        "task": task,
        "dataset_id": payload.dataset_id,
        "seed": payload.seed,
        "samples": payload.samples,
        "epochs": payload.epochs,
        "base_weights": payload.base_weights,
        "dataset_yaml": payload.dataset_yaml,
        "device": resolve_device(cfg.get("device", "auto")),
    }
    ds = db.scalar(select(Dataset).where(Dataset.public_id == params["dataset_id"])) if params["dataset_id"] else None
    if params["dataset_id"] and not ds:
        raise HTTPException(404, "Training dataset not found")
    if task == "yolo_detector":
        if not params["base_weights"] or not params["dataset_yaml"]:
            raise HTTPException(422, "Vehicle-detector fine-tuning requires local base_weights and dataset_yaml paths")
        for raw_path in (params["base_weights"], params["dataset_yaml"]):
            p = (root / str(raw_path)).resolve()
            if root not in p.parents or not p.is_file():
                raise HTTPException(422, "Training paths must reference existing files inside the project directory")
        try:
            __import__("ultralytics")
        except Exception:
            raise HTTPException(
                409,
                "Optional Ultralytics package is not installed. Review AGPL-3.0 terms and install requirements/ml.txt first.",
            )
    job = record_job(db, "training", params, "synthetic_fixture" if task == "toy_slot_classifier" and not ds else "uploaded_dataset")
    tr = TrainingRun(job_id=job.id, dataset_id=ds.id if ds else None, task=task, spec_json=json.dumps(params))
    db.add(tr)
    db.commit()
    request.app.state.bus.publish_sync("training.queued", {"job_id": job.public_id, "task": task})
    return job_payload(job)


@router.get("/training/runs")
def training_runs(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
):
    return {
        "items": [
            {
                "id": r.public_id,
                "job_id": db.get(Job, r.job_id).public_id,
                "task": r.task,
                "spec": jload(r.spec_json),
                "metrics": jload(r.metrics_json),
            }
            for r in db.scalars(select(TrainingRun).order_by(desc(TrainingRun.created_at)).limit(limit))
        ]
    }


@router.get("/models")
def list_models(
    request: Request,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
):
    root = request.app.state.root
    return {
        "items": [
            {
                "id": m.public_id,
                "name": m.name,
                "version": m.version,
                "kind": m.kind,
                "backend": m.backend,
                "task": m.task,
                "status": m.status,
                "license": m.license_name,
                "evaluation": jload(m.evaluation_json),
                "weights_available": bool(m.weights_relpath and (root / m.weights_relpath).exists()),
            }
            for m in db.scalars(select(ModelVersion).order_by(desc(ModelVersion.created_at)).limit(limit))
        ]
    }


@router.post("/models")
def register_model(
    payload: RegisterModelRequest,
    request: Request,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    root = request.app.state.root
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "Model name is required")
    backend = payload.backend
    if backend not in {"torchvision", "ultralytics", "sklearn_slot_classifier"}:
        raise HTTPException(422, "Unsupported model backend")
    task = payload.task
    if task not in {"vehicle_detection", "slot_occupancy"}:
        raise HTTPException(422, "Unsupported model task")
    if backend == "sklearn_slot_classifier" and task != "slot_occupancy":
        raise HTTPException(422, "The scikit-learn slot classifier can only be registered for slot_occupancy")
    if backend in {"torchvision", "ultralytics"} and task != "vehicle_detection":
        raise HTTPException(422, "Vehicle detection backends must be registered for vehicle_detection")
    kind = payload.kind
    if kind not in {"pretrained", "fine_tuned", "custom"}:
        raise HTTPException(422, "Unsupported model kind")
    rel = payload.weights_relpath
    checksum = None
    if rel:
        p = (root / str(rel)).resolve()
        if root not in p.parents or not p.is_file():
            raise HTTPException(422, "Weights path must point to an existing file inside the project")
        checksum = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(root).as_posix()
    m = ModelVersion(
        name=name,
        version=payload.version,
        kind=kind,
        backend=backend,
        task=task,
        weights_relpath=rel,
        checksum=checksum,
        license_name=payload.license,
    )
    db.add(m)
    db.commit()
    db.refresh(m)
    return {"id": m.public_id, "name": m.name, "checksum": m.checksum}


@router.post("/models/{model_id}/activate")
def activate_model(
    model_id: str,
    request: Request,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    root = request.app.state.root
    m = db.scalar(select(ModelVersion).where(ModelVersion.public_id == model_id))
    if not m:
        raise HTTPException(404, "Model not found")

    if m.task == "vehicle_detection":
        if m.backend not in {"torchvision", "ultralytics"}:
            raise HTTPException(409, "Vehicle detection activation requires a torchvision or ultralytics model.")
        if m.status not in {"validated", "active"}:
            raise HTTPException(409, "Vehicle detector must be evaluated against a labelled test split before activation.")
        setting_key = "detector"
        setting_value = {"backend": m.backend, "model_id": m.public_id, "weights_path": m.weights_relpath}
    elif m.task == "slot_occupancy":
        if m.backend != "sklearn_slot_classifier":
            raise HTTPException(409, "Slot occupancy activation requires the sklearn_slot_classifier backend.")
        metrics = jload(m.evaluation_json)
        split_method = str(metrics.get("split_method", ""))
        grouped_test_ok = (
            split_method.startswith("ParkSense grouped")
            and int(metrics.get("train_samples", 0) or 0) > 0
            and int(metrics.get("test_samples", 0) or 0) > 0
            and int(metrics.get("train_groups", 0) or 0) > 0
            and int(metrics.get("test_groups", 0) or 0) > 0
        )
        if not grouped_test_ok:
            raise HTTPException(
                409,
                "Slot classifier needs held-out camera/day-group evaluation metrics before activation. Retrain using the grouped ParkSense split.",
            )
        if m.status not in {"candidate", "validated", "active"}:
            raise HTTPException(409, "Slot classifier is not in an activatable registry state.")
        setting_key = "occupancy_classifier"
        setting_value = {
            "backend": "sklearn_slot_classifier",
            "model_id": m.public_id,
            "weights_path": m.weights_relpath,
            "probability_threshold": 0.65,
            "occupy_seconds": 3.0,
            "free_seconds": 5.0,
        }
    else:
        raise HTTPException(409, f"Unsupported model task for activation: {m.task}")

    model_path = (root / m.weights_relpath).resolve() if m.weights_relpath else None
    if not model_path or root not in model_path.parents or not model_path.is_file():
        raise HTTPException(409, "Model weights are not available inside the project directory")

    for other in db.scalars(select(ModelVersion).where(ModelVersion.status == "active", ModelVersion.task == m.task)):
        if other.id != m.id:
            other.status = "candidate"
    m.status = "active"
    request.app.state.config = settings_service.set_key(db, setting_key, setting_value)
    audit_event(db, user, "model.activate", "model", {"model_id": m.public_id, "task": m.task, "backend": m.backend})
    db.commit()
    return {"activated": True, "id": m.public_id, "task": m.task, "setting": setting_key}


@router.post("/evaluations")
def evaluate_model(
    payload: EvaluationRequest,
    request: Request,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    root = request.app.state.root
    m = db.scalar(select(ModelVersion).where(ModelVersion.public_id == payload.model_id))
    d = db.scalar(select(Dataset).where(Dataset.public_id == payload.dataset_id))
    if not m:
        raise HTTPException(404, "Model not found")
    if not d:
        raise HTTPException(404, "Dataset not found")
    if m.task != "vehicle_detection":
        raise HTTPException(409, "Detection evaluation requires a vehicle-detection model")
    if d.task != "vehicle_detection":
        raise HTTPException(409, "Choose a dataset whose task is vehicle_detection")
    cfg = settings_service.get(db)
    try:
        device = resolve_device(cfg.get("device", "auto"))
        metrics = evaluate_detector_on_dataset(db, m, d, root, device, confidence=payload.confidence)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(409, f"Model inference/evaluation failed: {exc}")
    e = Evaluation(model_id=m.id, metrics_json=json.dumps(metrics))
    db.add(e)
    m.evaluation_json = json.dumps(metrics)
    m.status = "validated" if metrics.get("test_images_evaluated", 0) > 0 else "candidate"
    audit_event(db, user, "model.evaluate", "model", {"model_id": m.public_id, "dataset_id": d.public_id, "f1": metrics.get("f1")})
    db.commit()
    db.refresh(e)
    return {
        "id": e.public_id,
        "metrics": metrics,
        "validation_meaning": "Evaluated against this stored labelled test split; inspect metrics before operational use.",
    }
