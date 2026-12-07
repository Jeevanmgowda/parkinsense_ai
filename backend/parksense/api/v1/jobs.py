from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...core.hardware import resolve_device
from ...core.paths import data_root
from ...db.models import Job, User, VideoFile
from ...schemas import VideoJobRequest
from ...services import settings_service
from ..deps import audit_event, auth_user, get_db, get_lot, jload, job_payload, record_job, require_csrf, require_role

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


@router.post("/video")
def create_video_job(
    payload: VideoJobRequest,
    request: Request,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    if request.app.state.live_simulation.is_running():
        raise HTTPException(
            409,
            "Stop the running simulation before processing real parking footage. Simulation and real data modes are kept separate.",
        )
    if request.app.state.live_camera.is_running():
        raise HTTPException(409, "Stop live camera processing before starting an uploaded-video job.")
    v = db.scalar(select(VideoFile).where(VideoFile.public_id == payload.video_id))
    if not v:
        raise HTTPException(404, "Video not found")
    lot = get_lot(db, payload.lot_id)
    if not lot:
        raise HTTPException(404, "Parking lot not found")

    root = request.app.state.root
    cfg = settings_service.get(db)
    detector_cfg = cfg.get("detector", {})
    backend = str(detector_cfg.get("backend", "torchvision"))
    detector_rel = detector_cfg.get("weights_path")
    detector_path = None
    if detector_rel:
        if backend not in {"torchvision", "ultralytics"}:
            raise HTTPException(409, "The configured vehicle detector backend is unsupported.")
        resolved = (root / str(detector_rel)).resolve()
        if root not in resolved.parents or not resolved.is_file():
            raise HTTPException(409, "Configured detector checkpoint is missing or outside the project directory")
        detector_path = resolved

    occupancy_cfg = cfg.get("occupancy_classifier", {})
    occupancy_rel = occupancy_cfg.get("weights_path")
    occupancy_path = None
    if occupancy_rel:
        resolved = (root / str(occupancy_rel)).resolve()
        if root not in resolved.parents or not resolved.is_file():
            raise HTTPException(409, "Configured occupancy-classifier artifact is missing or outside the project directory")
        occupancy_path = resolved

    allow_fallback = payload.allow_classical_fallback
    if detector_path is None and occupancy_path is None and not allow_fallback:
        raise HTTPException(
            409,
            "No active vehicle detector or slot-occupancy classifier is configured. Activate a model or allow the labelled classical fallback.",
        )

    params = {
        "video_id": v.public_id,
        "lot_id": lot.public_id,
        "sample_fps": float(payload.sample_fps),
        "backend": backend,
        "device": resolve_device(cfg.get("device", "auto")),
        "allow_classical_fallback": allow_fallback,
    }
    if detector_path is not None:
        params.update({"backend": backend, "weights_path": str(detector_path)})
    if occupancy_path is not None:
        params.update(
            {
                "occupancy_classifier_path": str(occupancy_path),
                "occupancy_classifier_threshold": float(occupancy_cfg.get("probability_threshold", 0.65)),
                "occupancy_classifier_occupy_seconds": float(occupancy_cfg.get("occupy_seconds", 3.0)),
                "occupancy_classifier_free_seconds": float(occupancy_cfg.get("free_seconds", 5.0)),
            }
        )
    job = record_job(db, "video", params, "uploaded_video")
    audit_event(db, user, "video.process", "job", {"job_id": job.public_id})
    db.commit()
    request.app.state.bus.publish_sync("job.queued", {"job_id": job.public_id, "type": job.type})
    return job_payload(job)


@router.get("")
def list_jobs(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    rows = db.scalars(select(Job).order_by(desc(Job.created_at)).offset(offset).limit(limit))
    return {"items": [job_payload(j) for j in rows]}


@router.get("/{job_id}")
def job_detail(job_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    j = db.scalar(select(Job).where(Job.public_id == job_id))
    if not j:
        raise HTTPException(404, "Job not found")
    return job_payload(j)


@router.post("/{job_id}/cancel")
def cancel_job(
    job_id: str,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    j = db.scalar(select(Job).where(Job.public_id == job_id))
    if not j:
        raise HTTPException(404, "Job not found")
    j.cancel_requested = True
    db.commit()
    return {"cancel_requested": True}


@router.get("/{job_id}/output")
def job_output(job_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    j = db.scalar(select(Job).where(Job.public_id == job_id))
    if not j:
        raise HTTPException(404, "Job not found")
    result = jload(j.result_json)
    name = result.get("output_file")
    path = data_root() / "outputs" / str(name)
    if not name or not path.is_file():
        raise HTTPException(404, "Processed output is not available")
    return FileResponse(path, media_type="video/mp4", filename="parksense_annotated.mp4")
