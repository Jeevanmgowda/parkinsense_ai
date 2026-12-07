from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ...db.models import Job, User
from ...schemas import CameraStartRequest
from ..deps import auth_user, get_db, get_lot, require_csrf, require_role

router = APIRouter(prefix="/api/v1/live/camera", tags=["camera"])


@router.get("/status")
def live_camera_status(request: Request, user: User = Depends(auth_user)):
    return request.app.state.live_camera.status()


@router.post("/start")
def live_camera_start(
    payload: CameraStartRequest,
    request: Request,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    if request.app.state.live_simulation.is_running():
        raise HTTPException(409, "Stop simulation before starting a real camera source.")
    active_job = db.scalar(select(Job).where(Job.status.in_(["queued", "running"]), Job.type == "video"))
    if active_job:
        raise HTTPException(409, "Wait for the uploaded-video processing job to finish.")
    lot = get_lot(db, payload.lot_id)
    if not lot:
        raise HTTPException(404, "Parking lot not found")
    try:
        res = request.app.state.live_camera.start(lot.public_id, payload.device_index, payload.allow_classical_fallback)
        request.app.state.bus.publish_sync("camera.started", {"lot_id": lot.public_id})
        return res
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.post("/capture-reference")
def live_camera_reference(
    request: Request,
    user: User = Depends(require_role("operator")),
    _: str = Depends(require_csrf),
):
    try:
        return request.app.state.live_camera.capture_reference()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.post("/stop")
def live_camera_stop(
    request: Request,
    user: User = Depends(require_role("operator")),
    _: str = Depends(require_csrf),
):
    res = request.app.state.live_camera.stop()
    request.app.state.bus.publish_sync("camera.stopped", {})
    return res


@router.get("/stream.mjpg")
def live_camera_stream(request: Request, user: User = Depends(auth_user)):
    async def frames():
        while request.app.state.live_camera.is_running():
            jpg = request.app.state.live_camera.jpeg()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.08)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )
