from __future__ import annotations

import cv2
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...core.paths import data_root
from ...db.models import User, VideoFile
from ...ingest.service import save_upload
from ...services import settings_service
from ..deps import audit_event, auth_user, dt_iso, get_db, require_csrf, require_role

router = APIRouter(prefix="/api/v1/videos", tags=["videos"])


@router.post("")
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    cfg = settings_service.get(db)
    row = await save_upload(file, "video", int(cfg["video"]["max_upload_mb"]) * 1024 * 1024, db, data_root())
    audit_event(db, user, "video.upload", "video", {"id": row.public_id, "bytes": row.size_bytes})
    db.commit()
    return {
        "id": row.public_id,
        "filename": row.original_name,
        "size_bytes": row.size_bytes,
        "width": row.width,
        "height": row.height,
        "fps": row.fps,
        "frame_count": row.frame_count,
        "duration_s": row.duration_s,
    }


@router.get("")
def list_videos(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    rows = db.scalars(select(VideoFile).order_by(desc(VideoFile.created_at)).offset(offset).limit(limit))
    return {
        "items": [
            {
                "id": v.public_id,
                "filename": v.original_name,
                "size_bytes": v.size_bytes,
                "width": v.width,
                "height": v.height,
                "fps": v.fps,
                "frame_count": v.frame_count,
                "duration_s": v.duration_s,
                "created_at": dt_iso(v.created_at),
            }
            for v in rows
        ]
    }


@router.get("/{video_id}/file")
def video_file(video_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    v = db.scalar(select(VideoFile).where(VideoFile.public_id == video_id))
    if not v:
        raise HTTPException(404, "Video not found")
    return FileResponse(data_root() / "videos" / v.storage_name, filename=v.original_name)


@router.get("/{video_id}/frame")
def video_frame(
    video_id: str,
    time_s: float = Query(0.0, ge=0),
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
):
    v = db.scalar(select(VideoFile).where(VideoFile.public_id == video_id))
    if not v:
        raise HTTPException(404, "Video not found")
    path = data_root() / "videos" / v.storage_name
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise HTTPException(422, "Uploaded video cannot be decoded")
        if time_s > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(time_s) * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(416, "Requested frame is outside the video")
        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not success:
            raise HTTPException(500, "Could not encode video frame")
        return Response(content=encoded.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    finally:
        cap.release()


@router.delete("/{video_id}")
def delete_video(
    video_id: str,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    v = db.scalar(select(VideoFile).where(VideoFile.public_id == video_id))
    if not v:
        raise HTTPException(404, "Video not found")
    (data_root() / "videos" / v.storage_name).unlink(missing_ok=True)
    db.delete(v)
    db.commit()
    return {"deleted": True}
