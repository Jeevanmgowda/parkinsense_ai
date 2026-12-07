from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...audio.tts import discover_tts
from ...core.paths import data_root
from ...db.models import AudioEvent, User
from ...schemas import AudioPreviewRequest
from ..deps import auth_user, dt_iso, get_db, require_csrf, require_role

router = APIRouter(prefix="/api/v1/audio", tags=["audio"])


@router.get("/status")
def audio_status(user: User = Depends(auth_user)):
    engine = discover_tts()
    return {
        "available": bool(engine),
        "engine": engine.name if engine else None,
        "binary": getattr(engine, "binary", None) if engine else None,
        "voices": engine.list_voices() if engine else [],
        "install_hint": "Install pyttsx3 (Windows SAPI) or espeak-ng (Linux) for offline speech.",
    }


@router.post("/preview")
def audio_preview(
    payload: AudioPreviewRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    text = payload.text.strip()
    if not text:
        raise HTTPException(422, "Announcement text required")
    engine = discover_tts()
    if not engine:
        raise HTTPException(503, "No offline TTS engine available")
    eid = str(uuid.uuid4())
    out = data_root() / "audio" / f"{eid}.wav"
    try:
        engine.synthesize(text, out, voice=payload.voice, rate=payload.rate, volume=1.0, lang="en")
        status = "synthesized"
        err = None
    except Exception as e:
        status = "failed"
        err = str(e)
    row = AudioEvent(
        public_id=eid,
        text=text,
        status=status,
        engine=engine.name,
        wav_relpath=f"data/audio/{eid}.wav" if status == "synthesized" else None,
        error=err,
    )
    db.add(row)
    db.commit()
    if status == "failed":
        raise HTTPException(500, err)
    return {
        "id": eid,
        "status": status,
        "engine": engine.name,
        "audio_url": f"/api/v1/audio/{eid}/file",
        "playback_status_note": "Synthesis is verified; browser playback is recorded only when the user confirms playback.",
    }


@router.get("")
def audio_history(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
):
    rows = db.scalars(select(AudioEvent).order_by(desc(AudioEvent.created_at)).limit(limit))
    return {
        "items": [
            {
                "id": a.public_id,
                "text": a.text,
                "status": a.status,
                "engine": a.engine,
                "error": a.error,
                "created_at": dt_iso(a.created_at),
            }
            for a in rows
        ]
    }


@router.get("/{audio_id}/file")
def audio_file(audio_id: str, request: Request, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    a = db.scalar(select(AudioEvent).where(AudioEvent.public_id == audio_id))
    if not a or not a.wav_relpath:
        raise HTTPException(404, "Audio file not found")
    return FileResponse(request.app.state.root / a.wav_relpath, media_type="audio/wav")


@router.post("/{audio_id}/played")
def audio_played(
    audio_id: str,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    a = db.scalar(select(AudioEvent).where(AudioEvent.public_id == audio_id))
    if not a or not a.wav_relpath:
        raise HTTPException(404, "Audio file not found")
    a.status = "played"
    db.commit()
    return {"status": "played", "confirmation": "Reported by browser client; not independently measured by server."}
