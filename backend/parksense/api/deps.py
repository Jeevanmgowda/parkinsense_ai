from __future__ import annotations

import json
import secrets
from typing import Any

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..auth.security import audit, current_session, token_hash
from ..db.models import Job, ParkingLot, Session as LoginSession, User

ROLE_LEVEL = {"viewer": 0, "operator": 1, "trainer": 2, "admin": 3}


def jload(obj: str | None) -> Any:
    return json.loads(obj) if obj else {}


def dt_iso(dt) -> str | None:
    return dt.isoformat().replace("+00:00", "Z") if dt else None


def get_db(request: Request):
    db = request.app.state.SessionFactory()
    try:
        yield db
    finally:
        db.close()


def auth_user(request: Request, db: Session = Depends(get_db)) -> User:
    raw = request.cookies.get("ps_session")
    result = current_session(db, raw)
    if not result:
        raise HTTPException(401, detail={"code": "UNAUTHENTICATED", "message": "Login required"})
    user, sess = result
    request.state.user = user
    request.state.session = sess
    return user


def require_role(minimum: str = "viewer"):
    def dep(user: User = Depends(auth_user)) -> User:
        if ROLE_LEVEL.get(user.role, -1) < ROLE_LEVEL[minimum]:
            raise HTTPException(403, detail={"code": "FORBIDDEN", "message": f"{minimum} role required"})
        return user

    return dep


def require_csrf(
    request: Request,
    db: Session = Depends(get_db),
    x_csrf_token: str | None = Header(default=None, alias="X-CSRF-Token"),
) -> str:
    if not x_csrf_token:
        raise HTTPException(403, detail={"code": "CSRF_REQUIRED", "message": "Missing X-CSRF-Token"})
    raw = request.cookies.get("ps_session")
    sess = db.get(LoginSession, token_hash(raw)) if raw else None
    if not sess or not secrets.compare_digest(sess.csrf_hash, token_hash(x_csrf_token)):
        raise HTTPException(403, detail={"code": "CSRF_INVALID", "message": "Invalid CSRF token"})
    return x_csrf_token


def check_csrf(request: Request, db: Session, raw_token: str | None) -> None:
    require_csrf(request, db, raw_token)


def audit_event(db: Session, user: User | None, action: str, entity: str = "", details: dict | None = None) -> None:
    audit(db, user, action, entity, details)


def user_payload(user: User) -> dict[str, Any]:
    return {"id": user.public_id, "username": user.username, "role": user.role, "active": user.active}


def job_payload(j: Job) -> dict[str, Any]:
    return {
        "id": j.public_id,
        "type": j.type,
        "status": j.status,
        "progress": j.progress,
        "params": jload(j.params_json),
        "result": jload(j.result_json),
        "error": j.error,
        "data_origin": j.data_origin,
        "created_at": dt_iso(j.created_at),
        "started_at": dt_iso(j.started_at),
        "finished_at": dt_iso(j.finished_at),
    }


def lot_payload(lot: ParkingLot) -> dict[str, Any]:
    return {
        "id": lot.public_id,
        "name": lot.name,
        "location": lot.location,
        "zones": [
            {
                "id": z.public_id,
                "name": z.name,
                "slots": [
                    {
                        "id": s.public_id,
                        "name": s.name,
                        "polygon": jload(s.polygon_json),
                        "active": s.active,
                        "state": s.state,
                        "confidence": s.confidence,
                        "reason_code": s.reason_code,
                    }
                    for s in z.slots
                ],
            }
            for z in lot.zones
        ],
    }


def slot_counts(lot: ParkingLot) -> dict[str, int]:
    slots = [s for z in lot.zones for s in z.slots if s.active]
    return {
        "total": len(slots),
        "free": sum(s.state == "FREE" for s in slots),
        "occupied": sum(s.state == "OCCUPIED" for s in slots),
        "unknown": sum(s.state == "UNKNOWN" for s in slots),
    }


def get_lot(db: Session, public_id: str | None = None) -> ParkingLot | None:
    if public_id:
        return db.scalar(select(ParkingLot).where(ParkingLot.public_id == public_id))
    return db.scalar(select(ParkingLot).order_by(ParkingLot.id))


def record_job(db: Session, kind: str, params: dict[str, Any], origin: str = "uploaded_video") -> Job:
    row = Job(type=kind, status="queued", progress=0, params_json=json.dumps(params), data_origin=origin)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row
