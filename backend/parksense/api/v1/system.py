from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import desc, select, text
from sqlalchemy.orm import Session

from ...core.hardware import probe_hardware
from ...db.models import AuditLog, ModelVersion, User, now_utc
from ...services import settings_service
from ..deps import audit_event, auth_user, dt_iso, get_db, jload, require_csrf, require_role

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health")
def health(request: Request, db: Session = Depends(get_db)):
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    active_models = [
        {"name": m.name, "task": m.task, "backend": m.backend}
        for m in db.scalars(select(ModelVersion).where(ModelVersion.status == "active"))
    ]
    hw = probe_hardware()
    return {
        "status": "ok" if db_ok else "degraded",
        "application": "ParkSense AI",
        "version": "2.0.0",
        "database": "ok" if db_ok else "error",
        "gpu": hw.get("cuda", False),
        "active_models": active_models,
        "timestamp": dt_iso(now_utc()),
    }


@router.get("/blocked-features")
def blocked(request: Request):
    p = request.app.state.root / "docs" / "BLOCKED_FEATURES.md"
    return {"items": p.read_text(encoding="utf-8") if p.exists() else "See docs/BLOCKED_FEATURES.md"}


@router.get("/hardware")
def hardware(user: User = Depends(auth_user)):
    return probe_hardware()


@router.get("/licenses")
def licenses(user: User = Depends(auth_user)):
    return {
        "items": [
            {"component": "ParkSense application", "license": "MIT (project default)", "status": "project-owned source"},
            {
                "component": "torchvision detection code",
                "license": "BSD-3-Clause",
                "status": "verify installed package and pretrained weight terms before redistribution",
            },
            {
                "component": "Ultralytics adapter",
                "license": "AGPL-3.0",
                "status": "optional; distribution may require AGPL compliance or commercial licence",
            },
            {
                "component": "PKLot",
                "license": "CC BY 4.0 as stated in supplied research document",
                "status": "cite original paper and verify current official terms before import",
            },
            {
                "component": "CNRPark-EXT",
                "license": "unverified in supplied research document",
                "status": "do not use beyond local evaluation until official terms verified",
            },
        ]
    }


@router.get("/config")
def get_sys_config(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    return {"settings": settings_service.get(db)}


@router.patch("/config")
def patch_sys_config(
    payload: dict,
    request: Request,
    user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    allowed = {
        "device",
        "detector",
        "tracking",
        "occupancy",
        "occupancy_classifier",
        "video",
        "audio",
        "forecasting",
        "emissions",
        "network",
    }
    current = settings_service.get(db)
    updates = {}
    for key, val in payload.items():
        if key not in allowed or not isinstance(val, (dict, str, int, float, bool)):
            raise HTTPException(422, f"Invalid setting: {key}")
        if isinstance(val, dict):
            base = dict(current.get(key, {}))
            for sub, v in val.items():
                if sub not in base:
                    raise HTTPException(422, f"Unknown setting {key}.{sub}")
                base[sub] = v
            updates[key] = base
        else:
            updates[key] = val
    merged = settings_service.update_many(db, updates)
    request.app.state.config = merged
    audit_event(db, user, "settings.update", "system", {"keys": list(payload)})
    db.commit()
    return {"saved": True, "settings": merged}


@router.get("/audit-log")
def audit_log(
    user: User = Depends(require_role("admin")),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
):
    rows = db.scalars(select(AuditLog).order_by(desc(AuditLog.created_at)).limit(limit))
    return {
        "items": [
            {
                "id": r.id,
                "actor_user_id": r.actor_user_id,
                "action": r.action,
                "entity": r.entity,
                "details": jload(r.details_json),
                "created_at": dt_iso(r.created_at),
            }
            for r in rows
        ]
    }
