from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from ...analytics.emissions import estimate_emissions
from ...db.models import OccupancyEvent, User, VideoFile
from ...services import settings_service
from ..deps import auth_user, get_db, get_lot, lot_payload, slot_counts

router = APIRouter(prefix="/api", tags=["legacy"])


@router.get("/status")
def legacy_status(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db)
    counts = slot_counts(lot) if lot else {"total": 0, "free": 0, "occupied": 0, "unknown": 0}
    return {
        "application": "ParkSense AI",
        "version": "2.0.0",
        "camera": {
            "running": False,
            "mode": "uploaded_video",
            "total": counts["total"],
            "free": counts["free"],
            "occupied": counts["occupied"],
            "unknown": counts["unknown"],
        },
        "database_integrity": "ok",
    }


@router.get("/parking")
def legacy_parking(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db)
    c = slot_counts(lot) if lot else {"total": 0, "free": 0, "occupied": 0, "unknown": 0}
    return {
        **c,
        "occupancy_pct": round(c["occupied"] / c["total"] * 100, 1) if c["total"] else 0,
        "slots": [],
        "source": "database",
        "camera_running": False,
    }


@router.get("/parking/history")
def legacy_history(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(OccupancyEvent).order_by(desc(OccupancyEvent.timestamp)).limit(200))
    lot = get_lot(db)
    total = slot_counts(lot)["total"] if lot else 0
    return {
        "samples": [
            {
                "timestamp": e.timestamp.timestamp(),
                "total": total,
                "free": 0,
                "occupied": 0,
                "unknown": 0,
                "occupancy_pct": 0,
                "source": e.data_origin,
            }
            for e in rows
        ]
    }


@router.get("/config")
def legacy_config(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db)
    return {"settings": settings_service.get(db), "calibration": lot_payload(lot) if lot else {}}


@router.get("/videos")
def legacy_videos(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    return {"videos": [v.original_name for v in db.scalars(select(VideoFile))]}


@router.get("/emissions")
def legacy_emissions(user: User = Depends(auth_user), db: Session = Depends(get_db)):
    n = (
        db.scalar(
            select(func.count(OccupancyEvent.id)).where(
                OccupancyEvent.old_state == "OCCUPIED",
                OccupancyEvent.new_state == "FREE",
                OccupancyEvent.data_origin != "simulation",
            )
        )
        or 0
    )
    return {"status": "scenario_estimate", **estimate_emissions(n, settings_service.get(db)["emissions"])}
