from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from ...analytics.emissions import estimate_emissions
from ...db.models import Alert, Forecast, OccupancyEvent, User
from ...forecasting.service import make_forecast
from ...schemas import PredictionRequest
from ...services import settings_service
from ..deps import auth_user, dt_iso, get_db, get_lot, require_csrf, require_role, slot_counts

router = APIRouter(prefix="/api/v1", tags=["occupancy"])


@router.get("/occupancy")
def occupancy(lot_id: str | None = None, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db, lot_id)
    if not lot:
        raise HTTPException(404, "Lot not found")
    counts = slot_counts(lot)
    total = counts["total"]
    counts["occupancy_pct"] = round(counts["occupied"] / total * 100, 1) if total else 0
    counts["lot_id"] = lot.public_id
    counts["slots"] = [
        {
            "id": s.public_id,
            "name": s.name,
            "zone": s.zone.name,
            "state": s.state,
            "confidence": s.confidence,
            "reason_code": s.reason_code,
        }
        for z in lot.zones
        for s in z.slots
        if s.active
    ]
    return counts


@router.get("/occupancy/events")
def occupancy_events(
    lot_id: str | None = None,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    q = select(OccupancyEvent)
    if lot_id:
        lot = get_lot(db, lot_id)
        if not lot:
            raise HTTPException(404, "Lot not found")
        q = q.where(OccupancyEvent.lot_id == lot.id)
    rows = db.scalars(q.order_by(desc(OccupancyEvent.timestamp)).offset(offset).limit(limit))
    return {
        "items": [
            {
                "id": e.public_id,
                "slot_id": e.slot_id,
                "old_state": e.old_state,
                "new_state": e.new_state,
                "timestamp": dt_iso(e.timestamp),
                "data_origin": e.data_origin,
                "source_run_id": e.source_run_id,
            }
            for e in rows
        ]
    }


@router.get("/analytics/summary")
def analytics(lot_id: str | None = None, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db, lot_id)
    counts = slot_counts(lot) if lot else {"total": 0, "free": 0, "occupied": 0, "unknown": 0}
    real_q = select(func.count(OccupancyEvent.id)).where(OccupancyEvent.data_origin.in_(["live_camera", "uploaded_video"]))
    sim_q = select(func.count(OccupancyEvent.id)).where(OccupancyEvent.data_origin == "simulation")
    if lot:
        real_q = real_q.where(OccupancyEvent.lot_id == lot.id)
        sim_q = sim_q.where(OccupancyEvent.lot_id == lot.id)
    real = db.scalar(real_q) or 0
    sim = db.scalar(sim_q) or 0
    return {
        "parking": counts,
        "real_event_count": real,
        "simulation_event_count": sim,
        "occupancy_pct": round(counts["occupied"] / counts["total"] * 100, 1) if counts["total"] else 0,
    }


@router.get("/analytics/history")
def analytics_history(
    lot_id: str | None = None,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=1000),
):
    q = select(OccupancyEvent).where(OccupancyEvent.data_origin.in_(["live_camera", "uploaded_video"]))
    if lot_id:
        lot = get_lot(db, lot_id)
        if not lot:
            raise HTTPException(404, "Lot not found")
        q = q.where(OccupancyEvent.lot_id == lot.id)
    rows = list(db.scalars(q.order_by(desc(OccupancyEvent.timestamp)).limit(limit)))
    return {
        "items": [
            {"timestamp": dt_iso(r.timestamp), "slot_id": r.slot_id, "state": r.new_state, "origin": r.data_origin}
            for r in reversed(rows)
        ]
    }


@router.get("/emissions")
def emissions(lot_id: str | None = None, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    q = select(func.count(OccupancyEvent.id)).where(
        OccupancyEvent.old_state == "OCCUPIED",
        OccupancyEvent.new_state == "FREE",
        OccupancyEvent.data_origin != "simulation",
    )
    if lot_id:
        lot = get_lot(db, lot_id)
        if not lot:
            raise HTTPException(404, "Lot not found")
        q = q.where(OccupancyEvent.lot_id == lot.id)
    n = db.scalar(q) or 0
    params = settings_service.get(db)["emissions"]
    return {"status": "scenario_estimate", "result": estimate_emissions(n, params), "note": "modelled estimate, not a measurement"}


@router.post("/predictions")
def predictions(
    payload: PredictionRequest | None = None,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    lot = get_lot(db, payload.lot_id if payload else None)
    q = select(OccupancyEvent).order_by(OccupancyEvent.timestamp)
    if lot:
        q = q.where(OccupancyEvent.lot_id == lot.id)
    ev = list(db.scalars(q))
    total = slot_counts(lot)["total"] if lot else 0
    result = make_forecast(ev, total, demo=bool(payload.demo if payload else False))
    row = Forecast(kind="forecast", data_origin=result.get("data_origin", "live_camera"), payload_json=json.dumps(result))
    db.add(row)
    db.commit()
    return result


@router.get("/alerts")
def list_alerts(
    lot_id: str | None = None,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
):
    q = select(Alert).order_by(desc(Alert.created_at)).limit(limit)
    if lot_id:
        lot = get_lot(db, lot_id)
        if lot:
            q = q.where(Alert.lot_id == lot.id)
    return {
        "items": [
            {
                "id": a.public_id,
                "level": a.level,
                "category": a.category,
                "message": a.message,
                "acknowledged": a.acknowledged,
                "created_at": dt_iso(a.created_at),
            }
            for a in db.scalars(q)
        ]
    }
