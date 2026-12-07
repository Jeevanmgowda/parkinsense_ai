from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from shapely.geometry import Polygon
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...db.models import CalibrationVersion, ParkingLot, ParkingSlot, ParkingZone, User
from ...schemas import CreateLotRequest, CreateSlotRequest, CreateZoneRequest, SaveCalibrationRequest, UpdateSlotRequest
from ..deps import audit_event, auth_user, dt_iso, get_db, get_lot, jload, lot_payload, require_csrf, require_role

router = APIRouter(prefix="/api/v1", tags=["lots"])


@router.get("/lots")
def list_lots(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    rows = db.scalars(select(ParkingLot).order_by(ParkingLot.id).offset(offset).limit(limit))
    return {"items": [lot_payload(x) for x in rows]}


@router.post("/lots")
def create_lot(
    payload: CreateLotRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "Lot name is required")
    row = ParkingLot(name=name, location=payload.location)
    db.add(row)
    db.commit()
    db.refresh(row)
    audit_event(db, user, "lot.create", "lot", {"name": name})
    db.commit()
    return lot_payload(row)


@router.post("/lots/{lot_id}/zones")
def create_zone(
    lot_id: str,
    payload: CreateZoneRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    lot = get_lot(db, lot_id)
    if not lot:
        raise HTTPException(404, "Lot not found")
    row = ParkingZone(lot_id=lot.id, name=payload.name.strip() or "Zone")
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.public_id, "name": row.name}


@router.post("/zones/{zone_id}/slots")
def create_slot(
    zone_id: str,
    payload: CreateSlotRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    zone = db.scalar(select(ParkingZone).where(ParkingZone.public_id == zone_id))
    if not zone:
        raise HTTPException(404, "Zone not found")
    name = payload.name.strip()
    poly = payload.polygon
    if not name or len(poly) < 3:
        raise HTTPException(422, "Slot needs a name and polygon with at least three points")
    try:
        polygon = Polygon(poly)
        if not polygon.is_valid or polygon.area < 10:
            raise ValueError()
    except Exception:
        raise HTTPException(422, "Invalid slot polygon")
    s = ParkingSlot(zone_id=zone.id, name=name, polygon_json=json.dumps(poly), state="UNKNOWN", active=payload.active)
    db.add(s)
    db.commit()
    db.refresh(s)
    return {"id": s.public_id, "name": s.name, "polygon": poly, "state": s.state}


@router.get("/slots")
def get_slots(
    lot_id: str | None = None,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(500, ge=1, le=2000),
):
    q = select(ParkingSlot).join(ParkingZone)
    if lot_id:
        lot = get_lot(db, lot_id)
        if not lot:
            raise HTTPException(404, "Lot not found")
        q = q.where(ParkingZone.lot_id == lot.id)
    q = q.limit(limit)
    return {
        "items": [
            {
                "id": s.public_id,
                "zone_id": s.zone.public_id,
                "name": s.name,
                "polygon": jload(s.polygon_json),
                "active": s.active,
                "state": s.state,
                "confidence": s.confidence,
                "reason_code": s.reason_code,
            }
            for s in db.scalars(q)
        ]
    }


@router.patch("/slots/{slot_id}")
def update_slot(
    slot_id: str,
    payload: UpdateSlotRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    s = db.scalar(select(ParkingSlot).where(ParkingSlot.public_id == slot_id))
    if not s:
        raise HTTPException(404, "Slot not found")
    if payload.name is not None:
        s.name = payload.name
    if payload.active is not None:
        s.active = payload.active
    if payload.polygon is not None:
        try:
            p = Polygon(payload.polygon)
            assert p.is_valid and p.area >= 10
        except Exception:
            raise HTTPException(422, "Invalid polygon")
        s.polygon_json = json.dumps(payload.polygon)
        s.state = "UNKNOWN"
        s.reason_code = "CALIBRATION_CHANGED"
    db.commit()
    return {"updated": True, "id": s.public_id}


@router.get("/lots/{lot_id}/calibrations")
def calibrations(lot_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    lot = get_lot(db, lot_id)
    if not lot:
        raise HTTPException(404, "Lot not found")
    rows = db.scalars(
        select(CalibrationVersion).where(CalibrationVersion.lot_id == lot.id).order_by(desc(CalibrationVersion.version))
    )
    return {
        "items": [
            {
                "id": r.public_id,
                "version": r.version,
                "calibration": jload(r.calibration_json),
                "created_at": dt_iso(r.created_at),
            }
            for r in rows
        ]
    }


@router.post("/lots/{lot_id}/calibrations")
def save_calibration(
    lot_id: str,
    payload: SaveCalibrationRequest,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    lot = get_lot(db, lot_id)
    if not lot:
        raise HTTPException(404, "Lot not found")
    width = payload.frame_width
    height = payload.frame_height
    existing = db.scalar(
        select(CalibrationVersion).where(CalibrationVersion.lot_id == lot.id).order_by(desc(CalibrationVersion.version))
    )
    ver = (existing.version + 1) if existing else 1
    cleaned = []
    for item in payload.slots:
        name = (item.name or item.id or "").strip()
        poly = item.polygon
        try:
            p = Polygon(poly)
            valid = p.is_valid and p.area >= 10 and all(0 <= float(x) < width and 0 <= float(y) < height for x, y in poly)
        except Exception:
            valid = False
        if not name or not valid:
            raise HTTPException(422, f"Invalid slot polygon: {name}")
        cleaned.append(
            {
                "id": item.id or str(uuid.uuid4()),
                "name": name,
                "zone": str(item.zone or name[:1] or "A"),
                "polygon": poly,
                "active": bool(item.active),
            }
        )
    for z in lot.zones:
        for existing_slot in z.slots:
            existing_slot.active = False
    for item in cleaned:
        zone_name = str(item["zone"] or "A")
        zone = db.scalar(
            select(ParkingZone).where(ParkingZone.lot_id == lot.id, ParkingZone.name == f"Zone {zone_name}")
        )
        if not zone:
            zone = ParkingZone(lot_id=lot.id, name=f"Zone {zone_name}")
            db.add(zone)
            db.flush()
        s = db.scalar(select(ParkingSlot).where(ParkingSlot.zone_id == zone.id, ParkingSlot.name == item["name"]))
        if not s:
            s = ParkingSlot(zone_id=zone.id, name=item["name"], polygon_json=json.dumps(item["polygon"]))
            db.add(s)
        s.polygon_json = json.dumps(item["polygon"])
        s.active = item["active"]
        s.state = "UNKNOWN"
        s.reason_code = "CALIBRATION_CHANGED"
    row = CalibrationVersion(
        lot_id=lot.id,
        version=ver,
        calibration_json=json.dumps({"frame_width": width, "frame_height": height, "slots": cleaned}),
    )
    db.add(row)
    audit_event(db, user, "calibration.save", "lot", {"version": ver, "slots": len(cleaned)})
    db.commit()
    return {"saved": True, "version": ver, "slots": len(cleaned)}
