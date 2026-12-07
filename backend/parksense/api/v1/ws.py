from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import desc, select

from ...auth.security import current_session
from ...db.models import Job, now_utc
from ..deps import dt_iso, get_lot, slot_counts

router = APIRouter(tags=["realtime"])


def _build_snapshot(app) -> dict:
    with app.state.SessionFactory() as tx:
        jrows = list(tx.scalars(select(Job).order_by(desc(Job.created_at)).limit(12)))
        lot = get_lot(tx)
        counts = slot_counts(lot) if lot else {"total": 0, "free": 0, "occupied": 0, "unknown": 0}
        sim_state = app.state.live_simulation.status()
        camera_state = app.state.live_camera.status()
        operating_mode = (
            "simulation"
            if sim_state.get("running")
            else "live_camera"
            if camera_state.get("running")
            else "real"
            if any(j.type == "video" and j.status == "running" for j in jrows)
            else "idle"
        )
        return {
            "type": "snapshot",
            "timestamp": dt_iso(now_utc()),
            "operating_mode": operating_mode,
            "simulation": sim_state,
            "live_camera": camera_state,
            "parking": counts,
            "slots": [
                {"id": s.public_id, "name": s.name, "state": s.state, "reason_code": s.reason_code}
                for z in lot.zones
                for s in z.slots
                if s.active
            ]
            if lot
            else [],
            "jobs": [
                {"id": j.public_id, "type": j.type, "status": j.status, "progress": j.progress} for j in jrows
            ],
        }


@router.websocket("/ws/events")
async def realtime_events(websocket: WebSocket):
    app = websocket.app
    raw = websocket.cookies.get("ps_session")
    with app.state.SessionFactory() as auth_db:
        authenticated = current_session(auth_db, raw) is not None
    if not authenticated:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    app.state.bus.bind_loop(asyncio.get_running_loop())
    sub = app.state.bus.subscribe()
    try:
        await websocket.send_json(_build_snapshot(app))
        while True:
            try:
                await asyncio.wait_for(sub.__anext__(), timeout=2.0)
            except asyncio.TimeoutError:
                pass
            await websocket.send_json(_build_snapshot(app))
    except (WebSocketDisconnect, StopAsyncIteration):
        return
