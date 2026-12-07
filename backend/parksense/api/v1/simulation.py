from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from ...core.paths import data_root
from ...db.models import Job, SimulationRun, User
from ...schemas import LiveSimulationStartRequest
from ...simulation.service import run_simulation
from ..deps import auth_user, dt_iso, get_db, get_lot, jload, require_csrf, require_role

router = APIRouter(prefix="/api/v1/simulation", tags=["simulation"])


@router.get("/live/status")
def simulation_live_status(request: Request, user: User = Depends(auth_user)):
    return request.app.state.live_simulation.status()


@router.post("/live/start")
def simulation_live_start(
    payload: LiveSimulationStartRequest,
    request: Request,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    if request.app.state.live_simulation.is_running():
        raise HTTPException(409, "A simulation is already running")
    if request.app.state.live_camera.is_running():
        raise HTTPException(409, "Stop live camera processing before starting simulation.")
    active_job = db.scalar(select(Job).where(Job.status.in_(["queued", "running"]), Job.type == "video"))
    if active_job:
        raise HTTPException(409, "Wait for the real video-processing job to finish before starting a simulation")
    lot = get_lot(db, payload.lot_id)
    if not lot:
        raise HTTPException(404, "Parking lot not found")
    try:
        result = request.app.state.live_simulation.start(
            lot_id=lot.public_id,
            seed=payload.seed,
            duration_s=max(15, min(900, int(payload.duration_s))),
            speed=max(1.0, min(12.0, float(payload.speed))),
            arrival_rate_per_min=max(0.2, min(20.0, float(payload.arrival_rate_per_min))),
            audio_enabled=payload.audio_enabled,
        )
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    request.app.state.bus.publish_sync("sim.started", {"lot_id": lot.public_id})
    return result


@router.post("/live/pause")
def simulation_live_pause(
    request: Request,
    user: User = Depends(require_role("operator")),
    _: str = Depends(require_csrf),
):
    if not request.app.state.live_simulation.is_running():
        raise HTTPException(409, "No live simulation is running")
    res = request.app.state.live_simulation.pause()
    request.app.state.bus.publish_sync("sim.paused", {})
    return res


@router.post("/live/resume")
def simulation_live_resume(
    request: Request,
    user: User = Depends(require_role("operator")),
    _: str = Depends(require_csrf),
):
    if not request.app.state.live_simulation.is_running():
        raise HTTPException(409, "No live simulation is running")
    res = request.app.state.live_simulation.resume()
    request.app.state.bus.publish_sync("sim.resumed", {})
    return res


@router.post("/live/stop")
def simulation_live_stop(
    request: Request,
    user: User = Depends(require_role("operator")),
    _: str = Depends(require_csrf),
):
    res = request.app.state.live_simulation.stop()
    request.app.state.bus.publish_sync("sim.stopped", {})
    return res


@router.post("/run")
def simulation(
    payload: dict,
    user: User = Depends(require_role("operator")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    lot = get_lot(db, payload.get("lot_id"))
    if not lot:
        raise HTTPException(404, "Parking lot not found")
    try:
        row, result = run_simulation(
            db,
            lot,
            int(payload.get("seed", 42)),
            int(payload.get("duration_min", 30)),
            float(payload.get("arrival_rate", 0.12)),
        )
    except Exception as e:
        raise HTTPException(422, str(e))
    return {
        "id": row.public_id,
        "status": row.status,
        "result": result,
        "video_url": f"/api/v1/simulation/{row.public_id}/video",
    }


@router.get("")
def simulation_list(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
):
    rows = db.scalars(select(SimulationRun).order_by(desc(SimulationRun.created_at)).limit(limit))
    return {
        "items": [
            {
                "id": r.public_id,
                "seed": r.seed,
                "scenario": jload(r.scenario_json),
                "result": jload(r.result_json),
                "status": r.status,
                "created_at": dt_iso(r.created_at),
            }
            for r in rows
        ]
    }


@router.get("/{run_id}/video")
def simulation_video(run_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    r = db.scalar(select(SimulationRun).where(SimulationRun.public_id == run_id))
    if not r:
        raise HTTPException(404, "Simulation not found")
    p = data_root() / "sim" / f"{run_id}.mp4"
    if not p.exists():
        raise HTTPException(404, "Simulation video unavailable")
    return FileResponse(p, media_type="video/mp4", filename="parksense_simulation.mp4")
