from __future__ import annotations

import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from .api.v1 import (
    audio as audio_router,
    auth as auth_router,
    camera as camera_router,
    datasets as datasets_router,
    jobs as jobs_router,
    legacy as legacy_router,
    lots as lots_router,
    models as models_router,
    occupancy as occupancy_router,
    simulation as simulation_router,
    system as system_router,
    users as users_router,
    videos as videos_router,
    ws as ws_router,
)
from .audio.queue import AnnouncementQueue
from .core.logging import configure_logging
from .core.paths import db_path, ensure_data_dirs, project_root
from .db.models import CalibrationVersion, ParkingLot, ParkingSlot, ParkingZone
from .db.session import initialize, make_engine, make_session_factory
from .live_camera import LiveCameraController
from .realtime.bus import EventBus
from .services import settings_service
from .simulation.live import LiveSimulationController

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


def _seed_initial_lot(SessionFactory, root: Path) -> None:
    with SessionFactory() as db:
        lot = db.scalar(select(ParkingLot).limit(1))
        if not lot:
            lot = ParkingLot(name="Main Lot", location="Local demonstration environment")
            db.add(lot)
            db.flush()
            slots_cfg: dict = {}
            try:
                slots_cfg = json.loads((root / "config" / "parking_slots.json").read_text(encoding="utf-8"))
            except Exception:
                pass
            raw_slots = slots_cfg.get("slots", []) if isinstance(slots_cfg, dict) else []
            groups: dict[str, list[dict]] = {}
            for item in raw_slots:
                sid = str(item.get("id", "SLOT"))
                prefix = sid[:1] or "A"
                groups.setdefault(prefix, []).append(item)
            if not groups:
                groups = {
                    "A": [
                        {"id": f"A{i + 1}", "polygon": [[20 + i * 100, 20], [110 + i * 100, 20], [110 + i * 100, 140], [20 + i * 100, 140]]}
                        for i in range(5)
                    ]
                }
            all_cal = []
            for gname, items in groups.items():
                z = ParkingZone(lot_id=lot.id, name=f"Zone {gname}")
                db.add(z)
                db.flush()
                for item in items:
                    s = ParkingSlot(
                        zone_id=z.id,
                        name=str(item.get("id", "SLOT")),
                        polygon_json=json.dumps(item.get("polygon", [])),
                        state="UNKNOWN",
                        reason_code="WARMING_UP",
                    )
                    db.add(s)
                    all_cal.append({"id": s.public_id, "name": s.name, "polygon": item.get("polygon", []), "active": True})
            db.flush()
            db.add(
                CalibrationVersion(
                    lot_id=lot.id,
                    version=1,
                    calibration_json=json.dumps(
                        {
                            "frame_width": slots_cfg.get("frame_width", 1280),
                            "frame_height": slots_cfg.get("frame_height", 720),
                            "slots": all_cal,
                        }
                    ),
                )
            )
            db.commit()


def create_app(root_dir: Path | str | None = None, start_demo: bool = False) -> FastAPI:
    root = Path(root_dir or project_root()).resolve()
    os.environ["PARKSENSE_ROOT"] = str(root)
    if root_dir is not None:
        os.environ["PARKSENSE_DATA_DIR"] = str(root / "data")
    else:
        os.environ.setdefault("PARKSENSE_DATA_DIR", str(root / "data"))
    ensure_data_dirs()
    (root / "data").mkdir(parents=True, exist_ok=True)

    target_db = None if os.environ.get("DATABASE_URL") else (root / "data" / "parksense_ai.db" if root_dir is not None else db_path())
    engine = make_engine(target_db)
    initialize(engine)
    SessionFactory = make_session_factory(engine)
    logger = configure_logging(root / "data" / "logs")

    _seed_initial_lot(SessionFactory, root)
    with SessionFactory() as db:
        cfg = settings_service.seed_defaults(db)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        import asyncio

        app_instance.state.bus.bind_loop(asyncio.get_running_loop())
        yield
        if app_instance.state.live_simulation.is_running():
            app_instance.state.live_simulation.stop()
        if app_instance.state.live_camera.is_running():
            app_instance.state.live_camera.stop()

    app = FastAPI(
        title="ParkSense AI",
        version="2.0.0",
        description="Hardware-free parking intelligence, AI/ML model lifecycle, predictive analytics and offline audio.",
        lifespan=lifespan,
    )
    app.state.root = root
    app.state.engine = engine
    app.state.SessionFactory = SessionFactory
    app.state.config = cfg
    app.state.logger = logger
    app.state.login_failures = {}
    app.state.bus = EventBus()
    app.state.announcement_queue = AnnouncementQueue(cfg["audio"]["min_interval_s"])
    app.state.live_simulation = LiveSimulationController(SessionFactory, root)
    app.state.live_camera = LiveCameraController(SessionFactory, root)

    @app.middleware("http")
    async def request_id_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    static_dir = root / "frontend"
    dist_dir = static_dir / "dist"
    if (dist_dir / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist_dir / "assets", check_dir=False), name="assets")
    elif (static_dir / "public").exists():
        app.mount("/assets", StaticFiles(directory=static_dir / "public", check_dir=False), name="assets")

    def _spa_html() -> str:
        dist_index = dist_dir / "index.html"
        if dist_index.exists():
            return dist_index.read_text(encoding="utf-8")
        p = static_dir / "index.html"
        return p.read_text(encoding="utf-8") if p.exists() else "<h1>ParkSense AI frontend missing</h1>"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/login", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/display", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/calibration", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        return HTMLResponse(_spa_html())

    for r in (
        auth_router.router,
        system_router.router,
        lots_router.router,
        videos_router.router,
        jobs_router.router,
        occupancy_router.router,
        datasets_router.router,
        models_router.router,
        audio_router.router,
        camera_router.router,
        simulation_router.router,
        users_router.router,
        legacy_router.router,
        ws_router.router,
    ):
        app.include_router(r)

    return app


app = create_app()
