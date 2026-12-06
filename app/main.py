from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.camera.manager import CameraManager
from app.config import (
    DB_PATH, ROOT_DIR, SETTINGS_PATH, SLOTS_PATH, ensure_directories,
    load_calibration, load_settings, save_calibration, save_settings,
)
from app.database.database import Database
from app.emissions.calculator import estimate_potential_savings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("parksense")


def create_app(root_dir: Path = ROOT_DIR, start_demo: bool = True) -> FastAPI:
    root_dir = root_dir.resolve()
    settings_path = root_dir / "config" / "settings.json"
    slots_path = root_dir / "config" / "parking_slots.json"
    db_path = root_dir / "data" / "parksense.db"
    static_dir = root_dir / "app" / "static"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        ensure_directories(root_dir)
        settings = load_settings(settings_path)
        calibration = load_calibration(slots_path)
        database = Database(db_path)
        manager = CameraManager(root_dir, settings, calibration, database)
        application.state.settings = settings
        application.state.calibration = calibration
        application.state.database = database
        application.state.camera = manager
        if start_demo:
            try:
                camera_config = settings.get("camera", {})
                startup_mode = str(camera_config.get("mode", "demo"))
                manager.start(
                    startup_mode,
                    device_index=int(camera_config.get("device_index", 0)),
                    video_name=str(camera_config.get("video_name", "")),
                )
            except Exception as exc:
                logger.exception("Could not start configured camera source: %s", exc)
        yield
        manager.stop()

    application = FastAPI(
        title="ParkSense API",
        description="Fixed-camera parking occupancy and entry-display service.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.mount("/static", StaticFiles(directory=static_dir, check_dir=False), name="static")

    def state(request: Request):
        return request.app.state

    @application.get("/", include_in_schema=False)
    async def dashboard():
        return FileResponse(static_dir / "index.html")

    @application.get("/display", include_in_schema=False)
    async def entry_display():
        return FileResponse(static_dir / "display.html")

    @application.get("/calibration", include_in_schema=False)
    async def calibration_page():
        return FileResponse(static_dir / "calibration.html")

    @application.get("/api/status")
    async def api_status(request: Request):
        s = state(request)
        camera = s.camera.state()
        return {
            "application": "ParkSense",
            "version": "1.0.0",
            "camera": camera,
            "database_integrity": s.database.integrity_check(),
        }

    @application.get("/api/parking")
    async def api_parking(request: Request):
        camera = state(request).camera.state()
        return {
            "total": camera["total"], "free": camera["free"],
            "occupied": camera["occupied"], "unknown": camera["unknown"],
            "occupancy_pct": camera["occupancy_pct"], "slots": camera["slots"],
            "source": camera["mode"], "camera_running": camera["running"],
        }

    @application.get("/api/parking/history")
    async def api_history(request: Request, limit: int = 100):
        return {"samples": state(request).database.history(limit)}

    @application.get("/api/config")
    async def api_get_config(request: Request):
        s = state(request)
        return {"settings": s.settings, "calibration": s.calibration}

    @application.post("/api/config")
    async def api_update_config(request: Request):
        s = state(request)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Request must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Configuration must be a JSON object")
        merged = json.loads(json.dumps(s.settings))
        for section in ("camera", "vision", "emissions"):
            if section in payload:
                if not isinstance(payload[section], dict):
                    raise HTTPException(status_code=400, detail=f"{section} must be an object")
                merged[section].update(payload[section])
        vision = merged["vision"]
        if not 0 <= int(vision["pixel_delta_threshold"]) <= 255:
            raise HTTPException(status_code=400, detail="pixel_delta_threshold must be between 0 and 255")
        if not 0.0 < float(vision["occupancy_ratio_threshold"]) <= 1.0:
            raise HTTPException(status_code=400, detail="occupancy_ratio_threshold must be between 0 and 1")
        if int(vision["consecutive_frames"]) < 1:
            raise HTTPException(status_code=400, detail="consecutive_frames must be at least 1")
        if float(vision["detection_interval_seconds"]) < 0.05:
            raise HTTPException(status_code=400, detail="detection_interval_seconds must be at least 0.05")
        s.settings = merged
        save_settings(merged, settings_path)
        s.camera.update_settings(merged)
        return {"saved": True, "settings": merged}

    @application.post("/api/camera/start")
    async def api_camera_start(request: Request):
        s = state(request)
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            payload = {}
        mode = str(payload.get("mode", "demo"))
        try:
            result = s.camera.start(
                mode=mode,
                device_index=int(payload.get("device_index", 0)),
                video_name=str(payload.get("video_name", "")),
            )
            s.settings["camera"].update({"mode": mode, "device_index": int(payload.get("device_index", 0)),
                                          "video_name": str(payload.get("video_name", ""))})
            save_settings(s.settings, settings_path)
            return result
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/camera/stop")
    async def api_camera_stop(request: Request):
        state(request).camera.stop()
        return {"running": False, "stopped": True}

    @application.post("/api/video/upload")
    async def api_video_upload(request: Request, filename: str = "parking-video.mp4"):
        s = state(request)
        safe_name = Path(filename).name
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)
        if not safe_name.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".m4v")):
            raise HTTPException(status_code=400, detail="Unsupported video extension")
        content = await request.body()
        if not content or len(content) > 500 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Video is empty or exceeds the 500 MB limit")
        videos_dir = root_dir / "data" / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        destination = videos_dir / safe_name
        destination.write_bytes(content)
        capture = cv2.VideoCapture(str(destination))
        valid = capture.isOpened()
        capture.release()
        if not valid:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded file could not be opened as a video")
        return {"uploaded": True, "video_name": safe_name, "size_bytes": len(content)}

    @application.get("/api/videos")
    async def api_videos():
        videos_dir = root_dir / "data" / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        return {"videos": sorted(p.name for p in videos_dir.iterdir() if p.is_file())}

    @application.get("/api/calibration")
    async def api_get_calibration(request: Request):
        return state(request).calibration

    @application.post("/api/calibration/save")
    async def api_save_calibration(request: Request):
        s = state(request)
        try:
            payload = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Request must be valid JSON") from exc
        try:
            width = int(payload.get("frame_width", 0))
            height = int(payload.get("frame_height", 0))
            slots = payload.get("slots")
            if width <= 0 or height <= 0 or not isinstance(slots, list):
                raise ValueError("Calibration needs frame dimensions and a slots array")
            seen: set[str] = set()
            normalized = []
            for item in slots:
                slot_id = str(item.get("id", "")).strip()
                points = item.get("polygon")
                if not slot_id or slot_id in seen:
                    raise ValueError("Every slot needs a unique non-empty ID")
                if not isinstance(points, list) or len(points) < 3:
                    raise ValueError(f"Slot {slot_id} needs at least three polygon points")
                polygon = []
                for point in points:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        raise ValueError(f"Slot {slot_id} contains an invalid point")
                    x, y = float(point[0]), float(point[1])
                    if not (0 <= x < width and 0 <= y < height):
                        raise ValueError(f"Slot {slot_id} has a point outside the frame")
                    polygon.append([round(x, 2), round(y, 2)])
                normalized.append({"id": slot_id, "polygon": polygon})
                seen.add(slot_id)
            calibration = {"frame_width": width, "frame_height": height, "slots": normalized}
            save_calibration(calibration, slots_path)
            s.calibration = calibration
            s.camera.update_calibration(calibration)
            return {"saved": True, "slot_count": len(normalized), "calibration": calibration}
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/calibration/reference")
    async def api_capture_reference(request: Request):
        try:
            return state(request).camera.capture_reference()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/api/frame.jpg")
    async def api_raw_frame(request: Request):
        frame = state(request).camera.raw_jpeg()
        if frame is None:
            raise HTTPException(status_code=503, detail="No camera frame is available")
        from fastapi.responses import Response
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @application.get("/api/stream.mjpg")
    async def api_stream(request: Request):
        camera = state(request).camera

        async def generate():
            while True:
                if await request.is_disconnected():
                    break
                frame = camera.stream_jpeg()
                if frame is None:
                    await asyncio.sleep(0.1)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"
                await asyncio.sleep(0.08)

        return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

    @application.get("/api/display")
    async def api_display(request: Request):
        camera = state(request).camera.state()
        return {
            "total": camera["total"], "available": camera["free"],
            "occupied": camera["occupied"], "unknown": camera["unknown"],
            "slots": camera["slots"], "updated_at": time.time(),
            "camera_running": camera["running"], "source": camera["mode"],
        }

    @application.get("/api/emissions")
    async def api_emissions(request: Request):
        s = state(request)
        event_counts = s.database.event_counts()
        assumptions = s.settings.get("emissions", {})
        result = estimate_potential_savings(event_counts["vacancy_announcements"], assumptions)
        result.update({"slot_transitions": event_counts["slot_transitions"], "status": "scenario_estimate"})
        return result

    return application


app = create_app()
