from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select

from .core.config import data_root
from .services import settings_service
from .db.models import OccupancyEvent, ParkingLot, ParkingSlot, ParkingZone, AudioEvent
from .vision.detectors import build_detector
from .vision.tracking.tracker import MultiObjectTracker
from .vision.occupancy.engine import OccupancyEngine
from .vision.occupancy.classical import ClassicalOccupancyEngine


class LiveCameraController:
    """Optional USB-webcam integration. Uploaded-video processing remains the primary real-footage path."""

    def __init__(self, session_factory, project_root: Path):
        self.SessionFactory = session_factory
        self.project_root = Path(project_root)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._reference_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap = None
        self._last_frame: np.ndarray | None = None
        self._jpeg: bytes | None = None
        self._reference_ready = False
        self._snapshot: dict[str, Any] = {"running": False, "mode": "stopped", "low_trust": False, "reference_ready": False, "error": None}

    def status(self):
        with self._lock:
            return json.loads(json.dumps(self._snapshot))

    def is_running(self):
        with self._lock:
            return bool(self._snapshot.get("running"))

    def start(self, lot_id: str, device_index: int = 0, allow_classical_fallback: bool = True):
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Live camera is already running")
            self._stop = threading.Event()
            self._reference_requested = threading.Event()
            self._jpeg = None
            self._last_frame = None
            self._reference_ready = False
            self._snapshot = {"running": True, "mode": "starting", "source": "usb_camera", "device_index": int(device_index),
                              "low_trust": False, "reference_ready": False, "error": None,
                              "counts": {"total": 0, "free": 0, "occupied": 0, "unknown": 0}, "slots": []}
            self._thread = threading.Thread(target=self._run, args=(lot_id, int(device_index), bool(allow_classical_fallback)),
                                            daemon=True, name="parksense-live-usb-camera")
            self._thread.start()
            return self.status()

    def stop(self):
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=4)
        with self._lock:
            self._snapshot["running"] = False
            self._snapshot["mode"] = "stopped"
            self._thread = None
        return self.status()

    def capture_reference(self):
        with self._lock:
            if not self._snapshot.get("running"):
                raise RuntimeError("Start the USB camera before capturing an empty-space reference")
            self._reference_requested.set()
        return {"requested": True, "message": "Reference will be captured from the next camera frame. Ensure the parking area is empty for the most reliable classical baseline."}

    def jpeg(self):
        with self._lock:
            return self._jpeg

    def _run(self, lot_id: str, device_index: int, allow_fallback: bool):
        cap = None
        try:
            with self.SessionFactory() as db:
                lot = db.scalar(select(ParkingLot).where(ParkingLot.public_id == lot_id))
                if not lot:
                    raise RuntimeError("Parking lot not found")
                slots = []
                for zone in lot.zones:
                    for slot in zone.slots:
                        if slot.active:
                            slots.append({"id": slot.public_id, "name": slot.name, "polygon": json.loads(slot.polygon_json), "active": True})
                if not slots:
                    raise RuntimeError("Calibrate at least one parking slot before starting live camera integration")
                lot_pk = lot.id
            if sys.platform.startswith("win"):
                cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    cap.release(); cap = cv2.VideoCapture(device_index, cv2.CAP_MSMF)
                if not cap.isOpened():
                    cap.release(); cap = cv2.VideoCapture(device_index)
            else:
                cap = cv2.VideoCapture(device_index)
                if not cap.isOpened():
                    cap.release(); cap = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open camera device {device_index}. Check webcam permissions and that another application is not using it.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            with self.SessionFactory() as db:
                cfg = settings_service.get(db)
            detector = None
            low_trust = False
            mode = "deep_learning"
            try:
                backend = cfg["detector"].get("backend", "torchvision")
                weight_rel = cfg["detector"].get("weights_path")
                weight_path = (self.project_root / weight_rel).resolve() if weight_rel else None
                if weight_path and self.project_root not in weight_path.parents:
                    raise RuntimeError("Configured detector weights path escapes project directory")
                if not weight_path or not weight_path.is_file():
                    raise FileNotFoundError("No active local vehicle detector checkpoint")
                detector = build_detector(backend, str(weight_path), cfg.get("device", "cpu"))
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(f"Vehicle detector unavailable: {exc}") from exc
                mode = "classical_fallback_low_trust"
                low_trust = True
            classical = ClassicalOccupancyEngine(slots)
            tracker = MultiObjectTracker(buffer_s=cfg["tracking"].get("track_buffer_s", 3), match_iou=cfg["tracking"].get("match_iou", .3))
            occupancy = OccupancyEngine(slots, cfg["occupancy"])
            previous: dict[str, str] = {}
            frame_idx = 0
            last_db = 0.0
            with self._lock:
                self._snapshot.update({"mode": mode, "low_trust": low_trust, "model_backend": cfg["detector"].get("backend") if detector else None,
                                       "reference_ready": False, "message": "Capture an empty-space reference for classical mode." if low_trust else "Deep-learning detector active."})
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(.05)
                    continue
                frame_idx += 1
                h, w = frame.shape[:2]
                with self._lock:
                    self._last_frame = frame.copy()
                if self._reference_requested.is_set() and detector is None:
                    classical.set_reference(frame)
                    self._reference_requested.clear()
                    self._reference_ready = True
                    with self._lock:
                        self._snapshot["reference_ready"] = True
                        self._snapshot["message"] = "Empty-space reference captured. Occupancy comparison is active and remains low-trust."
                if detector is not None:
                    ds = detector.detect(frame, frame_idx, frame_idx / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 25), cfg["detector"].get("confidence", .35))
                    ds = tracker.update(ds, frame_idx / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 25))
                    speeds = {tid: tracker.speed(tid) for tid in tracker.tracks}
                    obs = occupancy.update(ds, frame_idx / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 25), frame.shape, speeds)
                    states = {o.slot_id: o.state for o in obs}
                    overlay = frame.copy()
                    for d in ds:
                        x1, y1, x2, y2 = map(int, d.bbox_xyxy)
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 170, 25), 2)
                        cv2.putText(overlay, f"{d.class_name} {d.track_id or ''} {d.confidence:.2f}", (x1, max(16, y1-4)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,170,25), 1)
                    by_id = {s["id"]: s for s in slots}
                    for o in obs:
                        p = np.asarray(by_id[o.slot_id]["polygon"], dtype=np.int32)
                        color = (70,190,100) if o.state == "FREE" else (55,65,220) if o.state == "OCCUPIED" else (35,180,225)
                        cv2.polylines(overlay, [p], True, color, 3)
                        cv2.putText(overlay, f"{by_id[o.slot_id]['name']} {o.state}", tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
                else:
                    raw = classical.process(frame)
                    states = {o["slot_id"]: (o["state"] if self._reference_ready else "UNKNOWN") for o in raw}
                    overlay = frame.copy()
                    by_id = {s["id"]: s for s in slots}
                    for o in raw:
                        state = states[o["slot_id"]]
                        p = np.asarray(by_id[o["slot_id"]]["polygon"], dtype=np.int32)
                        color = (70,190,100) if state == "FREE" else (55,65,220) if state == "OCCUPIED" else (35,180,225)
                        cv2.polylines(overlay, [p], True, color, 3)
                        cv2.putText(overlay, f"{by_id[o['slot_id']]['name']} {state} · LOW TRUST", tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1)
                for sid, new_state in states.items():
                    old_state = previous.get(sid)
                    if old_state and old_state != new_state and old_state != "UNKNOWN" and new_state != "UNKNOWN":
                        with self.SessionFactory() as db:
                            slot = db.scalar(select(ParkingSlot).where(ParkingSlot.public_id == sid))
                            if slot:
                                slot.state = new_state; slot.reason_code = "LIVE_CAMERA_LOW_TRUST" if low_trust else "LIVE_CAMERA_DETECTOR"
                                slot.confidence = None
                                db.add(OccupancyEvent(lot_id=lot_pk, slot_id=slot.id, old_state=old_state, new_state=new_state, data_origin="live_camera"))
                                db.commit()
                    previous[sid] = new_state
                if time.monotonic() - last_db > 1.0:
                    with self.SessionFactory() as db:
                        for sid, new_state in states.items():
                            slot = db.scalar(select(ParkingSlot).where(ParkingSlot.public_id == sid))
                            if slot:
                                slot.state = new_state
                                slot.reason_code = "LIVE_CAMERA_LOW_TRUST" if low_trust else "LIVE_CAMERA_DETECTOR"
                        db.commit()
                    last_db = time.monotonic()
                c = {"total": len(states), "free": sum(v == "FREE" for v in states.values()),
                     "occupied": sum(v == "OCCUPIED" for v in states.values()), "unknown": sum(v == "UNKNOWN" for v in states.values())}
                cv2.putText(overlay, "LIVE CAMERA · LOW TRUST" if low_trust else "LIVE CAMERA · MODEL INFERENCE", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,245,250), 2)
                cv2.putText(overlay, f"FREE {c['free']}  OCCUPIED {c['occupied']}  UNKNOWN {c['unknown']}", (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, .65, (240,245,250), 2)
                success, encoded = cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if success:
                    with self._lock:
                        self._jpeg = encoded.tobytes()
                        self._snapshot.update({"running": True, "mode": mode, "low_trust": low_trust, "reference_ready": self._reference_ready,
                                               "counts": c, "slots": [{**s, "state": states.get(s["id"], "UNKNOWN")} for s in slots],
                                               "frame_index": frame_idx, "updated_at": time.time()})
                time.sleep(.03)
        except Exception as exc:
            with self._lock:
                self._snapshot.update({"running": False, "mode": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._snapshot["running"] = False
                if self._snapshot.get("mode") != "error":
                    self._snapshot["mode"] = "stopped"
