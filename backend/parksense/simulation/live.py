from __future__ import annotations

import json
import math
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select

from ..core.config import data_root
from ..db.models import OccupancyEvent, ParkingLot, ParkingSlot, ParkingZone, SimulationRun


def _counts(states: dict[str, str]) -> dict[str, int]:
    return {
        "total": len(states),
        "free": sum(v == "FREE" for v in states.values()),
        "occupied": sum(v == "OCCUPIED" for v in states.values()),
        "unknown": sum(v == "UNKNOWN" for v in states.values()),
    }


def _render_timeline(slots: list[dict[str, Any]], timeline: list[dict[str, str]], run_id: str) -> Path | None:
    """Render an explicitly synthetic top-down MP4 from recorded simulation states."""
    if not timeline:
        return None
    out = data_root() / "sim" / f"{run_id}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 720
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 8, (width, height))
    if not writer.isOpened():
        return None

    # Render at most 240 evenly sampled states to keep output size bounded.
    indices = np.linspace(0, len(timeline) - 1, min(240, len(timeline))).astype(int)
    colors = [(210, 150, 80), (90, 170, 210), (180, 130, 190), (80, 190, 150), (190, 180, 80)]
    slot_map = {s["id"]: s for s in slots}
    for frame_no, idx in enumerate(indices):
        state = timeline[int(idx)]
        frame = np.full((height, width, 3), (48, 55, 61), dtype=np.uint8)
        # Main traffic aisle.
        cv2.rectangle(frame, (0, 330), (width, 390), (39, 44, 49), -1)
        for x in range(10, width, 70):
            cv2.line(frame, (x, 360), (x + 34, 360), (190, 190, 180), 2)
        cv2.putText(frame, "PARKSENSE AI  |  SIMULATED PARKING LOT", (24, 38), cv2.FONT_HERSHEY_SIMPLEX, .75, (240, 245, 248), 2)
        for slot_id, status in state.items():
            s = slot_map.get(slot_id)
            if not s:
                continue
            pts = np.asarray(s["polygon"], dtype=np.int32)
            color = (68, 184, 106) if status == "FREE" else (65, 78, 220) if status == "OCCUPIED" else (40, 180, 220)
            cv2.fillPoly(frame, [pts], tuple(int(c * .18 + 48) for c in color))
            cv2.polylines(frame, [pts], True, color, 3)
            x, y = map(int, pts[0])
            cv2.putText(frame, s["name"], (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 2)
            if status == "OCCUPIED":
                x1, y1 = pts.min(axis=0); x2, y2 = pts.max(axis=0)
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                body = (cx - 33, cy - 65, cx + 33, cy + 65)
                cv2.rectangle(frame, (body[0], body[1]), (body[2], body[3]), colors[frame_no % len(colors)], -1)
                cv2.rectangle(frame, (cx - 24, cy - 42), (cx + 24, cy + 42), (48, 57, 68), -1)
                cv2.circle(frame, (cx - 25, cy - 43), 7, (20, 20, 20), -1)
                cv2.circle(frame, (cx + 25, cy - 43), 7, (20, 20, 20), -1)
                cv2.circle(frame, (cx - 25, cy + 43), 7, (20, 20, 20), -1)
                cv2.circle(frame, (cx + 25, cy + 43), 7, (20, 20, 20), -1)
        c = _counts(state)
        cv2.putText(frame, f"FREE {c['free']}   OCCUPIED {c['occupied']}   UNKNOWN {c['unknown']}", (24, height - 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (245, 245, 245), 2)
        cv2.putText(frame, "SYNTHETIC GROUND TRUTH — NOT A REAL CAMERA DETECTION", (24, height - 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (190, 125, 240), 1)
        writer.write(frame)
    writer.release()
    return out if out.exists() and out.stat().st_size else None


class LiveSimulationController:
    """Runs an interactive, reproducible simulation while keeping its state separate from real events."""

    def __init__(self, session_factory, project_root: Path):
        self.SessionFactory = session_factory
        self.project_root = Path(project_root)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._thread: threading.Thread | None = None
        self._snapshot: dict[str, Any] = {"running": False, "paused": False, "status": "idle", "data_origin": "simulation"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._snapshot))

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._snapshot.get("running"))

    def start(self, *, lot_id: str, seed: int = 42, duration_s: int = 90, speed: float = 4.0,
              arrival_rate_per_min: float = 4.0, audio_enabled: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("A live simulation is already running")
            self._stop = threading.Event()
            self._pause = threading.Event()
            run_id = str(uuid.uuid4())
            self._snapshot = {
                "running": True, "paused": False, "status": "starting", "run_id": run_id,
                "data_origin": "simulation", "tick": 0, "elapsed_real_s": 0,
                "elapsed_sim_min": 0, "speed": float(speed), "duration_s": int(duration_s),
                "arrival_rate_per_min": float(arrival_rate_per_min), "events": [],
                "vehicles": [], "traffic": [], "counts": {"total": 0, "free": 0, "occupied": 0, "unknown": 0},
                "slots": [], "audio_enabled": bool(audio_enabled), "video_url": None,
                "started_at": time.time(),
            }
            self._thread = threading.Thread(
                target=self._run,
                kwargs={"run_id": run_id, "lot_id": lot_id, "seed": int(seed), "duration_s": int(duration_s),
                        "speed": float(speed), "arrival_rate_per_min": float(arrival_rate_per_min), "audio_enabled": bool(audio_enabled)},
                name="parksense-live-simulation", daemon=True,
            )
            self._thread.start()
            return self.status()

    def pause(self) -> dict[str, Any]:
        self._pause.set()
        with self._lock:
            self._snapshot["paused"] = True
            self._snapshot["status"] = "paused"
        return self.status()

    def resume(self) -> dict[str, Any]:
        self._pause.clear()
        with self._lock:
            if self._snapshot.get("running"):
                self._snapshot["paused"] = False
                self._snapshot["status"] = "running"
        return self.status()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        return self.status()

    def _run(self, *, run_id, lot_id, seed, duration_s, speed, arrival_rate_per_min, audio_enabled):
        rng = random.Random(seed)
        timeline: list[dict[str, str]] = []
        slot_defs: list[dict[str, Any]] = []
        original: dict[str, tuple[str, float | None, str]] = {}
        occupied: dict[str, dict[str, Any]] = {}
        events: list[dict[str, Any]] = []
        started = time.monotonic()
        sim_minutes = 0.0
        tick = 0
        final_counts: dict[str, int] = {}
        run_pk = None
        lot_pk = None
        audio_last = 0.0
        try:
            with self.SessionFactory() as db:
                lot = db.scalar(select(ParkingLot).where(ParkingLot.public_id == lot_id))
                if not lot:
                    raise RuntimeError("Parking lot was not found")
                lot_pk = lot.id
                slots = [s for z in lot.zones for s in z.slots if s.active]
                if len(slots) < 2:
                    raise RuntimeError("Create at least two active parking spaces before running the simulation")
                for s in slots:
                    original[s.public_id] = (s.state, s.confidence, s.reason_code)
                    slot_defs.append({"id": s.public_id, "name": s.name, "zone": s.zone.name,
                                      "polygon": json.loads(s.polygon_json)})
                run = SimulationRun(public_id=run_id, seed=seed, scenario_json=json.dumps({
                    "lot_id": lot.public_id, "duration_s": duration_s, "speed": speed,
                    "arrival_rate_per_min": arrival_rate_per_min, "audio_enabled": audio_enabled,
                    "original_states": {k: list(v) for k, v in original.items()},
                }), result_json="{}", status="running")
                db.add(run); db.commit(); db.refresh(run); run_pk = run.id
                for s in slots:
                    s.state = "FREE"; s.confidence = 1.0; s.reason_code = "SIMULATION_GROUND_TRUTH"
                db.commit()
            with self._lock:
                self._snapshot.update({"status": "running", "slots": [{**s, "state": "FREE"} for s in slot_defs],
                                       "counts": _counts({s["id"]: "FREE" for s in slot_defs}), "total_slots": len(slot_defs)})

            tick_interval = max(0.25, min(1.0, 1.0 / max(1.0, min(speed, 4.0))))
            while not self._stop.is_set() and (time.monotonic() - started) < duration_s:
                while self._pause.is_set() and not self._stop.is_set():
                    time.sleep(.1)
                if self._stop.is_set():
                    break
                tick += 1
                sim_minutes += speed * tick_interval / 60.0
                state = {s["id"]: "FREE" for s in slot_defs}
                step_events = []
                # Departures are driven by a sampled simulated dwell time.
                for sid, car in list(occupied.items()):
                    if sim_minutes >= car["depart_at"]:
                        occupied.pop(sid, None)
                        step_events.append((sid, "OCCUPIED", "FREE", "vehicle_departed", car["vehicle_id"]))
                free_ids = [s["id"] for s in slot_defs if s["id"] not in occupied]
                arrival_p = min(.85, max(0.0, arrival_rate_per_min * speed * tick_interval / 60.0))
                if free_ids and rng.random() < arrival_p:
                    sid = rng.choice(free_ids)
                    vehicle_id = f"SIM-{tick:04d}-{rng.randint(10, 99)}"
                    occupied[sid] = {"vehicle_id": vehicle_id, "class_name": rng.choices(["car", "motorcycle", "van"], [0.78, .15, .07])[0],
                                     "color": rng.choice(["#6da9dc", "#d0a36b", "#7cb69d", "#b28acb", "#d17878"]),
                                     "depart_at": sim_minutes + rng.uniform(3.0, 12.0)}
                    step_events.append((sid, "FREE", "OCCUPIED", "vehicle_arrived", vehicle_id))
                for sid in occupied:
                    state[sid] = "OCCUPIED"
                with self.SessionFactory() as db:
                    for sid, old, new, reason, vehicle_id in step_events:
                        s = db.scalar(select(ParkingSlot).where(ParkingSlot.public_id == sid))
                        if not s:
                            continue
                        s.state = new; s.confidence = 1.0; s.reason_code = f"SIMULATION_{reason.upper()}"
                        db.add(OccupancyEvent(lot_id=lot_pk, slot_id=s.id, old_state=old, new_state=new,
                                              source_run_id=run_id, data_origin="simulation"))
                        slot_name = next(x["name"] for x in slot_defs if x["id"] == sid)
                        events.append({"tick": tick, "slot": slot_name, "slot_id": sid, "from": old, "to": new,
                                       "vehicle_id": vehicle_id, "reason": reason, "simulated_minute": round(sim_minutes, 2)})
                    db.commit()
                counts = _counts(state)
                parked = []
                slot_by_id = {s["id"]: s for s in slot_defs}
                for sid, car in occupied.items():
                    poly = np.asarray(slot_by_id[sid]["polygon"], dtype=float)
                    center = poly.mean(axis=0).tolist()
                    parked.append({"slot_id": sid, "vehicle_id": car["vehicle_id"], "class_name": car["class_name"],
                                   "color": car["color"], "x": center[0], "y": center[1]})
                traffic = []
                for i in range(3):
                    traffic.append({"id": f"T{i}", "x": float((tick * (26 + i * 7) + i * 340) % 1280),
                                    "y": float(353 + i * 8), "direction": 1, "color": ["#d4b17b", "#91a9c9", "#9ac5a7"][i]})
                frame_state = dict(state)
                if tick % max(1, round(1 / tick_interval)) == 0:
                    timeline.append(frame_state)
                elapsed = time.monotonic() - started
                snapshot = {
                    "running": True, "paused": False, "status": "running", "run_id": run_id,
                    "data_origin": "simulation", "tick": tick, "elapsed_real_s": round(elapsed, 1),
                    "elapsed_sim_min": round(sim_minutes, 2), "speed": speed, "duration_s": duration_s,
                    "arrival_rate_per_min": arrival_rate_per_min, "events_count": len(events),
                    "events": events[-12:], "vehicles": parked, "traffic": traffic, "counts": counts,
                    "slots": [{**s, "state": state[s["id"]]} for s in slot_defs],
                    "audio_enabled": audio_enabled,
                }
                with self._lock:
                    self._snapshot = snapshot
                final_counts = counts
                if audio_enabled and step_events and (time.monotonic() - audio_last) > 10:
                    self._synthesize_announcement(counts, run_id)
                    audio_last = time.monotonic()
                with self.SessionFactory() as db:
                    run = db.scalar(select(SimulationRun).where(SimulationRun.id == run_pk))
                    if run:
                        run.result_json = json.dumps({"ticks": tick, "events": len(events), "total_slots": len(slot_defs),
                                                      "occupied_final": counts["occupied"], "free_final": counts["free"],
                                                      "seed": seed, "data_origin": "simulation", "elapsed_sim_min": round(sim_minutes, 2)})
                        db.commit()
                time.sleep(tick_interval)

            # Snapshot the final state and video before restoring the real/current slot values.
            if not timeline:
                timeline.append({s["id"]: "FREE" for s in slot_defs})
            final_video = _render_timeline(slot_defs, timeline, run_id)
            with self.SessionFactory() as db:
                run = db.scalar(select(SimulationRun).where(SimulationRun.id == run_pk))
                if run:
                    run.status = "stopped" if self._stop.is_set() else "completed"
                    run.result_json = json.dumps({"ticks": tick, "events": len(events), "total_slots": len(slot_defs),
                                                  "occupied_final": final_counts.get("occupied", 0),
                                                  "free_final": final_counts.get("free", len(slot_defs)),
                                                  "seed": seed, "data_origin": "simulation",
                                                  "video_file": final_video.name if final_video else None,
                                                  "elapsed_sim_min": round(sim_minutes, 2), "events_detail": events})
                db.commit()
            with self._lock:
                self._snapshot.update({"running": False, "paused": False,
                                       "status": "stopped" if self._stop.is_set() else "completed",
                                       "events_count": len(events), "events": events[-12:],
                                       "counts": final_counts, "video_url": f"/api/v1/simulation/{run_id}/video" if final_video else None})
        except Exception as exc:
            with self._lock:
                self._snapshot.update({"running": False, "paused": False, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            try:
                with self.SessionFactory() as db:
                    if run_pk:
                        run = db.scalar(select(SimulationRun).where(SimulationRun.id == run_pk))
                        if run:
                            run.status = "failed"; run.result_json = json.dumps({"error": str(exc), "data_origin": "simulation"}); db.commit()
            except Exception:
                pass
        finally:
            # Simulated states must never persist as if they were real observations.
            if original and lot_pk is not None:
                try:
                    with self.SessionFactory() as db:
                        for sid, (old_state, confidence, reason) in original.items():
                            s = db.scalar(select(ParkingSlot).where(ParkingSlot.public_id == sid))
                            if s:
                                s.state = old_state; s.confidence = confidence; s.reason_code = reason
                        db.commit()
                except Exception:
                    pass
            with self._lock:
                self._snapshot["running"] = False

    def _synthesize_announcement(self, counts: dict[str, int], run_id: str) -> None:
        try:
            from ..audio.tts import discover_tts
            from ..db.models import AudioEvent
            engine = discover_tts()
            if not engine:
                return
            audio_id = str(uuid.uuid4())
            out = data_root() / "audio" / f"{audio_id}.wav"
            text = f"Simulation update. {counts['free']} spaces are available and {counts['occupied']} are occupied."
            engine.synthesize(text, out)
            with self.SessionFactory() as db:
                db.add(AudioEvent(public_id=audio_id, text=text, status="synthesized", engine=engine.name,
                                  wav_relpath=f"data/audio/{audio_id}.wav", dedupe_key=f"simulation:{run_id}:{counts['free']}"))
                db.commit()
        except Exception:
            return
