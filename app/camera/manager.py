from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.camera.synthetic_source import SyntheticSource
from app.camera.video_file import VideoFileSource
from app.camera.webcam import WebcamSource
from app.database.database import Database
from app.vision.annotation import annotate_frame
from app.vision.slot_detector import SlotDetector


class CameraManager:
    def __init__(self, root_dir: Path, settings: dict[str, Any],
                 calibration: dict[str, Any], database: Database) -> None:
        self.root_dir = root_dir
        self.settings = settings
        self.calibration = calibration
        self.database = database
        self.detector = SlotDetector(calibration, settings)
        self.source = None
        self.source_name = "stopped"
        self.running = False
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._raw_frame: np.ndarray | None = None
        self._annotated_frame: np.ndarray | None = None
        self._jpeg: bytes | None = None
        self._slot_states: list[dict[str, Any]] = []
        self._last_sample_time = 0.0
        self._last_transition_states: dict[str, str] = {}
        self._started_at: float | None = None

    def _make_source(self, mode: str, device_index: int = 0, video_name: str = ""):
        if mode == "demo":
            return SyntheticSource()
        if mode == "webcam":
            return WebcamSource(device_index=device_index)
        if mode == "video":
            candidate = (self.root_dir / "data" / "videos" / video_name).resolve()
            videos_dir = (self.root_dir / "data" / "videos").resolve()
            if candidate.parent != videos_dir or not candidate.is_file():
                raise ValueError("Choose a video uploaded to the ParkSense videos folder")
            return VideoFileSource(candidate)
        raise ValueError("Unsupported camera mode. Use demo, webcam, or video.")

    def start(self, mode: str = "demo", device_index: int = 0, video_name: str = "") -> dict[str, Any]:
        self.stop()
        source = self._make_source(mode, device_index, video_name)
        if not source.open():
            message = "Could not open the selected video source. Check camera permissions, device index, or video file."
            with self._lock:
                self.error = message
                self.running = False
                self.source_name = mode
            raise RuntimeError(message)

        reference = source.reference_frame()
        if reference is None:
            reference_path = self.root_dir / "data" / "reference" / "empty_reference.jpg"
            if reference_path.exists():
                reference = cv2.imread(str(reference_path))
        if reference is not None:
            self.detector.set_reference(reference)
        else:
            self.detector.set_reference(None)

        with self._lock:
            self.source = source
            self.source_name = mode
            self.running = True
            self.error = None
            self._started_at = time.time()
            self._stop_event.clear()
            self._slot_states = []
            self._last_transition_states.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="parksense-camera", daemon=True)
        self._thread.start()
        return {"running": True, "mode": mode, "reference_loaded": reference is not None}

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        with self._lock:
            if self.source is not None:
                self.source.release()
            self.source = None
            self.running = False
            self._thread = None

    def update_settings(self, settings: dict[str, Any]) -> None:
        with self._lock:
            self.settings = settings
            self.detector = SlotDetector(self.calibration, settings)

    def update_calibration(self, calibration: dict[str, Any]) -> None:
        with self._lock:
            self.calibration = calibration
            self.detector.set_calibration(calibration)

    def capture_reference(self) -> dict[str, Any]:
        with self._lock:
            if self._raw_frame is None:
                raise RuntimeError("No camera frame is available. Start a camera before capturing a reference.")
            frame = self._raw_frame.copy()
            height, width = frame.shape[:2]
            target = self.root_dir / "data" / "reference" / "empty_reference.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(target), frame):
                raise RuntimeError("Could not write the reference image")
            self.detector.set_reference(frame)
        return {"saved": True, "path": "data/reference/empty_reference.jpg", "width": width, "height": height}

    def _capture_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                with self._lock:
                    source = self.source
                    interval = float(self.settings.get("vision", {}).get("detection_interval_seconds", 0.2))
                if source is None:
                    break
                ok, frame = source.read()
                if not ok or frame is None:
                    self.error = "Video source stopped returning frames."
                    time.sleep(0.2)
                    if self.source_name != "webcam":
                        break
                    continue
                with self._lock:
                    self._raw_frame = frame.copy()
                    states = self.detector.process(frame)
                    self._slot_states = states
                    annotated = annotate_frame(frame, self.calibration, states)
                    self._annotated_frame = annotated
                    encoded_ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 84])
                    if encoded_ok:
                        self._jpeg = encoded.tobytes()
                    counts = self._counts(states)
                    now = time.time()
                    if now - self._last_sample_time >= 5.0:
                        self.database.record_sample(counts, self.source_name)
                        self._last_sample_time = now
                    self._record_transitions(states)
                time.sleep(max(0.01, interval))
        except Exception as exc:  # Keep the API process alive and expose the fault.
            logging.exception("Camera processing loop failed")
            self.error = f"Camera processing error: {exc}"
        finally:
            with self._lock:
                self.running = False

    @staticmethod
    def _counts(states: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "total": len(states),
            "free": sum(item.get("status") == "FREE" for item in states),
            "occupied": sum(item.get("status") == "OCCUPIED" for item in states),
            "unknown": sum(item.get("status") == "UNKNOWN" for item in states),
        }

    def _record_transitions(self, states: list[dict[str, Any]]) -> None:
        for item in states:
            slot_id = item["id"]
            new_state = item["status"]
            old_state = self._last_transition_states.get(slot_id)
            if old_state is not None and old_state != new_state and old_state != "UNKNOWN" and new_state != "UNKNOWN":
                self.database.record_transition(slot_id, old_state, new_state)
            if new_state != "UNKNOWN":
                self._last_transition_states[slot_id] = new_state

    def state(self) -> dict[str, Any]:
        with self._lock:
            slots = [dict(item) for item in self._slot_states]
            counts = self._counts(slots)
            return {
                "running": self.running,
                "mode": self.source_name,
                "error": self.error,
                "started_at": self._started_at,
                "slots": slots,
                **counts,
                "occupancy_pct": round(counts["occupied"] / counts["total"] * 100, 1) if counts["total"] else 0.0,
            }

    def raw_jpeg(self) -> bytes | None:
        with self._lock:
            if self._raw_frame is None:
                return None
            ok, encoded = cv2.imencode(".jpg", self._raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return encoded.tobytes() if ok else None

    def stream_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg
