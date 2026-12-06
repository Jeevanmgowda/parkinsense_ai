from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
SETTINGS_PATH = CONFIG_DIR / "settings.json"
SLOTS_PATH = CONFIG_DIR / "parking_slots.json"
REFERENCE_PATH = DATA_DIR / "reference" / "empty_reference.jpg"
DB_PATH = DATA_DIR / "parksense.db"

DEFAULT_SETTINGS: dict[str, Any] = {
    "camera": {"mode": "demo", "device_index": 0, "video_name": ""},
    "vision": {
        "pixel_delta_threshold": 28,
        "occupancy_ratio_threshold": 0.10,
        "consecutive_frames": 3,
        "detection_interval_seconds": 0.2,
    },
    "emissions": {
        "idle_fuel_litres_per_hour": 0.8,
        "co2_kg_per_litre": 2.31,
        "avoided_search_seconds_per_vacancy": 180,
    },
}


def ensure_directories(root: Path = ROOT_DIR) -> None:
    for relative in ("config", "data/reference", "data/videos", "app/static/css", "app/static/js"):
        (root / relative).mkdir(parents=True, exist_ok=True)


def _merge_defaults(default: dict[str, Any], value: dict[str, Any]) -> dict[str, Any]:
    merged = dict(default)
    for key, item in value.items():
        if isinstance(item, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_defaults(merged[key], item)
        else:
            merged[key] = item
    return merged


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        save_settings(DEFAULT_SETTINGS, path)
        return json.loads(json.dumps(DEFAULT_SETTINGS))
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("settings root must be an object")
        return _merge_defaults(DEFAULT_SETTINGS, loaded)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.exception("Could not load settings from %s", path)
        raise RuntimeError(f"Invalid settings file {path}: {exc}") from exc


def save_settings(settings: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_calibration(path: Path = SLOTS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"frame_width": 1280, "frame_height": 720, "slots": []}
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or not isinstance(result.get("slots"), list):
            raise ValueError("calibration must contain a slots array")
        return result
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.exception("Could not load calibration from %s", path)
        raise RuntimeError(f"Invalid calibration file {path}: {exc}") from exc


def save_calibration(calibration: dict[str, Any], path: Path = SLOTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    temporary.replace(path)
