from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DATA_SUBDIRS = (
    "videos",
    "images",
    "datasets",
    "models",
    "audio",
    "outputs",
    "sim",
    "logs",
    "thumbnails",
    "frames",
)


def project_root() -> Path:
    return Path(os.environ.get("PARKSENSE_ROOT", str(PACKAGE_ROOT))).resolve()


def data_root() -> Path:
    return Path(os.environ.get("PARKSENSE_DATA_DIR", str(project_root() / "data"))).resolve()


def db_path() -> Path:
    return data_root() / "parksense_ai.db"


def ensure_data_dirs() -> None:
    root = data_root()
    root.mkdir(parents=True, exist_ok=True)
    for name in DATA_SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
