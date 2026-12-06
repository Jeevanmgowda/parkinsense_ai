import json
import shutil
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_test_project(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir(parents=True, exist_ok=True)
    shutil.copytree(PROJECT_ROOT / "app" / "static", tmp_path / "app" / "static")
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    shutil.copy(PROJECT_ROOT / "config" / "parking_slots.json", tmp_path / "config" / "parking_slots.json")
    return tmp_path


def test_api_pages_status_and_parking(tmp_path):
    root = make_test_project(tmp_path)
    app = create_app(root_dir=root, start_demo=False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/display").status_code == 200
        assert client.get("/calibration").status_code == 200
        status = client.get("/api/status")
        assert status.status_code == 200
        assert status.json()["application"] == "ParkSense"
        parking = client.get("/api/parking")
        assert parking.status_code == 200
        assert parking.json()["total"] == 0
        assert client.get("/api/config").status_code == 200
        assert client.get("/api/parking/history").json()["samples"] == []
        assert client.get("/api/emissions").json()["status"] == "scenario_estimate"


def test_start_demo_and_save_calibration(tmp_path):
    root = make_test_project(tmp_path)
    app = create_app(root_dir=root, start_demo=False)
    with TestClient(app) as client:
        started = client.post("/api/camera/start", json={"mode": "demo"})
        assert started.status_code == 200
        assert started.json()["reference_loaded"] is True
        calibration = {
            "frame_width": 1280,
            "frame_height": 720,
            "slots": [{"id": "TEST1", "polygon": [[10, 10], [100, 10], [100, 100], [10, 100]]}],
        }
        saved = client.post("/api/calibration/save", json=calibration)
        assert saved.status_code == 200
        assert saved.json()["slot_count"] == 1
        assert client.get("/api/calibration").json()["slots"][0]["id"] == "TEST1"
        time.sleep(0.5)
        raw_frame = client.get("/api/frame.jpg")
        assert raw_frame.status_code == 200
        assert raw_frame.headers["content-type"] == "image/jpeg"
        reference = client.post("/api/calibration/reference")
        assert reference.status_code == 200
        assert reference.json()["saved"] is True
        assert (root / "data" / "reference" / "empty_reference.jpg").exists()
        assert client.post("/api/camera/stop").json()["stopped"] is True


def test_invalid_calibration_is_rejected(tmp_path):
    root = make_test_project(tmp_path)
    app = create_app(root_dir=root, start_demo=False)
    with TestClient(app) as client:
        response = client.post("/api/calibration/save", json={
            "frame_width": 100, "frame_height": 100,
            "slots": [{"id": "A1", "polygon": [[1, 1], [2, 2]]}],
        })
        assert response.status_code == 400
