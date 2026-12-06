#!/usr/bin/env python3
"""Convert the locally extracted MetaPKLot/CNRPark-EXT COCO annotations and import them into ParkSense.

Expected inputs (created by the user's successful extraction command):
  data/datasets/MetaPKLot/CNRPark-EXT/...
  data/datasets/MetaPKLot/annotations/extracted/cars/**/*.json
  data/datasets/MetaPKLot/annotations/extracted/spots/**/*.json

Outputs:
  data/datasets/MetaPKLot/parksense_import/vehicle_detection/camera*.zip
  data/datasets/MetaPKLot/parksense_import/slot_occupancy/camera*.zip
  data/datasets/metapklot_vehicle_yolo/dataset.yaml (+ hard-linked images/labels)
  data/datasets/MetaPKLot/import_state.json

This script does not download data. It uses the files already on disk.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import http.cookiejar
import zipfile
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT / "data/datasets/MetaPKLot"
IMAGE_ROOT = DATASET_ROOT / "CNRPark-EXT"
CAR_JSON_ROOT = DATASET_ROOT / "annotations/extracted/cars"
SPOT_JSON_ROOT = DATASET_ROOT / "annotations/extracted/spots"
STAGING_ROOT = DATASET_ROOT / "parksense_import"
STATE_PATH = DATASET_ROOT / "import_state.json"
VEHICLE_YOLO_ROOT = PROJECT / "data/datasets/metapklot_vehicle_yolo"

SOURCE_URL = "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset"
LICENSE_NOTE = "Underlying dataset terms must be checked at the original source before redistribution or commercial use; this import is for local research/evaluation only."


def safe_image_path(file_name: str) -> Path:
    rel = PurePosixPath(str(file_name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe COCO file_name: {file_name}")
    path = (DATASET_ROOT / Path(*rel.parts)).resolve()
    if DATASET_ROOT.resolve() not in path.parents:
        raise ValueError(f"Image path escapes dataset root: {file_name}")
    return path


def camera_from_path(file_name: str) -> str:
    for part in PurePosixPath(file_name).parts:
        m = re.fullmatch(r"camera(\d+)", part, re.IGNORECASE)
        if m:
            return f"camera{int(m.group(1))}"
    return "camera_unknown"


def group_from_path(file_name: str) -> str:
    parts = list(PurePosixPath(file_name).parts)
    if parts and parts[0].lower() == "cnrpark-ext":
        parts = parts[1:]
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    return "unknown_group"


def load_coco_collection(folder: Path, kind: str) -> list[tuple[str, dict[str, Any]]]:
    files = sorted(folder.rglob("*.json"))
    if not files:
        raise FileNotFoundError(f"No extracted {kind} COCO JSON files found under {folder}")
    result = []
    for file in files:
        with file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data.get("images"), list) or not isinstance(data.get("annotations"), list):
            raise ValueError(f"Not a COCO instances JSON: {file}")
        result.append((file.name, data))
    return result


def camera_images(coco: dict[str, Any]) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    images = {int(x["id"]): x for x in coco.get("images", [])}
    anns: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        try:
            anns[int(ann["image_id"])].append(ann)
        except Exception:
            continue
    return images, anns


def normalized_yolo_bbox(bbox: list[float], width: int, height: int) -> str | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x, y, w, h = map(float, bbox)
    if width <= 0 or height <= 0 or w <= 0 or h <= 0:
        return None
    x1 = max(0.0, min(float(width), x))
    y1 = max(0.0, min(float(height), y))
    x2 = max(0.0, min(float(width), x + w))
    y2 = max(0.0, min(float(height), y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def deterministic_group_splits(group_keys: list[str], seed: int = 42) -> dict[str, str]:
    keys = sorted(set(group_keys))
    random.Random(seed).shuffle(keys)
    n = len(keys)
    if n == 0:
        return {}
    if n == 1:
        return {keys[0]: "train"}
    if n == 2:
        return {keys[0]: "train", keys[1]: "test"}
    n_train = max(1, int(round(n * 0.70)))
    n_val = max(1, int(round(n * 0.20)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    mapping: dict[str, str] = {}
    for i, key in enumerate(keys):
        mapping[key] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return mapping


def unique_stem(file_name: str, image_id: int) -> str:
    p = PurePosixPath(file_name)
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.stem)[:80]
    digest = hashlib.sha1(str(file_name).encode()).hexdigest()[:8]
    return f"{base}_{image_id}_{digest}"


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_vehicle_dataset(car_docs: list[tuple[str, dict[str, Any]]], max_frames_per_camera: int = 0) -> dict[str, Any]:
    marker = VEHICLE_YOLO_ROOT / ".parksense_metapklot_managed"
    if VEHICLE_YOLO_ROOT.exists() and not marker.exists():
        raise RuntimeError(
            f"Refusing to overwrite existing directory without management marker: {VEHICLE_YOLO_ROOT}"
        )
    if VEHICLE_YOLO_ROOT.exists():
        shutil.rmtree(VEHICLE_YOLO_ROOT)
    VEHICLE_YOLO_ROOT.mkdir(parents=True, exist_ok=True)
    marker.write_text("Generated by scripts/integrate_metapklot.py\n", encoding="utf-8")
    for split in ("train", "val", "test"):
        (VEHICLE_YOLO_ROOT / "images" / split).mkdir(parents=True, exist_ok=True)
        (VEHICLE_YOLO_ROOT / "labels" / split).mkdir(parents=True, exist_ok=True)

    records = []
    missing = []
    for json_name, coco in car_docs:
        images, anns_by_image = camera_images(coco)
        for image_id, image_meta in images.items():
            file_name = str(image_meta.get("file_name", ""))
            source = safe_image_path(file_name)
            if not source.is_file():
                missing.append(file_name)
                continue
            camera = camera_from_path(file_name)
            group = group_from_path(file_name)
            width = int(image_meta.get("width") or 0)
            height = int(image_meta.get("height") or 0)
            if width <= 0 or height <= 0:
                im = cv2.imread(str(source))
                if im is None:
                    missing.append(file_name)
                    continue
                height, width = im.shape[:2]
            lines = []
            for ann in anns_by_image.get(image_id, []):
                # This CNRPark-EXT COCO set labels cars, category_id=1 in the supplied files.
                cat = int(ann.get("category_id", -1))
                if cat != 1:
                    continue
                line = normalized_yolo_bbox(ann.get("bbox", []), width, height)
                if line:
                    lines.append(line)
            records.append({
                "image_id": image_id,
                "file_name": file_name,
                "source": source,
                "camera": camera,
                "group": group,
                "width": width,
                "height": height,
                "labels": lines,
            })

    if max_frames_per_camera > 0:
        limited = []
        by_cam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_cam[r["camera"]].append(r)
        rng = random.Random(42)
        for cam, items in sorted(by_cam.items()):
            rng.shuffle(items)
            limited.extend(items[:max_frames_per_camera])
        records = limited

    split_map = deterministic_group_splits([r["group"] for r in records])
    camera_counts = Counter()
    split_counts = Counter()
    for r in records:
        split = split_map[r["group"]]
        p = PurePosixPath(r["file_name"])
        stem = unique_stem(r["file_name"], r["image_id"])
        ext = p.suffix.lower() if p.suffix else ".jpg"
        image_dst = VEHICLE_YOLO_ROOT / "images" / split / f"{stem}{ext}"
        label_dst = VEHICLE_YOLO_ROOT / "labels" / split / f"{stem}.txt"
        hardlink_or_copy(r["source"], image_dst)
        label_dst.write_text("\n".join(r["labels"]) + ("\n" if r["labels"] else ""), encoding="utf-8")
        r["split"] = split
        r["archive_rel"] = f"images/{r['camera']}/{r['group'].split('/', 1)[1] if '/' in r['group'] else 'unknown'}/{p.name}"
        # archive_rel is replaced below with the safe original relative path minus the CNRPark-EXT root.
        rel_parts = list(PurePosixPath(r["file_name"]).parts)
        if rel_parts and rel_parts[0].lower() == "cnrpark-ext":
            rel_parts = rel_parts[1:]
        r["archive_rel"] = "images/" + "/".join(rel_parts)
        camera_counts[r["camera"]] += 1
        split_counts[split] += 1

    yaml_text = (
        f"path: {VEHICLE_YOLO_ROOT.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n  0: car\n"
    )
    (VEHICLE_YOLO_ROOT / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (VEHICLE_YOLO_ROOT / "classes.txt").write_text("car\n", encoding="utf-8")
    return {
        "records": records,
        "missing_images": missing,
        "camera_counts": dict(camera_counts),
        "split_counts": dict(split_counts),
        "yaml": str((VEHICLE_YOLO_ROOT / "dataset.yaml").relative_to(PROJECT)),
    }


def build_vehicle_archives(vehicle: dict[str, Any]) -> list[Path]:
    out_dir = STAGING_ROOT / "vehicle_detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in vehicle["records"]:
        by_camera[r["camera"]].append(r)
    paths = []
    for camera, records in sorted(by_camera.items()):
        archive_path = out_dir / f"{camera}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("classes.txt", "car\n")
            for r in records:
                image_arc = r["archive_rel"]
                label_arc = str(PurePosixPath(image_arc).with_suffix(".txt")).replace("images/", "labels/", 1)
                z.write(r["source"], image_arc)
                z.writestr(label_arc, "\n".join(r["labels"]) + ("\n" if r["labels"] else ""))
        if archive_path.stat().st_size >= 900 * 1024 * 1024:
            raise RuntimeError(f"{archive_path} is too large for the ParkSense API upload limit")
        paths.append(archive_path)
        print(f"[vehicle] {camera}: {len(records)} frames -> {archive_path.stat().st_size / 1024 / 1024:.1f} MiB")
    return paths


def polygon_crop(image: np.ndarray, ann: dict[str, Any]) -> tuple[np.ndarray | None, bool]:
    h, w = image.shape[:2]
    bbox = ann.get("bbox") or []
    if len(bbox) != 4:
        return None, False
    x, y, bw, bh = map(float, bbox)
    if bw <= 3 or bh <= 3:
        return None, False
    pad = max(2, int(round(max(bw, bh) * 0.035)))
    x0 = max(0, int(np.floor(x)) - pad)
    y0 = max(0, int(np.floor(y)) - pad)
    x1 = min(w, int(np.ceil(x + bw)) + pad)
    y1 = min(h, int(np.ceil(y + bh)) + pad)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None, False
    crop = image[y0:y1, x0:x1].copy()
    masked = False
    segmentation = ann.get("segmentation")
    polygons = []
    if isinstance(segmentation, list):
        for poly in segmentation:
            if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] -= x0
                pts[:, 1] -= y0
                pts = np.round(pts).astype(np.int32)
                polygons.append(pts)
    if polygons:
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, polygons, 255)
        inside = crop[mask > 0]
        if len(inside) > 20:
            fill = np.median(inside, axis=0).astype(np.uint8)
            crop[mask == 0] = fill
            masked = True
    return crop, masked


def prepare_spot_samples(spot_docs: list[tuple[str, dict[str, Any]]], max_per_camera_per_class: int = 350) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Collect lightweight annotation references; do not retain thousands of image crops in RAM."""
    candidates: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"vacant_space": [], "occupied_space": []})
    missing_images = []
    category_names: dict[int, str] = {}

    for json_name, coco in spot_docs:
        category_names = {int(c["id"]): str(c["name"]).lower() for c in coco.get("categories", [])}
        images, anns_by_image = camera_images(coco)
        for image_id, image_meta in images.items():
            file_name = str(image_meta.get("file_name", ""))
            source = safe_image_path(file_name)
            if not source.is_file():
                missing_images.append(file_name)
                continue
            camera = camera_from_path(file_name)
            for ann in anns_by_image.get(image_id, []):
                raw_name = category_names.get(int(ann.get("category_id", -1)), "")
                if raw_name in {"empty", "free", "vacant"}:
                    cls = "vacant_space"
                elif raw_name in {"occupied", "busy"}:
                    cls = "occupied_space"
                else:
                    continue
                bbox = ann.get("bbox")
                segmentation = ann.get("segmentation")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                candidates[camera][cls].append({
                    "camera": camera,
                    "group": group_from_path(file_name),
                    "source": str(source),
                    "source_file": file_name,
                    "image_id": image_id,
                    "annotation_id": int(ann.get("id", 0)),
                    "class_name": cls,
                    "bbox": bbox,
                    "segmentation": segmentation,
                })

    rng = random.Random(42)
    selected: dict[str, list[dict[str, Any]]] = {}
    counts = {}
    for camera, classes in sorted(candidates.items()):
        selected[camera] = []
        counts[camera] = {}
        for cls in ("vacant_space", "occupied_space"):
            items = classes[cls]
            rng.shuffle(items)
            chosen = items[:max_per_camera_per_class] if max_per_camera_per_class > 0 else items
            selected[camera].extend(chosen)
            counts[camera][cls] = len(chosen)
    return selected, {"counts": counts, "missing_images": missing_images, "category_names": category_names}

def build_spot_archives(samples: dict[str, list[dict[str, Any]]]) -> list[Path]:
    out_dir = STAGING_ROOT / "slot_occupancy"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for camera, items in sorted(samples.items()):
        archive_path = out_dir / f"{camera}.zip"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("classes.txt", "vacant_space\noccupied_space\n")
            for item in items:
                image = cv2.imread(item["source"])
                if image is None:
                    continue
                ann = {"bbox": item["bbox"], "segmentation": item["segmentation"]}
                crop, masked = polygon_crop(image, ann)
                del image
                if crop is None:
                    continue
                ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    continue
                group = item["group"].split("/", 1)[1] if "/" in item["group"] else item["group"]
                name = f"spot_{item['image_id']}_{item['annotation_id']}.jpg"
                image_arc = f"images/{camera}/{group}/{name}"
                label_arc = f"labels/{camera}/{group}/{Path(name).with_suffix('.txt').name}"
                class_id = 0 if item["class_name"] == "vacant_space" else 1
                z.writestr(image_arc, encoded.tobytes())
                z.writestr(label_arc, f"{class_id} 0.5 0.5 1.0 1.0\n")
        if archive_path.stat().st_size >= 900 * 1024 * 1024:
            raise RuntimeError(f"{archive_path} is too large for the ParkSense API upload limit")
        paths.append(archive_path)
        print(f"[occupancy] {camera}: {len(items)} polygon crops -> {archive_path.stat().st_size / 1024 / 1024:.1f} MiB")
    return paths

def api_client(base_url: str):
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def request(method: str, path: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None):
        h = dict(headers or {})
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(base_url.rstrip("/") + path, data=body, headers=h, method=method)
        try:
            with opener.open(req, timeout=180) as response:
                raw = response.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API {method} {path} returned HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"API request failed for {method} {path}: {exc}") from exc

    def cookie_header() -> str:
        return "; ".join(f"{c.name}={c.value}" for c in jar)

    def upload(path: str, archive_path: Path, csrf: str) -> dict[str, Any]:
        url = urllib.parse.urlsplit(base_url)
        boundary = "----ParkSenseMetaPKLot" + hashlib.sha256(str(time.time()).encode()).hexdigest()[:16]
        filename = archive_path.name
        prefix = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/zip\r\n\r\n"
        ).encode("utf-8")
        suffix = f"\r\n--{boundary}--\r\n".encode("utf-8")
        length = len(prefix) + archive_path.stat().st_size + len(suffix)
        if length > 1024 * 1024 * 1024:
            raise RuntimeError(f"Upload exceeds 1 GiB API limit: {archive_path}")
        conn_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(url.hostname, url.port, timeout=300)
        try:
            target = (url.path.rstrip("/") + path) or "/"
            conn.putrequest("POST", target)
            conn.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            conn.putheader("Content-Length", str(length))
            conn.putheader("X-CSRF-Token", csrf)
            conn.putheader("Cookie", cookie_header())
            conn.endheaders()
            conn.send(prefix)
            with archive_path.open("rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    conn.send(chunk)
            conn.send(suffix)
            response = conn.getresponse()
            raw = response.read()
            if response.status < 200 or response.status >= 300:
                raise RuntimeError(f"API upload returned HTTP {response.status}: {raw.decode('utf-8', errors='replace')}")
            return json.loads(raw.decode("utf-8")) if raw else {}
        finally:
            conn.close()

    return request, upload


def login_to_api(base_url: str) -> tuple[Any, Any, str]:
    request, upload = api_client(base_url)
    status = request("GET", "/api/v1/auth/setup-status")
    if status.get("needs_admin"):
        print("No administrator is configured yet. Create the first administrator.")
        username = input("Admin username (3-80 chars): ").strip()
        password = getpass.getpass("Admin password (at least 10 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            raise RuntimeError("Passwords do not match")
        result = request("POST", "/api/v1/auth/setup", {"username": username, "password": password})
    else:
        username = input("ParkSense admin/trainer username: ").strip()
        password = getpass.getpass("ParkSense password: ")
        result = request("POST", "/api/v1/auth/login", {"username": username, "password": password})
    csrf = result.get("csrf_token")
    if not csrf:
        raise RuntimeError("Login succeeded but API did not return a CSRF token")
    me = request("GET", "/api/v1/auth/me")
    role = me.get("user", {}).get("role")
    if role not in {"trainer", "admin"}:
        raise RuntimeError(f"Dataset import requires trainer/admin role; current role is {role!r}")
    return request, upload, csrf


def load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"datasets": {}, "uploaded_batches": {}}


def save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def create_or_resume_dataset(request, state: dict[str, Any], key: str, name: str, task: str, classes: list[str]) -> str:
    datasets = request("GET", "/api/v1/datasets").get("items", [])
    known = state.get("datasets", {}).get(key)
    if known:
        if not any(d.get("id") == known for d in datasets):
            raise RuntimeError(f"Saved dataset ID {known} for {key} no longer exists in the ParkSense database")
        return known
    existing = next((d for d in datasets if d.get("name") == name), None)
    if existing:
        if int(existing.get("images", 0)) > 0:
            raise RuntimeError(
                f"Dataset '{name}' already exists with {existing['images']} images but no local import state. "
                "Refusing to duplicate it. Inspect Dataset Manager before proceeding."
            )
        dataset_id = existing["id"]
    else:
        created = request("POST", "/api/v1/datasets", {
            "name": name,
            "task": task,
            "format": "yolo",
            "license": "source terms require verification; local research/evaluation import",
            "provenance": {
                "source": SOURCE_URL,
                "upstream_dataset": "CNRPark-EXT within MetaPKLot-Dataset",
                "annotation_format": "COCO instances JSON converted to ParkSense YOLO boxes",
                "classes": classes,
                "license_note": LICENSE_NOTE,
                "imported_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        }, headers={"X-CSRF-Token": state["csrf_token"]})
        dataset_id = created["id"]
    state.setdefault("datasets", {})[key] = dataset_id
    save_state(state)
    return dataset_id


def upload_batches(request, upload, csrf: str, state: dict[str, Any], dataset_key: str, dataset_id: str, archives: list[Path]) -> None:
    state.setdefault("uploaded_batches", {}).setdefault(dataset_key, [])
    done = set(state["uploaded_batches"][dataset_key])
    for archive in archives:
        batch = archive.stem
        if batch in done:
            print(f"[resume] {dataset_key}/{batch} already imported; skipping")
            continue
        route = f"/api/v1/datasets/{dataset_id}/archive"
        print(f"[upload] {dataset_key}/{batch}: {archive.stat().st_size / 1024 / 1024:.1f} MiB")
        result = upload(route, archive, csrf)
        print(f"[imported] {batch}: {result.get('images_imported', 0)} images, {result.get('annotations_imported', 0)} annotations")
        state["uploaded_batches"][dataset_key].append(batch)
        save_state(state)

    split_result = request(
        "POST", f"/api/v1/datasets/{dataset_id}/split", {"seed": 42},
        headers={"X-CSRF-Token": csrf},
    )
    print(f"[split] {dataset_key}: {json.dumps(split_result)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--max-spots-per-camera-per-class", type=int, default=350,
                        help="Balanced occupancy crop cap per class per camera; use 0 for all")
    parser.add_argument("--max-vehicle-frames-per-camera", type=int, default=0,
                        help="Use all vehicle frames by default; set a positive cap for a smaller import")
    parser.add_argument("--prepare-only", action="store_true", help="Build archives and YOLO dataset but do not upload to ParkSense")
    parser.add_argument("--upload", action="store_true", help="Upload converted datasets into the running ParkSense API")
    parser.add_argument("--train-occupancy-classifier", action="store_true",
                        help="After import, queue the real slot-occupancy classifier training job")
    parser.add_argument("--rebuild", action="store_true",
                        help="Recreate converted archives even if a previous prepare-only run exists")
    args = parser.parse_args()

    if args.prepare_only and args.upload:
        parser.error("Use either --prepare-only or --upload, not both")
    if not args.prepare_only and not args.upload:
        parser.error("Specify --prepare-only first, then --upload when ready")
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(f"Image folder not found: {IMAGE_ROOT}")
    for p in (CAR_JSON_ROOT, SPOT_JSON_ROOT):
        if not p.is_dir():
            raise FileNotFoundError(f"Extracted annotations not found: {p}")

    manifest_path = STAGING_ROOT / "conversion_manifest.json"
    reuse_prepared = args.upload and manifest_path.is_file() and not args.rebuild
    if reuse_prepared:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        vehicle_archives = [PROJECT / p for p in manifest.get("vehicle_archives", [])]
        spot_archives = [PROJECT / p for p in manifest.get("occupancy_archives", [])]
        missing_archives = [p for p in vehicle_archives + spot_archives if not p.is_file()]
        yaml_path = PROJECT / str(manifest.get("vehicle_yaml", ""))
        if missing_archives or not yaml_path.is_file():
            print("Prepared manifest exists but some generated files are missing; rebuilding conversion outputs.")
            reuse_prepared = False
        else:
            vehicle = {"yaml": manifest["vehicle_yaml"]}
            print("Reusing previously prepared conversion archives and YOLO dataset.")
            print(f"Vehicle frames: {manifest.get('vehicle_frames')}")
            print(f"Occupancy crops: {manifest.get('occupancy_crops')}")

    if not reuse_prepared:
        print("Loading extracted COCO annotations...")
        car_docs = load_coco_collection(CAR_JSON_ROOT, "cars")
        spot_docs = load_coco_collection(SPOT_JSON_ROOT, "spots")
        print(f"Vehicle annotation files: {len(car_docs)}")
        print(f"Parking-space annotation files: {len(spot_docs)}")

        print("Preparing vehicle detection dataset...")
        vehicle = prepare_vehicle_dataset(car_docs, args.max_vehicle_frames_per_camera)
        vehicle_archives = build_vehicle_archives(vehicle)
        print(f"Vehicle frames ready: {len(vehicle['records'])}; grouped splits: {vehicle['split_counts']}")
        print(f"Vehicle YOLO YAML: {vehicle['yaml']}")
        if vehicle["missing_images"]:
            print(f"WARNING: missing vehicle source images: {len(vehicle['missing_images'])}")

        print("Preparing parking-space polygon crops...")
        spot_samples, spot_summary = prepare_spot_samples(spot_docs, args.max_spots_per_camera_per_class)
        spot_archives = build_spot_archives(spot_samples)
        total_spots = sum(map(len, spot_samples.values()))
        print(f"Occupancy crops ready: {total_spots}")
        print(f"Occupancy class counts: {json.dumps(spot_summary['counts'], indent=2)}")
        if spot_summary["missing_images"]:
            print(f"WARNING: missing occupancy source images: {len(spot_summary['missing_images'])}")

        manifest = {
            "source": SOURCE_URL,
            "license_note": LICENSE_NOTE,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "vehicle_frames": len(vehicle["records"]),
            "vehicle_camera_counts": vehicle["camera_counts"],
            "vehicle_splits": vehicle["split_counts"],
            "vehicle_yaml": vehicle["yaml"],
            "vehicle_archives": [str(p.relative_to(PROJECT)) for p in vehicle_archives],
            "vehicle_missing_images": len(vehicle["missing_images"]),
            "occupancy_crops": total_spots,
            "occupancy_counts": spot_summary["counts"],
            "occupancy_archives": [str(p.relative_to(PROJECT)) for p in spot_archives],
            "occupancy_missing_images": len(spot_summary["missing_images"]),
            "occupancy_sample_cap_per_camera_per_class": args.max_spots_per_camera_per_class,
            "category_mapping": {"COCO 0 empty": "vacant_space", "COCO 1 occupied": "occupied_space"},
        }
        STAGING_ROOT.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Conversion manifest: {manifest_path.relative_to(PROJECT)}")

    if reuse_prepared:
        print(f"Vehicle YOLO YAML: {vehicle['yaml']}")
        print(f"Vehicle archives: {len(vehicle_archives)}; occupancy archives: {len(spot_archives)}")

    if args.prepare_only:
        print("PREPARE-ONLY COMPLETE. No API import was attempted.")
        print("Review the manifest, then rerun with --upload to import into ParkSense.")
        return 0

    if not (args.api.startswith("http://127.0.0.1") or args.api.startswith("http://localhost")):
        raise RuntimeError("This importer is restricted to localhost; do not send local dataset archives to a remote host.")
    print("Connecting to ParkSense API...")
    request, upload, csrf = login_to_api(args.api)
    state = load_state()
    state["csrf_token"] = csrf
    save_state(state)

    vehicle_id = create_or_resume_dataset(
        request, state, "vehicle_detection", "CNRPark-EXT Vehicle Detection",
        "vehicle_detection", ["car"],
    )
    upload_batches(request, upload, csrf, state, "vehicle_detection", vehicle_id, vehicle_archives)

    occupancy_id = create_or_resume_dataset(
        request, state, "slot_occupancy", "CNRPark-EXT Parking-Slot Occupancy Crops",
        "slot_occupancy", ["vacant_space", "occupied_space"],
    )
    upload_batches(request, upload, csrf, state, "slot_occupancy", occupancy_id, spot_archives)

    state["vehicle_dataset_id"] = vehicle_id
    state["occupancy_dataset_id"] = occupancy_id
    state["vehicle_dataset_yaml"] = vehicle["yaml"]
    save_state(state)
    print("\nIMPORT COMPLETE")
    print(f"Vehicle dataset ID: {vehicle_id}")
    print(f"Occupancy dataset ID: {occupancy_id}")
    print(f"Vehicle YOLO training YAML: {vehicle['yaml']}")
    print("Open http://127.0.0.1:8000 -> Dataset Manager to verify both imports.")
    print("The occupancy dataset is ready for the ParkSense slot-classifier training workflow.")
    print("The vehicle YOLO dataset is ready for a compatible detector training backend and base checkpoint.")
    if args.train_occupancy_classifier:
        training_service = PROJECT / "backend/parksense/training/service.py"
        if not training_service.is_file() or "ParkSense grouped train/test split" not in training_service.read_text(encoding="utf-8"):
            raise RuntimeError("Group-aware training patch is not installed. Run scripts/patch_group_aware_slot_training.py first.")
        job = request("POST", "/api/v1/training/runs", {
            "task": "toy_slot_classifier",
            "dataset_id": occupancy_id,
            "seed": 42,
        }, headers={"X-CSRF-Token": csrf})
        print("OCCUPANCY TRAINING JOB QUEUED:")
        print(json.dumps(job, indent=2))
        print("Monitor Training Lab or GET /api/v1/training/runs while the ParkSense worker is running.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted. Completed API batches are recorded in import_state.json; rerun with --upload to resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
