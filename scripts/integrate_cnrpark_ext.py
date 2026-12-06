#!/usr/bin/env python3
"""Prepare and import official CNRPark + CNR-EXT occupancy patches into ParkSense AI.

Expected raw archives in data/datasets/cnrpark_ext/raw/:
  CNRPark-Patches-150x150.zip
  CNR-EXT-Patches-150x150.zip
  splits.zip

The app importer accepts image files paired with YOLO-format labels. Each CNR
parking patch is represented by a full-image box and an occupancy class.
CNR labels: 0=free, 1=busy. ParkSense labels: 0=occupied_space, 1=vacant_space.
"""
from __future__ import annotations

import getpass
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
import http.cookiejar
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "datasets" / "cnrpark_ext" / "raw"
WORK = ROOT / "data" / "datasets" / "cnrpark_ext" / "work"
STATE_PATH = ROOT / "data" / "datasets" / "cnrpark_ext" / "import_state.json"
BASE = "http://127.0.0.1:8000"
CHUNK_IMAGES = 8000  # 16,002 ZIP members including labels and metadata; app cap is 20,000.
DATASET_NAME = "CNRPark+EXT Parking Occupancy"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ["occupied_space", "vacant_space"]  # class 0=occupied, class 1=vacant


def log(message: str) -> None:
    print(message, flush=True)


def norm_path(value: str) -> str:
    value = value.strip().strip('"').strip("'").replace("\\", "/")
    value = re.sub(r"^\./+", "", value)
    return "/".join(p for p in value.split("/") if p not in ("", "."))


def group_for_cnr_ext(member: str) -> str:
    parts = member.split("/")
    cam = next((p.lower() for p in parts if re.fullmatch(r"camera\d+", p, re.I)), "camera_unknown")
    day = next((p for p in parts if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p)), "day_unknown")
    return f"CNR_EXT_{cam}_{day}"


def group_for_cnrpark(member: str) -> str:
    parts = member.split("/")
    cam = next((p.upper() for p in parts if p.upper() in {"A", "B"}), "camera_unknown")
    m = re.search(r"(\d{8})_\d{4}_", PurePosixPath(member).name)
    day = m.group(1) if m else "day_unknown"
    return f"CNRPARK_{cam}_{day}"


def extract_cnrpark_records(zf: zipfile.ZipFile) -> list[dict]:
    records = []
    for info in zf.infolist():
        if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in IMAGE_EXTS:
            continue
        parts = [p.lower() for p in norm_path(info.filename).split("/")]
        label_folder = next((p for p in parts if p in {"busy", "free"}), None)
        if label_folder is None:
            continue
        # CNRPark folder names are authoritative: busy=occupied, free=vacant.
        class_id = 0 if label_folder == "busy" else 1
        records.append({
            "source": "cnrpark",
            "member": info.filename,
            "class_id": class_id,
            "group": group_for_cnrpark(norm_path(info.filename)),
        })
    return records


def parse_manifest_line(line: str):
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    fields = line.rsplit(None, 1)
    if len(fields) != 2:
        return None
    path, raw_label = fields[0], fields[1]
    if PurePosixPath(path).suffix.lower() not in IMAGE_EXTS:
        return None
    if raw_label not in {"0", "1", "free", "busy"}:
        return None
    # Official CNR-EXT manifests: 0=free, 1=busy.
    if raw_label in {"0", "free"}:
        class_id = 1
    else:
        class_id = 0
    return norm_path(path), class_id


def image_lookup(zf: zipfile.ZipFile):
    exact = {}
    basenames = {}
    for info in zf.infolist():
        if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in IMAGE_EXTS:
            continue
        key = norm_path(info.filename)
        exact[key] = info.filename
        basenames.setdefault(PurePosixPath(key).name, []).append(info.filename)
    return exact, basenames


def resolve_image_path(raw: str, exact: dict, basenames: dict):
    p = norm_path(raw)
    candidates = [p]
    # Official manifests may include a parent directory not present in the ZIP.
    for marker in ("PATCHES/", "CNR-EXT-Patches-150x150/", "CNRPark-Patches-150x150/"):
        idx = p.find(marker)
        if idx >= 0:
            candidates.append(p[idx:])
    parts = p.split("/")
    for i in range(1, len(parts)):
        candidates.append("/".join(parts[i:]))
    for candidate in candidates:
        if candidate in exact:
            return exact[candidate]
    matches = basenames.get(PurePosixPath(p).name, [])
    if len(matches) == 1:
        return matches[0]
    return None


def extract_cnr_ext_records(patches_zip: zipfile.ZipFile, splits_zip: zipfile.ZipFile) -> list[dict]:
    exact, basenames = image_lookup(patches_zip)
    if not exact:
        raise RuntimeError("No image patches found inside CNR-EXT-Patches-150x150.zip")

    labels: dict[str, int] = {}
    manifests_seen = 0
    matched_lines = 0
    # The official page describes LABELS split files with lines: IMAGE_PATH LABEL.
    # They may be present in the patch archive, splits archive, or both.
    for archive in (patches_zip, splits_zip):
        for info in archive.infolist():
            if info.is_dir() or PurePosixPath(info.filename).suffix.lower() != ".txt":
                continue
            try:
                text = archive.read(info).decode("utf-8-sig", errors="replace")
            except Exception:
                continue
            parsed_any = False
            for line in text.splitlines():
                parsed = parse_manifest_line(line)
                if not parsed:
                    continue
                raw_path, class_id = parsed
                member = resolve_image_path(raw_path, exact, basenames)
                if member is None:
                    continue
                parsed_any = True
                matched_lines += 1
                old = labels.get(member)
                if old is not None and old != class_id:
                    raise RuntimeError(f"Conflicting labels for {member}: {old} vs {class_id}")
                labels[member] = class_id
            if parsed_any:
                manifests_seen += 1
                log(f"Read labelled entries from {info.filename}")

    if not labels:
        candidates = [i.filename for i in splits_zip.infolist() if not i.is_dir() and PurePosixPath(i.filename).suffix.lower() in {".txt", ".csv"}]
        raise RuntimeError(
            "No CNR-EXT labels matched the patch images. Label-list files found: "
            + json.dumps(candidates[:40], indent=2)
        )

    records = []
    for member, class_id in labels.items():
        records.append({
            "source": "cnr_ext",
            "member": member,
            "class_id": class_id,
            "group": group_for_cnr_ext(norm_path(member)),
        })
    log(f"CNR-EXT matched {len(records):,} images from {manifests_seen} label manifests ({matched_lines:,} matched rows before deduplication).")
    return records


def api_client():
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def call(method: str, path: str, payload=None, body=None, headers=None, timeout=300):
        h = dict(headers or {})
        data = body
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            h["Content-Type"] = "application/json"
        req = urllib.request.Request(BASE + path, data=data, headers=h, method=method)
        try:
            with opener.open(req, timeout=timeout) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc

    return call


def make_shard(records, start_index, shard_path: Path, archives: dict):
    end_index = min(start_index + CHUNK_IMAGES, len(records))
    with zipfile.ZipFile(shard_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
        out.writestr("classes.txt", "\n".join(CLASS_NAMES) + "\n")
        out.writestr("dataset_info.json", json.dumps({
            "dataset": "CNRPark+EXT",
            "source": "https://cnrpark.it/",
            "license": "Open Data Commons Open Database License (ODbL) v1.0",
            "label_mapping": {"0": "occupied_space (busy)", "1": "vacant_space (free)"},
            "shard_start": start_index,
            "shard_end_exclusive": end_index,
            "source_citation": "Amato et al., Deep learning for decentralized parking lot occupancy detection, Expert Systems with Applications, 72, 327–334, 2017."
        }, indent=2))
        for global_idx in range(start_index, end_index):
            row = records[global_idx]
            basename = PurePosixPath(row["member"]).name
            ext = PurePosixPath(basename).suffix.lower() or ".jpg"
            stem = f"{global_idx:07d}_{Path(basename).stem}"
            group = re.sub(r"[^A-Za-z0-9_-]+", "_", row["group"])
            image_name = f"images/{group}/{stem}{ext}"
            label_name = f"labels/{group}/{stem}.txt"
            source_zip = archives[row["source"]]
            raw = source_zip.read(row["member"])
            out.writestr(image_name, raw)
            out.writestr(label_name, f"{row['class_id']} 0.5 0.5 1.0 1.0\n")
    return end_index - start_index


def multipart_upload(call, dataset_id: str, archive_path: Path, csrf: str):
    boundary = "----ParkSenseCNRPark" + hashlib.sha256(archive_path.name.encode()).hexdigest()[:24]
    content = archive_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{archive_path.name}"\r\n'
        "Content-Type: application/zip\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    if len(content) > 900 * 1024 * 1024:
        raise RuntimeError(f"Shard exceeds safe upload size: {len(content)} bytes")
    return call(
        "POST",
        f"/api/v1/datasets/{dataset_id}/archive",
        body=body,
        headers={"X-CSRF-Token": csrf, "Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=900,
    )


def main():
    required = [
        RAW / "CNRPark-Patches-150x150.zip",
        RAW / "CNR-EXT-Patches-150x150.zip",
        RAW / "splits.zip",
    ]
    for p in required:
        if not p.is_file():
            raise RuntimeError(f"Missing archive: {p}. Download it before running this script.")
        if not zipfile.is_zipfile(p):
            raise RuntimeError(f"Invalid ZIP archive: {p}")
    WORK.mkdir(parents=True, exist_ok=True)

    log("Indexing CNRPark and CNR-EXT archives...")
    with zipfile.ZipFile(required[0]) as cnrpark, zipfile.ZipFile(required[1]) as cnrext, zipfile.ZipFile(required[2]) as splits:
        basic_records = extract_cnrpark_records(cnrpark)
        ext_records = extract_cnr_ext_records(cnrext, splits)
        records = basic_records + ext_records
        # Stable ordering is essential for safe resume using the local state file.
        records.sort(key=lambda r: (r["source"], r["group"], r["member"]))
        if not records:
            raise RuntimeError("No labelled parking patches were found.")
        groups = {r["group"] for r in records}
        log(f"CNRPark base patches: {len(basic_records):,}")
        log(f"CNR-EXT patches:       {len(ext_records):,}")
        log(f"Total labelled patches: {len(records):,}")
        log(f"Camera/day groups:      {len(groups):,}")

        call = api_client()
        health = call("GET", "/api/v1/system/health")
        if health.get("status") != "ok":
            raise RuntimeError(f"ParkSense API is not healthy: {health}")
        setup = call("GET", "/api/v1/auth/setup-status")
        if setup.get("needs_admin"):
            raise RuntimeError("No administrator exists. Create the first administrator in ParkSense before dataset import.")

        username = input("ParkSense admin/trainer username: ").strip()
        password = getpass.getpass("ParkSense password: ")
        call("POST", "/api/v1/auth/login", payload={"username": username, "password": password})
        csrf = call("GET", "/api/v1/auth/csrf")["csrf_token"]
        headers = {"X-CSRF-Token": csrf}

        datasets = call("GET", "/api/v1/datasets").get("items", [])
        existing = next((d for d in datasets if d["name"] == DATASET_NAME), None)
        state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else None
        if existing:
            if not state or state.get("dataset_id") != existing["id"]:
                raise RuntimeError(
                    f"Dataset '{DATASET_NAME}' already exists (id={existing['id']}) but local import_state.json does not match. "
                    "Stopping to prevent duplicate image imports."
                )
            dataset_id = existing["id"]
            log(f"Resuming existing dataset {dataset_id}")
        else:
            result = call("POST", "/api/v1/datasets", payload={
                "name": DATASET_NAME,
                "task": "slot_occupancy",
                "format": "yolo",
                "license": "ODbL-1.0",
                "provenance": {
                    "source": "https://cnrpark.it/",
                    "datasets": ["CNRPark-Patches-150x150", "CNR-EXT-Patches-150x150"],
                    "license": "Open Data Commons Open Database License (ODbL) v1.0",
                    "task": "parking-space occupancy classification",
                    "classes": ["occupied_space", "vacant_space"],
                    "source_label_mapping": {"0": "free", "1": "busy"},
                    "converted_label_mapping": {"0": "occupied_space", "1": "vacant_space"},
                    "citation": "Amato et al., Deep learning for decentralized parking lot occupancy detection, Expert Systems with Applications, 72, 327–334, 2017."
                }
            }, headers=headers)
            dataset_id = result["id"]
            state = {"dataset_id": dataset_id, "dataset_name": DATASET_NAME, "imported_shards": [], "expected_images": len(records)}
            STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            STATE_PATH.write_text(json.dumps(state, indent=2))
            log(f"Created dataset {dataset_id}")

        imported = set(state.get("imported_shards", []))
        total_shards = (len(records) + CHUNK_IMAGES - 1) // CHUNK_IMAGES
        for shard_number, start in enumerate(range(0, len(records), CHUNK_IMAGES), start=1):
            shard_name = f"cnrpark_ext_{shard_number:03d}.zip"
            if shard_name in imported:
                log(f"[{shard_number}/{total_shards}] Already imported; skipping {shard_name}")
                continue
            shard_path = WORK / shard_name
            count = make_shard(records, start, shard_path, {"cnrpark": cnrpark, "cnr_ext": cnrext})
            members_count = count * 2 + 2
            if members_count > 20000:
                raise RuntimeError(f"Internal shard too large: {members_count} ZIP members")
            log(f"[{shard_number}/{total_shards}] Uploading {count:,} images ({shard_path.stat().st_size / 1024 / 1024:.1f} MiB)...")
            result = multipart_upload(call, dataset_id, shard_path, csrf)
            log(f"Imported {result.get('images_imported')} images and {result.get('annotations_imported')} annotations")
            imported.add(shard_name)
            state["imported_shards"] = sorted(imported)
            state["last_import_result"] = result
            STATE_PATH.write_text(json.dumps(state, indent=2))
            shard_path.unlink(missing_ok=True)

        log("Creating camera/day-grouped train/validation/test split...")
        split = call("POST", f"/api/v1/datasets/{dataset_id}/split", payload={"seed": 42}, headers=headers)
        log("DATASET SPLIT: " + json.dumps(split, indent=2))
        state["split_result"] = split
        state["completed"] = True
        STATE_PATH.write_text(json.dumps(state, indent=2))
        log("DATASET IMPORT COMPLETE")
        log(f"Dataset ID: {dataset_id}")
        log(f"Imported images expected: {len(records):,}")
        log("Open http://127.0.0.1:8000 and select Dataset Manager.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed shard imports are recorded; rerun to resume.", flush=True)
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nDATASET INTEGRATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
