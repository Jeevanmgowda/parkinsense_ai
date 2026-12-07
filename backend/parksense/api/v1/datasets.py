from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session
import zipfile

from ...annotation.service import export_yolo, save_annotations
from ...core.paths import data_root
from ...datasets.service import create_dataset, import_dataset_archive, split_dataset
from ...db.models import Annotation, Dataset, DatasetImage, User
from ...ingest.service import save_upload
from ...schemas import CreateDatasetRequest, SaveAnnotationsRequest, SplitDatasetRequest
from ..deps import audit_event, auth_user, get_db, jload, require_csrf, require_role

router = APIRouter(prefix="/api/v1", tags=["datasets"])


@router.get("/datasets")
def list_datasets(
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    out = []
    for d in db.scalars(select(Dataset).order_by(desc(Dataset.created_at)).offset(offset).limit(limit)):
        n = db.scalar(select(func.count(DatasetImage.id)).where(DatasetImage.dataset_id == d.id)) or 0
        out.append(
            {
                "id": d.public_id,
                "name": d.name,
                "task": d.task,
                "format": d.format,
                "version": d.version,
                "license": d.license_name,
                "images": n,
                "provenance": jload(d.provenance_json),
            }
        )
    return {"items": out}


@router.post("/datasets")
def new_dataset(
    payload: CreateDatasetRequest,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    name = payload.name.strip()
    if not name:
        raise HTTPException(422, "Dataset name required")
    d = create_dataset(db, name, payload.task, payload.format, payload.license, payload.provenance)
    audit_event(db, user, "dataset.create", "dataset", {"id": d.public_id})
    db.commit()
    return {"id": d.public_id, "name": d.name}


@router.post("/datasets/{dataset_id}/archive")
async def dataset_archive(
    dataset_id: str,
    file: UploadFile = File(...),
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    d = db.scalar(select(Dataset).where(Dataset.public_id == dataset_id))
    if not d:
        raise HTTPException(404, "Dataset not found")
    if Path(file.filename or "").suffix.lower() != ".zip":
        raise HTTPException(415, "Dataset import must be a ZIP archive")
    tmp_dir = data_root() / "imports"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    archive = tmp_dir / f"{uuid.uuid4().hex}.zip"
    size = 0
    try:
        with archive.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > 1024 * 1024 * 1024:
                    raise HTTPException(413, "Dataset ZIP exceeds 1 GiB upload limit")
                out.write(chunk)
        if not zipfile.is_zipfile(archive):
            raise HTTPException(415, "Uploaded file is not a valid ZIP archive")
        try:
            result = import_dataset_archive(db, d, archive)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        audit_event(db, user, "dataset.archive_import", "dataset", {"dataset_id": d.public_id, **result})
        db.commit()
        return {"dataset_id": d.public_id, **result}
    finally:
        archive.unlink(missing_ok=True)


@router.post("/datasets/{dataset_id}/images")
async def dataset_image(
    dataset_id: str,
    file: UploadFile = File(...),
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    d = db.scalar(select(Dataset).where(Dataset.public_id == dataset_id))
    if not d:
        raise HTTPException(404, "Dataset not found")
    root = data_root()
    row = await save_upload(file, "image", 25 * 1024 * 1024, db, root)
    dest = root / "datasets" / f"{d.public_id}_{row.storage_name}"
    shutil.copy2(root / "images" / row.storage_name, dest)
    di = DatasetImage(
        dataset_id=d.id,
        image_id=row.id,
        storage_name=dest.name,
        width=row.width,
        height=row.height,
        group_key=Path(row.original_name).stem,
    )
    db.add(di)
    db.commit()
    db.refresh(di)
    return {"id": di.public_id, "filename": row.original_name, "width": di.width, "height": di.height}


@router.get("/datasets/{dataset_id}/images")
def dataset_images(
    dataset_id: str,
    user: User = Depends(auth_user),
    db: Session = Depends(get_db),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    d = db.scalar(select(Dataset).where(Dataset.public_id == dataset_id))
    if not d:
        raise HTTPException(404, "Dataset not found")
    rows = db.scalars(select(DatasetImage).where(DatasetImage.dataset_id == d.id).offset(offset).limit(limit))
    return {
        "items": [
            {
                "id": i.public_id,
                "width": i.width,
                "height": i.height,
                "split": i.split,
                "annotation_count": db.scalar(select(func.count(Annotation.id)).where(Annotation.image_row_id == i.id)) or 0,
            }
            for i in rows
        ]
    }


@router.get("/dataset-images/{image_id}/file")
def dataset_image_file(image_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    i = db.scalar(select(DatasetImage).where(DatasetImage.public_id == image_id))
    if not i:
        raise HTTPException(404, "Image not found")
    return FileResponse(data_root() / "datasets" / i.storage_name)


@router.get("/dataset-images/{image_id}/annotations")
def get_annotations(image_id: str, user: User = Depends(auth_user), db: Session = Depends(get_db)):
    i = db.scalar(select(DatasetImage).where(DatasetImage.public_id == image_id))
    if not i:
        raise HTTPException(404, "Image not found")
    return {
        "items": [
            {"id": a.public_id, "class_name": a.class_name, "bbox": jload(a.bbox_json)}
            for a in db.scalars(select(Annotation).where(Annotation.image_row_id == i.id))
        ]
    }


@router.put("/dataset-images/{image_id}/annotations")
def put_annotations(
    image_id: str,
    payload: SaveAnnotationsRequest,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    i = db.scalar(select(DatasetImage).where(DatasetImage.public_id == image_id))
    if not i:
        raise HTTPException(404, "Image not found")
    try:
        n = save_annotations(db, i.id, [item.model_dump() for item in payload.items])
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"saved": True, "count": n}


@router.post("/datasets/{dataset_id}/split")
def split_dataset_route(
    dataset_id: str,
    payload: SplitDatasetRequest,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
    _: str = Depends(require_csrf),
):
    d = db.scalar(select(Dataset).where(Dataset.public_id == dataset_id))
    if not d:
        raise HTTPException(404, "Dataset not found")
    return split_dataset(db, d, payload.seed)


@router.get("/datasets/{dataset_id}/export/yolo")
def export_dataset(
    dataset_id: str,
    user: User = Depends(require_role("trainer")),
    db: Session = Depends(get_db),
):
    d = db.scalar(select(Dataset).where(Dataset.public_id == dataset_id))
    if not d:
        raise HTTPException(404, "Dataset not found")
    path, _classes = export_yolo(db, d.id)
    shutil.make_archive(str(path), "zip", path)
    return FileResponse(str(path) + ".zip", filename=f"{d.name}_yolo.zip", media_type="application/zip")
