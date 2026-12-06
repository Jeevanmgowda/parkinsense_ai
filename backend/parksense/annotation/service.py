from __future__ import annotations
import json
from pathlib import Path
from sqlalchemy import select
from ..db.models import Annotation,DatasetImage
from ..core.config import data_root

VALID_CLASSES={'car','motorcycle','bus','truck','bicycle','occupied_space','vacant_space'}
def save_annotations(db,image_row_id:int,items:list[dict]):
    image=db.get(DatasetImage,image_row_id)
    if not image:raise ValueError('Dataset image not found')
    # Replace the image annotation set atomically.
    db.query(Annotation).filter_by(image_row_id=image_row_id).delete()
    for item in items:
        cls=str(item['class_name'])
        if cls not in VALID_CLASSES:raise ValueError(f'Unsupported class: {cls}')
        x,y,w,h=[float(v) for v in item['bbox']]
        if min(x,y,w,h)<0 or w<=0 or h<=0 or x+w>image.width or y+h>image.height:raise ValueError('Bounding box is outside image bounds')
        db.add(Annotation(image_row_id=image_row_id,class_name=cls,bbox_json=json.dumps([x,y,w,h])))
    db.commit();return len(items)

def export_yolo(db,dataset_id:int):
    dataset_images=list(db.scalars(select(DatasetImage).where(DatasetImage.dataset_id==dataset_id)))
    classes=sorted({a.class_name for r in dataset_images for a in db.scalars(select(Annotation).where(Annotation.image_row_id==r.id))})
    class_map={name:i for i,name in enumerate(classes)};out=data_root()/'datasets'/f'export_{dataset_id}';out.mkdir(parents=True,exist_ok=True)
    for r in dataset_images:
        lines=[]
        for a in db.scalars(select(Annotation).where(Annotation.image_row_id==r.id)):
            x,y,w,h=json.loads(a.bbox_json);lines.append(f'{class_map[a.class_name]} {(x+w/2)/r.width:.6f} {(y+h/2)/r.height:.6f} {w/r.width:.6f} {h/r.height:.6f}')
        (out/f'{Path(r.storage_name).stem}.txt').write_text('\n'.join(lines))
    (out/'classes.txt').write_text('\n'.join(classes));return out,classes
