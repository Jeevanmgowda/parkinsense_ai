from __future__ import annotations
import json, random, zipfile
from pathlib import Path, PurePosixPath
import cv2
from sqlalchemy import select
from ..core.config import data_root
from ..db.models import Dataset, DatasetImage, Annotation


def create_dataset(db,name,task='vehicle_detection',fmt='images',license_name='unspecified',provenance=None):
    row=Dataset(name=name,task=task,format=fmt,license_name=license_name,provenance_json=json.dumps(provenance or {}));db.add(row);db.commit();db.refresh(row);return row

def import_image_folder(db,dataset:Dataset,folder:Path):
    count=0
    for p in sorted(folder.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.webp'}:continue
        img=cv2.imread(str(p))
        if img is None:continue
        h,w=img.shape[:2];dest=f'{dataset.public_id}_{count:06d}{p.suffix.lower()}';out=data_root()/'datasets'/dest;out.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(out),img)
        row=DatasetImage(dataset_id=dataset.id,storage_name=dest,width=w,height=h,group_key=p.parent.name);db.add(row);count+=1
    db.commit();return count

def split_dataset(db,dataset:Dataset,seed=42,ratios=(.7,.2,.1)):
    rows=list(db.scalars(select(DatasetImage).where(DatasetImage.dataset_id==dataset.id)))
    groups={}
    for r in rows:groups.setdefault(r.group_key or r.public_id,[]).append(r)
    keys=list(groups);random.Random(seed).shuffle(keys);n=len(keys);a=int(n*ratios[0]);b=int(n*(ratios[0]+ratios[1]))
    train=set(keys[:a]);val=set(keys[a:b]);
    for k,items in groups.items():
        split='train' if k in train else 'val' if k in val else 'test'
        for r in items:r.split=split
    db.commit();return {'train':sum(1 for r in rows if r.split=='train'),'val':sum(1 for r in rows if r.split=='val'),'test':sum(1 for r in rows if r.split=='test'),'groups':n}

def zip_safe_extract(zip_path:Path,destination:Path):
    destination=destination.resolve();count=0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            target=(destination/PurePosixPath(info.filename)).resolve()
            if destination not in target.parents and target!=destination:raise ValueError('Archive contains path traversal')
        z.extractall(destination)
    return len(z.infolist())


def import_dataset_archive(db, dataset: Dataset, archive_path: Path, max_files: int = 20000,
                            max_uncompressed_bytes: int = 1_500_000_000):
    """Safely import images and optional YOLO labels from a ZIP archive.

    The archive is never extracted with ZipFile.extractall. Paths, symlinks, file counts,
    total uncompressed size and per-member sizes are validated before copying media.
    """
    import os
    import stat
    import uuid
    import cv2
    import numpy as np
    from pathlib import PurePosixPath
    from ..core.config import data_root

    image_exts={'.jpg','.jpeg','.png','.bmp','.webp'}
    with zipfile.ZipFile(archive_path) as zf:
        infos=[i for i in zf.infolist() if not i.is_dir()]
        if len(infos)>max_files:
            raise ValueError(f'Archive contains too many files ({len(infos)} > {max_files})')
        total=sum(i.file_size for i in infos)
        if total>max_uncompressed_bytes:
            raise ValueError('Archive expands beyond the configured import limit')
        members={}
        for info in infos:
            name=info.filename.replace('\\','/')
            rel=PurePosixPath(name)
            mode=(info.external_attr>>16)&0xFFFF
            if rel.is_absolute() or '..' in rel.parts or not rel.parts or stat.S_ISLNK(mode):
                raise ValueError(f'Unsafe archive member: {info.filename}')
            if info.file_size>250*1024*1024:
                raise ValueError(f'Archive member is too large: {info.filename}')
            members[str(rel)]=info
        # Read class names from a common YOLO metadata file when present.
        class_names=[]
        for candidate in ('classes.txt','names.txt'):
            if candidate in members:
                class_names=[x.strip() for x in zf.read(members[candidate]).decode('utf-8-sig').splitlines() if x.strip()]
                break
        if not class_names and 'data.yaml' in members:
            try:
                import yaml
                obj=yaml.safe_load(zf.read(members['data.yaml'])) or {}
                names=obj.get('names',[])
                if isinstance(names,dict): class_names=[str(names[k]) for k in sorted(names,key=lambda v:int(v) if str(v).isdigit() else str(v))]
                elif isinstance(names,list): class_names=[str(x) for x in names]
            except Exception:
                pass
        image_infos=[(name,info) for name,info in members.items() if PurePosixPath(name).suffix.lower() in image_exts]
        if not image_infos:
            raise ValueError('No supported JPEG, PNG, BMP or WebP images found in archive')
        labels_by_name={PurePosixPath(n).as_posix():i for n,i in members.items() if PurePosixPath(n).suffix.lower()=='.txt'}
        target_dir=data_root()/'datasets';target_dir.mkdir(parents=True,exist_ok=True)
        created=[];added=0;label_count=0
        try:
            for name,info in image_infos:
                raw=zf.read(info)
                arr=np.frombuffer(raw,dtype=np.uint8);image=cv2.imdecode(arr,cv2.IMREAD_COLOR)
                if image is None:
                    continue
                h,w=image.shape[:2]
                ext=PurePosixPath(name).suffix.lower()
                storage=f'{dataset.public_id}_{uuid.uuid4().hex}{ext}'
                out=target_dir/storage
                if not cv2.imwrite(str(out),image): raise RuntimeError(f'Could not store imported image: {name}')
                created.append(out)
                group=PurePosixPath(name).parent.as_posix()
                row=DatasetImage(dataset_id=dataset.id,storage_name=storage,width=w,height=h,group_key=group)
                db.add(row);db.flush();added+=1
                # Support common YOLO layouts: images/x.jpg -> labels/x.txt, or sibling x.txt.
                image_rel=PurePosixPath(name)
                candidate=str(image_rel.with_suffix('.txt'))
                label_candidate=None
                if candidate.replace('images/','labels/',1) in labels_by_name:
                    label_candidate=candidate.replace('images/','labels/',1)
                elif candidate in labels_by_name:
                    label_candidate=candidate
                if label_candidate:
                    lines=zf.read(labels_by_name[label_candidate]).decode('utf-8-sig').splitlines()
                    for line in lines:
                        parts=line.strip().split()
                        if len(parts)!=5: continue
                        try:cls=int(parts[0]);cx,cy,bw,bh=map(float,parts[1:])
                        except Exception:continue
                        if not (0<=cx<=1 and 0<=cy<=1 and 0<bw<=1 and 0<bh<=1):continue
                        cname=class_names[cls] if 0<=cls<len(class_names) else f'class_{cls}'
                        if cname not in {'car','motorcycle','bus','truck','bicycle','occupied_space','vacant_space'}:continue
                        x=(cx-bw/2)*w;y=(cy-bh/2)*h;box_w=bw*w;box_h=bh*h
                        if x<0 or y<0 or x+box_w>w or y+box_h>h:continue
                        db.add(Annotation(image_row_id=row.id,class_name=cname,bbox_json=json.dumps([x,y,box_w,box_h])))
                        label_count+=1
            if added==0:raise ValueError('Archive contained no decodable images')
            db.commit()
        except Exception:
            db.rollback()
            for p in created:p.unlink(missing_ok=True)
            raise
    return {'images_imported':added,'annotations_imported':label_count,'class_names':class_names,
            'archive_members':len(infos),'uncompressed_bytes':total}
