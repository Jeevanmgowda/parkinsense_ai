from __future__ import annotations
import hashlib, uuid
from pathlib import Path
import cv2
from fastapi import HTTPException, UploadFile
from ..core.config import data_root
from ..db.models import VideoFile, ImageFile

VIDEO_EXTS={'.mp4','.avi','.mov','.mkv','.m4v','.webm'}
IMAGE_EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}
async def save_upload(upload:UploadFile,kind:str,max_bytes:int,db,data_dir:Path|None=None):
    ext=Path(upload.filename or '').suffix.lower();allowed=VIDEO_EXTS if kind=='video' else IMAGE_EXTS
    if ext not in allowed:raise HTTPException(415,'Unsupported media extension')
    storage=f'{uuid.uuid4().hex}{ext}';folder='videos' if kind=='video' else 'images';base=data_dir or data_root();path=base/folder/storage;path.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256();size=0
    try:
        with path.open('wb') as f:
            while True:
                chunk=await upload.read(1024*1024)
                if not chunk:break
                size+=len(chunk)
                if size>max_bytes:raise HTTPException(413,'Upload exceeds configured size limit')
                h.update(chunk);f.write(chunk)
        if size==0:raise HTTPException(400,'Uploaded file is empty')
        digest=h.hexdigest()
        if kind=='video':
            cap=cv2.VideoCapture(str(path));ok,frame=cap.read();fps=float(cap.get(cv2.CAP_PROP_FPS) or 0);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));hh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
            if not ok or frame is None:raise HTTPException(415,'File could not be decoded as video')
            existing=next((x for x in db.query(VideoFile).filter_by(sha256=digest).all()),None)
            if existing:raise HTTPException(409,detail={'existing_id':existing.public_id,'message':'Duplicate video'})
            row=VideoFile(original_name=(upload.filename or 'video')[:255],storage_name=storage,sha256=digest,size_bytes=size,width=w,height=hh,fps=fps or None,frame_count=n or None,duration_s=(n/fps if fps>0 and n>0 else None))
        else:
            img=cv2.imread(str(path))
            if img is None:raise HTTPException(415,'File could not be decoded as image')
            hgt,w=img.shape[:2];existing=db.query(ImageFile).filter_by(sha256=digest).first()
            if existing:raise HTTPException(409,detail={'existing_id':existing.public_id,'message':'Duplicate image'})
            row=ImageFile(original_name=(upload.filename or 'image')[:255],storage_name=storage,sha256=digest,size_bytes=size,width=w,height=hgt)
        db.add(row);db.commit();db.refresh(row);return row
    except Exception:
        path.unlink(missing_ok=True);db.rollback();raise
