#!/usr/bin/env python3
"""Explicit opt-in fetch for Torchvision SSDLite COCO weights."""
import argparse, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['torchvision'],required=True);p.add_argument('--yes',action='store_true');a=p.parse_args()
    try:
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
        weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    except Exception as e:print(f'Torchvision detector weights unavailable: {e}',file=sys.stderr);return 2
    url=weights.url
    print('Selected weights: Torchvision SSDLite320 MobileNetV3 Large COCO')
    print('Source URL:',url)
    print('Approximate size: model weights are a remote download; check the source page before accepting.')
    print('Code licence: torchvision detection code is BSD-3-Clause; exact pretrained weight/data terms must be reviewed before redistribution.')
    if not a.yes and input('Download this checkpoint now? [y/N] ').strip().lower()!='y':print('Cancelled.');return 0
    try:
        import torch
        state=weights.get_state_dict(progress=True,check_hash=True)
        out=Path(__file__).resolve().parents[1]/'data'/'models'/'torchvision_ssdlite_coco.pth';out.parent.mkdir(parents=True,exist_ok=True)
        torch.save(state,out)
        digest=__import__('hashlib').sha256(out.read_bytes()).hexdigest()
        # Register the downloaded file as a candidate, never as validated.
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root))
        from backend.parksense.db.session import make_engine, make_session_factory, initialize
        from backend.parksense.db.models import ModelVersion
        from sqlalchemy import select
        engine=make_engine(root/'data'/'parksense_ai.db');initialize(engine);Factory=make_session_factory(engine)
        rel=out.relative_to(root).as_posix()
        with Factory() as db:
            exists=db.scalar(select(ModelVersion).where(ModelVersion.name=='Torchvision SSDLite COCO',ModelVersion.version=='COCO-DEFAULT'))
            if not exists:
                db.add(ModelVersion(name='Torchvision SSDLite COCO',version='COCO-DEFAULT',kind='pretrained',backend='torchvision',task='vehicle_detection',weights_relpath=rel,checksum=digest,status='candidate',license_name='Torchvision BSD-3-Clause code; pretrained weight/data terms require review'))
                db.commit()
        print('Saved:',out);print('SHA256:',digest);print('Registered as candidate; evaluate and activate it in the Model Registry.');return 0
    except Exception as e:print('Download failed:',e,file=sys.stderr);return 1
if __name__=='__main__':raise SystemExit(main())
