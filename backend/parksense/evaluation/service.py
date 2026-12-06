from __future__ import annotations
import time
from pathlib import Path
import cv2
from sqlalchemy import select
from ..db.models import Annotation, DatasetImage
from ..core.config import data_root
from ..vision.tracking.tracker import iou


def detection_metrics(predictions: list[dict], ground_truth: list[dict], iou_threshold: float = .5):
    """Greedy class-aware IoU matching for one image/frame."""
    used=set();tp=0
    for pred in predictions:
        best=(-1,None)
        for idx,gt in enumerate(ground_truth):
            if idx in used or pred.get('class_name')!=gt.get('class_name'):
                continue
            score=iou(pred['bbox_xyxy'],gt['bbox_xyxy'])
            if score>best[0]:best=(score,idx)
        if best[0]>=iou_threshold:
            tp+=1;used.add(best[1])
    fp=len(predictions)-tp;fn=len(ground_truth)-tp
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    f1=2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else None
    return {'true_positive':tp,'false_positive':fp,'false_negative':fn,'precision':precision,'recall':recall,'f1':f1,'iou_threshold':iou_threshold}


def evaluate_detector_on_dataset(db, model, dataset, project_root: Path, device: str = 'cpu', confidence: float = .25):
    """Run the selected real detector over the dataset's held-out test split.

    Metrics are calculated server-side from stored annotations and actual model outputs.
    Client-supplied prediction/ground-truth JSON is deliberately not accepted for model
    validation because it can be fabricated and must never promote a model to validated.
    """
    from ..vision.detectors import build_detector
    rows=list(db.scalars(select(DatasetImage).where(DatasetImage.dataset_id==dataset.id,DatasetImage.split=='test').order_by(DatasetImage.id)))
    if not rows:
        raise ValueError('Dataset has no test-split images. Split the dataset and make sure the held-out test split contains images.')
    weights=(project_root/model.weights_relpath).resolve() if model.weights_relpath else None
    if not weights or project_root.resolve() not in weights.parents or not weights.is_file():
        raise ValueError('Model checkpoint is missing or is outside the project directory.')
    detector=build_detector(model.backend,str(weights),device)
    total={'true_positive':0,'false_positive':0,'false_negative':0}
    valid_images=0;skipped_images=0;latencies=[];gt_total=0
    for index,row in enumerate(rows):
        image_path=data_root()/'datasets'/row.storage_name
        frame=cv2.imread(str(image_path))
        if frame is None:
            skipped_images+=1;continue
        gt=[]
        anns=list(db.scalars(select(Annotation).where(Annotation.image_row_id==row.id)))
        for ann in anns:
            x,y,w,h=__import__('json').loads(ann.bbox_json)
            gt.append({'class_name':ann.class_name,'bbox_xyxy':[x,y,x+w,y+h]})
        if not gt:
            # Unlabelled test images are not silently treated as negatives; they are excluded.
            skipped_images+=1;continue
        t0=time.perf_counter()
        dets=detector.detect(frame,frame_index=index,timestamp_s=0.0,confidence=confidence)
        latencies.append((time.perf_counter()-t0)*1000)
        pred=[{'class_name':d.class_name,'bbox_xyxy':list(d.bbox_xyxy)} for d in dets]
        m=detection_metrics(pred,gt)
        for key in ('true_positive','false_positive','false_negative'):total[key]+=m[key]
        gt_total+=len(gt);valid_images+=1
    if valid_images==0 or gt_total==0:
        raise ValueError('No labelled test images could be evaluated. Add valid annotations to test-split images.')
    tp,fp,fn=total['true_positive'],total['false_positive'],total['false_negative']
    precision=tp/(tp+fp) if tp+fp else 0.0
    recall=tp/(tp+fn) if tp+fn else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    latencies_sorted=sorted(latencies)
    def percentile(p):
        if not latencies_sorted:return None
        return round(latencies_sorted[min(len(latencies_sorted)-1,max(0,int((len(latencies_sorted)-1)*p)))],3)
    return {
        **total,'precision':round(precision,6),'recall':round(recall,6),'f1':round(f1,6),
        'iou_threshold':.5,'test_images_evaluated':valid_images,'test_images_skipped':skipped_images,
        'ground_truth_objects':gt_total,'latency_ms_median':percentile(.5),'latency_ms_p95':percentile(.95),
        'throughput_fps':round(1000/(sum(latencies)/len(latencies)),3) if latencies else None,
        'dataset_id':dataset.public_id,'dataset_name':dataset.name,'dataset_split':'test',
        'model_id':model.public_id,'model_backend':model.backend,'device':device,
        'evaluation_origin':'actual_model_inference_on_annotated_test_split',
        'note':'This is an IoU=0.5 aggregate precision/recall/F1 evaluation. It is not a full COCO mAP calculation.'
    }
